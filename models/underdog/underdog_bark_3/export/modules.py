# Copyright 2027 The LiteRT Torch Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Exportable PyTorch modules for Underdog Bark 3.0.

The modules wrap a loaded `transformers.ParakeetForTDT` and compute the same
values with static shapes and float masks only, so that the encoder runs on GPU
delegates: no boolean masks, `where`, or integer arithmetic.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

# Added to the attention scores of padded frames. Large enough to zero their
# softmax weight and within the float16 range.
_MASKED_SCORE = -30000.0
_LOG_ZERO_GUARD = 2.0**-24
_NORM_EPSILON = 1e-5


class BarkMelFrontend(nn.Module):
  """Waveform to normalized log-mel features, as `ParakeetFeatureExtractor`.

  The STFT is a product with a constant DFT basis. Masks are computed in
  float32, which is exact for sample counts below 2^24.
  """

  def __init__(self, feature_extractor: Any, mel_frames: int):
    super().__init__()
    self.mel_frames = int(mel_frames)
    self.hop_length = int(feature_extractor.hop_length)
    self.win_length = int(feature_extractor.win_length)
    self.preemphasis = float(feature_extractor.preemphasis)
    self.num_samples = self.mel_frames * self.hop_length
    n_fft = int(feature_extractor.n_fft)
    if self.win_length > 3 * self.hop_length or self.win_length > n_fft:
      raise ValueError(
          f'Unsupported STFT layout: win_length={self.win_length}, '
          f'hop_length={self.hop_length}, n_fft={n_fft}.'
      )
    self.num_bins = n_fft // 2 + 1

    window = torch.hann_window(
        self.win_length, periodic=False, dtype=torch.float64
    )
    sample = torch.arange(self.win_length, dtype=torch.float64)
    sample = sample + (n_fft - self.win_length) // 2
    frequency = torch.arange(self.num_bins, dtype=torch.float64)
    phase = 2.0 * math.pi * torch.outer(frequency, sample) / n_fft
    basis = torch.cat([torch.cos(phase) * window, -torch.sin(phase) * window])
    self.register_buffer('dft_basis', basis.float())
    self.register_buffer(
        'mel_filters', feature_extractor.mel_filters.float().clone()
    )
    self.register_buffer(
        'sample_index',
        torch.arange(self.num_samples, dtype=torch.float32)[None],
    )
    self.register_buffer(
        'frame_index', torch.arange(self.mel_frames, dtype=torch.float32)
    )

  def _frame(self, audio: torch.Tensor) -> torch.Tensor:
    """Returns centered `[mel_frames, win_length]` frames of `[1, samples]`."""
    hop, win, frames = self.hop_length, self.win_length, self.mel_frames
    left = win // 2
    right = (frames + 2) * hop - self.num_samples - left
    hops = F.pad(audio, (left, right)).reshape(frames + 2, hop)
    return torch.cat(
        [
            hops[:frames],
            hops[1 : frames + 1],
            hops[2 : frames + 2, : win - 2 * hop],
        ],
        dim=1,
    )

  def forward(
      self, audio: torch.Tensor, n_valid: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    num_valid = n_valid.to(torch.float32)
    sample_mask = (self.sample_index < num_valid).to(torch.float32)
    previous = F.pad(audio[:, :-1], (1, 0))
    emphasized = (audio - self.preemphasis * previous) * sample_mask

    spectrum = F.linear(self._frame(emphasized), self.dft_basis)
    real = spectrum[:, : self.num_bins]
    imag = spectrum[:, self.num_bins :]
    # The square root and square reproduce the rounding of the reference.
    magnitude = torch.sqrt(real * real + imag * imag)
    mel = F.linear(magnitude * magnitude, self.mel_filters)
    log_mel = torch.log(mel + _LOG_ZERO_GUARD)

    valid_frames = torch.floor(num_valid / self.hop_length)
    frame_mask = (self.frame_index < valid_frames).to(torch.float32)
    mask = frame_mask[:, None]
    masked = log_mel * mask
    mean = masked.sum(0, keepdim=True) / valid_frames
    variance = (((masked - mean) ** 2) * mask).sum(0, keepdim=True)
    std = torch.sqrt(variance / (valid_frames - 1.0))
    features = (log_mel - mean) / (std + _NORM_EPSILON) * mask
    return {'features': features.t()[None], 'mel_mask': frame_mask[None]}


class _LayerNorm(nn.Module):
  """`nn.LayerNorm` with rank-3 scale and bias, for GPU broadcasting."""

  def __init__(self, norm: nn.LayerNorm):
    super().__init__()
    self.normalized_shape = tuple(norm.normalized_shape)
    self.eps = float(norm.eps)
    self.register_buffer('scale', norm.weight.detach().view(1, 1, -1))
    self.register_buffer('offset', norm.bias.detach().view(1, 1, -1))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = F.layer_norm(x, self.normalized_shape, None, None, self.eps)
    return x * self.scale + self.offset


def _pointwise_linear(conv: nn.Conv1d) -> nn.Linear:
  """Returns the `nn.Linear` equivalent of a kernel-1 `nn.Conv1d`."""
  linear = nn.Linear(
      conv.in_channels, conv.out_channels, bias=conv.bias is not None
  )
  linear.weight = nn.Parameter(conv.weight.detach()[:, :, 0])
  if conv.bias is not None:
    linear.bias = nn.Parameter(conv.bias.detach())
  return linear


def _relative_shift(scores: torch.Tensor) -> torch.Tensor:
  """Aligns relative-position scores with absolute key positions."""
  batch, heads, queries, positions = scores.shape
  scores = F.pad(scores, (1, 0)).view(batch, heads, -1, queries)
  return scores[:, :, 1:].view(batch, heads, queries, positions)


class _Attention(nn.Module):
  """Relative-position self-attention with an additive float mask."""

  def __init__(self, attention: nn.Module, num_heads: int):
    super().__init__()
    self.num_heads = int(num_heads)
    self.head_dim = int(attention.head_dim)
    self.scaling = float(attention.scaling)
    self.q_proj = attention.q_proj
    self.k_proj = attention.k_proj
    self.v_proj = attention.v_proj
    self.o_proj = attention.o_proj
    self.relative_k_proj = attention.relative_k_proj
    shape = (1, self.num_heads, 1, self.head_dim)
    self.register_buffer('bias_u', attention.bias_u.detach().view(shape))
    self.register_buffer('bias_v', attention.bias_v.detach().view(shape))

  def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
    return x.view(1, -1, self.num_heads, self.head_dim).transpose(1, 2)

  def forward(
      self, x: torch.Tensor, positions: torch.Tensor, key_mask: torch.Tensor
  ) -> torch.Tensor:
    frames = x.shape[1]
    query = self._split_heads(self.q_proj(x))
    key = self._split_heads(self.k_proj(x))
    value = self._split_heads(self.v_proj(x))
    relative_key = self._split_heads(self.relative_k_proj(positions))
    position_scores = (query + self.bias_v) @ relative_key.transpose(-1, -2)
    position_scores = _relative_shift(position_scores)[..., :frames]
    context = F.scaled_dot_product_attention(
        query + self.bias_u,
        key,
        value,
        attn_mask=position_scores * self.scaling + key_mask,
        scale=self.scaling,
    )
    return self.o_proj(context.transpose(1, 2).reshape(1, frames, -1))


class _Convolution(nn.Module):
  """Conformer convolution with fully connected pointwise layers."""

  def __init__(self, conv: nn.Module):
    super().__init__()
    self.pointwise1 = _pointwise_linear(conv.pointwise_conv1)
    self.depthwise = conv.depthwise_conv
    self.norm = conv.norm
    self.activation = conv.activation
    self.pointwise2 = _pointwise_linear(conv.pointwise_conv2)

  def forward(self, x: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
    x = F.glu(self.pointwise1(x), dim=-1) * frame_mask
    x = self.activation(self.norm(self.depthwise(x.transpose(1, 2))))
    return self.pointwise2(x.transpose(1, 2))


class _ConformerBlock(nn.Module):
  """One encoder layer."""

  def __init__(self, layer: nn.Module, num_heads: int):
    super().__init__()
    self.norm_feed_forward1 = _LayerNorm(layer.norm_feed_forward1)
    self.feed_forward1 = layer.feed_forward1
    self.norm_attention = _LayerNorm(layer.norm_self_att)
    self.attention = _Attention(layer.self_attn, num_heads)
    self.norm_convolution = _LayerNorm(layer.norm_conv)
    self.convolution = _Convolution(layer.conv)
    self.norm_feed_forward2 = _LayerNorm(layer.norm_feed_forward2)
    self.feed_forward2 = layer.feed_forward2
    self.norm_out = _LayerNorm(layer.norm_out)

  def forward(
      self,
      x: torch.Tensor,
      positions: torch.Tensor,
      key_mask: torch.Tensor,
      frame_mask: torch.Tensor,
  ) -> torch.Tensor:
    x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
    x = x + self.attention(self.norm_attention(x), positions, key_mask)
    x = x + self.convolution(self.norm_convolution(x), frame_mask)
    x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
    return self.norm_out(x)


class BarkEncoderLayers(nn.Module):
  """Encoder weights, shared by the `BarkEncoder` of every window size."""

  def __init__(self, model: nn.Module):
    super().__init__()
    encoder = model.encoder
    self.input_scale = float(encoder.input_scale)
    # Conv2d, ReLU, then (depthwise Conv2d, pointwise Conv2d, ReLU) per stage.
    self.subsampling_layers = encoder.subsampling.layers
    self.subsampling_linear = encoder.subsampling.linear
    num_heads = encoder.config.num_attention_heads
    self.blocks = nn.ModuleList(
        [_ConformerBlock(layer, num_heads) for layer in encoder.layers]
    )
    self.projector = model.encoder_projector

  def forward(
      self,
      features: torch.Tensor,
      mel_mask: torch.Tensor,
      positions: torch.Tensor,
  ) -> torch.Tensor:
    x = features.transpose(1, 2)[:, None]
    mask = mel_mask.reshape(1, 1, -1, 1)
    for layer in self.subsampling_layers:
      x = layer(x)
      if isinstance(layer, nn.Conv2d):
        # A strided layer keeps ceil(n / 2) valid frames, which is every second
        # entry of the mask.
        if layer.stride[0] > 1:
          mask = mask[:, :, :: layer.stride[0]]
        x = x * mask
    x = x.transpose(1, 2).reshape(1, mask.shape[2], -1)
    x = self.subsampling_linear(x) * self.input_scale

    key_mask = ((1.0 - mask) * _MASKED_SCORE).reshape(1, 1, 1, -1)
    frame_mask = mask.reshape(1, -1, 1)
    for block in self.blocks:
      x = block(x, positions, key_mask, frame_mask)
    return self.projector(x)


class BarkEncoder(nn.Module):
  """Encoder for one window size. Returns projected encoder frames."""

  def __init__(
      self, model: nn.Module, layers: BarkEncoderLayers, encoder_frames: int
  ):
    super().__init__()
    self.layers = layers
    hidden_size = int(model.config.encoder_config.hidden_size)
    with torch.no_grad():
      positions = model.encoder.encode_positions(
          torch.zeros(1, int(encoder_frames), hidden_size)
      )
    self.register_buffer('positions', positions.detach().clone())

  def forward(
      self, features: torch.Tensor, mel_mask: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    return {'enc': self.layers(features, mel_mask, self.positions)}


class BarkPredictor(nn.Module):
  """One step of the prediction network, with the LSTM cells unrolled."""

  def __init__(self, model: nn.Module):
    super().__init__()
    decoder = model.decoder
    lstm = decoder.lstm
    self.embedding = decoder.embedding
    self.projector = decoder.decoder_projector
    self.num_layers = int(lstm.num_layers)
    for kind in ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh'):
      weights = [getattr(lstm, f'{kind}_l{i}') for i in range(self.num_layers)]
      setattr(self, kind, nn.ParameterList(weights))

  def forward(
      self, token: torch.Tensor, h: torch.Tensor, c: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    x = self.embedding(token)[:, 0]
    hidden_states, cell_states = [], []
    for i in range(self.num_layers):
      gates = F.linear(x, self.weight_ih[i], self.bias_ih[i]) + F.linear(
          h[i], self.weight_hh[i], self.bias_hh[i]
      )
      input_gate, forget_gate, candidate, output_gate = gates.chunk(4, dim=-1)
      cell = torch.sigmoid(forget_gate) * c[i]
      cell = cell + torch.sigmoid(input_gate) * torch.tanh(candidate)
      x = torch.sigmoid(output_gate) * torch.tanh(cell)
      hidden_states.append(x)
      cell_states.append(cell)
    return {
        'dec_out': self.projector(x),
        'h_out': torch.stack(hidden_states),
        'c_out': torch.stack(cell_states),
    }


class BarkJoint(nn.Module):
  """Token logits followed by duration logits for one encoder frame."""

  def __init__(self, model: nn.Module):
    super().__init__()
    self.activation = model.joint.activation
    self.head = model.joint.head

  def forward(
      self, enc_frame: torch.Tensor, dec_out: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    return {'logits': self.head(self.activation(enc_frame + dec_out))}
