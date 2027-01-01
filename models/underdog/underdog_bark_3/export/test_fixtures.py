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
"""Tiny synthetic Underdog Bark 3.0 checkpoints for tests."""

from collections.abc import Mapping
import json
import lzma
import os
from typing import Any

import constriction
from litert_torch.generative.export_hf.model_ext import omni_testing
import numpy as np
import safetensors.torch
import torch
import transformers

HELLO_TOKEN_ID = 1
EOS_TOKEN_ID = 3
BLANK_TOKEN_ID = 31
NUM_MEL_BINS = 32
_VOCAB_SIZE = 32
_NUM_COLUMN_CLASSES = 16
_NUM_LEVELS = 2


def _tiny_config() -> dict[str, Any]:
  return {
      'architectures': ['ParakeetForTDT'],
      'model_type': 'parakeet_tdt',
      'vocab_size': _VOCAB_SIZE,
      'decoder_hidden_size': 16,
      'num_decoder_layers': 2,
      'hidden_act': 'relu',
      'max_symbols_per_step': 4,
      'pad_token_id': 2,
      'blank_token_id': BLANK_TOKEN_ID,
      'durations': [0, 1, 2],
      'is_encoder_decoder': True,
      'encoder_config': {
          'model_type': 'parakeet_encoder',
          'hidden_size': 32,
          'num_hidden_layers': 2,
          'num_attention_heads': 4,
          'num_key_value_heads': 4,
          'intermediate_size': 64,
          'hidden_act': 'silu',
          'attention_bias': False,
          'convolution_bias': False,
          'conv_kernel_size': 5,
          'subsampling_factor': 8,
          'subsampling_conv_channels': 8,
          'subsampling_conv_kernel_size': 3,
          'subsampling_conv_stride': 2,
          'num_mel_bins': NUM_MEL_BINS,
          'dropout': 0.0,
          'dropout_positions': 0.0,
          'layerdrop': 0.0,
          'activation_dropout': 0.0,
          'attention_dropout': 0.0,
          'max_position_embeddings': 512,
          'scale_input': False,
      },
  }


def _write_tokenizer(ckpt_dir: str) -> None:
  """Writes a Metaspace tokenizer plus the processor configuration."""
  path = omni_testing.write_tiny_wordlevel_tokenizer(
      ckpt_dir,
      vocab_size=_VOCAB_SIZE,
      base_tokens={
          '<unk>': 0,
          '▁hello': HELLO_TOKEN_ID,
          '<pad>': 2,
          '<|endoftext|>': EOS_TOKEN_ID,
          '<blank>': BLANK_TOKEN_ID,
      },
      special_tokens=('<unk>', '<pad>', '<|endoftext|>', '<blank>'),
  )
  with open(path, 'r', encoding='utf-8') as f:
    payload = json.load(f)
  payload['pre_tokenizer'] = {'type': 'Metaspace', 'replacement': '▁'}
  payload['decoder'] = {'type': 'Metaspace', 'replacement': '▁'}
  with open(path, 'w', encoding='utf-8') as f:
    json.dump(payload, f)
  with open(
      os.path.join(ckpt_dir, 'tokenizer_config.json'), 'w', encoding='utf-8'
  ) as f:
    json.dump(
        {
            'tokenizer_class': 'PreTrainedTokenizerFast',
            'unk_token': '<unk>',
            'pad_token': '<pad>',
            'eos_token': '<|endoftext|>',
        },
        f,
    )
  with open(
      os.path.join(ckpt_dir, 'processor_config.json'), 'w', encoding='utf-8'
  ) as f:
    json.dump(
        {
            'processor_class': 'ParakeetProcessor',
            'feature_extractor': {
                'feature_extractor_type': 'ParakeetFeatureExtractor',
                'feature_size': NUM_MEL_BINS,
                'sampling_rate': 16000,
                'hop_length': 160,
                'n_fft': 512,
                'win_length': 400,
                'preemphasis': 0.97,
                'padding_side': 'right',
                'padding_value': 0.0,
                'return_attention_mask': True,
            },
        },
        f,
    )


def write_tiny_checkpoint(
    ckpt_dir: str, *, constant_hello: bool = False
) -> dict[str, torch.Tensor]:
  """Writes a tiny random checkpoint and returns its tensors.

  Args:
    ckpt_dir: Output directory.
    constant_hello: When True, the joint network predicts "hello" with duration
      1 on every encoder frame.

  Returns:
    The written state dict.
  """
  os.makedirs(ckpt_dir, exist_ok=True)
  config = _tiny_config()
  with open(os.path.join(ckpt_dir, 'config.json'), 'w', encoding='utf-8') as f:
    json.dump(config, f)
  _write_tokenizer(ckpt_dir)

  torch.manual_seed(2027)
  model = transformers.ParakeetForTDT(
      transformers.ParakeetTDTConfig.from_dict(config)
  )
  with torch.no_grad():
    for module in model.modules():
      if isinstance(module, torch.nn.BatchNorm1d):
        module.running_mean.normal_(std=0.1)
        module.running_var.uniform_(0.5, 2.0)
      elif isinstance(module, torch.nn.LayerNorm):
        module.weight.uniform_(0.5, 1.5)
        module.bias.normal_(std=0.1)
    for name, parameter in model.named_parameters():
      if name.endswith(('bias_u', 'bias_v')):
        parameter.normal_(std=0.1)
    if constant_hello:
      model.joint.head.weight.zero_()
      model.joint.head.bias.zero_()
      model.joint.head.bias[HELLO_TOKEN_ID] = 5.0
      model.joint.head.bias[_VOCAB_SIZE + 1] = 5.0
  state = {k: v.detach().clone() for k, v in model.state_dict().items()}
  safetensors.torch.save_file(
      state, os.path.join(ckpt_dir, 'model.safetensors')
  )
  return state


def _encode_symbols(runs: list[tuple[np.ndarray, np.ndarray]]) -> bytes:
  """Entropy codes `(symbols, counts)` runs so that they decode in order."""
  coder = constriction.stream.stack.AnsCoder()
  for symbols, counts in reversed(runs):
    weights = counts.astype(np.float64)
    coder.encode_reverse(
        symbols.astype(np.int32),
        constriction.stream.model.Categorical(
            weights / weights.sum(), perfect=False
        ),
    )
  return coder.get_compressed().astype(np.uint32).tobytes()


def _pack_levels(name: str, weight: np.ndarray):
  """Packs `weight` as `levels2`. Returns entry, payload, decoded weight."""
  rows, cols = weight.shape[0], int(np.prod(weight.shape[1:]))
  flat = weight.reshape(rows, cols)
  peak = np.abs(flat).max(axis=1, keepdims=True)
  levels = (peak * np.array([[0.4, 0.9]])).astype(np.float16)
  table = np.concatenate([np.zeros((rows, 1)), levels, -levels], axis=1)
  table = table.astype(np.float32)
  codes = np.abs(flat[:, :, None] - table[:, None, :]).argmin(axis=2)
  # Leaves the last classes without columns.
  classes = np.arange(cols) % (_NUM_COLUMN_CLASSES - 2)
  counts = np.ones((_NUM_COLUMN_CLASSES, 2 * _NUM_LEVELS + 1), np.uint32)
  runs = []
  for c in range(_NUM_COLUMN_CLASSES):
    symbols = codes[:, classes == c].T.reshape(-1)
    counts[c] += np.bincount(symbols, minlength=counts.shape[1]).astype(
        np.uint32
    )
    runs.append((symbols, counts[c]))
  runs = [run for run in runs if run[0].size]
  bits = (classes[:, None] >> np.array([3, 2, 1, 0])) & 1
  meta = np.packbits(bits.astype(np.uint8).reshape(-1)).tobytes()
  meta += counts.tobytes()
  level_bytes = lzma.compress(levels.tobytes())
  words = _encode_symbols(runs)
  entry = {
      'n': name,
      'k': 'levels2',
      'shape': list(weight.shape),
      'K': _NUM_LEVELS,
      'lev': len(level_bytes),
      'zl': True,
      'meta': len(meta),
      'b': len(words),
  }
  decoded = np.take_along_axis(table, codes, axis=1).reshape(weight.shape)
  return entry, level_bytes + meta + words, decoded


def _pack_integers(name: str, weight: np.ndarray, bits: int = 6):
  """Packs `weight` as `ansint<bits>`. Returns entry, payload, decoded."""
  limit = 2 ** (bits - 1) - 1
  flat = weight.reshape(weight.shape[0], -1)
  scale = (np.abs(flat).max(axis=1) / limit + 1e-6).astype(np.float16)
  scale32 = scale.astype(np.float32)[:, None]
  values = np.clip(np.round(flat / scale32), -limit, limit)
  symbols = (values + limit).astype(np.int64).reshape(-1)
  counts = np.bincount(symbols, minlength=2 * limit + 1).astype(np.uint32) + 1
  counts = counts.astype(np.uint32)
  words = _encode_symbols([(symbols, counts)])
  entry = {
      'n': name,
      'k': f'ansint{bits}',
      'shape': list(weight.shape),
      's': scale.nbytes,
      'zs': False,
      'meta': counts.nbytes,
      'b': len(words),
  }
  decoded = (values.astype(np.float32) * scale32).reshape(weight.shape)
  return entry, scale.tobytes() + counts.tobytes() + words, decoded


def _pack_raw(name: str, value: np.ndarray):
  """Packs `value` as `raw`. Returns entry, payload, decoded value."""
  is_float = value.dtype.kind == 'f'
  stored = value.astype(np.float16) if is_float else value
  payload = stored.tobytes()
  entry = {
      'n': name,
      'k': 'raw',
      'dtype': 'torch.float16' if is_float else 'torch.int64',
      'shape': list(value.shape),
      'b': len(payload),
      'zr': False,
  }
  return entry, payload, stored.astype(np.float32) if is_float else stored


def write_bark_file(
    path: str, config: Mapping[str, Any], state: Mapping[str, torch.Tensor]
) -> dict[str, np.ndarray]:
  """Writes `state` as a `.bark` file and returns the values it decodes to."""
  index, payloads, decoded = [], [], {}
  for name, tensor in state.items():
    value = tensor.numpy()
    if '.feed_forward' in name or '.pointwise_conv' in name:
      packed = _pack_levels(name, value)
    elif name.startswith('decoder.') and value.ndim == 2:
      packed = _pack_integers(name, value)
    else:
      packed = _pack_raw(name, value)
    index.append(packed[0])
    payloads.append(packed[1])
    decoded[name] = packed[2]
  header = json.dumps({
      'format': 'bark-levels-v3',
      'config': json.dumps(config),
      'index': index,
  }).encode('utf-8')
  with open(path, 'wb') as f:
    f.write(len(header).to_bytes(8, 'little') + header + b''.join(payloads))
  return decoded
