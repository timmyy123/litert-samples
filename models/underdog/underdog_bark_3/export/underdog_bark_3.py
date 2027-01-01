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
"""LiteRT-LM exporter for the Underdog Bark 3.0 speech-to-text models."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import gc
import json
import os
from typing import Any

import litert_torch
from litert_torch.generative.export_hf.core import checkpoint_utils
from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core import quantization
from litert_torch.generative.export_hf.core.mu import mu_pass_lib
from litert_torch.generative.export_hf.core.speech import asr_model
from litert_torch.generative.export_hf.model_ext import extension_utils
import torch
import transformers

from litert_lm_builder.runtime.proto import speech2text_metadata_pb2
from litert_quantizer import recipe as recipe_lib
from litert_quantizer import recipe_manager
from models.underdog.underdog_bark_3.export import modules
from models.underdog.underdog_bark_3.runner import underdog_bark_3_pb2

BARK_EXTRA_KWARGS = ('window_seconds',)
exportable_module_config.register_extra_kwargs_keys(BARK_EXTRA_KWARGS)

DEFAULT_WINDOW_SECONDS = (10, 30)
DEFAULT_QUANTIZATION_RECIPE = 'bark_dynamic_wi8_afp32'

_GENERIC_EXPORT_ERROR = (
    'UnderdogBark3 needs named multi-signature tracing and cannot be exported '
    'with the generic export_lib.export_asr_models. Use extension.export(...) '
    'or export_main instead.'
)


def parse_window_seconds(raw: Any) -> tuple[int, ...]:
  """Parses window lengths such as `30`, `'10,30'`, or `(10, 30)`.

  Args:
    raw: Value from Python or from the command line.

  Returns:
    Strictly ascending window lengths in seconds.

  Raises:
    ValueError: If a length is not a positive integer or the order is wrong.
  """
  if isinstance(raw, str):
    parts: Sequence[Any] = [p for p in raw.split(',') if p.strip()]
  elif isinstance(raw, Sequence):
    parts = raw
  else:
    parts = (raw,)
  seconds = []
  for part in parts:
    if isinstance(part, (bool, float)):
      raise ValueError(f'window_seconds must be integers, got {part!r}.')
    seconds.append(int(part))
  if (
      not seconds
      or seconds[0] <= 0
      or any(a >= b for a, b in zip(seconds, seconds[1:]))
  ):
    raise ValueError(
        f'window_seconds must be positive and strictly ascending, got {raw!r}.'
    )
  return tuple(seconds)


def expected_checkpoint_keys(
    config: transformers.ParakeetTDTConfig,
) -> tuple[frozenset[str], frozenset[str]]:
  """Returns the required and the optional tensor names for `config`."""
  with torch.device('meta'):
    keys = transformers.ParakeetForTDT(config).state_dict().keys()
  # Batch normalization counters are only used in training.
  optional = frozenset(k for k in keys if k.endswith('num_batches_tracked'))
  return frozenset(keys) - optional, optional


class UnderdogBark3(asr_model.AsrModel):
  """Exportable `AsrModel` for Underdog Bark 3.0 (Base, Plus, and Pro)."""

  HF_MODEL_ID = 'LoyalAI/Underdog-Bark-3.0'

  def __init__(
      self,
      model_id: str,
      override_transformers: bool = False,
      *,
      window_seconds: Any = DEFAULT_WINDOW_SECONDS,
  ):
    """Loads a checkpoint directory.

    Args:
      model_id: Directory with `config.json`, safetensors weights, and a
        tokenizer. `bark_checkpoint.prepare_checkpoint` creates one from a
        `.bark` file.
      override_transformers: Accepted for the `AsrModel` interface. The modules
        of this exporter do not depend on the patched attention function.
      window_seconds: Window lengths to export, in ascending order.
    """
    del override_transformers
    super().__init__()
    self._checkpoint_dir = checkpoint_utils.resolve_checkpoint_dir(model_id)
    self.config = transformers.AutoConfig.from_pretrained(self._checkpoint_dir)
    if not isinstance(self.config, transformers.ParakeetTDTConfig):
      raise ValueError(
          f'Expected a ParakeetTDTConfig, got {type(self.config).__name__}.'
      )
    required, optional = expected_checkpoint_keys(self.config)
    checkpoint_utils.verify_checkpoint_keys(
        self._checkpoint_dir, required, optional_keys=optional
    )
    self._processor = asr_model.TransformersProcessor(self._checkpoint_dir)
    self._feature_extractor = (
        transformers.AutoFeatureExtractor.from_pretrained(self._checkpoint_dir)
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(self._checkpoint_dir)
    if tokenizer.eos_token_id is None:
      raise ValueError('The tokenizer has no end-of-sequence token.')
    self._eos_token_id = int(tokenizer.eos_token_id)
    self._durations = [int(d) for d in self.config.durations]
    if self._durations != list(range(len(self._durations))):
      raise ValueError(
          f'The runner needs durations 0..N-1, got {self._durations}.'
      )
    self._window_mel_frames = self._to_mel_frames(window_seconds)

    self._model: transformers.ParakeetForTDT | None = (
        transformers.ParakeetForTDT.from_pretrained(
            self._checkpoint_dir, dtype=torch.float32
        ).eval()
    )
    self._encoder_layers: modules.BarkEncoderLayers | None = (
        modules.BarkEncoderLayers(self._model).eval()
    )

  @property
  def window_mel_frames(self) -> tuple[int, ...]:
    """Mel frames of each exported window, in ascending order."""
    return self._window_mel_frames

  @property
  def feature_extractor(self) -> Any:
    return self._feature_extractor

  @property
  def source_model(self) -> transformers.ParakeetForTDT:
    """The loaded reference model."""
    if self._model is None:
      raise RuntimeError('The weights have already been released.')
    return self._model

  def _to_mel_frames(self, window_seconds: Any) -> tuple[int, ...]:
    sample_rate = int(self._feature_extractor.sampling_rate)
    hop_length = int(self._feature_extractor.hop_length)
    factor = int(self.config.encoder_config.subsampling_factor)
    mel_frames = []
    for seconds in parse_window_seconds(window_seconds):
      frames, remainder = divmod(seconds * sample_rate, hop_length)
      if remainder or frames % factor:
        raise ValueError(
            f'A window of {seconds} s is not a whole number of encoder frames.'
        )
      mel_frames.append(frames)
    return tuple(mel_frames)

  def configure_windows(
      self, export_config: exportable_module_config.ExportableModuleConfig
  ) -> None:
    """Applies the `window_seconds` export option, if it is set."""
    raw = (export_config.extra_kwargs or {}).get('window_seconds')
    if raw is not None:
      self._window_mel_frames = self._to_mel_frames(raw)

  def release_weights(self) -> None:
    """Drops the PyTorch weights to lower peak memory before quantization."""
    self._model = None
    self._encoder_layers = None
    gc.collect()

  def get_frontend(self, mel_frames: int) -> modules.BarkMelFrontend:
    """Returns the log-mel frontend for one window size."""
    return modules.BarkMelFrontend(self._feature_extractor, mel_frames).eval()

  def get_window_encoder(self, mel_frames: int) -> modules.BarkEncoder:
    """Returns the encoder for one window size."""
    if self._encoder_layers is None:
      raise RuntimeError('The weights have already been released.')
    factor = int(self.config.encoder_config.subsampling_factor)
    return modules.BarkEncoder(
        self.source_model, self._encoder_layers, mel_frames // factor
    ).eval()

  def get_encoder(self) -> modules.BarkEncoder:
    return self.get_window_encoder(self._window_mel_frames[-1])

  def get_predictor(self) -> modules.BarkPredictor:
    return modules.BarkPredictor(self.source_model).eval()

  def get_decoder(self) -> modules.BarkPredictor:
    return self.get_predictor()

  def get_joint(self) -> modules.BarkJoint:
    return modules.BarkJoint(self.source_model).eval()

  def get_processor(self) -> asr_model.AsrProcessor:
    return self._processor

  def get_signatures(
      self,
  ) -> dict[str, tuple[torch.nn.Module, dict[str, torch.Tensor]]]:
    """Returns every signature with its module and named sample inputs."""
    hidden = int(self.config.decoder_hidden_size)
    num_layers = int(self.config.num_decoder_layers)
    signatures: dict[
        str, tuple[torch.nn.Module, dict[str, torch.Tensor]]
    ] = {}
    for frames in self._window_mel_frames:
      frontend = self.get_frontend(frames)
      signatures[f'features_{frames}'] = (
          frontend,
          {
              'audio': torch.zeros(1, frontend.num_samples),
              'n_valid': torch.tensor(
                  [frontend.num_samples], dtype=torch.int32
              ),
          },
      )
    num_mel_bins = int(self.config.encoder_config.num_mel_bins)
    for frames in self._window_mel_frames:
      signatures[f'encode_{frames}'] = (
          self.get_window_encoder(frames),
          {
              'features': torch.zeros(1, num_mel_bins, frames),
              'mel_mask': torch.ones(1, frames),
          },
      )
    signatures['predict'] = (
        self.get_predictor(),
        {
            'token': torch.tensor(
                [[int(self.config.blank_token_id)]], dtype=torch.int32
            ),
            'h': torch.zeros(num_layers, 1, hidden),
            'c': torch.zeros(num_layers, 1, hidden),
        },
    )
    signatures['joint'] = (
        self.get_joint(),
        {
            'enc_frame': torch.zeros(1, hidden),
            'dec_out': torch.zeros(1, hidden),
        },
    )
    return signatures

  def get_speech2text_metadata(
      self, export_config: exportable_module_config.ExportableModuleConfig
  ) -> speech2text_metadata_pb2.Speech2TextMetadata:
    """Builds `Speech2TextMetadata` with the packed `UnderdogBark3` message."""
    self.configure_windows(export_config)
    encoder_config = self.config.encoder_config
    sample_rate = int(self._feature_extractor.sampling_rate)
    blank_id = int(self.config.blank_token_id)
    vocab_size = int(self.config.vocab_size)
    custom = underdog_bark_3_pb2.UnderdogBark3(
        sample_rate_hz=sample_rate,
        num_mel_bins=int(encoder_config.num_mel_bins),
        hop_length=int(self._feature_extractor.hop_length),
        window_mel_frames=self._window_mel_frames,
        subsampling_factor=int(encoder_config.subsampling_factor),
        decoder_hidden_size=int(self.config.decoder_hidden_size),
        vocab_size=vocab_size,
        blank_token_id=blank_id,
        eos_token_id=self._eos_token_id,
        num_durations=len(self._durations),
        max_symbols_per_step=int(self.config.max_symbols_per_step),
        skip_special_tokens=True,
    )
    metadata = speech2text_metadata_pb2.Speech2TextMetadata(
        sample_rate_hz=sample_rate,
        decode_start_token_ids=[blank_id],
        vocab_size=vocab_size,
        blank_token_id=blank_id,
    )
    return extension_utils.pack_custom_model_metadata(metadata, custom)

  def get_encoder_sample_input(
      self, processed_audio: Any
  ) -> tuple[torch.Tensor, ...]:
    del processed_audio
    raise NotImplementedError(_GENERIC_EXPORT_ERROR)

  def get_decoder_sample_input(
      self, encoder_output: Any, num_tokens: int
  ) -> tuple[torch.Tensor, ...]:
    del encoder_output, num_tokens
    raise NotImplementedError(_GENERIC_EXPORT_ERROR)

  def get_decode_start_token_id(self) -> int:
    return int(self.config.blank_token_id)

  def get_decode_stop_token_id(self) -> int:
    return self._eos_token_id

  def run_original_model(
      self, processed_audio: dict[str, torch.Tensor]
  ) -> asr_model.AsrModel.OriginalModelOutput:
    """Runs `ParakeetForTDT.generate` for parity checks.

    Args:
      processed_audio: Processor output for one or more clips.

    Returns:
      Token sequences that start with the blank token and keep the blanks.
    """
    vocab_size = int(self.config.vocab_size)
    # Not every checkpoint ships a generation config.
    generation_config = transformers.GenerationConfig(
        decoder_start_token_id=int(self.config.blank_token_id),
        eos_token_id=self._eos_token_id,
        pad_token_id=int(self.config.pad_token_id),
        # The duration logits follow the token logits.
        suppress_tokens=[vocab_size + i for i in range(len(self._durations))],
    )
    with torch.no_grad():
      tokens = self.source_model.generate(
          **processed_audio, generation_config=generation_config
      ).sequences
    return asr_model.AsrModel.OriginalModelOutput(
        logits=torch.zeros(*tokens.shape, vocab_size),
        tokens=tokens,
    )


def write_default_recipe(work_dir: str) -> str:
  """Writes the default INT8 recipe and returns its path.

  The recipe is `dynamic_wi8_afp32` with two exceptions. The audio frontend
  stays in float because its DFT basis and mel filters lose too much precision
  in 8 bits, and the depthwise convolutions stay in float because they are small
  and sensitive.

  Args:
    work_dir: Directory for the JSON file.
  """
  manager = recipe_manager.RecipeManager()
  manager.load_quantization_recipe(recipe_lib.dynamic_wi8_afp32())
  for regex, operation in (
      (
          modules.BarkMelFrontend.__name__,
          recipe_lib.TFLOperationName.ALL_SUPPORTED,
      ),
      ('.*', recipe_lib.TFLOperationName.DEPTHWISE_CONV_2D),
  ):
    manager.add_quantization_config(
        regex=regex,
        operation_name=operation,
        algorithm_key=recipe_lib.AlgorithmName.NO_QUANTIZE,
    )
  path = os.path.join(work_dir, f'{DEFAULT_QUANTIZATION_RECIPE}.json')
  with open(path, 'w', encoding='utf-8') as f:
    json.dump(manager.get_quantization_recipe(), f, indent=2)
  return path


def export_bark_model(
    source_model_artifacts: export_lib.SourceModelArtifacts,
    export_config: exportable_module_config.ExportableModuleConfig,
    exported_model_artifacts: export_lib.ExportedModelArtifacts,
) -> export_lib.ExportedModelArtifacts:
  """Exports all signatures into one TFLite model with named tensors.

  Args:
    source_model_artifacts: Loaded `UnderdogBark3` with config and tokenizer.
    export_config: Active `ExportableModuleConfig`.
    exported_model_artifacts: Accumulated artifact paths.

  Returns:
    `exported_model_artifacts` with `prefill_decode_model_path` set.
  """
  model = source_model_artifacts.model
  if not isinstance(model, UnderdogBark3):
    raise TypeError(f'Expected UnderdogBark3, got {type(model).__name__}.')
  work_dir = export_config.work_dir or export_config.output_dir
  if not work_dir:
    raise ValueError('export_config.work_dir or output_dir must be set.')
  model.configure_windows(export_config)

  lightweight = export_config.experimental_lightweight_conversion
  converter = litert_torch.Converter()
  for name, (module, sample_kwargs) in model.get_signatures().items():
    converter.add_signature(name, module, sample_kwargs=sample_kwargs)
  with export_lib.patch_builtin_tuple_for_export():
    lrt_model = converter.convert(
        lightweight_conversion=lightweight,
        strict_export=False,
    )
  if not isinstance(lrt_model, litert_torch.Model):
    raise TypeError(f'Expected litert_torch.Model, got {type(lrt_model)}.')
  lrt_model = mu_pass_lib.update_model(lrt_model)
  if export_config.experimental_use_mixed_precision:
    lrt_model = mu_pass_lib.apply_mixed_precision(lrt_model)
  model_path = os.path.join(work_dir, 'asr_model.tflite')
  lrt_model.export(model_path)

  # Free the float weights before the quantizer loads its own copy.
  del lrt_model, converter, module, sample_kwargs
  model.release_weights()

  recipe = export_config.quantization_recipe
  if recipe == DEFAULT_QUANTIZATION_RECIPE:
    recipe = write_default_recipe(work_dir)
  model_path = quantization.quantize_and_cleanup(
      model_path,
      recipe,
      keep_temporary_files=bool(export_config.keep_temporary_files),
  )
  return dataclasses.replace(
      exported_model_artifacts, prefill_decode_model_path=model_path
  )
