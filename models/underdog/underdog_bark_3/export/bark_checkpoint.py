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
"""Reads Underdog Bark 3.0 checkpoints, including the packed `.bark` format.

A `.bark` file is an 8-byte little-endian header length, a JSON header with the
model config and a tensor index, and the tensor payloads in index order. Each
index entry has one of three kinds:

*   `levels2`: every weight is a code that selects a signed per-row level. The
    codes are entropy coded per column, with one of 16 symbol models.
*   `ansint<bits>`: symmetric integers with one scale per row, entropy coded
    with one symbol model.
*   `raw`: plain float16 or integer values.

`prepare_checkpoint` expands such a file into a standard Hugging Face
checkpoint directory, so the rest of the exporter has a single code path.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import lzma
import os
import shutil
from typing import Any

import numpy as np
import safetensors.numpy

BARK_FILENAME = 'model.bark'
# The `.bark` repositories ship no tokenizer. This is the one they are
# evaluated with.
DEFAULT_TOKENIZER = 'nvidia/parakeet-tdt-0.6b-v3'

_BARK_FORMATS = ('bark-levels-v2', 'bark-levels-v3')
_NUM_COLUMN_CLASSES = 16
_MAX_HEADER_BYTES = 1 << 26
_RAW_DTYPES = {'torch.int64': np.int64, 'torch.int32': np.int32}
_TOKENIZER_FILES = (
    'tokenizer.json',
    'tokenizer_config.json',
    'processor_config.json',
)


class _Payload:
  """Sequential reader over the tensor payloads of a `.bark` file."""

  def __init__(self, data: memoryview):
    self._data = data
    self._pos = 0

  def read(self, num_bytes: int, *, compressed: bool = False) -> bytes:
    end = self._pos + int(num_bytes)
    if num_bytes < 0 or end > len(self._data):
      raise ValueError('The .bark file is truncated.')
    chunk = bytes(self._data[self._pos : end])
    self._pos = end
    return lzma.decompress(chunk) if compressed else chunk

  def array(
      self, num_bytes: int, dtype: Any, *, compressed: bool = False
  ) -> np.ndarray:
    return np.frombuffer(self.read(num_bytes, compressed=compressed), dtype)


def _decode_symbols(
    words: np.ndarray, models: list[tuple[np.ndarray, int]]
) -> list[np.ndarray]:
  """Decodes runs of `(counts, num_symbols)` from one ANS stream."""
  import constriction  # pylint: disable=g-import-not-at-top

  decoder = constriction.stream.stack.AnsCoder(words.copy())
  decoded = []
  for counts, num_symbols in models:
    if num_symbols == 0:
      decoded.append(np.empty(0, np.int64))
      continue
    weights = counts.astype(np.float64)
    model = constriction.stream.model.Categorical(
        weights / weights.sum(), perfect=False
    )
    decoded.append(np.asarray(decoder.decode(model, num_symbols)))
  return decoded


def _read_levels(payload: _Payload, entry: Mapping[str, Any]) -> np.ndarray:
  """Decodes a `levels2` tensor."""
  shape = tuple(entry['shape'])
  num_levels = int(entry['K'])
  rows, cols = shape[0], int(np.prod(shape[1:]))
  levels = payload.array(
      entry['lev'], np.float16, compressed=bool(entry.get('zl'))
  ).reshape(rows, num_levels)
  meta = payload.read(entry['meta'])
  num_class_bytes = (cols * 4 + 7) // 8
  class_bits = np.unpackbits(np.frombuffer(meta[:num_class_bytes], np.uint8))
  classes = class_bits[: cols * 4].reshape(cols, 4) @ np.array([8, 4, 2, 1])
  counts = np.frombuffer(meta[num_class_bytes:], np.uint32).reshape(
      _NUM_COLUMN_CLASSES, 2 * num_levels + 1
  )
  words = payload.array(entry['b'], np.uint32)

  columns = [np.nonzero(classes == c)[0] for c in range(_NUM_COLUMN_CLASSES)]
  runs = _decode_symbols(
      words, [(counts[c], rows * len(idx)) for c, idx in enumerate(columns)]
  )
  codes = np.empty((rows, cols), np.int64)
  for idx, run in zip(columns, runs):
    codes[:, idx] = run.reshape(len(idx), rows).T

  # Code 0 is zero, 1..K are the positive levels, K+1..2K the negative ones.
  table = np.concatenate(
      [np.zeros((rows, 1), np.float32), levels, -levels], axis=1
  ).astype(np.float32)
  return np.take_along_axis(table, codes, axis=1).reshape(shape)


def _read_integers(payload: _Payload, entry: Mapping[str, Any]) -> np.ndarray:
  """Decodes an `ansint<bits>` tensor."""
  shape = tuple(entry['shape'])
  bits = int(entry['k'].removeprefix('ansint'))
  scale = payload.array(
      entry['s'], np.float16, compressed=bool(entry.get('zs'))
  ).astype(np.float32)
  counts = payload.array(entry['meta'], np.uint32)
  words = payload.array(entry['b'], np.uint32)
  (symbols,) = _decode_symbols(words, [(counts, int(np.prod(shape)))])
  values = (symbols - (2 ** (bits - 1) - 1)).astype(np.float32)
  return (values.reshape(len(scale), -1) * scale[:, None]).reshape(shape)


def _read_raw(payload: _Payload, entry: Mapping[str, Any]) -> np.ndarray:
  """Decodes a `raw` tensor; float16 values are returned as float32."""
  dtype = _RAW_DTYPES.get(entry['dtype'], np.float16)
  values = payload.array(entry['b'], dtype, compressed=bool(entry.get('zr')))
  values = values.reshape(tuple(entry['shape']))
  return values.astype(np.float32) if dtype == np.float16 else values.copy()


def _parse_header(data: memoryview, path: str) -> tuple[dict[str, Any], int]:
  """Returns the JSON header and the offset of the first payload."""
  header_bytes = int.from_bytes(data[:8], 'little')
  if not 0 < header_bytes <= min(_MAX_HEADER_BYTES, len(data) - 8):
    raise ValueError(f'{path!r} is not a .bark file: bad header length.')
  try:
    header = json.loads(bytes(data[8 : 8 + header_bytes]))
  except ValueError as e:
    raise ValueError(f'{path!r} is not a .bark file: bad header.') from e
  if not isinstance(header, dict) or header.get('format') not in _BARK_FORMATS:
    raise ValueError(f'{path!r} is not one of {_BARK_FORMATS}.')
  return header, 8 + header_bytes


def load_bark(
    path: str, *, config_only: bool = False
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
  """Decodes a `.bark` file.

  Args:
    path: Path to the `.bark` file.
    config_only: When True, skips the tensors and returns an empty mapping.

  Returns:
    Tensor mapping (float32 weights) and the Hugging Face model config.

  Raises:
    ValueError: If the file is not a complete, supported `.bark` file.
  """
  with open(path, 'rb') as f:
    data = memoryview(f.read())
  header, offset = _parse_header(data, path)
  config = json.loads(header['config'])
  if config_only:
    return {}, config

  payload = _Payload(data[offset:])
  tensors: dict[str, np.ndarray] = {}
  for entry in header['index']:
    kind = entry['k']
    if kind == 'levels2':
      tensors[entry['n']] = _read_levels(payload, entry)
    elif kind.startswith('ansint'):
      tensors[entry['n']] = _read_integers(payload, entry)
    elif kind == 'raw':
      tensors[entry['n']] = _read_raw(payload, entry)
    else:
      raise ValueError(f'Unsupported .bark tensor kind: {kind!r}.')
  return tensors, config


def _resolve_source(model: str, config_only: bool) -> str:
  """Returns a local `.bark` file or checkpoint directory for `model`."""
  if os.path.exists(model):
    return model
  import huggingface_hub  # pylint: disable=g-import-not-at-top

  patterns = [BARK_FILENAME, '*.json']
  if not config_only:
    patterns.append('*.safetensors')
  return huggingface_hub.snapshot_download(model, allow_patterns=patterns)


def _link_files(source_dir: str, output_dir: str) -> None:
  """Hard-links the files of `source_dir`, or copies them across devices."""
  for entry in os.scandir(source_dir):
    if not entry.is_file():
      continue
    source = os.path.realpath(entry.path)
    target = os.path.join(output_dir, entry.name)
    try:
      os.link(source, target)
    except OSError:
      shutil.copyfile(source, target)


def _copy_tokenizer(source_dir: str, tokenizer: str, output_dir: str) -> None:
  """Copies the tokenizer files, preferring those of the checkpoint itself."""
  if not os.path.isfile(os.path.join(source_dir, _TOKENIZER_FILES[0])):
    if os.path.isdir(tokenizer):
      source_dir = tokenizer
    else:
      import huggingface_hub  # pylint: disable=g-import-not-at-top

      source_dir = huggingface_hub.snapshot_download(
          tokenizer, allow_patterns=list(_TOKENIZER_FILES)
      )
  for name in _TOKENIZER_FILES:
    path = os.path.join(source_dir, name)
    if os.path.isfile(path):
      shutil.copyfile(path, os.path.join(output_dir, name))
    elif name == _TOKENIZER_FILES[0]:
      raise FileNotFoundError(f'No {name} in {source_dir!r}.')


def prepare_checkpoint(
    model: str,
    output_dir: str,
    *,
    tokenizer: str = DEFAULT_TOKENIZER,
    config_only: bool = False,
) -> str:
  """Returns a standard Hugging Face checkpoint directory for `model`.

  Args:
    model: Hugging Face repo ID, checkpoint directory, or `.bark` file.
    output_dir: Existing empty directory for an expanded `.bark` file, or for
      the files of a checkpoint that consists of symbolic links. The Hugging
      Face cache may link to files outside of the repository's cache directory,
      which the checkpoint loader rejects.
    tokenizer: Repo ID or directory of the tokenizer for checkpoints that ship
      without one.
    config_only: When True, writes `config.json` but no weights or tokenizer.

  Returns:
    `model`'s own directory when it already is a safetensors checkpoint with
    regular files, otherwise `output_dir`.
  """
  source = _resolve_source(model, config_only)
  source_dir = source if os.path.isdir(source) else os.path.dirname(source)
  bark_path = source
  if os.path.isdir(source):
    bark_path = os.path.join(source, BARK_FILENAME)
    if not os.path.isfile(bark_path):
      if not any(entry.is_symlink() for entry in os.scandir(source)):
        return source
      _link_files(source, output_dir)
      return output_dir

  tensors, config = load_bark(bark_path, config_only=config_only)
  with open(
      os.path.join(output_dir, 'config.json'), 'w', encoding='utf-8'
  ) as f:
    json.dump(config, f, indent=2)
  if not config_only:
    safetensors.numpy.save_file(
        tensors, os.path.join(output_dir, 'model.safetensors')
    )
    _copy_tokenizer(source_dir, tokenizer, output_dir)
  return output_dir
