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
"""Tests for the Underdog Bark 3.0 exporter."""

import json
import os

from absl.testing import absltest
from ai_edge_litert.compiled_model import CompiledModel
from google.protobuf import text_format
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext import omni_testing
import numpy as np
import safetensors.numpy
import torch

from litert_lm_builder.runtime.proto import speech2text_metadata_pb2
from models.underdog.underdog_bark_3.export import bark_checkpoint
from models.underdog.underdog_bark_3.export import extension as bark_ext
from models.underdog.underdog_bark_3.export import test_fixtures
from models.underdog.underdog_bark_3.export import underdog_bark_3 as bark_lib
from models.underdog.underdog_bark_3.runner import underdog_bark_3_pb2

_WINDOW_SECONDS = (2, 4)
_EXPECTED_TENSORS = {
    'features_200': ({'audio', 'n_valid'}, {'features', 'mel_mask'}),
    'features_400': ({'audio', 'n_valid'}, {'features', 'mel_mask'}),
    'encode_200': ({'features', 'mel_mask'}, {'enc'}),
    'encode_400': ({'features', 'mel_mask'}, {'enc'}),
    'predict': ({'token', 'h', 'c'}, {'dec_out', 'h_out', 'c_out'}),
    'joint': ({'enc_frame', 'dec_out'}, {'logits'}),
}


def _make_audio(num_samples: int) -> np.ndarray:
  rng = np.random.default_rng(7)
  time = np.arange(num_samples) / 16000.0
  audio = 0.3 * np.sin(2 * np.pi * 220.0 * time * (1.0 + 0.3 * time))
  return (audio + 0.02 * rng.standard_normal(num_samples)).astype(np.float32)


class BarkCheckpointTest(absltest.TestCase):

  def test_bark_file_expands_to_checkpoint(self):
    """Verifies every tensor kind, the config, and the tokenizer files."""
    root = self.create_tempdir().full_path
    ckpt_dir = os.path.join(root, 'ckpt')
    state = test_fixtures.write_tiny_checkpoint(ckpt_dir)
    with open(os.path.join(ckpt_dir, 'config.json'), encoding='utf-8') as f:
      config = json.load(f)
    bark_dir = os.path.join(root, 'packed')
    os.makedirs(bark_dir)
    bark_path = os.path.join(bark_dir, bark_checkpoint.BARK_FILENAME)
    expected = test_fixtures.write_bark_file(bark_path, config, state)

    for source in (bark_dir, bark_path):
      out_dir = self.create_tempdir().full_path
      self.assertEqual(
          bark_checkpoint.prepare_checkpoint(
              source, out_dir, tokenizer=ckpt_dir
          ),
          out_dir,
      )
      actual = safetensors.numpy.load_file(
          os.path.join(out_dir, 'model.safetensors')
      )
      self.assertEqual(actual.keys(), expected.keys())
      for name, value in expected.items():
        np.testing.assert_array_equal(actual[name], value, err_msg=name)
      with open(os.path.join(out_dir, 'config.json'), encoding='utf-8') as f:
        self.assertEqual(json.load(f), config)
      # The expanded checkpoint loads like any other.
      model = bark_lib.UnderdogBark3(out_dir, window_seconds=2)
      self.assertEqual(model.window_mel_frames, (200,))

    # Standard checkpoints are used in place.
    self.assertEqual(
        bark_checkpoint.prepare_checkpoint(ckpt_dir, root), ckpt_dir
    )

  def test_symlinked_checkpoint_loads(self):
    """Covers caches that link to weights outside of the checkpoint."""
    root = self.create_tempdir().full_path
    store_dir = os.path.join(root, 'store')
    test_fixtures.write_tiny_checkpoint(store_dir)
    cache_dir = os.path.join(root, 'cache')
    os.makedirs(cache_dir)
    for name in os.listdir(store_dir):
      os.symlink(os.path.join(store_dir, name), os.path.join(cache_dir, name))
    with self.assertRaisesRegex(ValueError, 'escapes'):
      bark_lib.UnderdogBark3(cache_dir)

    out_dir = os.path.join(root, 'out')
    os.makedirs(out_dir)
    self.assertEqual(
        bark_checkpoint.prepare_checkpoint(cache_dir, out_dir), out_dir
    )
    self.assertCountEqual(os.listdir(out_dir), os.listdir(store_dir))
    bark_lib.UnderdogBark3(out_dir)

  def test_rejects_damaged_bark_files(self):
    root = self.create_tempdir().full_path
    state = {'x': torch.ones(4)}
    path = os.path.join(root, 'model.bark')
    test_fixtures.write_bark_file(path, {}, state)
    with open(path, 'rb') as f:
      data = f.read()
    for damaged in (
        b'',
        data[:4],
        data[:20],
        data[:-1],
        data.replace(b'levels-v3', b'levels-v9'),
        data.replace(b'"k": "raw"', b'"k": "new"'),
    ):
      with open(path, 'wb') as f:
        f.write(damaged)
      with self.assertRaises(ValueError):
        bark_checkpoint.load_bark(path)


class UnderdogBark3ExportTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.ckpt_dir = os.path.join(self.create_tempdir().full_path, 'ckpt')
    test_fixtures.write_tiny_checkpoint(self.ckpt_dir)

  def test_extension_registration_and_dry_run(self):
    self.assertIsInstance(
        extension_lib.get_model_extension('parakeet_tdt'),
        bark_ext.UnderdogBark3Extension,
    )
    match = bark_ext.UnderdogBark3Extension.match_checkpoint
    self.assertTrue(match('/tmp/x', config_dict={'model_type': 'parakeet_tdt'}))
    self.assertTrue(match('LoyalAI/Underdog-Bark-3.0-Plus'))
    self.assertFalse(match('other/model', config_dict={'model_type': 'llama'}))
    self.assertFalse(match('LoyalAI/Underdog-Bark-3.0', task='text_generation'))

    plan = bark_ext.export(self.ckpt_dir, dry_run='True')
    self.assertEqual(plan.model_type, 'parakeet_tdt')
    self.assertEqual(plan.task, 'automatic_speech_recognition')
    self.assertEqual(
        plan.export_kwargs.get('quantization_recipe'),
        bark_lib.DEFAULT_QUANTIZATION_RECIPE,
    )
    with self.assertRaisesRegex(ValueError, 'output_dir'):
      bark_ext.export(self.ckpt_dir, dry_run='False')

  def test_window_seconds_parsing(self):
    for raw in ((10, 30), [10, 30], '10,30', '10, 30'):
      self.assertEqual(bark_lib.parse_window_seconds(raw), (10, 30))
    self.assertEqual(bark_lib.parse_window_seconds(30), (30,))
    for raw in ('', 0, -1, (30, 10), (10, 10), 1.5, True):
      with self.assertRaises(ValueError):
        bark_lib.parse_window_seconds(raw)
    # One second is 100 mel frames, which is not a multiple of 8.
    with self.assertRaisesRegex(ValueError, 'whole number'):
      bark_lib.UnderdogBark3(self.ckpt_dir, window_seconds=1)

  def test_rejects_missing_and_unexpected_tensors(self):
    path = os.path.join(self.ckpt_dir, 'model.safetensors')
    tensors = safetensors.numpy.load_file(path)
    missing = {k: v for k, v in tensors.items() if k != 'joint.head.bias'}
    extra = tensors | {'joint.extra.weight': np.zeros(1, np.float32)}
    for bad in (missing, extra):
      safetensors.numpy.save_file(bad, path)
      with self.assertRaisesRegex(ValueError, 'key verification failed'):
        bark_lib.UnderdogBark3(self.ckpt_dir)

  def test_modules_match_reference(self):
    """Compares every module with the `transformers` implementation."""
    model = bark_lib.UnderdogBark3(
        self.ckpt_dir, window_seconds=_WINDOW_SECONDS
    )
    reference = model.source_model
    for frames in model.window_mel_frames:
      for num_samples in (frames * 160, frames * 160 - 1, 9 * 160 + 37, 320):
        with self.subTest(frames=frames, num_samples=num_samples):
          audio = _make_audio(num_samples)
          padded = np.zeros((1, frames * 160), np.float32)
          padded[0, :num_samples] = audio
          expected = model.feature_extractor(
              audio, sampling_rate=16000, return_tensors='pt'
          )
          valid = int(expected['attention_mask'].sum())
          with torch.no_grad():
            mel = model.get_frontend(frames)(
                torch.from_numpy(padded),
                torch.tensor([num_samples], dtype=torch.int32),
            )
            self.assertEqual(int(mel['mel_mask'].sum()), valid)
            np.testing.assert_allclose(
                mel['features'][0, :, :valid].T.numpy(),
                expected['input_features'][0, :valid].numpy(),
                atol=2e-3,
            )
            self.assertFalse(mel['features'][0, :, valid:].any())

            enc = model.get_window_encoder(frames)(**mel)['enc']
            expected_enc = reference.get_audio_features(
                input_features=mel['features'].transpose(1, 2),
                attention_mask=mel['mel_mask'].bool(),
            ).pooler_output
          valid_enc = (valid + 7) // 8
          np.testing.assert_allclose(
              enc[0, :valid_enc].numpy(),
              expected_enc[0, :valid_enc].numpy(),
              atol=1e-4,
          )

    predictor, joint = model.get_predictor(), model.get_joint()
    h = c = torch.zeros(2, 1, 16)
    enc_frame = torch.randn(1, 16)
    with torch.no_grad():
      for token in (test_fixtures.BLANK_TOKEN_ID, 5, 0):
        ids = torch.tensor([[token]], dtype=torch.int32)
        out = predictor(ids, h, c)
        lstm_out, (h, c) = reference.decoder.lstm(
            reference.decoder.embedding(ids.long()), (h, c)
        )
        expected_out = reference.decoder.decoder_projector(lstm_out)[:, 0]
        torch.testing.assert_close(out['dec_out'], expected_out)
        torch.testing.assert_close(out['h_out'], h)
        torch.testing.assert_close(out['c_out'], c)
        torch.testing.assert_close(
            joint(enc_frame, out['dec_out'])['logits'],
            reference.joint(
                decoder_hidden_states=expected_out,
                encoder_hidden_states=enc_frame,
            ),
        )

  def test_reference_generation(self):
    """Runs the reference model without a generation config."""
    ckpt_dir = os.path.join(self.create_tempdir().full_path, 'hello')
    test_fixtures.write_tiny_checkpoint(ckpt_dir, constant_hello=True)
    model = bark_lib.UnderdogBark3(ckpt_dir, window_seconds=_WINDOW_SECONDS)
    processed = model.feature_extractor(
        _make_audio(16000), sampling_rate=16000, return_tensors='pt'
    )
    tokens = model.run_original_model(dict(processed)).tokens[0].tolist()
    # One second has 100 mel frames, which give 13 encoder frames.
    self.assertEqual(
        tokens,
        [test_fixtures.BLANK_TOKEN_ID] + [test_fixtures.HELLO_TOKEN_ID] * 13,
    )

  def test_export_bundle_contents_and_parity(self):
    """Exports FP32 and INT8 bundles and checks metadata and outputs."""
    root = self.create_tempdir().full_path
    plans = {}
    for name, recipe in (('fp32', 'none'), ('int8', None)):
      plans[name] = bark_ext.export(
          self.ckpt_dir,
          output_dir=os.path.join(root, name),
          quantization_recipe=recipe,
          window_seconds=_WINDOW_SECONDS,
          keep_temporary_files=True,
      )
      # Temporary checkpoint directories are removed.
      self.assertFalse([
          entry.name
          for entry in os.scandir(os.path.join(root, name))
          if entry.is_dir()
      ])

    dump_dir = os.path.join(root, 'unpacked')
    os.makedirs(dump_dir)
    peek = omni_testing.inspect_litertlm_bundle(
        os.path.join(root, 'int8', 'model.litertlm'), dump_files_dir=dump_dir
    )
    for section in (
        'Speech2TextMetadataProto',
        'HF_Tokenizer_Zlib',
        'tf_lite_encoder_decoder',
        'type.googleapis.com/litert.lm.proto.UnderdogBark3',
    ):
      self.assertIn(section, peek)
    with open(
        os.path.join(dump_dir, 'Speech2TextMetadataProto.pbtext'),
        encoding='utf-8',
    ) as f:
      metadata = text_format.Parse(
          f.read(), speech2text_metadata_pb2.Speech2TextMetadata()
      )
    custom = underdog_bark_3_pb2.UnderdogBark3()
    self.assertTrue(metadata.asr_model_type.custom_model.Unpack(custom))
    self.assertEqual(metadata.vocab_size, 32)
    self.assertEqual(metadata.blank_token_id, test_fixtures.BLANK_TOKEN_ID)
    self.assertEqual(list(custom.window_mel_frames), [200, 400])
    self.assertEqual(custom.num_mel_bins, test_fixtures.NUM_MEL_BINS)
    self.assertEqual(custom.eos_token_id, test_fixtures.EOS_TOKEN_ID)
    self.assertEqual(custom.num_durations, 3)
    self.assertEqual(custom.max_symbols_per_step, 4)

    reference = bark_lib.UnderdogBark3(
        self.ckpt_dir, window_seconds=_WINDOW_SECONDS
    )
    rng = np.random.default_rng(3)
    inputs = {}
    for name, (module, sample) in reference.get_signatures().items():
      inputs[name] = {
          k: torch.from_numpy(
              rng.standard_normal(v.shape).astype(np.float32) * 0.1
          )
          if v.is_floating_point() and k != 'mel_mask'
          else v
          for k, v in sample.items()
      }
      omni_testing.assert_tflite_parity(
          plans['fp32'].artifacts.prefill_decode_model_path,
          module,
          inputs[name],
          signature_name=name,
      )

    outputs = {}
    for precision, plan in plans.items():
      path = plan.artifacts.prefill_decode_model_path
      with CompiledModel.from_file(path) as compiled:
        signatures = compiled.get_signature_list()
        self.assertEqual(signatures.keys(), _EXPECTED_TENSORS.keys())
        for name, (names_in, names_out) in _EXPECTED_TENSORS.items():
          self.assertEqual(set(signatures[name]['inputs']), names_in)
          self.assertEqual(set(signatures[name]['outputs']), names_out)
        outputs[precision] = {
            name: omni_testing.run_tflite_signature(
                compiled,
                {k: v.numpy() for k, v in tensors.items()},
                signature_name=name,
            )
            for name, tensors in inputs.items()
        }
    # The frontend stays in float, the encoder does not.
    for name in ('features_200', 'features_400'):
      for key, value in outputs['fp32'][name].items():
        np.testing.assert_array_equal(outputs['int8'][name][key], value)
    self.assertFalse(
        np.array_equal(
            outputs['fp32']['encode_200']['enc'],
            outputs['int8']['encode_200']['enc'],
        )
    )

  def test_windows_share_weights(self):
    """A second window must not store the encoder weights again."""
    root = self.create_tempdir().full_path
    sizes = []
    for seconds in ((4,), _WINDOW_SECONDS):
      plan = bark_ext.export(
          self.ckpt_dir,
          output_dir=os.path.join(root, str(len(seconds))),
          quantization_recipe='none',
          window_seconds=seconds,
          bundle_litert_lm=False,
      )
      sizes.append(
          os.path.getsize(plan.artifacts.prefill_decode_model_path)
      )
    weights = os.path.getsize(os.path.join(self.ckpt_dir, 'model.safetensors'))
    # The frontend of the 2 s window has its own sample index and basis.
    frontend = 4 * (32000 + 2 * 257 * 400 + 32 * 257)
    self.assertLess(sizes[1] - sizes[0], frontend + weights // 2)


if __name__ == '__main__':
  absltest.main()
