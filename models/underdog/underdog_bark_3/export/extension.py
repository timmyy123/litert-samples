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
"""Out-of-tree `ModelExtension` for the Underdog Bark 3.0 models.

The checkpoints use the `parakeet_tdt` architecture, so importing this module
replaces the built-in `parakeet_tdt` extension in the current process.
"""

from collections.abc import Mapping
import os
import tempfile
from typing import Any

from litert_torch.generative.export_hf import export as export_hf_export
from litert_torch.generative.export_hf import export_pipeline
from litert_torch.generative.export_hf.core import export_utils
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext import extension_utils

from models.underdog.underdog_bark_3.export import bark_checkpoint
from models.underdog.underdog_bark_3.export import underdog_bark_3 as bark_lib


@extension_lib.register_model_extension()
class UnderdogBark3Extension(extension_lib.ModelExtension):
  """Extension for the Underdog Bark 3.0 FastConformer-TDT ASR models."""

  model_types = ('parakeet_tdt', 'underdog-bark-3.0', 'underdog_bark_3')
  extra_kwargs_keys = bark_lib.BARK_EXTRA_KWARGS

  @classmethod
  def match_checkpoint(
      cls,
      model_path: str,
      task: Any = None,
      config_dict: Mapping[str, Any] | None = None,
  ) -> bool:
    """Identifies Underdog Bark checkpoints by config or path."""
    return extension_utils.match_checkpoint_by_metadata(
        model_path,
        task=task,
        config_dict=config_dict,
        allowed_tasks=(
            None,
            extension_lib.ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
        ),
        model_types=('parakeet_tdt',),
        architectures=('ParakeetForTDT',),
        path_substrings=('underdog-bark-3', 'underdog_bark_3'),
    )

  def get_export_defaults(
      self,
      config_dict: Mapping[str, Any],
      task: str | None = None,
      target: str = 'cpu_gpu',
  ) -> extension_lib.ExportDefaults:
    """Returns the recommended task and INT8 recipe."""
    del config_dict, task, target
    return extension_lib.ExportDefaults(
        task=extension_lib.ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
        export_kwargs={
            'quantization_recipe': bark_lib.DEFAULT_QUANTIZATION_RECIPE,
        },
    )

  def get_speech_model_cls(
      self, model_type: str
  ) -> type[bark_lib.UnderdogBark3]:
    """See base class."""
    del model_type
    return bark_lib.UnderdogBark3


def export(
    model: str = bark_lib.UnderdogBark3.HF_MODEL_ID,
    output_dir: str | None = None,
    *,
    tokenizer: str = bark_checkpoint.DEFAULT_TOKENIZER,
    task: exportable_module_config.ExportTask | str | None = (
        export_hf_export.TASK_AUTO
    ),
    target: str | None = None,
    keep_temporary_files: bool = False,
    dry_run: bool = False,
    quantization_recipe: str | None = None,
    bundle_litert_lm: bool = True,
    window_seconds: Any = None,
    **kwargs: Any,
) -> export_hf_export.ExportPlan:
  """Exports an Underdog Bark 3.0 checkpoint to `.litertlm`.

  Args:
    model: Hugging Face repo ID, checkpoint directory, or `.bark` file.
    output_dir: Directory for `model.litertlm`. Required unless `dry_run`.
    tokenizer: Repo ID or directory of the tokenizer for checkpoints that ship
      without one.
    task: Export task. `'auto'` resolves to `'automatic_speech_recognition'`.
    target: Hardware target preset (defaults to `'cpu_gpu'`).
    keep_temporary_files: Whether to keep the intermediate files in
      `output_dir`.
    dry_run: When True, returns the resolved plan without loading weights.
    quantization_recipe: Recipe override. The default quantizes weights to INT8
      except in the audio frontend; `'none'` keeps the model in FP32.
    bundle_litert_lm: Whether to package the model into `model.litertlm`.
    window_seconds: Window lengths in seconds, such as `'10,30'` (the default).
    **kwargs: Additional `ExportableModuleConfig` overrides.

  Returns:
    The resolved `ExportPlan`, with `artifacts` unless `dry_run`.

  Raises:
    ValueError: If `output_dir` is missing or an option is invalid.
  """
  keep_temporary_files = export_utils.parse_bool_flag(
      keep_temporary_files, flag_name='keep_temporary_files'
  )
  dry_run = export_utils.parse_bool_flag(dry_run, flag_name='dry_run')
  bundle_litert_lm = export_utils.parse_bool_flag(
      bundle_litert_lm, flag_name='bundle_litert_lm'
  )
  if not dry_run and not output_dir:
    raise ValueError('output_dir is required when dry_run=False.')
  plan_kwargs: dict[str, Any] = dict(kwargs)
  if quantization_recipe is not None:
    plan_kwargs['quantization_recipe'] = quantization_recipe
  if window_seconds is not None:
    plan_kwargs['window_seconds'] = bark_lib.parse_window_seconds(
        window_seconds
    )

  # An expanded `.bark` checkpoint takes several gigabytes, so it is written
  # next to the output instead of to the system temp directory.
  temp_root = None
  if not dry_run:
    os.makedirs(output_dir, exist_ok=True)
    temp_root = output_dir
  with tempfile.TemporaryDirectory(dir=temp_root) as checkpoint_dir:
    return export_pipeline.run_custom_export_pipeline(
        bark_checkpoint.prepare_checkpoint(
            model, checkpoint_dir, tokenizer=tokenizer, config_only=dry_run
        ),
        output_dir,
        [bark_lib.export_bark_model],
        task=task,
        target=target,
        keep_temporary_files=keep_temporary_files,
        dry_run=dry_run,
        bundle_litert_lm=bundle_litert_lm,
        include_tokenizer_and_package=True,
        **plan_kwargs,
    )
