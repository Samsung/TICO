# Copyright (c) 2026 Samsung Electronics Co., Ltd. All Rights Reserved
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

try:
    from quantization.recipes.optional_dependency_stubs import (
        install_optional_dependency_stubs,
    )
except ModuleNotFoundError:
    from test.quantization.recipes.optional_dependency_stubs import (
        install_optional_dependency_stubs,
    )

install_optional_dependency_stubs()

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import tico.quantization.examples.export as export_cli
import tico.quantization.examples.quantize as quantize_cli
import tico.quantization.recipes.runner as runner_mod
import yaml  # type: ignore[import-untyped]
from tico.quantization.recipes.runner import QuantizationRunner


class SmokeAdapter:
    """Small adapter used to exercise the full recipe runner flow."""

    family = "smoke"

    def __init__(self, events):
        self.events = events

    def load_model(self, ctx):
        """Attach a synthetic model."""
        self.events.append("load")
        ctx.model = SimpleNamespace(name="model")
        return ctx

    def build_calibration_inputs(self, ctx):
        """Return synthetic calibration samples."""
        self.events.append("calibration")
        return ["sample-0"]

    def evaluate(self, ctx):
        """Record evaluation."""
        self.events.append(("evaluate", ctx.model))

    def export(self, ctx):
        """Record export."""
        self.events.append(("export", ctx.model))


class SmokeStage:
    """Small stage used to mutate the context in a deterministic way."""

    def __init__(self, name, events):
        self.name = name
        self.events = events

    def run(self, ctx, stage_cfg):
        """Append the stage name to the model marker."""
        self.events.append(("stage", self.name, list(ctx.calibration_inputs)))
        ctx.model = f"{ctx.model.name if hasattr(ctx.model, 'name') else ctx.model}->{self.name}"
        return ctx


class TestRecipePipelineSmoke(unittest.TestCase):
    def test_runner_pipeline_smoke(self):
        """A synthetic recipe should execute through the same public runner path as examples."""
        events = []

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.object(
                runner_mod, "set_seed", lambda seed: events.append(("seed", seed))
            ),
            patch.object(
                runner_mod, "resolve_adapter", lambda cfg: SmokeAdapter(events)
            ),
            patch.object(
                runner_mod, "get_stage", lambda name: SmokeStage(name, events)
            ),
            patch.object(
                runner_mod,
                "save_effective_config",
                lambda path, cfg: events.append(("save", path.name)),
            ),
        ):
            cfg = {
                "model": {"family": "smoke", "name_or_path": "synthetic"},
                "runtime": {"seed": 123},
                "pipeline": [{"name": "first"}, {"name": "second"}],
                "export": {"output_dir": tmpdir},
            }

            with contextlib.redirect_stdout(io.StringIO()):
                ctx = QuantizationRunner().run(cfg)

        self.assertEqual(ctx.model, "model->first->second")
        self.assertIn(("stage", "first", ["sample-0"]), events)
        self.assertIn(("stage", "second", ["sample-0"]), events)
        self.assertIn(("evaluate", "model->first->second"), events)
        self.assertIn(("export", "model->first->second"), events)
        self.assertIn(("save", "effective_quantize_config.yaml"), events)

    def test_stage_effective_configs_coexist(self):
        """Both CLIs save their resolved configs without overwriting each other."""
        events: list[Any] = []
        adapter = SmokeAdapter(events)

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.object(runner_mod, "resolve_adapter", return_value=adapter),
            patch.object(export_cli, "resolve_adapter", return_value=adapter),
            patch.object(
                runner_mod, "get_stage", lambda name: SmokeStage(name, events)
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            output_dir = Path(tmpdir) / "output"
            cfg: dict[str, Any] = {
                "model": {"family": "smoke", "name_or_path": "synthetic"},
                "runtime": {"seed": 123},
                "pipeline": [{"name": "first"}],
                "export": {"output_dir": str(output_dir)},
            }
            config_path = Path(tmpdir) / "recipe.yaml"
            input_yaml = yaml.safe_dump(cfg)
            config_path.write_text(input_yaml, encoding="utf-8")
            argv = ["quantize.py", "--config", str(config_path)]
            with patch.object(sys, "argv", argv):
                quantize_cli.main()

            quantize_path = output_dir / "effective_quantize_config.yaml"
            quantize_yaml = quantize_path.read_bytes()
            expected_quantize_cfg = {
                **cfg,
                "calibration": {
                    "resolved_sources": [],
                    "transductive": False,
                    "unverified": False,
                },
            }
            self.assertEqual(yaml.safe_load(quantize_yaml), expected_quantize_cfg)

            argv = [
                "export.py",
                "--config",
                str(config_path),
                "--source",
                "model",
                "--set",
                "runtime.seed=456",
            ]
            with patch.object(sys, "argv", argv):
                export_cli.main()

            export_path = output_dir / "effective_export_config.yaml"
            expected_export_cfg = {
                **cfg,
                "runtime": {"seed": 456},
                "export": {**cfg["export"], "enabled": True},
            }
            self.assertEqual(
                yaml.safe_load(export_path.read_text(encoding="utf-8")),
                expected_export_cfg,
            )
            self.assertEqual(quantize_path.read_bytes(), quantize_yaml)
            self.assertEqual(set(output_dir.iterdir()), {quantize_path, export_path})
            self.assertEqual(config_path.read_text(encoding="utf-8"), input_yaml)
