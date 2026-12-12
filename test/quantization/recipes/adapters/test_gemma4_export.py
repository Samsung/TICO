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
    from optional_dependency_stubs import install_optional_dependency_stubs

install_optional_dependency_stubs()

import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import tico.quantization.recipes.adapters.gemma4 as gemma4_mod
from tico.quantization.recipes.adapters.gemma4 import Gemma4Adapter
from tico.quantization.recipes.config import load_recipe_config, save_effective_config
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.export.gemma4 import export_gemma4_per_layer


class TestGemma4AdapterExport(unittest.TestCase):
    """Tests for config-driven Gemma4 checkpoint export."""

    def test_export_saves_configured_checkpoint_artifacts(self):
        """Checkpoint artifact aliases should use the shared export helper."""
        adapter = Gemma4Adapter()
        model = object()

        for artifact in ("ptq_checkpoint", "checkpoint"):
            with (
                self.subTest(artifact=artifact),
                tempfile.TemporaryDirectory() as tmpdir,
            ):
                ctx = RecipeContext(
                    cfg={
                        "export": {
                            "enabled": True,
                            "output_dir": tmpdir,
                            "artifacts": [artifact],
                        }
                    },
                    adapter=adapter,
                    model=model,
                )

                with patch.object(gemma4_mod, "save_checkpoint") as save_checkpoint:
                    adapter.export(ctx)

                save_checkpoint.assert_called_once_with(model, Path(tmpdir))

    def test_export_is_noop_when_disabled(self):
        """Disabled export should not write a checkpoint."""
        adapter = Gemma4Adapter()
        ctx = RecipeContext(
            cfg={
                "export": {
                    "enabled": False,
                    "output_dir": "./out/gemma4",
                    "artifacts": ["ptq_checkpoint"],
                }
            },
            adapter=adapter,
            model=object(),
        )

        with patch.object(gemma4_mod, "save_checkpoint") as save_checkpoint:
            adapter.export(ctx)

        save_checkpoint.assert_not_called()

    def test_finalize_policy_routes_through_recipe_export_and_saved_config(self):
        """CLI-style overrides reach the exporter and remain reproducible."""
        adapter = Gemma4Adapter()
        for requested in (None, "strict", "approximate"):
            with self.subTest(policy=requested), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / "recipe.yaml"
                source.write_text(
                    "export:\n  enabled: true\n  artifacts: [circle_per_layer]\n"
                    "  max_seq_len: 10\n  prefill_decode: true\n",
                    encoding="utf-8",
                )
                overrides = (
                    []
                    if requested is None
                    else [f"export.finalize_compatibility={requested}"]
                )
                cfg = load_recipe_config(source, overrides=overrides)
                cfg["export"]["output_dir"] = str(root)
                ctx = RecipeContext(cfg=cfg, adapter=adapter, model=object())
                with patch.object(gemma4_mod, "export_gemma4_per_layer") as export:
                    adapter.export(ctx)
                kwargs = export.call_args.kwargs
                self.assertEqual(
                    kwargs["finalize_compatibility"], requested or "strict"
                )
                self.assertTrue(kwargs["prefill_decode"])
                self.assertFalse(kwargs["ple_prefill_split"])
                effective = root / "effective_export_config.yaml"
                save_effective_config(effective, cfg)
                saved = load_recipe_config(effective)
                self.assertEqual(
                    saved["export"]["finalize_compatibility"],
                    requested or "strict",
                )

    def test_finalize_policy_rejects_invalid_recipe_values_before_export(self):
        """Invalid types cannot be coerced into approximate permission."""
        adapter = Gemma4Adapter()
        invalid_values: tuple[object, ...] = (
            None,
            True,
            1,
            [],
            {},
            "",
            "auto",
            "Approximate",
        )
        for value in invalid_values:
            with self.subTest(value=value):
                ctx = RecipeContext(
                    cfg={
                        "export": {
                            "enabled": True,
                            "artifacts": ["circle_per_layer"],
                            "finalize_compatibility": value,
                        }
                    },
                    adapter=adapter,
                    model=object(),
                )
                error = ValueError if isinstance(value, str) else TypeError
                with (
                    patch.object(gemma4_mod, "export_gemma4_per_layer") as export,
                    self.assertRaisesRegex(error, "export.finalize_compatibility"),
                ):
                    adapter.export(ctx)
                export.assert_not_called()
                with self.assertRaisesRegex(error, "export.finalize_compatibility"):
                    export_gemma4_per_layer(
                        q_model=cast(Any, object()),
                        max_seq_len=10,
                        output_dir="unused",
                        model_args={},
                        finalize_compatibility=cast(Any, value),
                    )


if __name__ == "__main__":
    unittest.main()
