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

"""Exercise public selectors and the runnable per-site Llama recipe."""

import unittest
from pathlib import Path

import torch

from tico.quantization import convert, prepare
from tico.quantization.config import affine, PTQConfig
from tico.quantization.recipes.config import load_recipe_config
from tico.quantization.recipes.debug.cpu_fixtures import fixture_context
from tico.quantization.recipes.override_policies import apply_ptq_override_policies
from tico.quantization.recipes.utils import quant_spec_from_config
from tico.quantization.wrapq.dtypes import INT8
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.observers.mse_matmul import (
    MSEBatchedMatMulObserver,
    MSEMatMulObserver,
)
from tico.quantization.wrapq.qscheme import QScheme

from test.quantization.config.test_quant_specs import DummyWrapper


class TestMatmulSpecs(unittest.TestCase):
    def test_recipe_selectors_and_kwargs(self):
        for selector, cls in (
            ("mse_matmul", MSEMatMulObserver),
            ("mse_batched_matmul", MSEBatchedMatMulObserver),
        ):
            with self.subTest(selector=selector):
                spec = quant_spec_from_config(
                    dict(
                        kind="affine",
                        dtype="int8",
                        observer=selector,
                        num_grid=3,
                        search_chunk_size=7,
                    )
                )
                assert spec is not None
                wrapper = DummyWrapper(PTQConfig(overrides={"act_in": spec}))
                self.assertIsInstance(wrapper.obs_act_in, cls)
                self.assertEqual(wrapper.obs_act_in.num_grid, 3)
                self.assertEqual(wrapper.obs_act_in.search_chunk_size, 7)
                self.assertIsInstance(wrapper.obs_act_out, MinMaxObserver)
                with self.assertRaisesRegex(TypeError, "alternating_search"):
                    DummyWrapper(
                        PTQConfig(
                            overrides={
                                "act_in": {
                                    "observer": cls,
                                    "alternating_search": True,
                                }
                            }
                        )
                    )

    def test_mask_selection_preserves_dtype_scheme_and_rejects_direct_override(self):
        for cls in (MSEMatMulObserver, MSEBatchedMatMulObserver):
            config = PTQConfig(activation=affine(INT8, observer=cls, num_grid=3))
            wrapper = DummyWrapper(config)
            for name in ("attn_mask", "attention_mask", "causal_mask"):
                mask = wrapper._make_obs(name)
                self.assertIsInstance(mask, MinMaxObserver)
                self.assertEqual(mask.dtype, INT8)
                self.assertEqual(mask.qscheme, QScheme.PER_TENSOR_SYMM)
                config.set_override(name, affine(INT8, observer=cls))
                with self.assertRaisesRegex(ValueError, "attention mask"):
                    wrapper._make_obs(name)

    def test_documented_preset_targets_supported_sites_and_runs_on_tiny_cpu_fixture(
        self,
    ):
        torch.set_num_threads(1)
        root = Path(__file__).resolve().parents[3]
        recipe = load_recipe_config(
            root / "tico/quantization/examples/configs/llama_matmul_ptq_only.yaml"
        )
        stage = recipe["pipeline"][0]
        ctx = fixture_context("llama")
        config = ctx.adapter.build_ptq_config(ctx, stage)
        apply_ptq_override_policies(
            config, stage, family="llama", model=ctx.model, adapter=ctx.adapter
        )
        prepared = prepare(ctx.model, config)
        linear = []
        attention = []
        for name, obs in prepared.named_modules():
            if isinstance(obs, MSEMatMulObserver):
                self.assertTrue(name.endswith("obs_act_in"), name)
                linear.append(obs)
            elif isinstance(obs, MSEBatchedMatMulObserver):
                self.assertTrue(
                    name.endswith(("obs_present_key", "obs_present_value")), name
                )
                attention.append(obs)
            elif name.endswith(
                ("obs_new_k", "obs_new_v", "obs_attn_mask", "obs_causal_mask")
            ):
                self.assertIsInstance(obs, MinMaxObserver)
        self.assertTrue(linear)
        self.assertTrue(attention)
        report = ctx.adapter.calibrate_prepared_model(ctx, prepared, stage)
        self.assertEqual(report.runtime_passes, 2)
        convert(prepared)
        for obs in linear + attention:
            self.assertEqual(obs.search_chunk_size, 1 << 20)
            scale = obs.require_frozen().scale
            assert scale is not None
            self.assertEqual(scale.numel(), 1)
        with torch.no_grad():
            self.assertTrue(
                torch.isfinite(
                    prepared(ctx.calibration_inputs[0], use_cache=True).logits
                ).all()
            )
