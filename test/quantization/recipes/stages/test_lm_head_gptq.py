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

import io
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from tico.quantization.config import affine, PTQConfig
from tico.quantization.recipes.adapters.gemma4 import Gemma4Adapter
from tico.quantization.recipes.config import load_recipe_config
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.stages import get_stage
from tico.quantization.wrapq.dtypes import INT16, UINT4
from tico.quantization.wrapq.lifecycle import validate_frozen_model
from tico.quantization.wrapq.wrappers.nn.quant_embedding import QuantEmbedding
from tico.quantization.wrapq.wrappers.nn.quant_linear import QuantLinear
from torch import nn


class _TiedModel(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = PTQConfig(weight=affine(UINT4), activation=affine(INT16))
        embedding = nn.Embedding(11, 4, padding_idx=0)
        layer = nn.Linear(4, 11, bias=False)
        layer.weight = embedding.weight
        self.table = QuantEmbedding(embedding, qcfg=cfg)
        self.head = QuantLinear(layer, qcfg=cfg, fp_name="lm_head")
        self.table.enable_calibration()
        self.head.enable_calibration()
        self(torch.arange(11).reshape(1, -1), use_cache=False)
        self.table.freeze_qparams()
        self.head.freeze_qparams()

    def forward(self, input_ids, *, use_cache):
        if use_cache:
            raise AssertionError("Expected a stateless prefill")
        return self.head(self.table(input_ids))


class TestLMHeadGPTQ(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.model = _TiedModel().eval()
        self.cfg = load_recipe_config(
            Path(__file__).resolve().parents[4]
            / "tico/quantization/examples/configs/gemma4_e2b_w4a16.yaml"
        )
        self.stage = self.cfg["pipeline"][-1]
        self.ctx = RecipeContext(
            cfg=self.cfg, adapter=Gemma4Adapter(), model=self.model
        )
        for d, n in zip(self.cfg["calibration"]["datasets"], [3, 6, 1]):
            d["n_samples"] = n
        self.ctx.calibration_inputs = [
            dict(input_ids=torch.tensor([[i, i + 1]])) for i in range(10)
        ]
        self.run_stage = get_stage(self.stage["name"]).run

    @torch.no_grad()
    def test_tied_head_and_checkpoint(self):
        original = self.model.table.module.weight.detach().clone()
        head = self.model.head
        self.assertIs(self.model.table.module.weight, head.module.weight)
        inputs = []

        def record(module, args):
            inputs.append(args[0][0, 0].item())

        with self.model.table.register_forward_pre_hook(record):
            self.run_stage(self.ctx, dict(self.stage, rows_per_chunk=3))
        self.assertEqual(inputs, [0, 1, 3, 4, 5, 6, 7, 8])
        self.assertTrue(torch.equal(self.model.table.module.weight, original))
        self.assertIsNot(self.model.table.module.weight, head.module.weight)
        self.assertTrue(head.obs_weight.require_frozen().locked)
        self.assertTrue(head.obs_weight.fake_quant_enabled)
        self.assertEqual(head.obs_weight.dtype, UINT4)
        self.assertEqual(head.obs_act_in.dtype, INT16)
        self.assertTrue(
            torch.equal(
                head.obs_weight.fake_quant(head.module.weight), head.module.weight
            )
        )
        self.model.table.eager_embedding_rows = True
        buf = io.BytesIO()
        torch.save(self.model, buf)
        buf.seek(0)
        restored = torch.load(buf, weights_only=False)
        validate_frozen_model(restored)
        restored.table.eager_embedding_rows = False
        x = torch.tensor([[7, 3, 0, 7], [1, 10, 0, 1]])
        self.assertTrue(
            torch.equal(self.model(x, use_cache=False), restored(x, use_cache=False))
        )
        self.assertTrue(restored.head.obs_weight.require_frozen().locked)
        with self.assertRaisesRegex(ValueError, "unlocked"):
            self.run_stage(self.ctx, self.stage)

    def test_bad_prefix_is_rejected_before_overwriting_tied_weight(self):
        for counts in ([4, 1, 0], [0, 0, 0], [2, 6]):
            with self.assertRaisesRegex(ValueError, "sample counts"):
                self.run_stage(self.ctx, dict(self.stage, samples=counts))
        self.assertIs(self.model.table.module.weight, self.model.head.module.weight)

    @torch.no_grad()
    def test_selected_rows_match_full_table(self):
        table = self.model.table
        ids = torch.tensor([[3, 10, 0, 3], [7, 3, 1, 0]], dtype=torch.int32)
        expected = table(ids)
        table.eager_embedding_rows = True
        with patch.object(
            table.weight_obs,
            "fake_quant",
            side_effect=AssertionError("full weight copy"),
        ):
            self.assertTrue(torch.equal(table(ids), expected))
        table.weight_obs.disable_fake_quant()
        bypassed = table(ids)
        table.eager_embedding_rows = False
        self.assertTrue(torch.equal(table(ids), bypassed))

    def test_invalid_options(self):
        for key, value in (
            ("rows_per_chunk", 0),
            ("percdamp", 0),
            ("mse", "bad"),
            ("actorder", 1),
        ):
            with self.assertRaisesRegex(ValueError, key):
                self.run_stage(self.ctx, dict(self.stage, **{key: value}))
        self.cfg["pipeline"][1]["eager_embedding_rows"] = "false"
        with self.assertRaisesRegex(TypeError, "eager_embedding_rows"):
            self.ctx.adapter.load_model(self.ctx)

    def test_separate_prompt_budgets(self):
        adapter = self.ctx.adapter
        self.cfg["runtime"]["show_progress"] = False
        self.assertEqual(self.cfg["calibration"]["seq_len"], 2048)
        with patch.object(adapter, "_build_inputs", return_value=[]) as build:
            adapter.build_calibration_inputs(self.ctx)
            build.assert_called_once_with(self.ctx, 8)
            adapter.forward_calibration(
                self.ctx, self.model, [], desc="GPTQ calibration"
            )
            build.assert_called_with(self.ctx, 0)
            build.reset_mock()
            del self.cfg["calibration"]["gptq_prefill_only"]
            adapter.forward_calibration(
                self.ctx, self.model, [], desc="GPTQ calibration"
            )
            build.assert_not_called()
