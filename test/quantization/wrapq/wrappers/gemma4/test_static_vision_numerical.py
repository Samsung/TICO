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

"""Previous compact attention versus the static logits-owned softmax grid.

These tiny random-weight tests establish numerical contracts, not pretrained
model accuracy. Q0 restores the prior attention observer ownership on compact
inputs; the top-level profile, preprocessing and weight state stay identical.
"""

import copy
import unittest
from contextlib import ExitStack
from unittest import mock

import torch
from tico.quantization import convert, prepare
from tico.quantization.config.gemma4_builders import build_gemma4_ptq_config
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import affine
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.wrappers.gemma4.quant_for_conditional_generation import (
    QuantGemma4ForConditionalGeneration,
)
from tico.quantization.wrapq.wrappers.gemma4.quant_vision_attention import (
    QuantGemma4VisionAttention,
)
from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
    Gemma4StaticVisionProfile,
)

from test.quantization.wrapq.wrappers.gemma4.test_quant_for_conditional_generation import (
    _has_gemma4,
    _make_gemma4_config,
)
from test.quantization.wrapq.wrappers.gemma4.test_quant_text_model import (
    _make_text_config,
)


def numerical_metrics(expected, actual):
    """Return reproducible tensor metrics for the offline validation report."""
    lhs, rhs = expected.double().flatten(), actual.double().flatten()
    error = rhs - lhs
    return {
        "max_abs": error.abs().max().item(),
        "relative_l2": (error.norm() / lhs.norm().clamp_min(1e-30)).item(),
        "cosine": torch.nn.functional.cosine_similarity(lhs, rhs, dim=0).item(),
    }


def _restore_q0_attention(model):
    # The generic attention implementation retains the exact previous #1193
    # compact arithmetic when passed None: logits FQ followed by mask_add FQ.
    # This test-only restoration also observes zero masks during calibration.
    for module in model.modules():
        if isinstance(module, QuantGemma4VisionAttention):
            module._static_vision = False


def _capture(model, sample):
    owner = model.wrapped if hasattr(model, "wrapped") else model
    core = owner.model.wrapped
    vision = core.vision_tower.wrapped
    captured = {}

    def save(name, select=lambda value: value):
        def hook(_module, _args, output):
            captured[name] = select(output).detach().clone()

        return hook

    with ExitStack() as stack:
        for name, module, select in (
            ("patch", vision.patch_embedder, lambda value: value),
            ("layer", vision.encoder.wrapped.layers[0], lambda value: value),
            ("pooled", vision.pooler, lambda value: value[0]),
            ("visual", core.embed_vision, lambda value: value),
        ):
            handle = module.register_forward_hook(save(name, select))
            stack.callback(handle.remove)
        attention = vision.encoder.wrapped.layers[0].wrapped.self_attn.wrapped
        original = attention._fq
        sites = {
            attention.obs_logits_raw: "logits_raw",
            attention.obs_logits: "logits",
            attention.obs_softmax: "softmax",
            attention.obs_attn_out: "pv",
        }

        def capture_site(tensor, observer, **kwargs):
            result = original(tensor, observer, **kwargs)
            if observer in sites:
                captured.setdefault(sites[observer], []).append(result.detach().clone())
            return result

        stack.enter_context(
            mock.patch.object(attention, "_fq", side_effect=capture_site)
        )
        captured["prefill"] = model(**sample).logits.detach().clone()
    for name in sites.values():
        captured[name] = torch.cat(captured[name], dim=1)
    return captured


@unittest.skipUnless(_has_gemma4(), "transformers Gemma4 is unavailable")
class TestStaticVisionNumerical(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(1193)
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4ForConditionalGeneration,
        )

        self.profile = Gemma4StaticVisionProfile(
            name="custom",
            visual_start_idx=1,
            num_visual_tokens=4,
            max_soft_tokens=5,
            patch_grid_height=4,
            patch_grid_width=4,
            patch_size=4,
            pooling_kernel_size=2,
        )
        config = _make_gemma4_config()
        config.text_config = _make_text_config(
            vocab_size=256,
            hidden_size_per_layer_input=4,
            vocab_size_per_layer_input=256,
        )
        config.vision_config.default_output_length = self.profile.max_soft_tokens
        self.fp = Gemma4ForConditionalGeneration(config).eval()
        with torch.no_grad():
            self.fp.model.vision_tower.std_bias.zero_()
            self.fp.model.vision_tower.std_scale.fill_(1)
        args = self.profile.to_vision_model_args()
        del args["profile"]
        self.model_args = {"vision": args}
        self.sample: dict[str, torch.Tensor] = {
            "input_ids": torch.tensor([[2, 20, 10, 10, 10, 10, 21]]),
            "pixel_values": torch.randn(
                1, self.profile.num_patches, self.profile.patch_vector_size
            ),
            "image_position_ids": self.profile.build_image_position_ids(),
        }
        self.sample["pixel_values"][:, 0] = 0

    def test_fp32_bf16_all_vision_boundaries_and_prefill_are_exact(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype), torch.no_grad():
                q1 = QuantGemma4ForConditionalGeneration(
                    copy.deepcopy(self.fp).to(dtype),
                    qcfg=PTQConfig(model_args=self.model_args),
                ).eval()
                q0 = copy.deepcopy(q1)
                _restore_q0_attention(q0)
                sample = {
                    **self.sample,
                    "pixel_values": self.sample["pixel_values"].to(dtype),
                }
                before, after = _capture(q0, sample), _capture(q1, sample)
                self.assertEqual(before.keys(), after.keys())
                for name in before:
                    torch.testing.assert_close(
                        after[name], before[name], atol=0, rtol=0, msg=name
                    )
                self.assertEqual(
                    after["patch"].shape[1], self.profile.graph_num_patches
                )
                self.assertEqual(
                    after["visual"].numel(), 4 * self.fp.config.text_config.hidden_size
                )

    def test_fresh_w4a16_q0_q1_default_grids_and_generation(self):
        qcfg = build_gemma4_ptq_config(
            num_text_layers=self.fp.config.text_config.num_hidden_layers,
            num_vision_layers=self.fp.config.vision_config.num_hidden_layers,
            model_args=self.model_args,
            linear_weight=affine(DType.uint(4)),
            vision_patch_embed_weight=affine(DType.uint(4)),
        )
        q0 = prepare(copy.deepcopy(self.fp), qcfg)
        q1 = prepare(copy.deepcopy(self.fp), qcfg)
        _restore_q0_attention(q0)
        with torch.no_grad():
            # Same weights, calibration samples, ordering and seed. No pretrained
            # GPTQ state is available; this isolates the activation boundary with
            # identical four-bit weight quantization in both variants.
            for scale in (0.5, 1.0, 1.5):
                sample = {
                    **self.sample,
                    "pixel_values": self.sample["pixel_values"] * scale,
                }
                q0(**sample)
                q1(**sample)
        q0, q1 = convert(q0), convert(q1)
        fp_static = QuantGemma4ForConditionalGeneration(
            copy.deepcopy(self.fp), qcfg=PTQConfig(model_args=self.model_args)
        ).eval()
        with torch.no_grad():
            before, after = _capture(q0, self.sample), _capture(q1, self.sample)
            reference = _capture(fp_static, self.sample)
            self.metrics = {
                variant: {
                    name: numerical_metrics(reference[name], values[name])
                    for name in ("visual", "prefill")
                }
                for variant, values in (("Q0", before), ("Q1", after))
            }
            for name in before:
                torch.testing.assert_close(
                    after[name], before[name], atol=0, rtol=0, msg=name
                )
            # Identical freshly calibrated MinMax grids make the old second FQ
            # idempotent in this fixture; policies/overrides need not do so.
            attention = (
                q0.wrapped.model.wrapped.vision_tower.wrapped.encoder.wrapped.layers[
                    0
                ].wrapped.self_attn.wrapped
            )
            for old, new in zip(
                attention.obs_logits.compute_qparams(),
                attention.obs_mask_add.compute_qparams(),
            ):
                torch.testing.assert_close(old, new, atol=0, rtol=0)
            self.generated_tokens: dict[str, list[int]] = {"Q0": [], "Q1": []}
            for name, model in (("Q0", q0), ("Q1", q1)):
                ids = self.sample["input_ids"]
                for _ in range(3):
                    logits = model(**{**self.sample, "input_ids": ids}).logits
                    token = logits[:, -1].argmax(-1, keepdim=True)
                    self.generated_tokens[name].append(token.item())
                    ids = torch.cat((ids, token), dim=-1)
            self.assertEqual(self.generated_tokens["Q0"], self.generated_tokens["Q1"])


if __name__ == "__main__":
    unittest.main()
