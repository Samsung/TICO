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

"""Compact vision preserves the wrapped multimodal text and PLE contracts."""

import copy
import unittest
from typing import cast

import torch

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.wrappers.gemma4.quant_for_conditional_generation import (
    QuantGemma4ForConditionalGeneration,
)
from tico.quantization.wrapq.wrappers.gemma4.quant_model import QuantGemma4Model
from tico.quantization.wrapq.wrappers.gemma4.quant_vision_model import (
    QuantGemma4VisionModel,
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


def _metrics(expected, actual):
    lhs, rhs = expected.double().flatten(), actual.double().flatten()
    error = rhs - lhs
    return {
        "max_abs": error.abs().max().item(),
        "mean_abs": error.abs().mean().item(),
        "relative_l2": (error.norm() / lhs.norm().clamp_min(1e-30)).item(),
        "cosine": torch.nn.functional.cosine_similarity(lhs, rhs, dim=0).item(),
    }


@unittest.skipUnless(_has_gemma4(), "transformers Gemma4 is unavailable")
class TestCompactMultimodal(unittest.TestCase):
    def setUp(self):
        rng = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, rng)
        torch.manual_seed(1134)

    def test_static_wrapper_preserves_prefill_generation_and_text_inputs(self):
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4ForConditionalGeneration,
        )

        profile = Gemma4StaticVisionProfile(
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
        config.vision_config.default_output_length = profile.max_soft_tokens
        fp = Gemma4ForConditionalGeneration(config).eval()
        with torch.no_grad():
            fp.model.vision_tower.std_bias.zero_()
            fp.model.vision_tower.std_scale.fill_(1)
        generic = QuantGemma4ForConditionalGeneration(
            copy.deepcopy(fp), qcfg=PTQConfig()
        ).eval()
        vision_args = profile.to_vision_model_args()
        del vision_args["profile"]
        compact = QuantGemma4ForConditionalGeneration(
            copy.deepcopy(fp),
            qcfg=PTQConfig(model_args={"vision": vision_args}),
        ).eval()
        # The explicit host scope selects static vision execution; eager text
        # fusion and PLE retain their normal forward contract.
        compact_owner = cast(QuantGemma4Model, compact.model.wrapped)
        assert compact_owner.vision_tower is not None
        compact_vision = cast(
            QuantGemma4VisionModel, compact_owner.vision_tower.wrapped
        )
        self.assertIsNotNone(compact_vision.static_vision_profile)
        self.assertIs(generic._mode, Mode.NO_QUANT)
        self.assertIs(compact._mode, Mode.NO_QUANT)
        self.assertEqual(compact.model.wrapped.visual_start_idx, 1)
        self.assertEqual(compact.model.wrapped.num_visual_tokens, 4)

        pixels = torch.randn(1, profile.num_patches, profile.patch_vector_size)
        pixels[:, 0] = 0  # A genuinely black valid patch must remain present.
        positions = profile.build_image_position_ids()
        ids = torch.tensor([[2, 10, 10, 10, 10, 20, 21]])
        captures: dict[str, list[dict[str, torch.Tensor]]] = {
            "generic": [],
            "compact": [],
        }
        encoder_lengths: dict[str, list[int]] = {"generic": [], "compact": []}

        def capture_text(name):
            def hook(_module, _args, kwargs):
                captures[name].append(
                    {
                        key: kwargs[key].detach().clone()
                        for key in (
                            "per_layer_inputs",
                            "attention_mask",
                            "position_ids",
                            "inputs_embeds",
                        )
                    }
                )

            return hook

        def capture_encoder(name):
            def hook(_module, _args, kwargs):
                encoder_lengths[name].append(kwargs["inputs_embeds"].shape[1])

            return hook

        handles = []
        for name, model in (("generic", generic), ("compact", compact)):
            owner = cast(QuantGemma4Model, model.model.wrapped)
            assert owner.vision_tower is not None
            vision = cast(QuantGemma4VisionModel, owner.vision_tower.wrapped)
            handles.append(
                owner.language_model.register_forward_pre_hook(
                    capture_text(name), with_kwargs=True
                )
            )
            handles.append(
                vision.encoder.register_forward_pre_hook(
                    capture_encoder(name), with_kwargs=True
                )
            )
        for handle in handles:
            self.addCleanup(handle.remove)

        self.metrics = []
        self.generated_tokens = []
        with torch.no_grad():
            # Compare prefill plus every full-context greedy generation step,
            # including their logits; generated strings alone are insufficient.
            for step in range(4):
                mask = torch.ones_like(ids)
                text_positions = torch.arange(ids.shape[1]).unsqueeze(0)
                inputs = dict(
                    input_ids=ids,
                    attention_mask=mask,
                    position_ids=text_positions,
                    pixel_values=pixels,
                    image_position_ids=positions,
                    use_cache=False,
                )
                baseline = generic(**inputs).logits
                with compact_vision.static_execution(pixels, positions) as (
                    compact_pixels,
                    compact_positions,
                ):
                    candidate = compact(
                        **{
                            **inputs,
                            "pixel_values": compact_pixels,
                            "image_position_ids": compact_positions,
                        }
                    ).logits
                # FP32 attention reductions may use different GEMM shapes after
                # compaction; 2e-5 covers roundoff as in nearby wrapper tests.
                torch.testing.assert_close(candidate, baseline, atol=2e-5, rtol=2e-5)
                self.metrics.append(_metrics(baseline, candidate))
                generic_text, compact_text = (
                    captures["generic"][-1],
                    captures["compact"][-1],
                )
                for key in ("per_layer_inputs", "attention_mask", "position_ids"):
                    torch.testing.assert_close(
                        compact_text[key], generic_text[key], atol=0, rtol=0
                    )
                self.assertEqual(
                    generic_text["per_layer_inputs"].shape,
                    (1, ids.shape[1], config.text_config.num_hidden_layers, 4),
                )
                torch.testing.assert_close(
                    compact_text["inputs_embeds"],
                    generic_text["inputs_embeds"],
                    atol=2e-5,
                    rtol=2e-5,
                )
                self.assertEqual(encoder_lengths["generic"][-1], profile.num_patches)
                self.assertEqual(
                    encoder_lengths["compact"][-1], profile.graph_num_patches
                )
                if step < 3:
                    next_generic = baseline[:, -1].argmax(-1, keepdim=True)
                    next_compact = candidate[:, -1].argmax(-1, keepdim=True)
                    torch.testing.assert_close(
                        next_compact, next_generic, atol=0, rtol=0
                    )
                    self.generated_tokens.append(next_compact.item())
                    ids = torch.cat((ids, next_generic), dim=-1)
        self.assertEqual(len(captures["compact"]), 4)


if __name__ == "__main__":
    unittest.main()
