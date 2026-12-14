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


"""Every Gemma4 vision wrapper owns a compact, mask-free observer contract."""

import copy
import io
import unittest
from typing import Any
from unittest import mock

import torch
from tico.quantization import convert, prepare
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import affine
from tico.quantization.recipes.override_policies import (
    apply_ptq_override_policies_to_config,
    ComponentQuantTargetInfo,
    QuantTargetResolverContext,
)
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.gemma4.quant_vision_attention import (
    QuantGemma4VisionAttention,
)

from test.quantization.wrapq.wrappers.gemma4.test_quant_vision_encoder import (
    _has_gemma4_vision,
    _make_encoder,
    _make_vision_config,
    _vision_position_ids,
)


def _qcfg(layout="unrolled", profile=False):
    vision: dict[str, Any] = {"attention": {"layout": layout}}
    if profile:
        vision["profile"] = "e2b_66x36_264"
    return PTQConfig(
        activation=affine(DType.int(16), qscheme=QScheme.PER_TENSOR_SYMM),
        weight=affine(DType.uint(4)),
        model_args={"vision": vision},
    )


@unittest.skipUnless(_has_gemma4_vision(), "transformers Gemma4 is unavailable")
class TestCompactVisionMasks(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(1192)
        from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionAttention

        self.config = _make_vision_config(num_hidden_layers=1)
        self.attention = Gemma4VisionAttention(self.config, layer_idx=0).eval()
        self.hidden = torch.randn(1, 8, self.config.hidden_size)
        angles = torch.randn(1, 8, self.config.head_dim)
        self.rope = (angles.cos(), angles.sin())
        self.zero = torch.zeros(1, 1, 8, 8)

    def test_all_attention_layouts_own_only_active_sites_and_round_trip(self):
        for layout in ("unrolled", "sdpa"):
            for profile in (False, True):
                with self.subTest(layout=layout, profile=profile):
                    qcfg = _qcfg(layout, profile)
                    prepared = prepare(copy.deepcopy(self.attention), qcfg)
                    attention = prepared.wrapped
                    self.assertFalse(hasattr(attention, "obs_attn_mask"))
                    self.assertFalse(hasattr(attention, "obs_mask_add"))
                    names = {obs.name for obs in attention._all_observers()}
                    self.assertTrue(names.isdisjoint({"attn_mask", "mask_add"}))
                    calls = []
                    original = attention._fq

                    def observe(tensor, observer, **kwargs):
                        calls.append(observer.name)
                        return original(tensor, observer, **kwargs)

                    with (
                        torch.no_grad(),
                        mock.patch.object(attention, "_fq", side_effect=observe),
                    ):
                        prepared(self.hidden, self.rope, None)
                    self.assertTrue(set(calls).isdisjoint({"attn_mask", "mask_add"}))
                    frozen = convert(prepared)
                    for observer in attention._all_observers():
                        observer.require_frozen()
                    with torch.no_grad():
                        expected = frozen(self.hidden, self.rope, None)[0]
                    restored = prepare(copy.deepcopy(self.attention), qcfg)
                    restored.load_state_dict(copy.deepcopy(frozen.state_dict()))
                    data = io.BytesIO()
                    torch.save(frozen, data)
                    data.seek(0)
                    whole = torch.load(data, weights_only=False)
                    with torch.no_grad():
                        for candidate in (restored, whole):
                            torch.testing.assert_close(
                                candidate(self.hidden, self.rope, None)[0],
                                expected,
                                atol=0,
                                rtol=0,
                            )

    def test_encoder_has_no_mask_observer_or_synthetic_observation(self):
        for layout in ("unrolled", "sdpa"):
            prepared = prepare(_make_encoder(self.config), _qcfg(layout))
            encoder = prepared.wrapped
            self.assertFalse(hasattr(encoder, "obs_attention_mask"))
            calls = []
            original = encoder._fq

            def observe(tensor, observer, **kwargs):
                calls.append(observer.name)
                return original(tensor, observer, **kwargs)

            with (
                torch.no_grad(),
                mock.patch.object(encoder, "_fq", side_effect=observe),
            ):
                prepared(
                    inputs_embeds=self.hidden,
                    pixel_position_ids=_vision_position_ids(1, 8),
                )
            self.assertEqual(
                set(calls),
                {
                    "act_in",
                    "position_embeddings_cos",
                    "position_embeddings_sin",
                    "encoder_out",
                },
            )
            frozen = convert(prepared)
            for _, observer in frozen.wrapped.named_observers():
                observer.require_frozen()

    def test_removed_observer_overrides_fail_with_migration_for_every_model(self):
        for profile in (False, True):
            for site, factory in (
                ("attn_mask", lambda: copy.deepcopy(self.attention)),
                ("mask_add", lambda: copy.deepcopy(self.attention)),
                ("attention_mask", lambda: _make_encoder(self.config)),
                ("layers.0.self_attn.mask_add", lambda: _make_encoder(self.config)),
            ):
                with self.subTest(profile=profile, site=site):
                    qcfg = _qcfg(profile=profile)
                    qcfg.set_override(site, affine(DType.int(8)))
                    with self.assertRaisesRegex(ValueError, "no .*observer"):
                        prepare(factory(), qcfg)

    def test_all_layer_override_policy_cannot_target_removed_mask_add(self):
        context = QuantTargetResolverContext(
            components={
                "vision": ComponentQuantTargetInfo(
                    name="vision",
                    layer_path_prefixes=(("layers",),),
                    num_layers=1,
                    op_aliases={},
                )
            }
        )
        stage = {
            "override_policies": [
                {
                    "name": "softmax_grid",
                    "target": {
                        "component": "all",
                        "layers": "all",
                        "module": "self_attn",
                        "observers": ["mask_add"],
                    },
                    "spec": affine(DType.int(8)),
                }
            ]
        }
        for profile in (False, True):
            configured = apply_ptq_override_policies_to_config(
                _qcfg(profile=profile), stage, context
            )
            with self.assertRaisesRegex(ValueError, "Configure logits"):
                prepare(_make_encoder(self.config), configured)

    def test_prior_and_unversioned_checkpoints_are_rejected(self):
        prepared = prepare(copy.deepcopy(self.attention), _qcfg())
        with torch.no_grad():
            prepared(self.hidden, self.rope)
        frozen = convert(prepared)
        for old in (None, "generic", "static-mask-free-v1"):
            state = copy.deepcopy(frozen.state_dict())
            if old is None:
                del state["wrapped._extra_state"]
            else:
                state["wrapped._extra_state"]["vision_execution_contract"] = old
            with self.assertRaisesRegex(
                RuntimeError, "reprepare, recalibrate and regenerate"
            ):
                prepare(copy.deepcopy(self.attention), _qcfg()).load_state_dict(
                    state, strict=False
                )

    def test_attention_rejects_masks_before_collecting(self):
        for layout in ("unrolled", "sdpa"):
            prepared = prepare(copy.deepcopy(self.attention), _qcfg(layout))
            for mask in (self.zero, torch.ones(1, 8, dtype=torch.bool)):
                with self.assertRaisesRegex(ValueError, "mask-free"):
                    prepared(self.hidden, self.rope, mask)
            self.assertIsNone(prepared.wrapped.obs_hidden._observed_shape)

    def test_no_quant_none_never_materializes_an_additive_mask(self):
        attention = QuantGemma4VisionAttention(self.attention).eval()
        with mock.patch("torch.zeros", side_effect=AssertionError("mask allocated")):
            with torch.no_grad():
                result = attention(self.hidden, self.rope, None)[0]
        self.assertTrue(torch.isfinite(result).all())


if __name__ == "__main__":
    unittest.main()
