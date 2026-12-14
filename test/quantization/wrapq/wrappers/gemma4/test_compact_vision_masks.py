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

"""Static masks have no observer ownership; generic masks retain their grids."""

import copy
import io
import unittest
from unittest import mock

import torch
from tico.quantization import convert, prepare
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import affine, mx, no_quant
from tico.quantization.recipes.override_policies import (
    apply_ptq_override_policies_to_config,
    ComponentQuantTargetInfo,
    QuantTargetResolverContext,
)
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.observers.ema import EMAObserver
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


def _qcfg():
    return PTQConfig(
        activation=affine(DType.int(16), qscheme=QScheme.PER_TENSOR_SYMM),
        weight=affine(DType.uint(4)),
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

    def _run_capture(self, attention, mask):
        captures: dict[str, list[torch.Tensor]] = {}
        original = attention._fq

        def capture(tensor, observer, **kwargs):
            result = original(tensor, observer, **kwargs)
            if observer in (
                attention.obs_logits,
                attention.obs_mask_add,
                attention.obs_softmax,
                attention.obs_attn_out,
            ):
                captures.setdefault(observer.name, []).append(result.detach().clone())
            return result

        with torch.no_grad(), mock.patch.object(attention, "_fq", side_effect=capture):
            output = attention(self.hidden, self.rope, mask)
        return output, captures

    def _assert_mask_equivalent(self, attention):
        expected, old_sites = self._run_capture(attention, self.zero)
        actual, new_sites = self._run_capture(attention, None)
        self.assertEqual(old_sites.keys(), new_sites.keys())
        for name in old_sites:
            for old, new in zip(old_sites[name], new_sites[name]):
                torch.testing.assert_close(new, old, atol=0, rtol=0)
        for old, new in zip(expected, actual):
            torch.testing.assert_close(new, old, atol=0, rtol=0)

    def test_fp32_and_bfloat16_zero_add_removal_is_exact(self):
        """Scaled logits, softmax, PV and projected outputs are unchanged."""
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                attention = QuantGemma4VisionAttention(
                    copy.deepcopy(self.attention).to(dtype=dtype)
                ).eval()
                self.hidden = self.hidden.to(dtype)
                self.rope = (self.rope[0].to(dtype), self.rope[1].to(dtype))
                self.zero = self.zero.to(dtype)
                self._assert_mask_equivalent(attention)

    def test_generic_unmasked_retains_softmax_input_grid(self):
        """An independent mask_add grid must remain even without mask addition."""
        for variant in ("identical", "different", "ema", "channel", "identity", "mx"):
            with self.subTest(variant=variant):
                qcfg = _qcfg()
                if variant == "different":
                    qcfg.set_override(
                        "mask_add",
                        affine(DType.int(8), qscheme=QScheme.PER_TENSOR_SYMM),
                    )
                elif variant == "ema":
                    qcfg.set_override(
                        "mask_add", affine(DType.int(16), observer=EMAObserver)
                    )
                elif variant == "channel":
                    qcfg.set_override(
                        "mask_add",
                        affine(
                            DType.int(16),
                            qscheme=QScheme.PER_CHANNEL_SYMM,
                            channel_axis=3,
                        ),
                    )
                elif variant == "identity":
                    qcfg.activation = no_quant()
                elif variant == "mx":
                    qcfg.set_override("logits", mx(axis=-1))
                    qcfg.set_override("mask_add", mx(axis=-1))
                prepared = prepare(copy.deepcopy(self.attention), qcfg)
                with torch.no_grad():
                    prepared(self.hidden, self.rope, self.zero)
                    prepared(self.hidden * 2, self.rope, self.zero)
                frozen = convert(prepared)
                attention = frozen.wrapped
                before = copy.deepcopy(attention.state_dict())
                self._assert_mask_equivalent(attention)
                if variant == "identical":
                    for logits, softmax_input in zip(
                        attention.obs_logits.compute_qparams(),
                        attention.obs_mask_add.compute_qparams(),
                    ):
                        torch.testing.assert_close(
                            logits, softmax_input, atol=0, rtol=0
                        )
                elif variant == "different":
                    self.assertFalse(
                        torch.equal(
                            attention.obs_logits.compute_qparams()[0],
                            attention.obs_mask_add.compute_qparams()[0],
                        )
                    )
                for name, value in before.items():
                    if isinstance(value, torch.Tensor):
                        torch.testing.assert_close(
                            attention.state_dict()[name], value, atol=0, rtol=0
                        )

    def test_generic_unmasked_calibration_matches_zero_mask_statistics(self):
        """CALIB-only zero views retain all mask observers and channel extents."""
        for axis in (None, 0, 1, 2, 3, -1):
            with self.subTest(axis=axis):
                qcfg = _qcfg()
                if axis is not None:
                    spec = affine(
                        DType.int(16),
                        qscheme=QScheme.PER_CHANNEL_SYMM,
                        channel_axis=axis,
                    )
                    qcfg.set_override("attention_mask", spec)
                    qcfg.set_override("layers.0.self_attn.attn_mask", spec)
                fp = _make_encoder(self.config)
                baseline = prepare(copy.deepcopy(fp), qcfg)
                candidate = prepare(copy.deepcopy(fp), qcfg)
                sample = dict(
                    inputs_embeds=self.hidden,
                    pixel_position_ids=_vision_position_ids(1, 8),
                )
                with torch.no_grad():
                    old = baseline(**sample, attention_mask=torch.ones(1, 8))
                    new = candidate(**sample, attention_mask=None)
                torch.testing.assert_close(new, old, atol=0, rtol=0)
                baseline, candidate = convert(baseline), convert(candidate)
                for name, old_value in baseline.state_dict().items():
                    if isinstance(old_value, torch.Tensor):
                        torch.testing.assert_close(
                            candidate.state_dict()[name], old_value, atol=0, rtol=0
                        )
                encoder = candidate.wrapped
                self.assertEqual(
                    encoder.obs_attention_mask.require_frozen().observed_shape,
                    (1, 1, 8, 8),
                )
                self.assertIn(encoder.obs_attention_mask, encoder._all_observers())
                attention = encoder.layers[0].wrapped.self_attn.wrapped
                self.assertEqual(
                    attention.obs_attn_mask.require_frozen().observed_shape,
                    (1, 1, 8, 8),
                )
                self.assertIn(attention.obs_attn_mask, attention._all_observers())

    def test_generic_unmasked_frozen_checkpoint_round_trip_and_padding(self):
        """Saving and loading needs no recalibration and keeps padded execution."""
        prepared = prepare(copy.deepcopy(self.attention), _qcfg())
        with torch.no_grad():
            prepared(self.hidden, self.rope, None)
        frozen = convert(prepared)
        data = io.BytesIO()
        torch.save(frozen.state_dict(), data)
        data.seek(0)
        restored = prepare(copy.deepcopy(self.attention), _qcfg())
        restored.load_state_dict(torch.load(data, weights_only=False))
        with torch.no_grad():
            torch.testing.assert_close(
                restored(self.hidden, self.rope, None)[0],
                frozen(self.hidden, self.rope, None)[0],
                atol=0,
                rtol=0,
            )
            keep = torch.ones(1, 8, dtype=torch.bool)
            keep[:, -2:] = False
            output = restored(self.hidden, self.rope, keep)[0]
        self.assertTrue(torch.isfinite(output).all())
        # Characterize the existing #1191 limitation, without mutating qparams:
        # a zero-only calibrated mask grid clips the negative padding sentinel.
        observer = restored.wrapped.obs_attn_mask
        fill = torch.tensor([restored.wrapped.qcfg.attention_mask_fill_value])
        self.assertFalse(torch.equal(observer.fake_quant(fill), fill))

    def _static_qcfg(self, layout="unrolled"):
        qcfg = _qcfg()
        qcfg.model_args = {
            "vision": {"profile": "e2b_66x36_264", "attention": {"layout": layout}}
        }
        return qcfg

    def test_static_attention_owns_only_active_sites_and_freezes_without_masks(self):
        for layout in ("unrolled", "sdpa"):
            with self.subTest(layout=layout):
                prepared = prepare(
                    copy.deepcopy(self.attention), self._static_qcfg(layout)
                )
                attention = prepared.wrapped
                inactive = (attention.obs_attn_mask, attention.obs_mask_add)
                for observer in inactive:
                    self.assertNotIn(observer, attention._all_observers())
                calls = []
                original = attention._fq

                def observe(tensor, observer, **kwargs):
                    calls.append(observer)
                    return original(tensor, observer, **kwargs)

                with (
                    torch.no_grad(),
                    mock.patch.object(attention, "_fq", side_effect=observe),
                ):
                    prepared(self.hidden, self.rope, None)
                for observer in inactive:
                    self.assertNotIn(observer, calls)
                    self.assertFalse(observer.collection_complete)
                frozen = convert(prepared)
                for observer in attention._all_observers():
                    observer.require_frozen()
                with torch.no_grad():
                    expected = frozen(self.hidden, self.rope, None)[0]
                state = copy.deepcopy(frozen.state_dict())
                restored = prepare(
                    copy.deepcopy(self.attention), self._static_qcfg(layout)
                )
                restored.load_state_dict(state)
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
                with self.assertRaisesRegex(ValueError, "mask-free"):
                    restored(self.hidden, self.rope, self.zero)

    def test_static_encoder_does_not_observe_synthetic_zero_masks(self):
        for layout in ("unrolled", "sdpa"):
            with self.subTest(layout=layout):
                prepared = prepare(
                    _make_encoder(self.config), self._static_qcfg(layout)
                )
                encoder = prepared.wrapped
                self.assertNotIn(encoder.obs_attention_mask, encoder._all_observers())
                with torch.no_grad():
                    prepared(
                        inputs_embeds=self.hidden,
                        attention_mask=None,
                        pixel_position_ids=_vision_position_ids(1, 8),
                    )
                self.assertFalse(encoder.obs_attention_mask.collection_complete)
                frozen = convert(prepared)
                for _, observer in frozen.wrapped.named_observers():
                    observer.require_frozen()
                with self.assertRaisesRegex(ValueError, "mask-free"):
                    frozen(
                        inputs_embeds=self.hidden,
                        attention_mask=torch.ones(1, 8),
                        pixel_position_ids=_vision_position_ids(1, 8),
                    )

    def test_static_inactive_overrides_fail_with_migration(self):
        for site, factory in (
            ("attn_mask", lambda: copy.deepcopy(self.attention)),
            ("mask_add", lambda: copy.deepcopy(self.attention)),
            ("attention_mask", lambda: _make_encoder(self.config)),
            ("layers.0.self_attn.mask_add", lambda: _make_encoder(self.config)),
        ):
            with self.subTest(site=site):
                qcfg = self._static_qcfg()
                qcfg.set_override(site, affine(DType.int(8)))
                with self.assertRaisesRegex(ValueError, "no active.*observer"):
                    prepare(factory(), qcfg)

    def test_all_layer_override_policy_cannot_silently_target_static_mask_add(self):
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
        static = apply_ptq_override_policies_to_config(
            self._static_qcfg(), stage, context
        )
        with self.assertRaisesRegex(ValueError, "Configure logits"):
            prepare(_make_encoder(self.config), static)
        generic = apply_ptq_override_policies_to_config(_qcfg(), stage, context)
        prepared = prepare(_make_encoder(self.config), generic)
        self.assertEqual(
            prepared.wrapped.layers[0].wrapped.self_attn.wrapped.obs_mask_add.dtype,
            DType.int(8),
        )

    def test_static_attention_checkpoint_rejects_generic_and_legacy_state(self):
        generic = prepare(copy.deepcopy(self.attention), _qcfg())
        static = prepare(copy.deepcopy(self.attention), self._static_qcfg())
        with torch.no_grad():
            generic(self.hidden, self.rope, self.zero)
            static(self.hidden, self.rope, None)
        generic, static = convert(generic), convert(static)
        with self.assertRaisesRegex(
            RuntimeError, "reprepare, recalibrate and regenerate"
        ):
            static.load_state_dict(generic.state_dict())
        with self.assertRaisesRegex(
            RuntimeError, "reprepare, recalibrate and regenerate"
        ):
            generic.load_state_dict(static.state_dict())
        legacy = copy.deepcopy(static.state_dict())
        del legacy["wrapped._extra_state"]["vision_execution_contract"]
        fresh = prepare(copy.deepcopy(self.attention), self._static_qcfg())
        with self.assertRaisesRegex(
            RuntimeError, "reprepare, recalibrate and regenerate"
        ):
            fresh.load_state_dict(legacy)
        # Older generic checkpoints remain valid when arithmetic is unchanged.
        legacy_generic = copy.deepcopy(generic.state_dict())
        del legacy_generic["wrapped._extra_state"]["vision_execution_contract"]
        prepare(copy.deepcopy(self.attention), _qcfg()).load_state_dict(legacy_generic)

    def test_no_quant_none_never_materializes_an_additive_mask(self):
        attention = QuantGemma4VisionAttention(self.attention).eval()
        with mock.patch("torch.zeros", side_effect=AssertionError("mask allocated")):
            with torch.no_grad():
                result = attention(self.hidden, self.rope, None)[0]
        self.assertTrue(torch.isfinite(result).all())


if __name__ == "__main__":
    unittest.main()
