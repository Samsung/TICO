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

"""Tests for the fused SDPA layout of Gemma4 vision attention."""

import copy
import pickle
import unittest
from typing import Any, cast

import tico
import torch
from circle_schema import circle
from tico.quantization import convert, prepare
from tico.quantization.config.gemma4_attention import (
    get_gemma4_vision_attention_options,
)
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import affine, mx
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.gemma4.quant_vision_attention import (
    QuantGemma4VisionAttention,
)
from tico.utils.mx.mx_ops import quantize_mx

from test.quantization.wrapq.wrappers.gemma4.test_quantize_vision_encoder import (
    _has_gemma4_vision,
    _make_vision_config,
    _SKIP_MSG,
    _vision_position_ids,
)

CUSTOM = circle.BuiltinOperator.BuiltinOperator.CUSTOM
SEQ_LEN = 8


def _qcfg(layout: str) -> PTQConfig:
    """Select one vision layout with per-tensor symmetric INT16 activations."""
    return PTQConfig(
        activation=affine(DType.int(16), qscheme=QScheme.PER_TENSOR_SYMM),
        model_args={"vision": {"attention": {"layout": layout}}},
    )


def _rope(seq_len: int, head_dim: int):
    emb = torch.randn(1, seq_len, head_dim)
    return emb.cos(), emb.sin()


def _padded_position_ids(num_padding: int) -> torch.Tensor:
    """Return profile coordinates whose trailing patches are padding."""
    position_ids = _vision_position_ids(1, SEQ_LEN).clone()
    if num_padding:
        position_ids[:, -num_padding:, :] = -1
    return position_ids


def _layer_attentions(encoder) -> list:
    """Return the attention wrapper of every encoder layer."""
    return [cast(Any, layer).wrapped.self_attn.wrapped for layer in encoder.layers]


def _sdpa_operators(circle_model):
    """Return ``(subgraph, operator)`` for every SDPA custom operator."""
    subgraph = circle_model.subgraphs[0]
    found = []
    for operator in subgraph.operators:
        code = circle_model.operatorCodes[operator.opcodeIndex]
        if code.builtinCode != CUSTOM:
            continue
        name = code.customCode
        name = name.decode() if isinstance(name, bytes) else name
        if name == "SDPA":
            found.append(operator)
    return subgraph, found


def _load(circle_bytes):
    return circle.Model.ModelT.InitFromObj(
        circle.Model.Model.GetRootAsModel(bytearray(circle_bytes), 0)
    )


@unittest.skipUnless(_has_gemma4_vision(), _SKIP_MSG)
class TestGemma4VisionAttentionSDPALayout(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)
        from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionAttention

        self.cfg = _make_vision_config()
        self.fp_attn = Gemma4VisionAttention(self.cfg, layer_idx=0).eval()

    def _wrapper(self, layout: str):
        return QuantGemma4VisionAttention(
            copy.deepcopy(self.fp_attn), qcfg=_qcfg(layout)
        ).eval()

    def _inputs(self):
        return (
            torch.randn(1, SEQ_LEN, self.cfg.hidden_size),
            _rope(SEQ_LEN, self.cfg.head_dim),
        )

    def test_unmasked_output_matches_unrolled(self):
        hidden, rope = self._inputs()
        with torch.no_grad():
            expected = self._wrapper("unrolled")(hidden, rope, None)
            actual = self._wrapper("sdpa")(hidden, rope, None)
        torch.testing.assert_close(actual[0], expected[0], atol=1e-5, rtol=1e-5)
        self.assertIsNone(actual[1])

    def test_all_non_none_masks_are_rejected(self):
        hidden, rope = self._inputs()
        for layout in ("unrolled", "sdpa"):
            for mask in (
                torch.ones(1, SEQ_LEN, dtype=torch.bool),
                torch.zeros(1, 1, SEQ_LEN, SEQ_LEN),
            ):
                with self.assertRaisesRegex(ValueError, "mask-free"):
                    self._wrapper(layout)(hidden, rope, mask)

    def test_only_logits_and_output_observers_are_active(self):
        names = {obs.name for obs in self._wrapper("sdpa")._all_observers()}
        self.assertIn("logits", names)
        self.assertIn("attn_out_h", names)
        for unused in ("softmax", "mask_add", "attn_weights", "attn_out"):
            self.assertNotIn(unused, names)

    def test_output_grid_keeps_head_major_axes_across_layouts(self):
        """Equal extents must not silently reinterpret a frozen channel grid."""
        for axis in (1, 2):
            for seq_len in (SEQ_LEN, self.cfg.num_attention_heads):
                with self.subTest(axis=axis, seq_len=seq_len):
                    qcfg = _qcfg("unrolled")
                    qcfg.set_override(
                        "attn_out_h",
                        affine(
                            DType.int(16),
                            qscheme=QScheme.PER_CHANNEL_SYMM,
                            channel_axis=axis,
                        ),
                    )
                    prepared = prepare(copy.deepcopy(self.fp_attn), qcfg)
                    hidden = torch.randn(1, seq_len, self.cfg.hidden_size)
                    rope = _rope(seq_len, self.cfg.head_dim)
                    with torch.no_grad():
                        prepared(hidden, rope)
                    quantized = convert(prepared)
                    attention = quantized.wrapped
                    observer = attention.obs_attn_out_h
                    scale, zp = (t.clone() for t in observer.compute_qparams())
                    policy = observer.require_frozen().policy
                    with torch.no_grad():
                        quantized(hidden, rope)
                    attention.select_layout("sdpa")
                    with torch.no_grad():
                        quantized(hidden, rope)

                    # Zero scores give exactly uniform weights for these
                    # power-of-two lengths. Dyadic values make their mean exact,
                    # so contraction rounding cannot cross a quantization bin.
                    query = torch.zeros(
                        1, seq_len, attention.num_heads, attention.head_dim
                    )
                    key = torch.zeros(
                        1, seq_len, attention.num_key_value_heads, attention.head_dim
                    )
                    value = (
                        torch.arange(1, key.numel() + 1, dtype=key.dtype).reshape_as(
                            key
                        )
                        / key.numel()
                    )
                    # Independently derive the head-major core output, including
                    # GQA repetition, before applying the frozen channel grid.
                    raw = (
                        value.transpose(1, 2)
                        .mean(dim=2, keepdim=True)
                        .repeat_interleave(attention.num_key_value_groups, dim=1)
                        .expand(-1, -1, seq_len, -1)
                    )
                    self.assertGreater(torch.unique(scale).numel(), 1)
                    expected = (
                        torch.fake_quantize_per_channel_affine(
                            raw, scale, zp, axis, -32768, 32767
                        )
                        .transpose(1, 2)
                        .reshape(1, seq_len, -1)
                    )
                    projected = []
                    hook = attention.o_proj.register_forward_pre_hook(
                        lambda _module, args: projected.append(args[0].detach().clone())
                    )
                    try:
                        with torch.no_grad():
                            attention._forward_sdpa(
                                query_states=query,
                                key_states=key,
                                value_states=value,
                            )
                    finally:
                        hook.remove()
                    torch.testing.assert_close(projected[0], expected, atol=0, rtol=0)
                    if seq_len == attention.num_heads:
                        wrong = torch.fake_quantize_per_channel_affine(
                            raw.transpose(1, 2), scale, zp, axis, -32768, 32767
                        ).reshape_as(expected)
                        self.assertFalse(torch.equal(wrong, expected))
                    self.assertIs(attention.obs_attn_out_h, observer)
                    self.assertEqual(observer.channel_axis, axis)
                    self.assertEqual(observer.require_frozen().policy, policy)
                    for actual, original in zip(
                        observer.compute_qparams(), (scale, zp)
                    ):
                        torch.testing.assert_close(actual, original, atol=0, rtol=0)

    def test_direct_sdpa_calibrates_canonical_output_grid(self):
        qcfg = _qcfg("sdpa")
        qcfg.set_override(
            "attn_out_h",
            affine(DType.int(16), qscheme=QScheme.PER_CHANNEL_SYMM, channel_axis=1),
        )
        prepared = prepare(copy.deepcopy(self.fp_attn), qcfg)
        hidden, rope = self._inputs()
        with torch.no_grad():
            prepared(hidden, rope)
        quantized = convert(prepared)
        self.assertEqual(
            quantized.wrapped.obs_attn_out_h.compute_qparams()[0].numel(),
            self.cfg.num_attention_heads,
        )
        restored = prepare(copy.deepcopy(self.fp_attn), qcfg)
        restored.load_state_dict(quantized.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(
                restored(hidden, rope)[0], quantized(hidden, rope)[0], atol=0, rtol=0
            )

    def test_unknown_layout_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "layout"):
            self._wrapper("batched")
        with self.assertRaisesRegex(ValueError, "Unknown"):
            get_gemma4_vision_attention_options(
                PTQConfig(model_args={"vision": {"attention": {"window": 3}}})
            )

    def test_mx_output_axes_remain_head_major_across_sdpa_and_variable_lengths(self):
        for axis in (1, 2):
            qcfg = _qcfg("sdpa")
            qcfg.set_override("attn_out_h", mx(axis=axis))
            prepared = prepare(copy.deepcopy(self.fp_attn), qcfg)
            hidden, rope = self._inputs()
            with torch.no_grad():
                prepared(hidden, rope)
            attention = convert(prepared).wrapped
            for seq_len in (8, 12):
                raw = torch.randn(
                    1, seq_len, self.cfg.num_attention_heads, self.cfg.head_dim
                )
                expected = quantize_mx(
                    raw.transpose(1, 2),
                    elem_format="int8",
                    axis=axis,
                    shared_exp_method="max",
                    round="nearest",
                ).transpose(1, 2)
                actual = attention._fq_attention_output(raw, token_major=True)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                attention.select_layout("unrolled")
                torch.testing.assert_close(
                    attention._fq_attention_output(
                        raw.transpose(1, 2), token_major=False
                    ),
                    expected.transpose(1, 2),
                    atol=0,
                    rtol=0,
                )

    def test_old_whole_checkpoint_contract_is_rejected(self):
        wrapper = self._wrapper("unrolled")
        state = wrapper.__getstate__()
        del state["_vision_execution_contract"]
        restored = QuantGemma4VisionAttention.__new__(QuantGemma4VisionAttention)
        with self.assertRaisesRegex(
            RuntimeError, "Unsupported Gemma4 vision checkpoint"
        ):
            restored.__setstate__(state)
        sdpa = pickle.loads(pickle.dumps(self._wrapper("sdpa")))
        self.assertEqual(sdpa.attn_options.layout, "sdpa")


@unittest.skipUnless(_has_gemma4_vision(), _SKIP_MSG)
class TestGemma4VisionEncoderSDPALayout(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)
        from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionEncoder

        self.cfg = _make_vision_config()
        self.fp_encoder = Gemma4VisionEncoder(self.cfg).eval()

    def _sample(self, num_padding: int = 0):
        return {
            "inputs_embeds": torch.randn(1, SEQ_LEN, self.cfg.hidden_size),
            "pixel_position_ids": _padded_position_ids(num_padding),
            "attention_mask": None,
        }

    def _quantized(self, layout: str, num_padding: int = 0):
        prepared = prepare(copy.deepcopy(self.fp_encoder), _qcfg(layout))
        with torch.no_grad():
            for _ in range(3):
                prepared(**self._sample(num_padding))
        return convert(prepared)

    def test_compact_encoder_matches_unrolled(self):
        from tico.quantization.wrapq.wrappers.gemma4.quant_vision_encoder import (
            QuantGemma4VisionEncoder,
        )

        sample = self._sample()
        with torch.no_grad():
            expected = QuantGemma4VisionEncoder(
                copy.deepcopy(self.fp_encoder), qcfg=_qcfg("unrolled")
            ).eval()(**sample)
            sdpa = QuantGemma4VisionEncoder(
                copy.deepcopy(self.fp_encoder), qcfg=_qcfg("sdpa")
            ).eval()
            actual = sdpa(**sample)
        self.assertTrue(sdpa.uses_sdpa_attention())
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)

    def test_mask_observer_is_removed_for_both_layouts(self):
        from tico.quantization.wrapq.wrappers.gemma4.quant_vision_encoder import (
            QuantGemma4VisionEncoder,
        )

        for layout in ("unrolled", "sdpa"):
            encoder = QuantGemma4VisionEncoder(
                copy.deepcopy(self.fp_encoder), qcfg=_qcfg(layout)
            )
            self.assertFalse(hasattr(encoder, "obs_attention_mask"))
            self.assertNotIn(
                "attention_mask", {obs.name for obs in encoder._all_observers()}
            )

    def test_mixed_layer_layouts_are_rejected(self):
        from tico.quantization.wrapq.wrappers.gemma4.quant_vision_encoder import (
            QuantGemma4VisionEncoder,
        )

        encoder = QuantGemma4VisionEncoder(
            copy.deepcopy(self.fp_encoder), qcfg=_qcfg("sdpa")
        )
        _layer_attentions(encoder)[0].select_layout("unrolled")
        with self.assertRaisesRegex(RuntimeError, "share one attention layout"):
            encoder.uses_sdpa_attention()

    def _export(self, quantized, num_padding: int):
        adapter = quantized.as_export_module(
            "prefill", pixel_position_ids=_padded_position_ids(num_padding)
        ).eval()
        hidden = torch.randn(1, SEQ_LEN, self.cfg.hidden_size)
        return _load(tico.convert(adapter, (hidden,)).circle_binary)

    def test_direct_encoder_rejects_padding_and_padded_export(self):
        prepared = prepare(copy.deepcopy(self.fp_encoder), _qcfg("sdpa"))
        with self.assertRaisesRegex(ValueError, "without padding"):
            prepared(**self._sample(3))
        with self.assertRaisesRegex(ValueError, "without padding"):
            self._export(self._quantized("sdpa"), num_padding=3)

    def test_export_omits_key_valid_without_padding(self):
        circle_model = self._export(self._quantized("sdpa"), num_padding=0)
        _, operators = _sdpa_operators(circle_model)
        self.assertEqual(len(operators), self.cfg.num_hidden_layers)
        for operator in operators:
            self.assertEqual(operator.inputs[3], -1)

    def test_unrolled_checkpoint_can_select_sdpa_at_export(self):
        """Observers calibrated for the explicit graph cover the operator."""
        quantized = self._quantized("unrolled")
        for attention in _layer_attentions(quantized.wrapped):
            attention.select_layout("sdpa")
        circle_model = self._export(quantized, num_padding=0)
        _, operators = _sdpa_operators(circle_model)
        self.assertEqual(len(operators), self.cfg.num_hidden_layers)

    def test_unrolled_export_has_no_sdpa_operator(self):
        circle_model = self._export(self._quantized("unrolled"), num_padding=0)
        _, operators = _sdpa_operators(circle_model)
        self.assertEqual(operators, [])


if __name__ == "__main__":
    unittest.main()
