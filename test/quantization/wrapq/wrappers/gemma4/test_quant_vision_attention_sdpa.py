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
from tico.quantization.config.specs import affine
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.gemma4.quant_vision_attention import (
    QuantGemma4VisionAttention,
)

from test.quantization.wrapq.wrappers.gemma4.test_quantize_vision_encoder import (
    _has_gemma4_vision,
    _make_vision_config,
    _SKIP_MSG,
    _vision_position_ids,
)

CUSTOM = circle.BuiltinOperator.BuiltinOperator.CUSTOM
UINT8 = circle.TensorType.TensorType.UINT8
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

    def test_keep_vector_matches_additive_padding_mask(self):
        """Excluding padding keys must equal the additive mask on valid rows."""
        hidden, rope = self._inputs()
        keep = torch.ones(1, SEQ_LEN, dtype=torch.bool)
        keep[:, -3:] = False
        additive = torch.zeros(1, 1, SEQ_LEN, SEQ_LEN)
        additive[..., -3:] = -1e9
        with torch.no_grad():
            expected = self._wrapper("unrolled")(hidden, rope, additive)[0]
            actual = self._wrapper("sdpa")(hidden, rope, keep)[0]
            eager_additive = self._wrapper("sdpa")(hidden, rope, additive)[0]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(eager_additive, expected, atol=1e-5, rtol=1e-5)

    def test_keep_vector_shape_and_dtype_are_validated(self):
        hidden, rope = self._inputs()
        sdpa = self._wrapper("sdpa")
        with self.assertRaisesRegex(RuntimeError, r"shaped \(B, S\)"):
            sdpa(hidden, rope, torch.ones(1, SEQ_LEN + 1, dtype=torch.bool))
        with self.assertRaisesRegex(RuntimeError, "bool/uint8 keep vector"):
            sdpa(hidden, rope, torch.ones(1, SEQ_LEN, dtype=torch.int64))

    def test_only_logits_and_output_observers_are_active(self):
        names = {obs.name for obs in self._wrapper("sdpa")._all_observers()}
        self.assertIn("logits", names)
        self.assertIn("attn_out_h", names)
        for unused in ("softmax", "mask_add", "attn_weights", "attn_out"):
            self.assertNotIn(unused, names)

    def test_unknown_layout_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "layout"):
            self._wrapper("batched")
        with self.assertRaisesRegex(ValueError, "Unknown"):
            get_gemma4_vision_attention_options(
                PTQConfig(model_args={"vision": {"attention": {"window": 3}}})
            )

    def test_checkpoint_without_layout_option_loads_as_unrolled(self):
        wrapper = self._wrapper("unrolled")
        state = wrapper.__getstate__()
        state = {
            key: value
            for key, value in state.items()
            if key not in ("attn_options", "_sdpa_export_logits_absmax")
        }
        restored = QuantGemma4VisionAttention.__new__(QuantGemma4VisionAttention)
        restored.__setstate__(state)
        self.assertEqual(restored.attn_options.layout, "unrolled")
        self.assertIsNone(restored._sdpa_export_logits_absmax)
        # The layout option itself survives a real pickle round trip.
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
        attention_mask = torch.ones(1, SEQ_LEN, dtype=torch.bool)
        if num_padding:
            attention_mask[:, -num_padding:] = False
        return {
            "inputs_embeds": torch.randn(1, SEQ_LEN, self.cfg.hidden_size),
            "pixel_position_ids": _padded_position_ids(num_padding),
            "attention_mask": attention_mask,
        }

    def _quantized(self, layout: str, num_padding: int = 0):
        prepared = prepare(copy.deepcopy(self.fp_encoder), _qcfg(layout))
        with torch.no_grad():
            for _ in range(3):
                prepared(**self._sample(num_padding))
        return convert(prepared)

    def test_valid_rows_match_unrolled_encoder(self):
        from tico.quantization.wrapq.wrappers.gemma4.quant_vision_encoder import (
            QuantGemma4VisionEncoder,
        )

        sample = self._sample(num_padding=3)
        with torch.no_grad():
            expected = QuantGemma4VisionEncoder(
                copy.deepcopy(self.fp_encoder), qcfg=_qcfg("unrolled")
            ).eval()(**sample)
            sdpa = QuantGemma4VisionEncoder(
                copy.deepcopy(self.fp_encoder), qcfg=_qcfg("sdpa")
            ).eval()
            actual = sdpa(**sample)
        self.assertTrue(sdpa.uses_sdpa_attention())
        torch.testing.assert_close(
            actual[:, :-3], expected[:, :-3], atol=1e-4, rtol=1e-4
        )

    def test_mask_observer_is_inactive(self):
        from tico.quantization.wrapq.wrappers.gemma4.quant_vision_encoder import (
            QuantGemma4VisionEncoder,
        )

        sdpa = QuantGemma4VisionEncoder(
            copy.deepcopy(self.fp_encoder), qcfg=_qcfg("sdpa")
        )
        unrolled = QuantGemma4VisionEncoder(
            copy.deepcopy(self.fp_encoder), qcfg=_qcfg("unrolled")
        )
        self.assertNotIn(sdpa.obs_attention_mask, tuple(sdpa._all_observers()))
        self.assertIn(unrolled.obs_attention_mask, tuple(unrolled._all_observers()))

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

    def test_export_bakes_padding_as_constant_key_valid(self):
        circle_model = self._export(self._quantized("sdpa", 3), num_padding=3)
        subgraph, operators = _sdpa_operators(circle_model)
        self.assertEqual(len(operators), self.cfg.num_hidden_layers)
        self.assertEqual(len(subgraph.inputs), 1)
        for operator in operators:
            key_valid = subgraph.tensors[operator.inputs[3]]
            self.assertEqual(key_valid.type, UINT8)
            self.assertEqual(list(key_valid.shape), [1, SEQ_LEN])
            self.assertIsNone(key_valid.quantization)
            data = circle_model.buffers[key_valid.buffer].data
            self.assertEqual(list(data), [1] * (SEQ_LEN - 3) + [0] * 3)

    def test_export_omits_key_valid_without_padding(self):
        circle_model = self._export(self._quantized("sdpa"), num_padding=0)
        _, operators = _sdpa_operators(circle_model)
        self.assertEqual(len(operators), self.cfg.num_hidden_layers)
        for operator in operators:
            self.assertEqual(operator.inputs[3], -1)

    def test_unrolled_checkpoint_can_select_sdpa_at_export(self):
        """Observers calibrated for the explicit graph cover the operator."""
        quantized = self._quantized("unrolled", 3)
        for attention in _layer_attentions(quantized.wrapped):
            attention.select_layout("sdpa")
        circle_model = self._export(quantized, num_padding=3)
        _, operators = _sdpa_operators(circle_model)
        self.assertEqual(len(operators), self.cfg.num_hidden_layers)

    def test_unrolled_export_has_no_sdpa_operator(self):
        circle_model = self._export(self._quantized("unrolled", 3), num_padding=3)
        _, operators = _sdpa_operators(circle_model)
        self.assertEqual(operators, [])


if __name__ == "__main__":
    unittest.main()
