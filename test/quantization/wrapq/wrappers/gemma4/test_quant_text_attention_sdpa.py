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

"""Tests for the opt-in ``sdpa`` layout of the Gemma4 text-attention wrapper."""

import copy
import unittest

import tico
import torch
from circle_schema import circle
from flatbuffers import flexbuffers
from tico.quantization import convert, prepare
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import affine
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.gemma4.quant_text_attention import (
    QuantGemma4TextAttention,
)

from test.quantization.wrapq.wrappers.gemma4.test_quant_text_attention import (
    _has_gemma4,
    _make_text_config,
    _rope_for_attention,
    _SKIP_MSG,
)

CUSTOM = circle.BuiltinOperator.BuiltinOperator.CUSTOM
INT16 = circle.TensorType.TensorType.INT16
UINT8 = circle.TensorType.TensorType.UINT8


def _qcfg(layout: str) -> PTQConfig:
    """Select one layout with per-tensor symmetric INT16 activations."""
    return PTQConfig(
        activation=affine(DType.int(16), qscheme=QScheme.PER_TENSOR_SYMM),
        model_args={"attention": {"layout": layout}},
    )


def _rope(seq_len: int, head_dim: int):
    emb = torch.randn(1, seq_len, head_dim)
    return emb.cos(), emb.sin()


@unittest.skipUnless(_has_gemma4(), _SKIP_MSG)
class TestGemma4TextAttentionSDPALayout(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)

    @staticmethod
    def _pair(cfg, layer_idx: int = 0):
        """Return batched (reference) and sdpa wrappers over identical weights."""
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention

        fp_attn = Gemma4TextAttention(cfg, layer_idx=layer_idx).eval()
        batched = QuantGemma4TextAttention(
            copy.deepcopy(fp_attn), qcfg=_qcfg("batched")
        ).eval()
        sdpa = QuantGemma4TextAttention(
            copy.deepcopy(fp_attn), qcfg=_qcfg("sdpa")
        ).eval()
        return batched, sdpa

    def _run_both(self, cfg, layer_idx, seq_len, attention_mask=None, **kwargs):
        batched, sdpa = self._pair(cfg, layer_idx)
        hidden = torch.randn(1, seq_len, cfg.hidden_size)
        raw_rope = _rope(seq_len, sdpa.head_dim)
        with torch.no_grad():
            expected = batched(
                hidden,
                _rope_for_attention(batched, raw_rope),
                attention_mask=attention_mask,
                **kwargs,
            )
            actual = sdpa(
                hidden,
                _rope_for_attention(sdpa, raw_rope),
                attention_mask=attention_mask,
                **kwargs,
            )
        return expected, actual

    def test_causal_prefill_matches_batched_reference(self):
        expected, actual = self._run_both(_make_text_config(), 0, seq_len=6)
        torch.testing.assert_close(actual[0], expected[0], atol=1e-5, rtol=1e-5)
        self.assertIsNone(actual[1])

    def test_sliding_window_is_an_operator_attribute(self):
        """With S > window the band, not a mask tensor, must hide old keys."""
        cfg = _make_text_config(
            num_hidden_layers=2,
            layer_types=["sliding_attention", "full_attention"],
            sliding_window=3,
        )
        expected, actual = self._run_both(cfg, 0, seq_len=7)
        torch.testing.assert_close(actual[0], expected[0], atol=1e-5, rtol=1e-5)

    def test_keep_mask_becomes_key_valid(self):
        keep = torch.tensor([[0, 1, 1, 1, 1, 1]], dtype=torch.bool)
        expected, actual = self._run_both(
            _make_text_config(), 0, seq_len=6, attention_mask=keep
        )
        # Query 0 has no attendable key: the reference yields a uniform row
        # over fill values, SDPA leaves it unspecified. Compare the defined rows.
        torch.testing.assert_close(
            actual[0][:, 1:], expected[0][:, 1:], atol=1e-5, rtol=1e-5
        )

    def test_decode_over_past_cache_matches_batched_reference(self):
        cfg = _make_text_config()
        key = torch.randn(1, cfg.num_key_value_heads, 5, cfg.head_dim)
        past = (key, torch.randn_like(key))
        expected, actual = self._run_both(
            cfg, 0, seq_len=1, past_key_value=past, use_cache=True
        )
        torch.testing.assert_close(actual[0], expected[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(actual[2][0], expected[2][0])

    def test_eager_additive_mask_uses_the_same_definition(self):
        mask = torch.zeros(1, 1, 4, 4)
        mask[..., 2] = -120.0
        mask = mask + torch.full((4, 4), -120.0).triu(1)
        expected, actual = self._run_both(
            _make_text_config(), 0, seq_len=4, attention_mask=mask
        )
        torch.testing.assert_close(actual[0], expected[0], atol=1e-5, rtol=1e-5)

    def test_static_export_rejects_additive_mask(self):
        cfg = _make_text_config()
        _, sdpa = self._pair(cfg)
        adapter = sdpa.as_export_module("prefill")
        with self.assertRaisesRegex(RuntimeError, "cannot export an additive"):
            adapter(
                torch.randn(1, 4, cfg.hidden_size),
                torch.zeros(1, 1, 4, 4),
                _rope_for_attention(sdpa, _rope(4, cfg.head_dim)),
            )

    def test_asymmetric_logits_grid_maps_to_enclosing_symmetric_range(self):
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention

        cfg = _make_text_config()
        sdpa = QuantGemma4TextAttention(
            Gemma4TextAttention(cfg, layer_idx=0).eval(),
            qcfg=PTQConfig(model_args={"attention": {"layout": "sdpa"}}),
        ).eval()
        observer = sdpa.obs_logits
        # uint8 grid, scale 0.5, zero point 200: real range [-100, 27.5].
        observer.load_qparams(torch.tensor([0.5]), torch.tensor([200]))  # type: ignore[operator]
        self.assertEqual(sdpa._sdpa_logits_absmax(), 100.0)

    def test_only_logits_and_output_observers_are_active(self):
        _, sdpa = self._pair(_make_text_config())
        active = set(map(id, sdpa._all_observers()))
        self.assertIn(id(sdpa.obs_logits), active)
        self.assertIn(id(sdpa.obs_attn_out_h), active)
        for dormant in (
            sdpa.obs_attn_mask,
            sdpa.obs_logits_raw,
            sdpa.obs_mask_add,
            sdpa.obs_softmax,
            sdpa.obs_attn_out,
            sdpa.obs_attn_weights,
        ):
            self.assertNotIn(id(dormant), active)

    def test_quantized_export_emits_one_sdpa_operator(self):
        cfg = _make_text_config(
            num_hidden_layers=2,
            layer_types=["sliding_attention", "full_attention"],
            sliding_window=3,
        )
        _, sdpa = self._pair(cfg, 0)
        seq_len = 6
        hidden = torch.randn(1, seq_len, cfg.hidden_size)
        rope = _rope_for_attention(sdpa, _rope(seq_len, sdpa.head_dim))
        keep = torch.ones(1, seq_len, dtype=torch.uint8)

        sdpa.enable_calibration()
        with torch.no_grad():
            sdpa(hidden, rope, attention_mask=keep)
        sdpa.freeze_qparams()
        self.assertIs(sdpa._mode, Mode.QUANT)

        scale, zero_point = sdpa.obs_logits.compute_qparams()
        self.assertEqual(int(zero_point.reshape(-1)[0]), 0)
        # INT16 spans [-32768, 32767]; the symmetric range that encloses the
        # whole grid is 32768 steps wide on each side.
        expected_absmax = float(scale.reshape(-1)[0]) * 32768.0

        adapter = sdpa.as_export_module("prefill", return_kv=False).eval()
        circle_model = tico.convert(adapter, (hidden, keep, rope))
        model = circle.Model.ModelT.InitFromPackedBuf(circle_model.circle_binary, 0)
        graph = model.subgraphs[0]

        names = [
            model.operatorCodes[op.opcodeIndex].builtinCode for op in graph.operators
        ]
        softmax = circle.BuiltinOperator.BuiltinOperator.SOFTMAX
        batch_matmul = circle.BuiltinOperator.BuiltinOperator.BATCH_MATMUL
        self.assertNotIn(softmax, names)
        self.assertNotIn(batch_matmul, names)
        sdpa_ops = [
            op
            for op in graph.operators
            if model.operatorCodes[op.opcodeIndex].builtinCode == CUSTOM
        ]
        self.assertEqual(len(sdpa_ops), 1)
        operator = sdpa_ops[0]
        self.assertEqual(model.operatorCodes[operator.opcodeIndex].customCode, b"SDPA")

        options = flexbuffers.Loads(bytearray(operator.customOptions))
        self.assertEqual(options["causal"], True)
        self.assertEqual(options["diagonal_offset"], 0)
        self.assertEqual(options["window"], 3)
        self.assertEqual(options["scale"], sdpa.scaling)
        self.assertAlmostEqual(options["logits_absmax"], expected_absmax, places=4)

        heads, kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
        shapes = [
            [int(dim) for dim in graph.tensors[index].shape]
            for index in operator.inputs
        ]
        self.assertEqual(
            shapes,
            [
                [1, seq_len, heads, sdpa.head_dim],
                [1, seq_len, kv_heads, sdpa.head_dim],
                [1, seq_len, kv_heads, sdpa.head_dim],
                [1, seq_len],
            ],
        )
        for index in list(operator.inputs[:3]) + [operator.outputs[0]]:
            self.assertEqual(graph.tensors[index].type, INT16)
        self.assertEqual(graph.tensors[operator.inputs[3]].type, UINT8)


def _builtin_codes(circle_model):
    """Return the model, its main graph, and the builtin code of each operator."""
    model = circle.Model.ModelT.InitFromPackedBuf(circle_model.circle_binary, 0)
    graph = model.subgraphs[0]
    codes = [model.operatorCodes[op.opcodeIndex].builtinCode for op in graph.operators]
    return model, graph, codes


@unittest.skipUnless(_has_gemma4(), _SKIP_MSG)
class TestGemma4TextAttentionSDPAPrefillLayout(unittest.TestCase):
    """``prefill_layout="sdpa"`` fuses the prefill graph and nothing else."""

    SOFTMAX = circle.BuiltinOperator.BuiltinOperator.SOFTMAX

    def setUp(self):
        torch.manual_seed(1234)

    @staticmethod
    def _qcfg() -> PTQConfig:
        return PTQConfig(
            activation=affine(DType.int(16), qscheme=QScheme.PER_TENSOR_SYMM),
            model_args={"attention": {"prefill_layout": "sdpa"}},
        )

    def _calibrated(self, cfg, seq_len: int):
        """Calibrate over a cached decode step so that cache grids are frozen."""
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention

        attn = QuantGemma4TextAttention(
            Gemma4TextAttention(cfg, layer_idx=0).eval(), qcfg=self._qcfg()
        ).eval()
        hidden = torch.randn(1, seq_len, cfg.hidden_size)
        rope = _rope_for_attention(attn, _rope(seq_len, attn.head_dim))
        attn.enable_calibration()
        with torch.no_grad():
            attn(hidden, rope, use_cache=True)
        attn.freeze_qparams()
        return attn, hidden, rope

    def test_layout_and_observers_stay_unrolled(self):
        attn, _, _ = self._calibrated(_make_text_config(), 6)
        options = attn.attn_options
        self.assertEqual(options.layout, "unrolled")
        self.assertEqual(options.export_layout("prefill"), "sdpa")
        self.assertEqual(options.export_layout("decode"), "unrolled")
        active = set(map(id, attn._all_observers()))
        for observer in (
            attn.obs_logits,
            attn.obs_mask_add,
            attn.obs_softmax,
            attn.obs_attn_out,
            attn.obs_attn_out_h,
        ):
            self.assertIn(id(observer), active)

    def test_batched_prefill_preserves_calibrated_output_axis(self):
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention

        cfg = _make_text_config()
        for seq_len in (6, cfg.num_attention_heads):
            with self.subTest(seq_len=seq_len):
                qcfg = _qcfg("batched")
                qcfg.set_override(
                    "attn_out_h",
                    affine(
                        DType.int(16),
                        qscheme=QScheme.PER_CHANNEL_SYMM,
                        channel_axis=1,
                    ),
                )
                prepared = prepare(Gemma4TextAttention(cfg, layer_idx=0).eval(), qcfg)
                hidden = torch.randn(1, seq_len, cfg.hidden_size)
                rope = _rope_for_attention(
                    prepared.wrapped, _rope(seq_len, cfg.head_dim)
                )
                with torch.no_grad():
                    prepared(hidden, rope)
                attention = convert(prepared).wrapped
                observer = attention.obs_attn_out_h
                scale, zp = (t.clone() for t in observer.compute_qparams())
                policy = observer.require_frozen().policy
                attention.select_prefill_export_layout("sdpa")
                self.assertEqual(attention.attn_options.layout, "batched")
                self.assertEqual(
                    attention.attn_options.export_layout("decode"), "batched"
                )

                query = torch.randn(1, seq_len, cfg.num_attention_heads, cfg.head_dim)
                key = torch.randn(1, cfg.num_key_value_heads, seq_len, cfg.head_dim)
                value = torch.randn_like(key)
                keys = key.repeat_interleave(attention.num_key_value_groups, dim=1)
                values = value.repeat_interleave(attention.num_key_value_groups, dim=1)
                logits = (
                    query.transpose(1, 2) @ keys.transpose(-2, -1)
                ) * attention.scaling
                bound = attention._sdpa_logits_absmax()
                causal = torch.ones(seq_len, seq_len, dtype=torch.bool).triu(1)
                logits = logits.clamp(-bound, bound).masked_fill(causal, -torch.inf)
                raw = logits.softmax(-1) @ values
                expected = (
                    torch.fake_quantize_per_channel_affine(
                        raw, scale, zp, 1, -32768, 32767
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
                            query_token_major=query,
                            key_states=key,
                            value_states=value,
                            attention_mask=None,
                            static_export=True,
                        )
                finally:
                    hook.remove()
                torch.testing.assert_close(projected[0], expected, atol=0, rtol=0)
                if seq_len == cfg.num_attention_heads:
                    wrong = torch.fake_quantize_per_channel_affine(
                        raw.transpose(1, 2), scale, zp, 1, -32768, 32767
                    ).reshape_as(expected)
                    self.assertFalse(torch.equal(wrong, expected))
                self.assertIs(attention.obs_attn_out_h, observer)
                self.assertEqual(observer.channel_axis, 1)
                self.assertEqual(observer.require_frozen().policy, policy)
                for actual, original in zip(observer.compute_qparams(), (scale, zp)):
                    torch.testing.assert_close(actual, original, atol=0, rtol=0)

                adapter = attention.as_export_module("prefill", return_kv=False).eval()
                exported = torch.export.export(adapter, (hidden, None, rope))
                targets = [node.target for node in exported.graph.nodes]
                self.assertEqual(targets.count(torch.ops.circle_custom.sdpa.default), 1)
                self.assertNotIn(torch.ops.aten.softmax.int, targets)
                with torch.no_grad():
                    torch.testing.assert_close(
                        exported.module()(hidden, None, rope),
                        adapter(hidden, None, rope),
                        atol=0,
                        rtol=0,
                    )

    def test_prefill_export_emits_sdpa_without_mask_input(self):
        cfg = _make_text_config(
            num_hidden_layers=2,
            layer_types=["sliding_attention", "full_attention"],
            sliding_window=3,
        )
        seq_len = 6
        attn, hidden, rope = self._calibrated(cfg, seq_len)

        adapter = attn.as_export_module("prefill", return_kv=False).eval()
        model, graph, codes = _builtin_codes(
            tico.convert(adapter, (hidden, None, rope))
        )
        self.assertNotIn(self.SOFTMAX, codes)
        self.assertEqual(codes.count(CUSTOM), 1)
        operator = graph.operators[codes.index(CUSTOM)]
        self.assertEqual(model.operatorCodes[operator.opcodeIndex].customCode, b"SDPA")
        self.assertEqual(operator.inputs[3], -1)
        # hidden states and the two RoPE tables; no mask tensor.
        self.assertEqual(len(graph.inputs), 3)

        options = flexbuffers.Loads(bytearray(operator.customOptions))
        self.assertEqual(options["causal"], True)
        self.assertEqual(options["diagonal_offset"], 0)
        self.assertEqual(options["window"], 3)
        self.assertGreater(options["logits_absmax"], 0.0)

    def test_decode_export_stays_unrolled(self):
        cfg = _make_text_config()
        attn, _, _ = self._calibrated(cfg, 6)
        capacity = 6
        key = torch.randn(1, cfg.num_key_value_heads, capacity - 1, cfg.head_dim)
        mask = torch.zeros(1, 1, 1, capacity)

        adapter = attn.as_export_module("decode", return_kv=True).eval()
        _, _, codes = _builtin_codes(
            tico.convert(
                adapter,
                (
                    torch.randn(1, 1, cfg.hidden_size),
                    mask,
                    _rope_for_attention(attn, _rope(1, attn.head_dim)),
                    (key, torch.randn_like(key)),
                ),
            )
        )
        self.assertNotIn(CUSTOM, codes)
        self.assertIn(self.SOFTMAX, codes)

    def test_unrolled_prefill_export_still_requires_a_mask(self):
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention

        cfg = _make_text_config()
        attn = QuantGemma4TextAttention(
            Gemma4TextAttention(cfg, layer_idx=0).eval(), qcfg=_qcfg("unrolled")
        ).eval()
        adapter = attn.as_export_module("prefill")
        with self.assertRaisesRegex(ValueError, "explicit attention_mask"):
            adapter(
                torch.randn(1, 4, cfg.hidden_size),
                None,
                _rope_for_attention(attn, _rope(4, cfg.head_dim)),
            )

    def test_prefill_layout_must_be_covered_by_layout(self):
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention

        cfg = _make_text_config()
        with self.assertRaisesRegex(ValueError, "prefill attention layout"):
            QuantGemma4TextAttention(
                Gemma4TextAttention(cfg, layer_idx=0).eval(),
                qcfg=PTQConfig(model_args={"attention": {"prefill_layout": "batched"}}),
            )


if __name__ == "__main__":
    unittest.main()
