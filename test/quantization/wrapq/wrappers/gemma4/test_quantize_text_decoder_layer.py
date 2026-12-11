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

"""Smoke tests for Gemma4 text decoder-layer prepare-calibrate-convert flow."""

import copy
import unittest

import torch

from tico.quantization import convert, prepare
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import affine
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper

_SKIP_MSG = "required transformers Gemma4 modules are not installed"

_GEMMA4_FULL_ROPE_PARAMETERS = {
    "rope_type": "proportional",
    "partial_rotary_factor": 0.25,
    "rope_theta": 1_000_000.0,
}


def _has_gemma4() -> bool:
    """Return whether the installed transformers package provides Gemma4."""
    try:
        from transformers.models.gemma4.configuration_gemma4 import (  # noqa: F401
            Gemma4TextConfig,
        )
        from transformers.models.gemma4.modeling_gemma4 import (  # noqa: F401
            Gemma4TextDecoderLayer,
        )
    except Exception:
        return False
    return True


def _make_text_config():
    """Create a tiny dense Gemma4 text config for synthetic smoke tests."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    cfg = Gemma4TextConfig.from_dict(
        dict(
            vocab_size=128,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            head_dim=4,
            global_head_dim=4,
            attention_bias=False,
            attention_dropout=0.0,
            max_position_embeddings=128,
            rms_norm_eps=1e-6,
            sliding_window=8,
            layer_types=["full_attention"],
            rope_parameters={"full_attention": dict(_GEMMA4_FULL_ROPE_PARAMETERS)},
            hidden_size_per_layer_input=0,
            attention_k_eq_v=False,
            num_kv_shared_layers=0,
            enable_moe_block=False,
        )
    )
    if not hasattr(cfg, "_attn_implementation"):
        setattr(cfg, "_attn_implementation", "eager")
    else:
        cfg._attn_implementation = "eager"
    return cfg


def _rope(batch_size: int, seq_len: int, head_dim: int):
    """Create synthetic Gemma4 text RoPE tables."""
    emb = torch.randn(batch_size, seq_len, head_dim)
    return emb.cos(), emb.sin()


@unittest.skipUnless(_has_gemma4(), _SKIP_MSG)
class TestGemma4TextDecoderLayerSmoke(unittest.TestCase):
    """Exercise the prepare-calibrate-convert flow for Gemma4 text decoder layers."""

    def setUp(self):
        """Create a deterministic tiny Gemma4 text decoder layer."""
        torch.manual_seed(2026)
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer

        self.cfg = _make_text_config()
        self.fp_layer = Gemma4TextDecoderLayer(self.cfg, layer_idx=0).eval()
        self.fp_ref = copy.deepcopy(self.fp_layer).eval()

    def test_prepare_convert_text_decoder_layer_flow(self):
        """Quantize a Gemma4 decoder layer and validate a synthetic output."""
        from tico.quantization.wrapq.wrappers.gemma4.quant_text_decoder_layer import (
            QuantGemma4TextDecoderLayer,
        )

        prepared = prepare(self.fp_layer, PTQConfig())
        self.assertIsInstance(prepared, PTQWrapper)
        self.assertIsInstance(prepared.wrapped, QuantGemma4TextDecoderLayer)

        batch_size, seq_len = 1, 8
        mask = torch.zeros(batch_size, 1, seq_len, seq_len)
        with torch.no_grad():
            for _ in range(3):
                hidden = torch.randn(batch_size, seq_len, self.cfg.hidden_size)
                prepared(
                    hidden_states=hidden,
                    position_embeddings=_rope(batch_size, seq_len, self.cfg.head_dim),
                    attention_mask=mask,
                    shared_kv_states={},
                )

        quantized = convert(prepared)
        self.assertIs(quantized._mode, Mode.QUANT)

        hidden = torch.randn(batch_size, seq_len, self.cfg.hidden_size)
        position_embeddings = _rope(batch_size, seq_len, self.cfg.head_dim)
        with torch.no_grad():
            quant_out = quantized(
                hidden_states=hidden,
                position_embeddings=position_embeddings,
                attention_mask=mask,
                shared_kv_states={},
            )
            fp_out = self.fp_ref(
                hidden,
                position_embeddings=position_embeddings,
                attention_mask=mask,
                shared_kv_states={},
            )

        self.assertEqual(quant_out.shape, fp_out.shape)
        self.assertTrue(torch.isfinite(quant_out).all())

    def test_decode_export_adapter_contract_after_convert(self):
        """Check the converted wrapper exposes the static decode adapter contract."""
        prepared = prepare(self.fp_layer, PTQConfig())

        hidden = torch.randn(1, 1, self.cfg.hidden_size)
        past = (
            torch.randn(1, self.cfg.num_key_value_heads, 7, self.cfg.head_dim),
            torch.randn(1, self.cfg.num_key_value_heads, 7, self.cfg.head_dim),
        )
        mask = torch.zeros(1, 1, 1, 8)
        position_embeddings = _rope(1, 1, self.cfg.head_dim)

        with torch.no_grad():
            for _ in range(3):
                prepared(
                    hidden_states=hidden,
                    position_embeddings=position_embeddings,
                    attention_mask=mask,
                    past_key_value=past,
                    use_cache=True,
                )

        quantized = convert(prepared)
        adapter = quantized.as_export_module("decode", return_kv=True).eval()

        with torch.no_grad():
            output = adapter(
                hidden,
                mask,
                position_embeddings,
                past_key_value=past,
            )

        self.assertIsInstance(output, tuple)
        self.assertEqual(len(output), 3)
        self.assertEqual(output[0].shape, (1, 1, self.cfg.hidden_size))
        self.assertEqual(
            output[1].shape, (1, self.cfg.num_key_value_heads, 1, self.cfg.head_dim)
        )
        self.assertEqual(output[2].shape, output[1].shape)
        self.assertTrue(torch.isfinite(output[0]).all())

    def test_prefill_sdpa_and_unrolled_decode_from_one_checkpoint(self):
        """An unrolled checkpoint should fuse prefill only, keeping decode as is."""
        import tico
        from circle_schema import circle

        custom = circle.BuiltinOperator.BuiltinOperator.CUSTOM
        softmax = circle.BuiltinOperator.BuiltinOperator.SOFTMAX

        def builtin_codes(circle_model):
            model = circle.Model.ModelT.InitFromPackedBuf(circle_model.circle_binary, 0)
            graph = model.subgraphs[0]
            return graph, [
                model.operatorCodes[op.opcodeIndex].builtinCode
                for op in graph.operators
            ]

        prepared = prepare(
            self.fp_layer,
            PTQConfig(
                activation=affine(DType.int(16), qscheme=QScheme.PER_TENSOR_SYMM)
            ),
        )
        seq_len = 8
        heads, head_dim = self.cfg.num_key_value_heads, self.cfg.head_dim
        prefill_hidden = torch.randn(1, seq_len, self.cfg.hidden_size)
        prefill_mask = torch.full((1, 1, seq_len, seq_len), -1e4).triu(1)
        prefill_rope = _rope(1, seq_len, head_dim)
        decode_hidden = torch.randn(1, 1, self.cfg.hidden_size)
        past = (
            torch.randn(1, heads, seq_len - 1, head_dim),
            torch.randn(1, heads, seq_len - 1, head_dim),
        )
        decode_mask = torch.zeros(1, 1, 1, seq_len)
        decode_rope = _rope(1, 1, head_dim)
        with torch.no_grad():
            prepared(
                hidden_states=prefill_hidden,
                position_embeddings=prefill_rope,
                attention_mask=prefill_mask,
                use_cache=True,
            )
            prepared(
                hidden_states=decode_hidden,
                position_embeddings=decode_rope,
                attention_mask=decode_mask,
                past_key_value=past,
                use_cache=True,
            )
        quantized = convert(prepared)

        attention = quantized.wrapped.self_attn.wrapped
        attention.select_prefill_export_layout("sdpa")
        self.assertEqual(attention.attn_options.layout, "unrolled")

        # The default export keeps requiring the canonical NPU profile.
        prefill = quantized.as_export_module("prefill", return_kv=True).eval()
        graph, codes = builtin_codes(
            tico.convert(prefill, (prefill_hidden, None, prefill_rope))
        )
        self.assertEqual(codes.count(custom), 1)
        self.assertNotIn(softmax, codes)
        # Hidden states and the two RoPE tables; no mask tensor.
        self.assertEqual(len(graph.inputs), 3)

        decode = quantized.as_export_module("decode", return_kv=True).eval()
        _, codes = builtin_codes(
            tico.convert(
                decode,
                (decode_hidden, decode_mask, decode_rope),
                kwargs={"past_key_value": past},
            )
        )
        self.assertNotIn(custom, codes)
        self.assertIn(softmax, codes)


if __name__ == "__main__":
    unittest.main()
