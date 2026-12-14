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

"""
The tests run only if *transformers* is available (they depend on the genuine
`transformers.models.llama.modeling_llama.LlamaModel`).
"""

import unittest
from typing import cast, TYPE_CHECKING
from unittest.mock import patch

if TYPE_CHECKING:
    from transformers.models.llama.modeling_llama import LlamaModel


import torch

from tico.quantization.config.llama_attention import LlamaAttentionOptions
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.utils.version import has_transformers_for
from tico.quantization.wrapq.wrappers.llama.quant_attention import QuantLlamaAttention
from tico.quantization.wrapq.wrappers.llama.quant_decoder_layer import (
    QuantLlamaDecoderLayer,
)
from tico.quantization.wrapq.wrappers.llama.quant_model import QuantLlamaModel
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper

from test.quantization.quant_spec_helpers import make_affine_ptq_config

skip_msg = "required transformers not installed — skipping LlamaModel tests"


@unittest.skipUnless(has_transformers_for("llama"), skip_msg)
class TestQuantLlamaModel(unittest.TestCase):
    seq_len: int
    vocab_size: int
    fp_model: "LlamaModel"
    head_dim: int

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)

        from transformers.models.llama.configuration_llama import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaModel

        cls.seq_len = 16
        cls.vocab_size = 10000
        cls.head_dim = 4

        cfg = LlamaConfig.from_dict(
            {
                "hidden_size": 8,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": cls.head_dim,
                "attention_bias": False,
                "attention_dropout": 0.0,
                "attn_implementation": "eager",
                "num_hidden_layers": 2,
                "max_position_embeddings": cls.seq_len,
                "use_cache": False,
                "return_dict": False,
            }
        )

        cls.fp_model = LlamaModel(cfg)

    def _assert_attention_options(
        self,
        options: LlamaAttentionOptions,
        *,
        scale_fusion: str,
        rope: str,
        layout: str,
    ) -> None:
        """Check the concrete options behind the dynamically registered wrapper."""
        self.assertIsInstance(options, LlamaAttentionOptions)
        self.assertEqual(options.scale_fusion, scale_fusion)
        self.assertEqual(options.rope, rope)
        self.assertEqual(options.layout, layout)

    def test_mode_transitions(self):
        qmodel = QuantLlamaModel(self.fp_model, qcfg=make_affine_ptq_config())
        self.assertIs(qmodel._mode, Mode.NO_QUANT)

        qmodel.enable_calibration()
        self.assertIs(qmodel._mode, Mode.CALIB)

        x = torch.randint(0, self.vocab_size, (1, self.seq_len))
        _ = qmodel(x, use_cache=False, return_dict=False)

        qmodel.freeze_qparams()
        self.assertIs(qmodel._mode, Mode.QUANT)

    def test_forward_diff(self):
        qmodel = QuantLlamaModel(self.fp_model, qcfg=make_affine_ptq_config())
        qmodel.enable_calibration()

        calib_set = []
        for _ in range(4):
            inp = torch.randint(0, self.vocab_size, (1, self.seq_len))
            _ = qmodel(inp, use_cache=False, return_dict=False)
            calib_set.append(inp)

        qmodel.freeze_qparams()

        with torch.no_grad():
            q_out = qmodel(
                calib_set[0],
                use_cache=False,
                return_dict=False,
            )[0]

            fp_out = self.fp_model(
                calib_set[0],
                use_cache=False,
                return_dict=False,
            )[0]

        diff = (fp_out - q_out).abs().mean().item()

        self.assertGreater(diff, 0.0)
        self.assertLess(diff, 0.4)
        self.assertEqual(fp_out.shape, q_out.shape)

    def test_reference_eval_profile_propagates_to_layers_and_attention(self):
        qcfg = make_affine_ptq_config(model_args={"profile": "reference_eval"})
        qmodel = QuantLlamaModel(self.fp_model, qcfg=qcfg)

        first_layer = cast(
            QuantLlamaDecoderLayer, cast(PTQWrapper, qmodel.layers[0]).wrapped
        )
        first_attn = cast(QuantLlamaAttention, first_layer.self_attn.wrapped)

        self._assert_attention_options(
            qmodel.attn_options,
            scale_fusion="none",
            rope="hf",
            layout="batched",
        )

        self._assert_attention_options(
            first_layer.attn_options,
            scale_fusion="none",
            rope="hf",
            layout="batched",
        )

        self._assert_attention_options(
            first_attn.attn_options,
            scale_fusion="none",
            rope="hf",
            layout="batched",
        )

    def test_attention_specific_profile_override_propagates(self):
        qcfg = make_affine_ptq_config(
            model_args={
                "profile": "reference_eval",
                "attention": {
                    "profile": "npu_export",
                },
            }
        )
        qmodel = QuantLlamaModel(self.fp_model, qcfg=qcfg)

        first_layer = cast(
            QuantLlamaDecoderLayer, cast(PTQWrapper, qmodel.layers[0]).wrapped
        )
        first_attn = cast(QuantLlamaAttention, first_layer.self_attn.wrapped)

        self._assert_attention_options(
            qmodel.attn_options,
            scale_fusion="k_proj",
            rope="pre_negated_sin",
            layout="unrolled",
        )
        self._assert_attention_options(
            first_attn.attn_options,
            scale_fusion="k_proj",
            rope="pre_negated_sin",
            layout="unrolled",
        )

    def test_rope_sin_convention_depends_on_profile(self):
        qmodel_ref = QuantLlamaModel(
            self.fp_model,
            qcfg=make_affine_ptq_config(model_args={"profile": "reference_eval"}),
        )
        qmodel_npu = QuantLlamaModel(
            self.fp_model,
            qcfg=make_affine_ptq_config(model_args={"profile": "npu_export"}),
        )

        hidden = torch.zeros(1, self.seq_len, self.fp_model.config.hidden_size)
        cos_ref, sin_ref = qmodel_ref.get_position_embeddings_for(hidden, start=0)
        cos_npu, sin_npu = qmodel_npu.get_position_embeddings_for(hidden, start=0)
        half_dim = self.head_dim // 2
        torch.testing.assert_close(cos_ref, cos_npu)
        torch.testing.assert_close(sin_npu[..., :half_dim], -sin_ref[..., :half_dim])
        torch.testing.assert_close(sin_npu[..., half_dim:], sin_ref[..., half_dim:])

    def test_layer_qscheme_override_propagates_to_projection_weight_observer(self):
        """
        Ensure layer-local qscheme overrides are propagated through
        QuantLlamaModel -> QuantLlamaDecoderLayer -> QuantLlamaAttention -> q_proj.

        This catches naming mismatches such as looking up `model.layers.0`
        after the config has already been narrowed to `layers`.
        """
        qcfg = make_affine_ptq_config(
            dtype=DType.int(16),
            qscheme=QScheme.PER_TENSOR_SYMM,
            overrides={
                "layers": {
                    "0": {
                        "self_attn": {
                            "q_proj": {
                                "weight": {
                                    "dtype": DType.uint(4),
                                    "qscheme": QScheme.PER_TENSOR_ASYMM,
                                }
                            }
                        }
                    }
                }
            },
        )

        qmodel = QuantLlamaModel(self.fp_model, qcfg=qcfg, fp_name="model")

        layer = cast(QuantLlamaDecoderLayer, cast(PTQWrapper, qmodel.layers[0]).wrapped)
        attention = cast(QuantLlamaAttention, layer.self_attn.wrapped)
        obs = attention.q_proj.get_observer("weight")

        assert obs is not None
        self.assertEqual(obs.dtype, DType.uint(4))
        self.assertEqual(obs.qscheme, QScheme.PER_TENSOR_ASYMM)

    def test_external_embeddings_do_not_require_token_lookup_calibration(self):
        torch.manual_seed(103)
        model = QuantLlamaModel(self.fp_model, qcfg=make_affine_ptq_config()).eval()
        hidden = torch.randn(1, 3, 8)
        model.enable_calibration()
        model(inputs_embeds=hidden, use_cache=False, return_dict=False)
        model.freeze_qparams()
        self.assertFalse(model.has_capability("token_embeddings"))
        self.assertTrue(model.has_capability("generated_rope"))
        self.assertEqual(
            model(inputs_embeds=hidden, use_cache=False, return_dict=False)[0].shape,
            hidden.shape,
        )
        with patch.object(model.embed_tokens, "forward") as lookup:
            with self.assertRaisesRegex(RuntimeError, "token_embeddings.*unavailable"):
                model(input_ids=torch.zeros(1, 3, dtype=torch.long), use_cache=False)
            lookup.assert_not_called()

    def test_explicit_rope_does_not_require_generated_rope_calibration(self):
        torch.manual_seed(104)
        model = QuantLlamaModel(self.fp_model, qcfg=make_affine_ptq_config()).eval()
        tokens = torch.arange(3).reshape(1, -1)
        phase = torch.arange(12).float().reshape(1, 3, 4) * 0.1
        sin = phase.sin()
        if model.attn_options.rope == "pre_negated_sin":
            sin[..., :2] = -sin[..., :2]
        rope = phase.cos(), sin
        model.enable_calibration()
        model(
            input_ids=tokens,
            position_embeddings=rope,
            use_cache=False,
            return_dict=False,
        )
        model.freeze_qparams()
        self.assertTrue(model.has_capability("token_embeddings"))
        self.assertFalse(model.has_capability("generated_rope"))
        expected = model(
            input_ids=tokens,
            position_embeddings=rope,
            use_cache=False,
            return_dict=False,
        )[0]
        hidden = model.embed_tokens(tokens)
        actual = model(
            inputs_embeds=hidden,
            position_embeddings=rope,
            use_cache=False,
            return_dict=False,
        )[0]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        with patch.object(model.embed_tokens, "forward") as lookup:
            with self.assertRaisesRegex(RuntimeError, "generated_rope.*unavailable"):
                model(input_ids=tokens, use_cache=False)
            lookup.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "generated_rope.*unavailable"):
            model.get_position_embeddings_for(hidden, start=0)
