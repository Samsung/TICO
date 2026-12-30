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

"""Llama keep masks and additive biases across attention layouts."""

import unittest
from typing import cast

import numpy as np

import tico

import torch
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime
from tico.quantization import calibrate, convert, prepare
from tico.quantization.config import affine, PTQConfig
from tico.quantization.recipes.debug.cpu_fixtures import llama_model
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.observers.dataset_mse import DatasetMSEObserver
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.observers.mse_octav import MSEOCTAVObserver

from tico.quantization.wrapq.utils.version import has_transformers_for
from tico.quantization.wrapq.wrappers.llama.quant_attention import QuantLlamaAttention
from tico.quantization.wrapq.wrappers.llama.quant_decoder_layer import (
    QuantLlamaDecoderLayer,
)
from tico.quantization.wrapq.wrappers.llama.quant_model import QuantLlamaModel
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase

from test.quantization.quant_spec_helpers import make_affine_ptq_config
from test.support.quantization.kv_cache import assert_cache_parity, tensor_qparam
from test.support.quantization.llama_kv_cache import rope


@unittest.skipUnless(has_transformers_for("llama"), "requires Transformers Llama")
class TestLlamaAttentionMasks(unittest.TestCase):
    @staticmethod
    def _wrapper(kind: str, profile: str) -> QuantModuleBase:
        from transformers import LlamaConfig, LlamaModel

        config = LlamaConfig(
            hidden_size=8,
            intermediate_size=16,
            vocab_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            attention_dropout=0.0,
            max_position_embeddings=8,
        )
        config._attn_implementation = "eager"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model = QuantLlamaModel(
                LlamaModel(config),
                qcfg=make_affine_ptq_config(model_args={"profile": profile}),
            ).eval()
        layer = cast(QuantLlamaDecoderLayer, model.layers[0].wrapped)
        if kind == "attention":
            return cast(QuantLlamaAttention, layer.self_attn.wrapped)
        if kind == "layer":
            return layer
        return model

    @staticmethod
    def _forward(wrapper: QuantModuleBase, mask: torch.Tensor):
        hidden = torch.sin(torch.arange(24).float() * 0.17).reshape(1, 3, 8)
        if isinstance(wrapper, QuantLlamaModel):
            result = wrapper(
                inputs_embeds=hidden,
                attention_mask=mask,
                use_cache=True,
                output_attentions=True,
                return_dict=True,
            )
            return result.last_hidden_state, result.attentions[0]
        if isinstance(wrapper, QuantLlamaDecoderLayer):
            result = wrapper(
                hidden,
                attention_mask=mask,
                use_cache=True,
                output_attentions=True,
                return_type="tuple",
            )
            return result[:2]
        phase = torch.arange(12).float().reshape(1, 3, 4) * 0.1
        sin = phase.sin()
        if cast(QuantLlamaAttention, wrapper).attn_options.rope == "pre_negated_sin":
            sin[..., :2] = -sin[..., :2]
        return wrapper(hidden, (phase.cos(), sin), attention_mask=mask, use_cache=True)[
            :2
        ]

    def _check_binary_masks(self, kind: str) -> None:
        # Nonzero integer values mean "keep", including values other than one.
        token_mask = torch.tensor([[3, -1, 0]])
        masks = (
            token_mask,
            token_mask[:, None, :].expand(1, 3, 3),
            token_mask[:, None, None, :].expand(1, 1, 3, 3),
        )
        dtypes = (
            torch.bool,
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        )
        for profile in ("npu_export", "reference_eval"):
            wrapper = self._wrapper(kind, profile)
            for quantized in (False, True):
                if quantized:
                    wrapper.enable_calibration()
                    with torch.no_grad():
                        self._forward(wrapper, token_mask.bool())
                    wrapper.freeze_qparams()
                with torch.no_grad():
                    expected_output, expected_weights = self._forward(
                        wrapper, token_mask.bool()
                    )
                    self.assertEqual(torch.count_nonzero(expected_weights[..., 2]), 0)
                    self.assertEqual(
                        torch.count_nonzero(expected_weights[..., 0, 1:]), 0
                    )
                    for mask in masks:
                        for dtype in dtypes:
                            with self.subTest(
                                kind=kind,
                                profile=profile,
                                quantized=quantized,
                                rank=mask.ndim,
                                dtype=dtype,
                            ):
                                output, weights = self._forward(wrapper, mask.to(dtype))
                                torch.testing.assert_close(
                                    output, expected_output, atol=0, rtol=0
                                )
                                torch.testing.assert_close(
                                    weights, expected_weights, atol=0, rtol=0
                                )

    def test_attention_binary_masks(self):
        self._check_binary_masks("attention")

    def test_layer_binary_masks(self):
        self._check_binary_masks("layer")

    def test_model_binary_masks(self):
        self._check_binary_masks("model")

    def test_finite_causal_padding_mask_with_dataset_observers(self):
        # Each query can attend to key zero. The last key is padding, and
        # causality also masks the second key for the first query.
        input_ids = torch.tensor([[3, 5, 0]])
        keep = torch.tensor([[True, True, False]])
        allowed = torch.ones((3, 3), dtype=torch.bool).tril() & keep

        def forward(model, tokens):
            return model(
                input_ids=tokens,
                attention_mask=keep,
                use_cache=True,
                output_attentions=True,
                return_dict=True,
            )

        for profile, layout in (
            ("reference_eval", "batched"),
            ("npu_export", "unrolled"),
        ):
            for spec in (
                affine(DType.int(16), observer=DatasetMSEObserver, num_grid=4),
                affine(DType.int(16), observer=MSEOCTAVObserver, num_bins=32),
            ):
                observer = spec.observer
                with self.subTest(layout=layout, observer=observer.__name__):
                    config = PTQConfig(
                        activation=spec,
                        model_args={"profile": profile},
                        attention_mask_fill_value=-120.0,
                    )
                    prepared = prepare(llama_model(head_dim=4, layers=1), config)
                    attention = next(
                        module
                        for module in prepared.modules()
                        if isinstance(module, QuantLlamaAttention)
                    )
                    self.assertEqual(attention.attn_options.layout, layout)
                    self.assertIs(type(attention.obs_attn_mask), MinMaxObserver)
                    self.assertIs(type(attention.obs_mask_add), MinMaxObserver)
                    self.assertIs(type(attention.obs_logits), observer)
                    self.assertIs(type(attention.obs_softmax), observer)

                    report = calibrate(
                        prepared,
                        data_factory=lambda: iter((input_ids,)),
                        forward_fn=forward,
                    )
                    self.assertEqual(report.runtime_passes, 2)
                    quantized = convert(prepared)
                    attention.obs_attn_mask.require_frozen()
                    attention.obs_mask_add.require_frozen()
                    with torch.no_grad():
                        weights = forward(quantized, input_ids).attentions[0]
                    self.assertEqual(weights.shape, (1, 2, 3, 3))
                    self.assertEqual(
                        torch.count_nonzero(weights.masked_select(~allowed)), 0
                    )
                    self.assertTrue((weights.masked_select(allowed) > 0).all())

    def _check_mask_circle(self, mask: torch.Tensor, reference_mask: torch.Tensor):
        wrapper = cast(QuantLlamaAttention, self._wrapper("attention", "npu_export"))
        adapter = wrapper.as_export_module("prefill", return_kv=False).eval()
        hidden = torch.sin(torch.arange(24).float() * 0.17).reshape(1, 3, 8)
        positions = rope(3)
        with torch.no_grad():
            expected = adapter(hidden, positions, reference_mask).numpy()
        converted = tico.convert(adapter, (hidden, positions, mask), strict=False)
        document = CircleDocument.from_bytes(converted.circle_binary)
        self.assertTrue(document.verify().ok)
        runtime = CircleReferenceRuntime(document)
        mask_tensor = runtime.program.tensor(runtime.program.inputs[-1])
        self.assertEqual(mask_tensor.dtype, mask.numpy().dtype)
        self.assertEqual(tuple(mask_tensor.shape), tuple(mask.shape))
        self.assertIsNone(mask_tensor.contract.quantization)
        result = runtime.run(
            [hidden.numpy(), positions[0].numpy(), positions[1].numpy(), mask.numpy()]
        )
        # Float-only attention accumulates in float32 in both implementations.
        np.testing.assert_allclose(result.outputs[0], expected, atol=1e-6, rtol=1e-5)

    def test_integer_mask_circle_matches_boolean_mask(self):
        mask = torch.tensor([[3, -1, 0]], dtype=torch.int32)
        self._check_mask_circle(mask, mask.bool())

    def test_rank_four_additive_mask_circle(self):
        # Distinct query biases make a head/query permutation visible after projection.
        bias = torch.tensor([[[0.0, -2.0, -4.0], [-4.0, 0.0, -2.0], [-2.0, -4.0, 0.0]]])
        self._check_mask_circle(bias.unsqueeze(1), bias)

    @torch.no_grad()
    def test_quantized_rank_four_mask_circle_prefill_and_decode(self):
        wrapper = cast(QuantLlamaAttention, self._wrapper("attention", "npu_export"))
        hidden = torch.sin(torch.arange(48).float() * 0.17).reshape(2, 3, 8)
        cos, sin = (t.expand(2, -1, -1).contiguous() for t in rope(3))
        prefill_bias = torch.tensor(
            [[[0.0, -4.0], [-2.0, 0.0]], [[0.0, -3.0], [-4.0, 0.0]]]
        )
        decode_bias = torch.tensor([[[0.0, -2.0, -4.0]], [[-4.0, -2.0, 0.0]]])
        prefill = (hidden[:, :2], (cos[:, :2], sin[:, :2]), prefill_bias.unsqueeze(1))
        decode = (hidden[:, 2:], (cos[:, 2:], sin[:, 2:]), decode_bias.unsqueeze(1))

        wrapper.enable_calibration()
        past = wrapper(*prefill, use_cache=True)[2]
        wrapper(*decode, past_key_value=past, use_cache=True)
        wrapper.freeze_qparams()
        frozen = wrapper.obs_attn_mask.require_frozen()
        assert frozen.scale is not None and frozen.zero_point is not None
        mask_qparam = (frozen.scale.item(), frozen.zero_point.item())

        def check_stage(mode, args):
            adapter = wrapper.as_export_module(mode, return_kv=True).eval()
            converted = tico.convert(adapter, args, strict=False)
            document = CircleDocument.from_bytes(converted.circle_binary)
            self.assertTrue(document.verify().ok)
            runtime = CircleReferenceRuntime(document)
            # Both stage signatures start with hidden, cos, sin, mask.
            mask = runtime.program.tensor(runtime.program.inputs[3])
            self.assertEqual(tuple(mask.shape), tuple(args[2].shape))
            self.assertEqual(mask.dtype, np.dtype("uint8"))
            self.assertEqual(tensor_qparam(mask), mask_qparam)
            return assert_cache_parity(
                self, wrapper, adapter, args, runtime, label=mode
            )

        # Feed the serialized prefill cache directly to the Q=1 decode graph.
        _, key, value = check_stage("prefill", prefill)
        past = (torch.from_numpy(key.copy()), torch.from_numpy(value.copy()))
        check_stage("decode", (*decode, past))

    @torch.no_grad()
    def test_unrolled_additive_mask_prefill_and_decode(self):
        wrapper = self._wrapper("attention", "npu_export")
        hidden = torch.sin(torch.arange(48).float() * 0.17).reshape(2, 3, 8)
        cos, sin = rope(3)
        bias = torch.tensor([[[0.0, -2.0, -4.0]], [[-4.0, -2.0, 0.0]]])
        prefill = (hidden[:, :2], (cos[:, :2], sin[:, :2]))
        decode = (hidden[:, 2:], (cos[:, 2:], sin[:, 2:]))
        prefill_bias = bias[:, :, :2].expand(2, 2, 2)

        wrapper.enable_calibration()
        past = wrapper(*prefill, prefill_bias, use_cache=True)[2]
        wrapper(*decode, bias, past_key_value=past, use_cache=True)
        wrapper.freeze_qparams()

        expected = wrapper(*prefill, prefill_bias, use_cache=True)
        actual = wrapper(*prefill, prefill_bias.unsqueeze(1), use_cache=True)
        self.assertEqual(actual[1].shape, (2, 2, 2, 2))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        expected = wrapper(*decode, bias, past_key_value=expected[2], use_cache=True)
        actual = wrapper(
            *decode, bias.unsqueeze(1), past_key_value=actual[2], use_cache=True
        )
        self.assertEqual(actual[1].shape, (2, 2, 1, 3))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_unrolled_rejects_per_head_mask(self):
        wrapper = self._wrapper("attention", "npu_export")
        with self.assertRaisesRegex(ValueError, "shared across heads"):
            self._forward(wrapper, torch.zeros(1, 2, 3, 3))

    def test_float_masks_remain_additive(self):
        for kind in ("attention", "layer", "model"):
            for profile in ("npu_export", "reference_eval"):
                with self.subTest(kind=kind, profile=profile):
                    wrapper = self._wrapper(kind, profile)
                    with torch.no_grad():
                        bias = torch.zeros(1, 3, 3)
                        output, weights = self._forward(wrapper, bias)
                        shared = self._forward(wrapper, bias.unsqueeze(1))
                    self.assertEqual(shared[1].shape, (1, 2, 3, 3))
                    torch.testing.assert_close(
                        shared, (output, weights), atol=0, rtol=0
                    )
                    # An explicitly supplied additive mask owns causality. Zero
                    # bias permits future and padded positions to receive weight.
                    self.assertGreater(weights[..., 0, 1:].sum().item(), 0)
                    self.assertGreater(weights[..., 2].sum().item(), 0)
