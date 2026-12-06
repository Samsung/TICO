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

"""Tests for exporting ``circle_custom::sdpa`` as the Circle custom op SDPA."""

import unittest
from typing import Optional

import numpy as np
import tico
import torch
from circle_schema import circle
from flatbuffers import flexbuffers
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.serialize.operators.op_sdpa import encode_sdpa_options
from tico.utils.errors import InvalidArgumentError

CUSTOM = circle.BuiltinOperator.BuiltinOperator.CUSTOM
INT16 = circle.TensorType.TensorType.INT16
UINT8 = circle.TensorType.TensorType.UINT8
Q_SCALE = 4.0 / 32767.0


class _SDPA(torch.nn.Module):
    def __init__(self, *, use_key_valid: bool, quantized: bool = False, **options):
        super().__init__()
        self.use_key_valid = use_key_valid
        self.quantized = quantized
        self.options = options

    def _fq(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self.quantized:
            return tensor
        return torch.fake_quantize_per_tensor_affine(tensor, Q_SCALE, 0, -32767, 32767)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        output = torch.ops.circle_custom.sdpa(
            self._fq(query),
            self._fq(key),
            self._fq(value),
            key_valid if self.use_key_valid else None,
            **self.options,
        )
        return self._fq(output)


def _inputs(*, q_len=3, kv_len=5, q_heads=4, kv_heads=2, dim=8):
    generator = torch.Generator().manual_seed(0)
    query = torch.randn(1, q_len, q_heads, dim, generator=generator)
    key = torch.randn(1, kv_len, kv_heads, dim, generator=generator)
    value = torch.randn(1, kv_len, kv_heads, dim, generator=generator)
    key_valid = torch.tensor([[0, 1, 1, 1, 1]], dtype=torch.uint8)
    return query, key, value, key_valid


def _load(circle_model) -> tuple:
    model = circle.Model.ModelT.InitFromPackedBuf(circle_model.circle_binary, 0)
    return model, model.subgraphs[0]


class SDPAExportTest(unittest.TestCase):
    def test_exports_single_custom_operator_with_flexbuffer_options(self):
        module = _SDPA(
            use_key_valid=True,
            scale=0.5,
            causal=True,
            diagonal_offset=2,
            window=3,
            logits_absmax=6.0,
        ).eval()
        inputs = _inputs()
        circle_model = tico.convert(module, inputs)
        model, graph = _load(circle_model)

        self.assertEqual(len(graph.operators), 1)
        operator = graph.operators[0]
        code = model.operatorCodes[operator.opcodeIndex]
        self.assertEqual(code.builtinCode, CUSTOM)
        self.assertEqual(code.deprecatedBuiltinCode, CUSTOM)
        self.assertEqual(code.customCode, b"SDPA")
        self.assertEqual([int(index) for index in operator.inputs], [0, 1, 2, 3])
        self.assertEqual(graph.tensors[3].type, UINT8)
        self.assertEqual(
            [int(dim) for dim in graph.tensors[operator.outputs[0]].shape],
            [1, 3, 4, 8],
        )
        self.assertEqual(
            flexbuffers.Loads(bytearray(operator.customOptions)),
            {
                "scale": 0.5,
                "causal": True,
                "diagonal_offset": 2,
                "window": 3,
                "logits_absmax": 6.0,
            },
        )

        expected = module(*inputs).numpy()
        actual = CircleReferenceRuntime(circle_model.circle_binary).run(inputs)
        # float32 export versus float64 reference accumulation.
        np.testing.assert_allclose(actual.outputs[0], expected, rtol=1e-5, atol=1e-6)

    def test_float_attributes_are_stored_in_single_precision(self):
        # 18.94 and 0.1 have no exact float32 value; the map must still use
        # 32-bit slots and decode to the nearest float32.
        raw = encode_sdpa_options(
            scale=0.1,
            causal=True,
            diagonal_offset=2048,
            window=512,
            logits_absmax=18.94,
        )
        exact = encode_sdpa_options(
            scale=0.5,
            causal=True,
            diagonal_offset=2048,
            window=512,
            logits_absmax=16.0,
        )
        self.assertEqual(len(raw), len(exact))
        options = flexbuffers.GetRoot(bytearray(raw)).Value
        self.assertEqual(options["scale"], float(np.float32(0.1)))
        self.assertEqual(options["logits_absmax"], float(np.float32(18.94)))
        self.assertEqual(options["diagonal_offset"], 2048)
        self.assertEqual(options["window"], 512)
        self.assertIs(options["causal"], True)

    def test_absent_key_valid_is_serialized_as_optional_input(self):
        module = _SDPA(use_key_valid=False).eval()
        query, key, value, _ = _inputs()
        circle_model = tico.convert(module, (query, key, value))
        _, graph = _load(circle_model)

        operator = graph.operators[0]
        self.assertEqual([int(index) for index in operator.inputs], [0, 1, 2, -1])
        self.assertEqual(
            flexbuffers.Loads(bytearray(operator.customOptions)),
            {
                "scale": 1.0,
                "causal": False,
                "diagonal_offset": 0,
                "window": 0,
                "logits_absmax": 0.0,
            },
        )
        expected = module(query, key, value).numpy()
        actual = CircleReferenceRuntime(circle_model.circle_binary).run(
            (query, key, value)
        )
        np.testing.assert_allclose(actual.outputs[0], expected, rtol=1e-5, atol=1e-6)

    def test_int16_qparams_live_on_boundary_tensors_only(self):
        module = _SDPA(
            use_key_valid=True, quantized=True, causal=True, diagonal_offset=2
        ).eval()
        inputs = _inputs()
        circle_model = tico.convert(module, inputs)
        _, graph = _load(circle_model)

        self.assertEqual(len(graph.operators), 1)
        operator = graph.operators[0]
        for index in (0, 1, 2, int(operator.outputs[0])):
            tensor = graph.tensors[index]
            self.assertEqual(tensor.type, INT16)
            np.testing.assert_allclose(tensor.quantization.scale, [Q_SCALE], rtol=1e-6)
            self.assertEqual([int(z) for z in tensor.quantization.zeroPoint], [0])
        key_valid = graph.tensors[3]
        self.assertEqual(key_valid.type, UINT8)
        self.assertTrue(
            key_valid.quantization is None or key_valid.quantization.scale is None
        )

        expected = module(*inputs).numpy()
        actual = CircleReferenceRuntime(circle_model.circle_binary).run(
            inputs, mode=ExecutionMode.FAKE_QUANTIZE
        )
        # Both sides round to the same INT16 output grid; allow one step.
        np.testing.assert_allclose(actual.outputs[0], expected, rtol=0, atol=Q_SCALE)

    def test_window_without_causal_is_rejected_at_export(self):
        module = _SDPA(use_key_valid=False, window=2).eval()
        query, key, value, _ = _inputs()
        with self.assertRaisesRegex(InvalidArgumentError, "requires causal=True"):
            tico.convert(module, (query, key, value))

    def test_query_heads_must_be_multiple_of_key_value_heads(self):
        module = _SDPA(use_key_valid=False).eval()
        query, key, value, _ = _inputs(q_heads=3, kv_heads=2)
        with self.assertRaisesRegex(InvalidArgumentError, "multiple of"):
            tico.convert(module, (query, key, value))


if __name__ == "__main__":
    unittest.main()
