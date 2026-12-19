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
from tico.serialize.circle_graph import CircleModel, CircleSubgraph
from tico.serialize.operators.op_sdpa import encode_sdpa_options, SDPAVisitor
from tico.utils.errors import InvalidArgumentError

from test.quantization.wrapq.wrappers.gemma4.test_quant_text_attention import (
    _has_gemma4,
    _make_text_config,
    _rope_for_attention,
    _SKIP_MSG,
)

CUSTOM = circle.BuiltinOperator.BuiltinOperator.CUSTOM
INT16 = circle.TensorType.TensorType.INT16
UINT8 = circle.TensorType.TensorType.UINT8
FLOAT32 = circle.TensorType.TensorType.FLOAT32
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


class _BoundarySDPA(torch.nn.Module):
    """Direct custom-op graph with independent affine boundary policies."""

    def __init__(self, families=("int16",) * 4):
        super().__init__()
        self.families = families

    def _fq(self, tensor, position):
        family = self.families[position]
        if family == "float32":
            return tensor
        if family == "uint8":
            return torch.fake_quantize_per_tensor_affine(tensor, 0.125, 100, 0, 255)
        # Different scales and nonzero zero points are supported.
        return torch.fake_quantize_per_tensor_affine(
            tensor, 0.001 * (position + 1), position - 2, -32768, 32767
        )

    def forward(self, query, key, value):
        output = torch.ops.circle_custom.sdpa(
            self._fq(query, 0), self._fq(key, 1), self._fq(value, 2)
        )
        return self._fq(output, 3)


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
    @unittest.skipUnless(_has_gemma4(), _SKIP_MSG)
    def test_serialized_contract_rejects_default_uint8_ptq_sdpa(self):
        from tico.quantization import calibrate, convert, prepare
        from tico.quantization.config import PTQConfig
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention

        torch.manual_seed(17)
        config = _make_text_config()
        prepared = prepare(
            Gemma4TextAttention(config, layer_idx=0).eval(),
            PTQConfig(model_args={"attention": {"layout": "sdpa"}}),
        )
        hidden = torch.randn(1, 3, config.hidden_size)
        angles = torch.randn(1, 3, config.head_dim)
        rope = _rope_for_attention(prepared.wrapped, (angles.cos(), angles.sin()))
        calibrate(
            prepared,
            data_factory=lambda: [(hidden, rope)],
            forward_fn=lambda model, sample: model(*sample),
        )
        quantized = convert(prepared)
        adapter = quantized.wrapped.as_export_module("prefill", return_kv=False).eval()
        with self.assertRaisesRegex(InvalidArgumentError, "SDPA query.*UINT8"):
            tico.convert(adapter, (hidden, None, rope))

    def test_serialized_contract_rejects_uint8_custom_op_graph(self):
        inputs = _inputs()[:3]
        # The FX tensors stay FLOAT32 even though fake quantization assigns
        # UINT8 storage to every effective Circle boundary.
        with self.assertRaisesRegex(InvalidArgumentError, "SDPA query.*UINT8"):
            tico.convert(_BoundarySDPA(("uint8",) * 4).eval(), inputs)

    def test_serialized_contract_rejects_mixed_boundary_families(self):
        for position, operand in enumerate(("query", "key", "value", "output")):
            with self.subTest(operand=operand):
                families = ["float32"] * 4
                families[position] = "int16"
                with self.assertRaisesRegex(InvalidArgumentError, "SDPA.*same.*family"):
                    tico.convert(_BoundarySDPA(families).eval(), _inputs()[:3])

    def test_serialized_contract_accepts_distinct_asymmetric_int16_grids(self):
        module = _BoundarySDPA().eval()
        inputs = _inputs()[:3]
        converted = tico.convert(module, inputs)
        _, graph = _load(converted)
        operator = graph.operators[0]
        for position, index in enumerate(
            list(operator.inputs[:3]) + [operator.outputs[0]]
        ):
            tensor = graph.tensors[index]
            self.assertEqual(tensor.type, INT16)
            np.testing.assert_allclose(
                tensor.quantization.scale, [0.001 * (position + 1)], rtol=1e-6
            )
            self.assertEqual(list(tensor.quantization.zeroPoint), [position - 2])
        actual = (
            CircleReferenceRuntime(converted.circle_binary)
            .run(inputs, mode=ExecutionMode.FAKE_QUANTIZE)
            .outputs[0]
        )
        np.testing.assert_allclose(actual, module(*inputs).numpy(), rtol=0, atol=0.004)

    @staticmethod
    def _visitor_graph():
        exported = torch.export.export(_SDPA(use_key_valid=True).eval(), _inputs())
        graph = CircleSubgraph(CircleModel())
        for node in exported.graph.nodes:
            if node.op in ("placeholder", "call_function"):
                graph.add_tensor_from_node(node)
        node = next(
            node
            for node in exported.graph.nodes
            if node.target == torch.ops.circle_custom.sdpa.default
        )
        return SDPAVisitor({}, graph), node

    def test_serialized_contract_rejects_malformed_effective_metadata(self):
        # The production tensor exporter has already materialized effective
        # metadata before the operator visitor runs. Exercise malformed tensor
        # contracts directly without changing their FLOAT32 FX values.
        cases: tuple[
            tuple[str, int, tuple[list[float], list[int], int] | None], ...
        ] = (
            ("query", INT16, None),
            ("key", INT16, ([], [], 0)),
            ("value", INT16, ([0.0], [0], 0)),
            ("output", INT16, ([float("nan")], [0], 0)),
            ("query", INT16, ([0.1], [], 0)),
            ("key", INT16, ([0.1], [40000], 0)),
            ("output", INT16, ([0.1], [0], 4)),
            ("value", INT16, ([0.1, 0.2], [0, 0], 1)),
            ("query", FLOAT32, ([0.1], [0], 0)),
            ("key_valid", FLOAT32, None),
            ("key_valid", UINT8, ([0.1], [0], 0)),
        )
        for operand, dtype, params in cases:
            with self.subTest(operand=operand, dtype=dtype, params=params):
                visitor, node = self._visitor_graph()
                operands = dict(zip(("query", "key", "value", "key_valid"), node.args))
                operands["output"] = node
                tensor = visitor.graph.get_tensor(operands[operand])
                tensor.type = dtype
                if params is not None:
                    tensor.quantization = (
                        circle.QuantizationParameters.QuantizationParametersT()
                    )
                    tensor.quantization.scale = params[0]
                    tensor.quantization.zeroPoint = params[1]
                    tensor.quantization.quantizedDimension = params[2]
                with self.assertRaisesRegex(InvalidArgumentError, "SDPA " + operand):
                    visitor.define_node(node)

    def test_serialized_contract_accepts_per_channel_int16_metadata(self):
        visitor, node = self._visitor_graph()
        for position, operand in enumerate(list(node.args[:3]) + [node]):
            tensor = visitor.graph.get_tensor(operand)
            tensor.type = INT16
            tensor.quantization = (
                circle.QuantizationParameters.QuantizationParametersT()
            )
            channels = int(tensor.shape[2])
            tensor.quantization.scale = [0.01 * (i + 1) for i in range(channels)]
            tensor.quantization.zeroPoint = [position + i for i in range(channels)]
            tensor.quantization.quantizedDimension = 2
        operator = visitor.define_node(node)
        self.assertEqual(len(operator.inputs), 4)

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
        for index in list(operator.inputs[:3]) + list(operator.outputs):
            self.assertEqual(graph.tensors[index].type, FLOAT32)
            self.assertIsNone(graph.tensors[index].quantization)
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
        model, graph = _load(circle_model)
        sdpa = [
            operator
            for operator in graph.operators
            if model.operatorCodes[operator.opcodeIndex].builtinCode == CUSTOM
            and model.operatorCodes[operator.opcodeIndex].customCode == b"SDPA"
        ]
        self.assertEqual(len(sdpa), 1)
        operator = sdpa[0]
        runtime = CircleReferenceRuntime(circle_model.circle_binary)
        quantizes = [op for op in runtime.program.operators if op.name == "QUANTIZE"]
        maxima = [op for op in runtime.program.operators if op.name == "MAXIMUM"]
        # This fixture excludes INT16's -32768 code at all four boundaries.
        # Circle Quantize uses the full storage range, so each narrow marker
        # needs an explicit same-grid lower clamp as well as its Quantize.
        self.assertEqual(len(quantizes), 4)
        self.assertEqual(len(maxima), 4)
        self.assertEqual(len(graph.operators), 9)
        for tensor in graph.tensors:
            if tensor.type != INT16:
                continue
            np.testing.assert_allclose(tensor.quantization.scale, [Q_SCALE], rtol=1e-6)
            self.assertEqual([int(z) for z in tensor.quantization.zeroPoint], [0])

        quantize_outputs = {op.outputs[0]: op for op in quantizes}
        maximum_outputs = {op.outputs[0]: op for op in maxima}
        for maximum in maxima:
            bounds = [
                runtime.program.tensor(index)
                for index in maximum.inputs
                if runtime.program.tensor(index).is_constant
            ]
            self.assertEqual(len(bounds), 1)
            bound = bounds[0]
            self.assertEqual(bound.dtype, np.dtype(np.int16))
            assert bound.constant is not None
            np.testing.assert_array_equal(bound.constant.reshape(-1), [-32767])
            activation = next(index for index in maximum.inputs if index != bound.index)
            self.assertIn(activation, quantize_outputs)
            for index in (*maximum.inputs, *maximum.outputs):
                self.assertEqual(
                    runtime.program.tensor(index).quantization, bound.quantization
                )
        for index in operator.inputs[:3]:
            self.assertIn(int(index), maximum_outputs)
        self.assertIn(runtime.program.outputs[0], maximum_outputs)
        key_valid = graph.tensors[3]
        self.assertEqual(key_valid.type, UINT8)
        self.assertTrue(
            key_valid.quantization is None or key_valid.quantization.scale is None
        )

        # Native SDPA/MAXIMUM arithmetic is backend-defined. Execute the saved
        # Quantize prefix natively, then compare the saved clamp prefix's fake
        # semantics with an independent maximum on integer endpoint codes.
        from tico.circle import CircleDocument
        from tico.circle.operations import extract_by_operator_indices

        source_document = CircleDocument.from_bytes(circle_model.circle_binary)
        maximum = maximum_outputs[int(operator.inputs[0])]
        quantize = next(
            quantize_outputs[index]
            for index in maximum.inputs
            if index in quantize_outputs
        )
        quantize_prefix = CircleReferenceRuntime(
            extract_by_operator_indices(source_document, [quantize.index]).document
        )
        endpoint_codes = np.resize(
            np.array([-32768, -32767, 0, 32767], dtype=np.int16),
            quantize_prefix.input_tensors[0].shape,
        )
        native = quantize_prefix.run([endpoint_codes], mode=ExecutionMode.NATIVE)
        np.testing.assert_array_equal(native.outputs[0], endpoint_codes)
        clamp_prefix = CircleReferenceRuntime(
            extract_by_operator_indices(
                source_document, [quantize.index, maximum.index]
            ).document
        )
        grid = clamp_prefix.output_tensors[0].quantization
        assert grid is not None
        serialized_scale = grid.scale[0]
        expected_codes = np.maximum(endpoint_codes, np.int16(-32767))
        clipped = clamp_prefix.run(
            [endpoint_codes.astype(np.float32) * serialized_scale],
            mode=ExecutionMode.FAKE_QUANTIZE,
        )
        np.testing.assert_array_equal(
            clipped.outputs[0], expected_codes.astype(np.float32) * serialized_scale
        )

        expected = module(*inputs).numpy()
        actual = runtime.run(inputs, mode=ExecutionMode.FAKE_QUANTIZE)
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
