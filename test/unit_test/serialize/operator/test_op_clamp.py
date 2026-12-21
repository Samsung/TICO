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

"""Tests for Clamp Circle serialization."""

import copy
import unittest
from typing import Dict

import numpy as np
import tico
import torch
from circle_schema import circle

from tico.circle import CircleDocument
from tico.serialize.circle_graph import CircleModel, CircleSubgraph
from tico.serialize.operators.hashable_opcode import OpCode
from tico.serialize.operators.op_clamp import ClampVisitor
from tico.serialize.quant_param import QPARAM_KEY, QuantParam


class _ClampModule(torch.nn.Module):
    """The bounds expand different axes and cross at one position."""

    lower: torch.Tensor
    upper: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("lower", torch.tensor([-0.5, 0.5]).reshape(2, 1, 1))
        self.register_buffer(
            "upper", torch.tensor([0.0, 0.75, 1.0, 1.25]).reshape(1, 4, 1)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(inputs, self.lower, self.upper)


class _Relu6Clamp(torch.nn.Module):
    lower: torch.Tensor
    upper: torch.Tensor

    def __init__(self, add_bias: bool) -> None:
        super().__init__()
        self.add_bias = add_bias
        self.register_buffer("lower", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("upper", torch.tensor(6.0, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.add_bias:
            x = x + 1.0
        return torch.clamp(x, self.lower, self.upper)


class TestClampVisitor(unittest.TestCase):
    """Validate MAXIMUM followed by MINIMUM for two-sided Clamp."""

    def test_intermediate_tensor_preserves_quantization_domain(self) -> None:
        """Both operators emitted for Clamp should share one INT16 qparam."""
        exported_program = torch.export.export(
            _ClampModule().eval(),
            (torch.zeros(1, 1, 3),),
        )
        nodes = list(exported_program.graph.nodes)
        clamp = next(node for node in nodes if node.op == "call_function")

        qparam = QuantParam(
            scale=[0.25],
            zero_point=[0],
            quantized_dimension=None,
            dtype="int16",
        )
        for node in nodes:
            if node.op in {"placeholder", "call_function"}:
                node.meta[QPARAM_KEY] = copy.deepcopy(qparam)

        model = CircleModel()
        graph = CircleSubgraph(model)
        for node in nodes:
            if node.op in {"placeholder", "call_function"}:
                graph.add_tensor_from_node(node)

        op_codes: Dict[OpCode, int] = {}
        visitor = ClampVisitor(op_codes=op_codes, graph=graph)
        minimum = visitor.define_node(clamp)

        self.assertEqual(len(graph.operators), 1)
        maximum = graph.operators[0]
        codes = {index: code.builtinCode for code, index in op_codes.items()}
        builtin = circle.BuiltinOperator.BuiltinOperator
        self.assertEqual(codes[maximum.opcodeIndex], builtin.MAXIMUM)
        self.assertEqual(codes[minimum.opcodeIndex], builtin.MINIMUM)
        inputs, lower, upper = clamp.all_input_nodes
        self.assertEqual(maximum.inputs, [graph.get_tid(inputs), graph.get_tid(lower)])
        self.assertEqual(minimum.inputs, [maximum.outputs[0], graph.get_tid(upper)])
        self.assertEqual(minimum.outputs, [graph.get_tid(clamp)])

        intermediate = graph.tensors[maximum.outputs[0]]
        self.assertEqual(intermediate.shape, [2, 1, 3])
        self.assertIsNone(intermediate.shapeSignature)
        self.assertEqual(graph.get_tensor(clamp).shape, [2, 4, 3])
        self.assertEqual(intermediate.type, circle.TensorType.TensorType.INT16)
        self.assertEqual(intermediate.type, graph.get_tensor(clamp).type)
        self.assertIsNotNone(intermediate.quantization)
        assert intermediate.quantization is not None
        self.assertEqual(intermediate.quantization.scale, [0.25])
        self.assertEqual(intermediate.quantization.zeroPoint, [0])

    def test_dynamic_broadcast_shape_signatures(self) -> None:
        model = tico.convert(
            _ClampModule().eval(),
            (torch.zeros(1, 1, 3),),
            dynamic_shapes={"inputs": {2: torch.export.Dim("width", min=1, max=8)}},
        )
        document = CircleDocument.from_bytes(model.circle_binary)
        self.assertTrue(document.verify().ok)
        graph = document.model.subgraphs[0]
        maximum, minimum = graph.operators
        intermediate = graph.tensors[maximum.outputs[0]]
        self.assertEqual(tuple(intermediate.shape), (2, 1, 1))
        self.assertEqual(tuple(intermediate.shapeSignature), (2, 1, -1))
        output = graph.tensors[minimum.outputs[0]]
        self.assertEqual(tuple(output.shapeSignature), (2, 4, -1))

    def test_float_clamp_uses_upper_where_bounds_cross(self) -> None:
        module = _ClampModule().eval()
        x = torch.tensor([-2.0, 0.0, 2.0]).repeat(2, 4, 1)
        model = tico.convert(module, (x,))
        np.testing.assert_array_equal(model(x), module(x).numpy())

    def test_tensor_bounds_preserve_relu6_fusion(self) -> None:
        x = torch.tensor([[-2.0, -1.0, 0.0, 2.5, 5.0, 6.0, 8.0]])
        builtin = circle.BuiltinOperator.BuiltinOperator
        activation = circle.ActivationFunctionType.ActivationFunctionType
        clamp = [builtin.MAXIMUM, builtin.MINIMUM]
        for add_bias, raw, optimized in (
            (False, clamp, [builtin.RELU6]),
            (True, [builtin.ADD, *clamp], [builtin.ADD]),
        ):
            module = _Relu6Clamp(add_bias).eval()
            expected = module(x).numpy()
            for optimize, expected_codes in ((False, raw), (True, optimized)):
                with self.subTest(add_bias=add_bias, optimize=optimize):
                    config = tico.CompileConfigV1(circle_optimize=optimize)
                    model = tico.convert(module, (x,), config=config)
                    document = CircleDocument.from_bytes(model.circle_binary)
                    self.assertTrue(document.verify().ok)
                    np.testing.assert_array_equal(model(x), expected)
                    operators = document.model.subgraphs[0].operators
                    codes = [
                        document.model.operatorCodes[op.opcodeIndex].builtinCode
                        for op in operators
                    ]
                    self.assertEqual(codes, expected_codes)
                    if add_bias:
                        self.assertEqual(
                            operators[0].builtinOptions.fusedActivationFunction,
                            activation.RELU6 if optimize else activation.NONE,
                        )


if __name__ == "__main__":
    unittest.main()
