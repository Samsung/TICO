# Copyright (c) 2025 Samsung Electronics Co., Ltd. All Rights Reserved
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

from typing import Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    import torch._ops
    import torch.fx
import torch
from circle_schema import circle

from tico.serialize.circle_graph import CircleSubgraph
from tico.serialize.circle_mapping import circle_legalize_dtype_to
from tico.serialize.operators.hashable_opcode import OpCode
from tico.serialize.operators.node_visitor import NodeVisitor, register_node_visitor
from tico.serialize.operators.utils import (
    create_builtin_operator,
    create_reduction_cast,
    get_op_index,
    get_reduction_input,
)
from tico.utils.validate_args_kwargs import CumsumArgs


@register_node_visitor
class CumsumVisitor(NodeVisitor):
    target: List[torch._ops.OpOverload] = [torch.ops.aten.cumsum.default]

    def __init__(self, op_codes: Dict[OpCode, int], graph: CircleSubgraph):
        super().__init__(op_codes, graph)

    def define_node(
        self,
        node: torch.fx.Node,
    ) -> circle.Operator.OperatorT:
        args = CumsumArgs(*node.args, **node.kwargs)  # type: ignore[arg-type]
        # ATen accepts scalar axes 0 and -1. A single prefix is the value
        # itself, with only the requested dtype or grid conversion.
        source = self.graph.get_tensor(args.input)
        result = self.graph.get_tensor(node)
        if not source.shape and result.quantization is None:
            return create_reduction_cast(
                self.graph, self._op_codes, source, result, node
            )

        operand = get_reduction_input(self.graph, self._op_codes, args.input, node)
        if not source.shape:
            index = get_op_index(
                circle.BuiltinOperator.BuiltinOperator.QUANTIZE, self._op_codes
            )
            op = create_builtin_operator(self.graph, index, [operand], [result])
            op.builtinOptionsType = circle.BuiltinOptions.BuiltinOptions.QuantizeOptions
            op.builtinOptions = circle.QuantizeOptions.QuantizeOptionsT()
            return op

        dim_i32 = circle_legalize_dtype_to(args.dim, dtype=torch.int32)

        inputs = [operand, dim_i32]
        outputs = [node]

        op_index = get_op_index(
            circle.BuiltinOperator.BuiltinOperator.CUMSUM, self._op_codes
        )
        operator = create_builtin_operator(self.graph, op_index, inputs, outputs)
        operator.builtinOptionsType = circle.BuiltinOptions.BuiltinOptions.CumsumOptions
        option = circle.CumsumOptions.CumsumOptionsT()
        operator.builtinOptions = option

        return operator
