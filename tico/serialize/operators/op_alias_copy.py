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

from tico.serialize.circle_mapping import extract_shape, extract_torch_dtype
from tico.serialize.operators.hashable_opcode import OpCode
from tico.serialize.operators.node_visitor import NodeVisitor, register_node_visitor
from tico.serialize.operators.utils import create_builtin_operator, get_op_index
from tico.serialize.quant_param import QPARAM_KEY
from tico.utils.validate_args_kwargs import AliasCopyArgs, CopyArgs


@register_node_visitor
class AliasCopyVisitor(NodeVisitor):
    target: List[torch._ops.OpOverload] = [
        torch.ops.aten.alias.default,
        torch.ops.aten.alias_copy.default,
        torch.ops.aten.copy.default,
    ]

    def __init__(self, op_codes: Dict[OpCode, int], graph):
        super().__init__(op_codes, graph)

    def define_node(
        self,
        node: torch.fx.Node,
    ) -> circle.Operator.OperatorT:
        if node.target == torch.ops.aten.copy.default:
            # LowerCopy resolves casts and broadcasts before an identity
            # copy can be used to preserve a distinct export binding.
            copy = CopyArgs(*node.args, **node.kwargs)  # type: ignore[arg-type]
            input = copy.src
            if extract_shape(input) != extract_shape(copy.dst) or extract_torch_dtype(
                input
            ) != extract_torch_dtype(copy.dst):
                raise RuntimeError("aten.copy requires LowerCopy before serialization")
            if input.meta.get(QPARAM_KEY) != node.meta.get(QPARAM_KEY):
                raise RuntimeError(
                    "aten.copy requires matching quantization parameters"
                )
        else:
            args = AliasCopyArgs(*node.args, **node.kwargs)  # type: ignore[arg-type]
            input = args.input

        op_index = get_op_index(
            circle.BuiltinOperator.BuiltinOperator.TRANSPOSE, self._op_codes
        )

        permute = torch.IntTensor(list(range(len(input.meta["val"].shape))))

        inputs = [input, permute]
        outputs = [node]

        operator = create_builtin_operator(self.graph, op_index, inputs, outputs)

        # Op-specific option
        operator.builtinOptionsType = (
            circle.BuiltinOptions.BuiltinOptions.TransposeOptions
        )
        option = circle.TransposeOptions.TransposeOptionsT()
        operator.builtinOptions = option

        return operator
