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

import copy
from typing import Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    import torch._ops
    import torch.fx
import torch
import torch.ao.quantization.fx._decomposed  # register `quantize_per_tensor`
from circle_schema import circle

from tico.serialize.circle_graph import CircleSubgraph
from tico.serialize.operators.hashable_opcode import OpCode
from tico.serialize.operators.node_visitor import NodeVisitor, register_node_visitor
from tico.serialize.operators.utils import create_builtin_operator, get_op_index
from tico.serialize.quant_param import QPARAM_KEY
from tico.utils.mx.dtypes import (
    is_mx_dtype,
    mx_dtype_from_elem_format,
    normalize_mx_axis,
)
from tico.utils.validate_args_kwargs import QuantizePerTensorArgs

_AFFINE_QUANTIZE_RANGES = {
    circle.TensorType.TensorType.UINT4: ((0, 15),),
    circle.TensorType.TensorType.UINT8: ((0, 255),),
    # Some frameworks use -32767 as quant_min of int16.
    circle.TensorType.TensorType.INT16: ((-32768, 32767), (-32767, 32767)),
}


def _require_matching_qparam(
    node: torch.fx.Node,
    output_tensor: circle.Tensor.TensorT,
    scale: float,
    zero_point: int,
) -> None:
    """Require Quantize arguments and output tensor metadata to agree."""
    quantization = output_tensor.quantization
    if quantization is None:
        raise RuntimeError(
            f"Quantize node {node.name!r} has no output qparam metadata."
        )
    tensor_scale = quantization.scale[0]
    tensor_zero_point = quantization.zeroPoint[0]
    if tensor_scale == scale and tensor_zero_point == zero_point:
        return
    raise RuntimeError(
        "Quantize qparam mismatch after propagation: "
        f"node={node.name!r}, op_scale={scale!r}, "
        f"tensor_scale={tensor_scale!r}, "
        f"op_zero_point={zero_point}, "
        f"tensor_zero_point={tensor_zero_point}. "
        "A pass retargeting a Quantize domain must update its arguments "
        "and output qparam metadata atomically."
    )


@register_node_visitor
class QuantizePerTensorDefaultVisitor(NodeVisitor):
    target: List[torch._ops.OpOverload] = [
        torch.ops.quantized_decomposed.quantize_per_tensor.default
    ]

    def __init__(self, op_codes: Dict[OpCode, int], graph: CircleSubgraph):
        super().__init__(op_codes, graph)

    def define_node(
        self,
        node: torch.fx.Node,
    ) -> circle.Operator.OperatorT:
        args = QuantizePerTensorArgs(*node.args, **node.kwargs)  # type: ignore[arg-type]
        tensor = args.tensor
        scale = args.scale
        zero_p = args.zero_p
        quant_min = args.quant_min
        quant_max = args.quant_max

        output_tensor: circle.Tensor.TensorT = self.graph.get_tensor(node)
        _require_matching_qparam(node, output_tensor, scale, zero_p)

        allowed_ranges = _AFFINE_QUANTIZE_RANGES.get(output_tensor.type)
        if allowed_ranges is not None and (quant_min, quant_max) not in allowed_ranges:
            raise RuntimeError(
                f"Quantize range mismatch for node {node.name!r}: "
                f"got [{quant_min}, {quant_max}], expected one of {allowed_ranges}."
            )

        inputs = [tensor]
        outputs: List[torch.fx.Node | circle.Tensor.TensorT] = [node]
        # Circle QUANTIZE saturates to the storage dtype endpoints and has no
        # quant_min field. Domain legalization marks boundaries requiring its
        # supported symmetric narrow INT16 range. Existing embedding islands
        # already clamp before QUANTIZE and keep their independent policy.
        narrow_int16 = (
            output_tensor.type == circle.TensorType.TensorType.INT16
            and quant_min == -32767
            and node.meta.get("_preserve_affine_clipping", False)
            and not tensor.meta.get("_embedding_range_clamp_", False)
        )
        if narrow_int16:
            intermediate = self.graph.add_tensor_from_scratch(
                prefix=f"{node.name}_full_int16",
                shape=list(output_tensor.shape),
                shape_signature=(
                    list(output_tensor.shapeSignature)
                    if output_tensor.shapeSignature is not None
                    else None
                ),
                dtype=output_tensor.type,
                qparam=copy.deepcopy(node.meta[QPARAM_KEY]),
                source_node=node,
            )
            outputs = [intermediate]

        op_index = get_op_index(
            circle.BuiltinOperator.BuiltinOperator.QUANTIZE, self._op_codes
        )
        operator = create_builtin_operator(self.graph, op_index, inputs, outputs)

        # Op-specific option
        operator.builtinOptionsType = (
            circle.BuiltinOptions.BuiltinOptions.QuantizeOptions
        )
        option = circle.QuantizeOptions.QuantizeOptionsT()
        operator.builtinOptions = option

        if narrow_int16:
            self.graph.add_operator(operator)
            lower_bound = self.graph.add_const_tensor(
                torch.tensor(-32767, dtype=torch.int16), source_node=node
            )
            lower_bound.quantization = copy.deepcopy(output_tensor.quantization)
            maximum_index = get_op_index(
                circle.BuiltinOperator.BuiltinOperator.MAXIMUM, self._op_codes
            )
            maximum = create_builtin_operator(
                self.graph, maximum_index, [intermediate, lower_bound], [node]
            )
            maximum.builtinOptionsType = (
                circle.BuiltinOptions.BuiltinOptions.MaximumMinimumOptions
            )
            maximum.builtinOptions = (
                circle.MaximumMinimumOptions.MaximumMinimumOptionsT()
            )
            return maximum

        return operator


@register_node_visitor
class QuantizeMXDefaultVisitor(NodeVisitor):
    """Serialize a logical MX quantize node as a Circle QUANTIZE operator."""

    target: List[torch._ops.OpOverload] = [
        torch.ops.circle_custom.quantize_mx.default,
    ]

    def __init__(self, op_codes: Dict[OpCode, int], graph: CircleSubgraph):
        super().__init__(op_codes, graph)

    def define_node(self, node: torch.fx.Node) -> circle.Operator.OperatorT:
        tensor = node.args[0]
        elem_format = node.args[1]
        axis = node.args[2]
        assert isinstance(elem_format, str)
        expected_dtype = mx_dtype_from_elem_format(elem_format)

        output_tensor: circle.Tensor.TensorT = self.graph.get_tensor(node)
        assert isinstance(axis, int), "MX axis must be a static integer."
        axis = normalize_mx_axis(axis, len(output_tensor.shape))
        assert output_tensor.quantization is not None
        assert output_tensor.quantization.quantizedDimension == axis
        assert QPARAM_KEY in node.meta
        assert is_mx_dtype(node.meta[QPARAM_KEY].dtype)
        assert node.meta[QPARAM_KEY].dtype == expected_dtype

        op_index = get_op_index(
            circle.BuiltinOperator.BuiltinOperator.QUANTIZE, self._op_codes
        )
        operator = create_builtin_operator(self.graph, op_index, [tensor], [node])
        operator.builtinOptionsType = (
            circle.BuiltinOptions.BuiltinOptions.QuantizeOptions
        )
        operator.builtinOptions = circle.QuantizeOptions.QuantizeOptionsT()
        return operator
