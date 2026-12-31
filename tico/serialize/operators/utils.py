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

import re
from collections.abc import Iterable
from typing import Dict, List

import torch
from circle_schema import circle

from tico.serialize.circle_graph import CircleSubgraph
from tico.serialize.circle_mapping import circle_legalize_dtype_to, extract_circle_dtype
from tico.serialize.operators.hashable_opcode import OpCode


def create_builtin_opcode(opcode: int) -> OpCode:
    op_code = OpCode()
    # deprecatedBuiltinCode is int8, so its maximum value is 127
    # (127 is reserved as a placeholder for greater opcodes)
    # opcode greater than 127 is saved in builtinCode
    op_code.deprecatedBuiltinCode = min(127, opcode)
    op_code.builtinCode = opcode
    op_code.version = 1
    return op_code


def get_op_index(opcode: int, opcode_map: Dict[OpCode, int]) -> int:
    op_code = create_builtin_opcode(opcode)
    if op_code not in opcode_map:
        op_index = len(opcode_map)
        opcode_map[op_code] = op_index
    else:
        op_index = opcode_map[op_code]
    return op_index


def get_custom_op_index(custom_code: str, opcode_map: Dict[OpCode, int]) -> int:
    """Return the operator-code index of a Circle CUSTOM operator."""
    op_code = create_builtin_opcode(circle.BuiltinOperator.BuiltinOperator.CUSTOM)
    op_code.customCode = custom_code
    if op_code not in opcode_map:
        opcode_map[op_code] = len(opcode_map)
    return opcode_map[op_code]


# TODO Move this to CircleSubGraph
def create_builtin_operator(
    graph, op_index: int, inputs: Iterable, outputs: Iterable
) -> circle.Operator.OperatorT:
    operator = circle.Operator.OperatorT()
    operator.opcodeIndex = op_index
    operator.inputs = [graph.get_tid(input) for input in inputs]
    operator.outputs = [graph.get_tid(output) for output in outputs]
    return operator


def get_reduction_axes(dim: list[int] | None, rank: int) -> torch.Tensor:
    # An empty list means all axes to ATen and no axes to Circle.
    # Scalars have no Circle axes, even when PyTorch specifies 0 or -1.
    if not dim or (rank == 0 and dim in ([0], [-1])):
        dim = list(range(rank))
    return circle_legalize_dtype_to(dim, dtype=torch.int32)


def get_reduction_input(
    graph: CircleSubgraph,
    op_codes: Dict[OpCode, int],
    source: torch.fx.Node | torch.Tensor | float | int,
    node: torch.fx.Node,
) -> circle.Tensor.TensorT:
    """Accumulate in the exported result dtype without changing other users."""
    operand = graph.tensors[graph.get_tid(source)]
    # Never cast quantized storage codes. For a plain input, the ATen result
    # dtype still determines the arithmetic even if folding assigned a different
    # storage type (or the same integer type as the input) to the output.
    dtype = extract_circle_dtype(node)
    if operand.quantization is not None:
        if graph.get_tensor(node).quantization is not None:
            return operand
    elif operand.type == dtype:
        return operand

    # Circle accumulates in the input dtype. A cast after a reduction cannot
    # recover values already lost to overflow or rounding.
    casted = graph.add_tensor_from_scratch(
        prefix=f"{operand.name}_cast",
        dtype=dtype,
        shape=operand.shape,
        shape_signature=operand.shapeSignature,
        source_node=node,
    )
    graph.add_operator(create_reduction_cast(graph, op_codes, operand, casted, node))
    return casted


def create_reduction_cast(
    graph: CircleSubgraph,
    op_codes: Dict[OpCode, int],
    operand: circle.Tensor.TensorT,
    result: circle.Tensor.TensorT,
    node: torch.fx.Node,
) -> circle.Operator.OperatorT:
    """Convert a reduction input to a plain tensor in the requested dtype."""
    builtin = circle.BuiltinOperator.BuiltinOperator
    if operand.quantization is not None:
        # Recover real values before converting to an explicit integer dtype.
        float_type = circle.TensorType.TensorType.FLOAT32
        target = result
        if result.type != float_type:
            target = graph.add_tensor_from_scratch(
                prefix=f"{operand.name}_dequant",
                dtype=float_type,
                shape=operand.shape,
                shape_signature=operand.shapeSignature,
                source_node=node,
            )
        index = get_op_index(builtin.DEQUANTIZE, op_codes)
        dequant = create_builtin_operator(graph, index, [operand], [target])
        dequant.builtinOptionsType = (
            circle.BuiltinOptions.BuiltinOptions.DequantizeOptions
        )
        dequant.builtinOptions = circle.DequantizeOptions.DequantizeOptionsT()
        if target is result:
            return dequant
        graph.add_operator(dequant)
        operand = target

    index = get_op_index(builtin.CAST, op_codes)
    cast = create_builtin_operator(graph, index, [operand], [result])
    cast.builtinOptionsType = circle.BuiltinOptions.BuiltinOptions.CastOptions
    options = circle.CastOptions.CastOptionsT()
    options.inDataType = operand.type
    options.outDataType = result.type
    cast.builtinOptions = options
    return cast


def get_integer_dtype_min(dtype_str: str):
    """
    Returns the minimum representable value for a given integer dtype string.

    Supports "intN" and "uintN" where N >= 2 and uses two's complement for
     signed integers.

    Args:
        dtype_str (str): A string representing the integer dtype.
                         Must be in the format "intN" or "uintN" where N is the bit width.

    Returns:
        int: The minimum representable integer value for the given dtype.

    Raises:
        ValueError: If the dtype format is invalid or bit width is less then 2.

    Examples:
        >>> get_integer_dtype_min("int8")
        -128
        >>> get_integer_dtype_min("uint4")
        0
        >>> get_integer_dtype_min("int4")
        -8
    """
    match = re.fullmatch(r"(u?)int(\d+)", dtype_str)

    if not match:
        raise ValueError(f"Unsupported or malformed dtype: {dtype_str}")

    is_unsigned = match.group(1) == "u"
    bits = int(match.group(2))

    if bits < 2:
        raise ValueError(f"Bit width too small: {bits} bits")

    if is_unsigned:
        return 0
    else:
        return -(2 ** (bits - 1))
