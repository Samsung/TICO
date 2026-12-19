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

"""Pure storage-domain rules and the final quantized-transport proof.

A quantizer's requested grid is not a transport operation's storage domain.
These helpers describe the latter only. They never assign metadata, retarget
quantizers, or discard rounding/clipping obligations. The resolver owns those
decisions; this module is also used to check its final result independently.
"""

from __future__ import annotations

import copy
import math
import operator
from dataclasses import dataclass
from typing import Any

import torch
from torch.export import ExportedProgram

from tico.passes.const_prop_pass import get_constant_placeholder_to_tensor_dict
from tico.quantization.passes.mx_qparam import remap_mx_qparam
from tico.quantization.passes.preserve_embedding_quantization import FLOAT_EMBEDDING
from tico.serialize.quant_param import QPARAM_KEY, QuantParam
from tico.utils.errors import NotYetSupportedError
from tico.utils.mx.dtypes import (
    assert_supported_mx_export_options,
    is_mx_dtype,
    mx_dtype_from_elem_format,
    normalize_mx_axis,
)
from tico.utils.utils import get_quant_dtype, quant_min_max, quant_storage_dtype

_UNARY_TRANSPORTS = frozenset(
    {
        torch.ops.aten.reshape.default,
        torch.ops.aten.permute.default,
        torch.ops.aten.slice.Tensor,
        torch.ops.aten.expand.default,
        torch.ops.aten.constant_pad_nd.default,
    }
)


@dataclass(frozen=True)
class TensorDomain:
    """Immutable comparison value; observer statistics are not an integer grid.

    Quantizer range and rounding are deliberately absent: equal tensor domains
    alone never prove two executable quantization boundaries interchangeable.
    """

    dtype: str
    scale: tuple[float, ...] | None
    zero_point: tuple[int, ...] | None
    axis: int | None

    @classmethod
    def from_qparam(cls, qparam: QuantParam) -> TensorDomain:
        return cls(
            qparam.dtype,
            None if qparam.scale is None else tuple(qparam.scale),
            None if qparam.zero_point is None else tuple(qparam.zero_point),
            qparam.quantized_dimension,
        )


def same_domain(lhs: QuantParam, rhs: QuantParam) -> bool:
    """Compare exact grids, excluding diagnostic min/max and quantizer effects."""
    return TensorDomain.from_qparam(lhs) == TensorDomain.from_qparam(rhs)


def exact_step_ratio(source: float, target: float) -> int | None:
    """Return the number of serialized target steps per source step, if exact."""
    # .9 / .3 is integral in Python, but three FLOAT32 steps of .3
    # do not reproduce the FLOAT32 value of .9.
    source, target = torch.tensor([source, target], dtype=torch.float32).tolist()
    if not (source > 0 and target > 0):
        return None
    ratio = source / target
    return int(ratio) if ratio >= 1 and ratio.is_integer() else None


def can_represent_domain(source: QuantParam, target: QuantParam) -> bool:
    """Prove that every source code maps exactly into a supported affine grid."""
    for domain in (source, target):
        if (
            domain.dtype not in ("uint4", "uint8", "int16")
            or domain.quantized_dimension is not None
            or len(domain.scale or ()) != 1
            or len(domain.zero_point or ()) != 1
        ):
            return False
    assert source.scale and source.zero_point and target.scale and target.zero_point
    # The step must be integral to avoid rounding. Both endpoints must
    # fit to avoid saturation. Narrow-range clipping remains a separate op.
    first, last = quant_min_max(source.dtype)
    low, high = quant_min_max(target.dtype)
    ratio = exact_step_ratio(source.scale[0], target.scale[0])
    return (
        ratio is not None
        and (first - source.zero_point[0]) * ratio + target.zero_point[0] >= low
        and (last - source.zero_point[0]) * ratio + target.zero_point[0] <= high
    )


def can_represent_literal(value: torch.Tensor, target: QuantParam) -> bool:
    """Check the actual constant encoding, including rounding and saturation."""
    if (
        target.dtype not in ("uint4", "uint8", "int16")
        or target.quantized_dimension is not None
        or not target.scale
        or not target.zero_point
    ):
        return False
    args = (
        float(target.scale[0]),
        target.zero_point[0],
        *quant_min_max(target.dtype),
        quant_storage_dtype(target.dtype),
    )
    # Use the same kernel as constant materialization. Only the new codes
    # belong to the quantized connection, never the shared float buffer.
    ops = torch.ops.quantized_decomposed
    codes = ops.quantize_per_tensor.default(value.detach(), *args)
    return torch.equal(ops.dequantize_per_tensor.default(codes, *args), value)


def constant_tensors(
    exported_program: ExportedProgram,
) -> dict[torch.fx.Node, torch.Tensor]:
    """Return actual data for live constant carriers without copying payloads.

    The existing constant-propagation inventory resolves parameter, buffer
    (including nonpersistent buffer), and lifted-constant input specifications
    against state_dict/constants. Value metadata alone never proves storage.
    """
    return get_constant_placeholder_to_tensor_dict(exported_program)


def _argument(node: torch.fx.Node, index: int, default: Any = None) -> Any:
    if index < len(node.args):
        return node.args[index]
    schema = getattr(node.target, "_schema", None)
    if schema is not None and index < len(schema.arguments):
        argument = schema.arguments[index]
        return node.kwargs.get(argument.name, argument.default_value)
    return default


def _is_split_result(node: torch.fx.Node) -> bool:
    if node.target != operator.getitem or len(node.args) < 2:
        return False
    split = node.args[0]
    return (
        isinstance(split, torch.fx.Node)
        and split.op == "call_function"
        and split.target == torch.ops.aten.split_with_sizes.default
    )


def is_transport(node: torch.fx.Node) -> bool:
    """Recognize scoped tensor results, excluding tuple/shape bookkeeping."""
    return node.op == "call_function" and (
        node.target in _UNARY_TRANSPORTS
        or node.target == torch.ops.aten.cat.default
        or _is_split_result(node)
    )


def _unsupported(node: torch.fx.Node, reason: str) -> NotYetSupportedError:
    return NotYetSupportedError(
        f"Transport domain on {node.name} ({node.target}): {reason}. "
        "Preserve the source domain and use an explicit Quantize boundary "
        "for a requested grid change."
    )


def transport_inputs(node: torch.fx.Node) -> list[torch.fx.Node]:
    """Return data connections, retaining repeated operands and excluding indices."""
    if not is_transport(node):
        return []
    if node.target == torch.ops.aten.cat.default:
        inputs = _argument(node, 0)
        if not isinstance(inputs, (list, tuple)) or not inputs:
            raise _unsupported(node, "concatenation has no data inputs")
    elif _is_split_result(node):
        split = node.args[0]
        assert isinstance(split, torch.fx.Node)
        sizes, index = _argument(split, 1), node.args[1]
        if (
            not isinstance(sizes, (tuple, list))
            or type(index) is not int
            or not -len(sizes) <= index < len(sizes)
        ):
            raise _unsupported(node, "split output index is not a valid static slot")
        inputs = [_argument(split, 0)]
    else:
        inputs = [_argument(node, 0)]
    if any(not isinstance(source, torch.fx.Node) for source in inputs):
        raise _unsupported(node, "a data input is not an FX tensor node")
    return list(inputs)


def _shape(node: torch.fx.Node, *, static: bool = False) -> tuple:
    shape = getattr(node.meta.get("val"), "shape", None)
    if shape is None:
        raise _unsupported(node, "tensor shape metadata is unavailable")
    shape = tuple(shape)
    if static and any(type(size) is not int or size <= 0 for size in shape):
        raise _unsupported(node, "positive static dimensions are required")
    return shape


def _axis(axis: int | None, rank: int, node: torch.fx.Node) -> int:
    if type(axis) is not int or not -rank <= axis < rank:
        raise _unsupported(node, f"quantized axis {axis!r} is invalid for rank {rank}")
    return axis % rank


def _validate_qparam(qparam: QuantParam, node: torch.fx.Node) -> None:
    if not isinstance(qparam, QuantParam) or not qparam.dtype:
        raise _unsupported(node, f"invalid storage domain {qparam!r}")
    if is_mx_dtype(qparam.dtype):
        _axis(qparam.quantized_dimension, len(_shape(node)), node)
        if qparam.scale is not None or qparam.zero_point is not None:
            raise _unsupported(node, "MX domains cannot carry affine scale/zero point")
        return
    scales, zero_points = qparam.scale, qparam.zero_point
    if (
        not scales
        or zero_points is None
        or len(scales) != len(zero_points)
        or any(
            type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0
            for scale in scales
        )
        or any(type(zero_point) is not int for zero_point in zero_points)
    ):
        raise _unsupported(node, f"invalid affine scale/zero point in {qparam!r}")
    if qparam.dtype in {"uint4", "int4"}:
        minimum, maximum = (0, 15) if qparam.dtype == "uint4" else (-8, 7)
    else:
        dtype = getattr(torch, qparam.dtype, None)
        if not isinstance(dtype, torch.dtype):
            raise _unsupported(node, f"invalid affine storage dtype {qparam.dtype!r}")
        try:
            info = torch.iinfo(dtype)
        except TypeError as exc:
            raise _unsupported(
                node, f"invalid affine storage dtype {qparam.dtype!r}"
            ) from exc
        minimum, maximum = info.min, info.max
    if any(not minimum <= zero_point <= maximum for zero_point in zero_points):
        raise _unsupported(node, "zero point is outside the storage dtype range")
    if qparam.quantized_dimension is None:
        if len(scales) != 1:
            raise _unsupported(
                node, "a per-tensor domain must have one scale/zero point"
            )
        return
    shape = _shape(node)
    axis = _axis(qparam.quantized_dimension, len(shape), node)
    if type(shape[axis]) is not int or len(scales) != shape[axis]:
        raise _unsupported(node, "per-channel qparams do not cover the channel extent")


def _validate_padding(node: torch.fx.Node) -> list[int]:
    pads = _argument(node, 1)
    value = _argument(node, 2, 0)
    if (
        not isinstance(pads, (list, tuple))
        or len(pads) % 2
        or any(type(pad) is not int or pad < 0 for pad in pads)
        or value != 0
    ):
        raise _unsupported(node, "only nonnegative zero padding has a transport rule")
    return list(pads)


def _map_channel_domain(
    qparam: QuantParam, node: torch.fx.Node, *, backward: bool
) -> QuantParam:
    """Map only proven existing scale-vector partitions, never synthesize a grid."""
    source = transport_inputs(node)[0]
    input_shape, output_shape = _shape(source, static=True), _shape(node, static=True)
    shape = output_shape if backward else input_shape
    axis = _axis(qparam.quantized_dimension, len(shape), node)
    if node.target == torch.ops.aten.permute.default:
        dims = _argument(node, 1)
        if not isinstance(dims, (list, tuple)):
            raise _unsupported(node, "permutation is not a static bijection")
        dims = [_axis(dim, len(input_shape), node) for dim in dims]
        if len(dims) != len(input_shape) or len(set(dims)) != len(dims):
            raise _unsupported(node, "permutation is not a static bijection")
        axis = dims[axis] if backward else dims.index(axis)
    elif node.target == torch.ops.aten.reshape.default:
        before, after = (
            (output_shape, input_shape) if backward else (input_shape, output_shape)
        )
        stride = math.prod(before[axis + 1 :])
        candidates = [
            index
            for index, size in enumerate(after)
            if size == before[axis] and math.prod(after[index + 1 :]) == stride
        ]
        if math.prod(before) != math.prod(after) or not candidates:
            raise _unsupported(node, "reshape changes the affine channel partition")
        axis = candidates[0]
    elif node.target == torch.ops.aten.expand.default:
        offset = len(output_shape) - len(input_shape)
        if offset < 0:
            raise _unsupported(node, "expand removes an input dimension")
        mapped = axis - offset if backward else axis + offset
        if not 0 <= mapped < len(input_shape if backward else output_shape):
            raise _unsupported(node, "expand cannot recover the affine channel axis")
        if shape[axis] != (input_shape if backward else output_shape)[mapped]:
            raise _unsupported(node, "expanding channels requires a new scale vector")
        axis = mapped
    elif node.target == torch.ops.aten.slice.Tensor:
        dim = _axis(_argument(node, 1, 0), len(input_shape), node)
        if dim == axis:
            bounds = slice(
                _argument(node, 2), _argument(node, 3), _argument(node, 4, 1)
            )
            if bounds.indices(input_shape[axis]) != (0, input_shape[axis], 1):
                raise _unsupported(
                    node, "channel slicing requires scale-vector slicing"
                )
    elif node.target == torch.ops.aten.constant_pad_nd.default:
        pads = _validate_padding(node)
        if len(pads) > 2 * len(input_shape):
            raise _unsupported(node, "padding exceeds the input rank")
        pair = len(input_shape) - 1 - axis
        if pair < len(pads) // 2 and any(pads[2 * pair : 2 * pair + 2]):
            raise _unsupported(node, "channel padding requires a new scale vector")
    elif node.target == torch.ops.aten.cat.default:
        dim = _axis(_argument(node, 1, 0), len(output_shape), node)
        if dim == axis:
            raise _unsupported(
                node, "channel concatenation requires a new scale vector"
            )
    else:
        # Split per-channel transport has no existing scale-vector contract.
        raise _unsupported(node, "affine per-channel split propagation is unsupported")
    result = copy.deepcopy(qparam)
    result.quantized_dimension = axis
    return result


def map_transport_domain(
    qparam: QuantParam, node: torch.fx.Node, *, backward: bool = False
) -> QuantParam:
    """Map a storage domain through a supported code-preserving operation.

    The domain belongs to the first data input (forward) or result (backward).
    For concat, callers check each input connection. A new independent metadata
    value is returned; this function never writes the graph or input qparams.
    """
    sources = transport_inputs(node)
    if not sources:
        raise _unsupported(node, "operation has no transport rule")
    _validate_qparam(qparam, node if backward else sources[0])
    if node.target == torch.ops.aten.constant_pad_nd.default:
        pads = _validate_padding(node)
        if len(pads) > 2 * len(_shape(sources[0])):
            raise _unsupported(node, "padding exceeds the input rank")
    if is_mx_dtype(qparam.dtype):
        mapped = remap_mx_qparam(qparam, node, backward=backward)
        assert mapped is not None
        return mapped
    if qparam.quantized_dimension is not None:
        return _map_channel_domain(qparam, node, backward=backward)
    return copy.deepcopy(qparam)


def validate_quantize(node: torch.fx.Node) -> None:
    """Prove marker arguments before erasure and final destination consistency."""
    schema = getattr(node.target, "_schema", None)
    name = getattr(schema, "name", "")
    if name == "quantized_decomposed::quantize_per_channel":
        raise _unsupported(node, "per-channel Quantize has no final Circle lowering")
    if name not in {
        "quantized_decomposed::quantize_per_tensor",
        "circle_custom::quantize_mx",
    }:
        return
    qparam = node.meta.get(QPARAM_KEY)
    if qparam is None:
        raise _unsupported(node, "Quantize has no destination storage domain")
    _validate_qparam(qparam, node)
    if name == "circle_custom::quantize_mx":
        fmt, axis = _argument(node, 1), _argument(node, 2)
        method, rounding = _argument(node, 3, "max"), _argument(node, 4, "nearest")
        assert_supported_mx_export_options(
            elem_format=fmt, shared_exp_method=method, round=rounding
        )
        expected = QuantParam(
            dtype=mx_dtype_from_elem_format(fmt),
            quantized_dimension=normalize_mx_axis(axis, len(_shape(node))),
        )
    else:
        scale, zero_point = _argument(node, 1), _argument(node, 2)
        minimum, maximum, dtype = (_argument(node, index) for index in (3, 4, 5))
        if (
            type(scale) not in (int, float)
            or not math.isfinite(scale)
            or scale <= 0
            or type(zero_point) is not int
            or type(minimum) is not int
            or type(maximum) is not int
            or not minimum <= zero_point <= maximum
        ):
            raise _unsupported(
                node, "Quantize arguments do not define a valid affine grid"
            )
        logical_dtype = get_quant_dtype(minimum, maximum)
        storage_dtype = {"uint4": "uint8", "int4": "int8"}.get(
            logical_dtype, logical_dtype
        )
        if dtype != getattr(torch, storage_dtype):
            raise _unsupported(node, "Quantize storage dtype disagrees with its range")
        source = _argument(node, 0)
        if (
            logical_dtype == "int16"
            and minimum == -32767
            and not node.meta.get("_preserve_affine_clipping")
            and not (
                isinstance(source, torch.fx.Node)
                and source.meta.get("_embedding_range_clamp_")
            )
        ):
            raise _unsupported(
                node, "Quantize narrow range lacks its clipping obligation"
            )
        expected = QuantParam(
            dtype=logical_dtype, scale=[scale], zero_point=[zero_point]
        )
    if not same_domain(qparam, expected):
        raise _unsupported(
            node,
            f"Quantize arguments disagree with output qparams: "
            f"arguments={expected!r}, destination={qparam!r}",
        )


def validate_transport_domains(exported_program: ExportedProgram) -> None:
    """Read-only proof of final transport relations and Quantize destinations.

    Fully floating transport is legitimate. Once any data connection/result has
    a domain, every connection must have one and satisfy the operation's rule.
    Index/shape operands, tuple containers and arithmetic are outside this proof.
    """
    for node, value in constant_tensors(exported_program).items():
        domain = node.meta.get(QPARAM_KEY)
        if domain is None:
            continue
        _validate_qparam(domain, node)
        if is_mx_dtype(domain.dtype):
            continue
        storage = {"uint4": "uint8", "int4": "int8"}.get(domain.dtype, domain.dtype)
        expected_dtype = getattr(torch, storage)
        if value.dtype != expected_dtype:
            raise _unsupported(
                node,
                f"constant storage dtype {value.dtype} disagrees with "
                f"domain {domain.dtype} (requires {expected_dtype}); "
                "metadata-only quantization cannot encode a constant",
            )
    for node in exported_program.graph.nodes:
        if node.op != "call_function":
            continue
        validate_quantize(node)
        if not is_transport(node):
            continue
        sources = transport_inputs(node)
        destination = node.meta.get(QPARAM_KEY)
        domains = [source.meta.get(QPARAM_KEY) for source in sources]
        if destination is None and all(domain is None for domain in domains):
            continue
        if (
            destination is None
            or any(domain is None for domain in domains)
            or node.meta.get(FLOAT_EMBEDDING)
            or any(source.meta.get(FLOAT_EMBEDDING) for source in sources)
        ):
            raise _unsupported(
                node,
                f"incomplete or protected-float transport: "
                f"sources={list(zip((source.name for source in sources), domains))!r}, "
                f"destination={destination!r}",
            )
        _validate_qparam(destination, node)
        for source, domain in zip(sources, domains):
            assert isinstance(domain, QuantParam)
            _validate_qparam(domain, source)
            mapped = map_transport_domain(domain, node)
            if not same_domain(mapped, destination):
                raise _unsupported(
                    node,
                    f"incompatible edge {source.name} -> {node.name}: "
                    f"source={domain!r}, mapped={mapped!r}, destination={destination!r}",
                )
