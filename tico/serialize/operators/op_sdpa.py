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

from typing import Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    import torch._ops
    import torch.fx
import numpy as np
import torch
from circle_schema import circle
from flatbuffers import flexbuffers

from tico.circle._schema import enum_name
from tico.serialize.circle_graph import CircleSubgraph
from tico.serialize.circle_mapping import extract_shape
from tico.serialize.operators.hashable_opcode import OpCode
from tico.serialize.operators.node_visitor import NodeVisitor, register_node_visitor
from tico.serialize.operators.utils import create_builtin_operator, get_custom_op_index
from tico.utils.errors import InvalidArgumentError
from tico.utils.validate_args_kwargs import CircleSDPAArgs

SDPA_CUSTOM_CODE = "SDPA"


def _validate_boundary_tensor(name: str, tensor: circle.Tensor.TensorT) -> int:
    """Validate effective serialized storage, independent of the FX value dtype."""
    dtype = tensor.type
    quantization = tensor.quantization
    scales = np.asarray(
        [] if quantization is None or quantization.scale is None else quantization.scale
    )
    zero_points = np.asarray(
        []
        if quantization is None or quantization.zeroPoint is None
        else quantization.zeroPoint
    )
    details = quantization is not None and (
        quantization.detailsType != 0 or quantization.details is not None
    )
    has_qparams = scales.size > 0 or zero_points.size > 0 or details
    actual = f"{enum_name('TensorType', dtype)} with {scales.size} scales and {zero_points.size} zero points"
    if name == "key_valid":
        if dtype != circle.TensorType.TensorType.UINT8 or has_qparams:
            raise InvalidArgumentError(
                f"SDPA key_valid requires unquantized UINT8 (no qparams), found {actual}."
            )
        return dtype
    if dtype == circle.TensorType.TensorType.FLOAT32 and not has_qparams:
        return dtype
    if dtype == circle.TensorType.TensorType.INT16 and quantization is not None:
        valid = bool(
            not details
            and scales.ndim == zero_points.ndim == 1
            and scales.size > 0
            and scales.size == zero_points.size
            and np.all(np.isfinite(scales))
            and np.all(scales > 0)
            and np.all(zero_points >= -32768)
            and np.all(zero_points <= 32767)
        )
        if valid:
            axis = int(quantization.quantizedDimension)
            valid = 0 <= axis < len(tensor.shape) and (
                scales.size == 1 or tensor.shape[axis] == scales.size
            )
        if valid:
            return dtype
    raise InvalidArgumentError(
        f"SDPA {name} requires unquantized FLOAT32 or affine INT16 with valid "
        f"scales, zero points and channel axis, found {actual}."
    )


def encode_sdpa_options(
    *,
    scale: float,
    causal: bool,
    diagonal_offset: int,
    window: int,
    logits_absmax: float,
) -> bytes:
    """Encode SDPA attributes as the FlexBuffers map stored in customOptions.

    Floats are stored in single precision. A value that float32 cannot
    represent exactly would otherwise widen every map slot to 64 bits, an
    encoding that some FlexBuffers readers (e.g. Netron's) fail to decode.
    """
    builder = flexbuffers.Builder()
    with builder.Map():
        builder.Key("scale")
        builder.Float(float(scale), byte_width=4)
        builder.Key("causal")
        builder.Bool(bool(causal))
        builder.Key("diagonal_offset")
        builder.Int(int(diagonal_offset))
        builder.Key("window")
        builder.Int(int(window))
        builder.Key("logits_absmax")
        builder.Float(float(logits_absmax), byte_width=4)
    return bytes(builder.Finish())


@register_node_visitor
class SDPAVisitor(NodeVisitor):
    target: List[torch._ops.OpOverload] = [
        torch.ops.circle_custom.sdpa.default,
    ]

    def __init__(self, op_codes: Dict[OpCode, int], graph: CircleSubgraph):
        super().__init__(op_codes, graph)

    def define_node(
        self,
        node: torch.fx.Node,
    ) -> circle.Operator.OperatorT:
        args = CircleSDPAArgs(*node.args, **node.kwargs)  # type: ignore[arg-type]

        # Tensor export precedes operator visitors. QPARAM_KEY can assign INT16
        # or UINT8 storage even when node.meta['val'] is still FLOAT32.
        boundaries = (
            ("query", args.query),
            ("key", args.key),
            ("value", args.value),
            ("output", node),
        )
        families = [
            (name, _validate_boundary_tensor(name, self.graph.get_tensor(operand)))
            for name, operand in boundaries
        ]
        for name, family in families[1:]:
            if family != families[0][1]:
                raise InvalidArgumentError(
                    f"SDPA {name} must use the same tensor family as query: "
                    f"expected {enum_name('TensorType', families[0][1])}, "
                    f"found {enum_name('TensorType', family)}."
                )
        if args.key_valid is not None:
            _validate_boundary_tensor(
                "key_valid", self.graph.get_tensor(args.key_valid)
            )

        query_shape = list(extract_shape(args.query))
        key_shape = list(extract_shape(args.key))
        value_shape = list(extract_shape(args.value))
        if not (len(query_shape) == len(key_shape) == len(value_shape) == 4):
            raise InvalidArgumentError(
                "SDPA query, key and value must be rank-4 [B, S, H, D] tensors, "
                f"found {query_shape}, {key_shape}, {value_shape}."
            )
        if key_shape[:3] != value_shape[:3] or query_shape[3] != key_shape[3]:
            raise InvalidArgumentError(
                "SDPA requires key/value to share [B, Skv, Hkv] and query/key to "
                f"share D, found {query_shape}, {key_shape}, {value_shape}."
            )
        if key_shape[2] <= 0 or query_shape[2] % key_shape[2] != 0:
            raise InvalidArgumentError(
                f"SDPA query heads ({query_shape[2]}) must be a multiple of "
                f"key/value heads ({key_shape[2]})."
            )
        if args.key_valid is not None:
            key_valid_shape = list(extract_shape(args.key_valid))
            if key_valid_shape != [key_shape[0], key_shape[1]]:
                raise InvalidArgumentError(
                    f"SDPA key_valid must have shape {key_shape[:2]}, "
                    f"found {key_valid_shape}."
                )
        if args.window < 0 or (args.window > 0 and not args.causal):
            raise InvalidArgumentError(
                "SDPA window must be non-negative and requires causal=True."
            )
        if args.logits_absmax < 0:
            raise InvalidArgumentError("SDPA logits_absmax must be non-negative.")

        op_index = get_custom_op_index(SDPA_CUSTOM_CODE, self._op_codes)

        # An absent key_valid is serialized as the optional-input index -1.
        inputs = [args.query, args.key, args.value, args.key_valid]
        outputs = [node]
        operator = create_builtin_operator(self.graph, op_index, inputs, outputs)

        operator.customOptions = list(
            encode_sdpa_options(
                scale=args.scale,
                causal=args.causal,
                diagonal_offset=args.diagonal_offset,
                window=args.window,
                logits_absmax=args.logits_absmax,
            )
        )
        operator.customOptionsFormat = (
            circle.CustomOptionsFormat.CustomOptionsFormat.FLEXBUFFERS
        )

        return operator
