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
import torch
from circle_schema import circle
from flatbuffers import flexbuffers

from tico.serialize.circle_graph import CircleSubgraph
from tico.serialize.circle_mapping import extract_shape
from tico.serialize.operators.hashable_opcode import OpCode
from tico.serialize.operators.node_visitor import NodeVisitor, register_node_visitor
from tico.serialize.operators.utils import create_builtin_operator, get_custom_op_index
from tico.utils.errors import InvalidArgumentError
from tico.utils.validate_args_kwargs import CircleSDPAArgs

SDPA_CUSTOM_CODE = "SDPA"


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
