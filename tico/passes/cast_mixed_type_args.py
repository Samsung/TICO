# Portions of this file are adapted from code originally authored by
# Meta Platforms, Inc. and affiliates, licensed under the BSD-style
# license found in the LICENSE file in the root directory of their source tree.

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

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch.fx
import torch
from torch._prims_common import elementwise_dtypes, ELEMENTWISE_TYPE_PROMOTION_KIND
from torch.export import ExportedProgram

from tico.serialize.circle_mapping import extract_torch_dtype
from tico.utils import logging
from tico.utils.graph import create_node
from tico.utils.passes import PassBase, PassResult
from tico.utils.trace_decorators import trace_graph_diff_on_pass
from tico.utils.utils import is_target_node, set_new_meta_val

scalar_to_tensor_comparison_ops = {
    torch.ops.aten.eq.Scalar: torch.ops.aten.eq.Tensor,
    torch.ops.aten.ne.Scalar: torch.ops.aten.ne.Tensor,
    torch.ops.aten.lt.Scalar: torch.ops.aten.lt.Tensor,
    torch.ops.aten.le.Scalar: torch.ops.aten.le.Tensor,
    torch.ops.aten.gt.Scalar: torch.ops.aten.gt.Tensor,
    torch.ops.aten.ge.Scalar: torch.ops.aten.ge.Tensor,
}

ops_to_promote = {
    **dict.fromkeys(
        scalar_to_tensor_comparison_ops, ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
    ),
    **dict.fromkeys(
        scalar_to_tensor_comparison_ops.values(),
        ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
    ),
    torch.ops.aten.add.Tensor: ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
    torch.ops.aten.div.Tensor: ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
    torch.ops.aten.mul.Tensor: ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
    torch.ops.aten.maximum.default: ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
    torch.ops.aten.minimum.default: ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
    torch.ops.aten.pow.Tensor_Scalar: ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
    torch.ops.aten.sub.Tensor: ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
}


def to_numeric_type(torch_dtype: torch.dtype):
    dmap = {
        torch.float32: float,
        torch.float: float,
        torch.int64: int,
        torch.bool: bool,
    }

    if torch_dtype not in dmap:
        return None

    return dmap[torch_dtype]


@trace_graph_diff_on_pass
class CastMixedTypeArgs(PassBase):
    def __init__(self, preserve_ep_invariant=True):
        super().__init__()
        self.preserve_ep_invariant = preserve_ep_invariant

    # TODO Folding float and int values before this pass
    def call(self, exported_program: ExportedProgram) -> PassResult:
        logger = logging.getLogger(__name__)

        graph_module = exported_program.graph_module
        graph = graph_module.graph
        modified = False
        for node in graph.nodes:
            if not is_target_node(node, list(ops_to_promote.keys())):
                continue

            assert len(node.args) == 2
            lhs, rhs = node.args
            assert isinstance(lhs, (torch.fx.Node, torch.Tensor, float, int)), type(lhs)
            assert isinstance(rhs, (torch.fx.Node, torch.Tensor, float, int)), type(rhs)
            lhs_val = (
                lhs.meta["val"]
                if isinstance(lhs, torch.fx.Node)
                else torch.as_tensor(lhs)
            )
            rhs_val = (
                rhs.meta["val"]
                if isinstance(rhs, torch.fx.Node)
                else torch.as_tensor(rhs)
            )
            kind = ops_to_promote[node.target]
            int_to_float = kind == ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT
            node_dtype_ori = extract_torch_dtype(node)
            # True division must promote even equal integer inputs before DIV.
            if int_to_float and not (
                node_dtype_ori.is_floating_point or node_dtype_ori.is_complex
            ):
                raise RuntimeError(
                    f"True division {node.name} has invalid result dtype {node_dtype_ori}. "
                    "Re-export with an explicit floating-point operand."
                )
            if lhs_val.dtype == rhs_val.dtype and (
                not int_to_float or lhs_val.dtype == node_dtype_ori
            ):
                continue

            # Keep the Python scalar's promotion priority for comparisons. Treating it
            # as a tensor would widen a zero-dimensional integer input to int64.
            tensor_overload = (
                scalar_to_tensor_comparison_ops.get(node.target)
                if isinstance(rhs, (int, float))
                else None
            )
            type_to_promote = (
                node_dtype_ori
                if int_to_float
                else elementwise_dtypes(
                    lhs_val,
                    rhs if tensor_overload is not None else rhs_val,
                    type_promotion_kind=kind,
                )[1]
            )
            # The common dtype can differ from both inputs (int8 + uint8 -> int16).
            for index, val in enumerate((lhs_val, rhs_val)):
                if val.dtype == type_to_promote:
                    continue
                arg = node.args[index]
                replacement: torch.fx.Node | torch.Tensor | int | float
                if isinstance(arg, torch.fx.Node):
                    with graph.inserting_after(arg):
                        replacement = create_node(
                            graph,
                            torch.ops.aten._to_copy.default,
                            (arg,),
                            {"dtype": type_to_promote},
                            origin=arg,
                        )
                        set_new_meta_val(replacement)
                elif isinstance(arg, torch.Tensor):
                    replacement = arg.to(type_to_promote)
                elif tensor_overload is not None or int_to_float:
                    # A Python number cannot encode an explicit dtype. Wait until
                    # the relaxed pass can introduce a typed tensor constant.
                    if self.preserve_ep_invariant:
                        continue
                    # Avoid rounding through the default float dtype. For integers
                    # use to() to retain PyTorch's wraparound on narrowing.
                    replacement = (
                        torch.tensor(arg, dtype=type_to_promote)
                        if type_to_promote.is_floating_point
                        else val.to(type_to_promote)
                    )
                    if tensor_overload is not None:
                        node.target = tensor_overload
                else:
                    # numerical types
                    numeric_type = to_numeric_type(type_to_promote)
                    if numeric_type is not None:
                        replacement = numeric_type(arg)
                    elif self.preserve_ep_invariant:
                        # A new tensor constant would require an EP placeholder.
                        continue
                    else:
                        replacement = val.to(type_to_promote)
                node.update_arg(index, replacement)
                modified = True
                logger.debug(
                    f"Cast argument {index} of {node.name} from {val.dtype} to {type_to_promote}"
                )

            # check if type promotion is valid.
            set_new_meta_val(node)
            node_dtype = extract_torch_dtype(node)
            assert (
                node_dtype == node_dtype_ori
            ), "Type casting doesn't change node's dtype."

        graph.eliminate_dead_code()
        graph.lint()
        graph_module.recompile()

        return PassResult(modified)
