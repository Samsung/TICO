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

from itertools import zip_longest
from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    import torch.fx
import torch
from torch.export import ExportedProgram
from torch.fx.experimental.symbolic_shapes import statically_known_true, sym_eq

from tico.passes import ops
from tico.serialize.circle_mapping import extract_shape, extract_torch_dtype
from tico.utils import logging
from tico.utils.graph import create_node
from tico.utils.passes import PassBase, PassResult
from tico.utils.trace_decorators import trace_graph_diff_on_pass
from tico.utils.utils import broadcastable, is_target_node, set_new_meta_val
from tico.utils.validate_args_kwargs import (
    AddTensorArgs,
    PermuteArgs,
    ReshapeArgs,
    SafeSoftmaxArgs,
    SoftmaxArgs,
)


def passes():
    """
    Return list of passes that remove redundant `aten.reshape` operators.
    """
    return [
        RemoveRedundantReshapePattern1(),
        RemoveRedundantReshapePattern2(),
        RemoveRedundantReshapePattern3(),
        RemoveRedundantReshapePattern4(),
        RemoveRedundantReshapePattern5(),
    ]


@trace_graph_diff_on_pass
class RemoveRedundantReshapePattern1(PassBase):
    mul_ops: List[torch._ops.OpOverload] = ops.aten.mul_scalar + ops.aten.mul_tensor

    def __init__(self):
        super().__init__()

    def call(self, exported_program: ExportedProgram) -> PassResult:
        """
        [BEFORE]
            `(AxBxC) - aten.reshape` - (1xAxBxC) - `aten.permute` - (1xAxCxB) - `aten.mul` - (1xAxCxB) - `aten.reshape - (AxCxB)`
        [AFTER]
            `(AxBxC) - `aten.permute` - (AxCxB) - `aten.mul` - (AxCxB)`

        All unchanged tensor operands of mul must have rank at most three:
        a rank-four operand would restore the leading axis through broadcasting.
        """
        logger = logging.getLogger(__name__)

        graph_module = exported_program.graph_module
        graph = graph_module.graph
        modified = False
        for reshape1 in graph.nodes:
            ### first reshape
            if not is_target_node(reshape1, ops.aten.reshape):
                continue

            # Assumes that other node do not use ops in the pattern for simplisity.
            if len(reshape1.users) != 1:
                continue
            reshape1_args = ReshapeArgs(*reshape1.args, **reshape1.kwargs)  # type: ignore[arg-type]
            reshape1_input = reshape1_args.input
            # `(AxBxC) - aten.reshape` - (1xAxBxC)
            if [1] + list(extract_shape(reshape1_input)) != list(
                extract_shape(reshape1)
            ):
                continue

            ### permute
            permute = next(iter(reshape1.users))
            if not is_target_node(permute, ops.aten.permute):
                continue
            if len(permute.users) != 1:
                continue
            permute_args = PermuteArgs(*permute.args, **permute.kwargs)  # type: ignore[arg-type]
            permute_dims = permute_args.dims
            # (1xAxBxC) - `aten.permute` - (1xAxCxB)
            if permute_dims != [0, 1, 3, 2]:
                continue

            ### mul
            mul = next(iter(permute.users))
            if not is_target_node(mul, RemoveRedundantReshapePattern1.mul_ops):
                continue
            if len(mul.users) != 1:
                continue
            if any(
                isinstance(operand.meta["val"], torch.Tensor)
                and operand.meta["val"].ndim > 3
                for operand in mul.all_input_nodes
                if operand is not permute
            ):
                continue

            ### second reshape
            reshape2 = next(iter(mul.users))
            if not is_target_node(reshape2, ops.aten.reshape):
                continue
            if len(reshape2.users) != 1:
                continue
            reshape2_args = ReshapeArgs(*reshape2.args, **reshape2.kwargs)  # type: ignore[arg-type]
            reshape2_input = reshape2_args.input
            # (1xAxCxB) - `aten.reshape - (AxCxB)
            if list(extract_shape(reshape2_input)) != [1] + list(
                extract_shape(reshape2)
            ):
                continue

            ### remove redundant reshapes
            # update permute (remove reshape1)
            permute.args = (reshape1_input, [0, 2, 1])
            set_new_meta_val(permute)
            set_new_meta_val(mul)
            # remove reshape2
            reshape2.replace_all_uses_with(mul, propagate_meta=False)

            modified = True
            logger.debug(f"{reshape1.name} and {reshape2.name} are removed.")

        graph.eliminate_dead_code()
        graph.lint()
        graph_module.recompile()

        return PassResult(modified)


@trace_graph_diff_on_pass
class RemoveRedundantReshapePattern2(PassBase):
    def __init__(self):
        super().__init__()

    def call(self, exported_program: ExportedProgram) -> PassResult:
        """
        [BEFORE]
            `(AxBxC) - aten.reshape` - (1xAxBxC) - `aten.permute` - (Bx1xAxC) - `aten.reshape - (Bx(A*C))`
        [AFTER]
            `(AxBxC) - `aten.permute` - (BxAxC) - `aten.reshape` - (Bx(A*C))`
        """
        logger = logging.getLogger(__name__)

        graph_module = exported_program.graph_module
        graph = graph_module.graph
        modified = False
        for reshape1 in graph.nodes:
            ### first reshape
            if not is_target_node(reshape1, ops.aten.reshape):
                continue
            if len(reshape1.users) != 1:
                continue
            reshape1_args = ReshapeArgs(*reshape1.args, **reshape1.kwargs)  # type: ignore[arg-type]
            reshape1_input = reshape1_args.input
            # `(AxBxC) - aten.reshape` - (1xAxBxC)
            if [1] + list(extract_shape(reshape1_input)) != list(
                extract_shape(reshape1)
            ):
                continue

            ### permute
            permute = next(iter(reshape1.users))
            if not is_target_node(permute, ops.aten.permute):
                continue
            if len(permute.users) != 1:
                continue
            permute_args = PermuteArgs(*permute.args, **permute.kwargs)  # type: ignore[arg-type]
            permute_dims = permute_args.dims
            # (1xAxBxC) - `aten.permute` - (Bx1xAxC)
            if permute_dims != [2, 0, 1, 3]:
                continue

            ### second reshape
            reshape2 = next(iter(permute.users))
            if not is_target_node(reshape2, ops.aten.reshape):
                continue
            if len(reshape2.users) != 1:
                continue
            reshape2_args = ReshapeArgs(*reshape2.args, **reshape2.kwargs)  # type: ignore[arg-type]
            reshape2_input, reshape2_size = reshape2_args.input, reshape2_args.shape
            # (Bx1xAxC) - `aten.reshape - (Bx(A*C))
            reshape2_input_shape = list(extract_shape(reshape2_input))
            assert len(reshape2_input_shape) == 4
            if list(extract_shape(reshape2)) != [
                reshape2_input_shape[0],
                (reshape2_input_shape[2] * reshape2_input_shape[3]),
            ]:
                continue

            ### remove redundant reshapes
            # update permute (remove reshape1)
            permute.args = (reshape1_input, [1, 0, 2])
            set_new_meta_val(permute)
            reshape1.replace_all_uses_with(permute, propagate_meta=False)
            # update reshape2 args
            assert permute == reshape2_input
            reshape2.args = (permute, reshape2_size)

            modified = True
            logger.debug(f"{reshape1.name} is removed.")

        graph.eliminate_dead_code()
        graph.lint()
        graph_module.recompile()

        return PassResult(modified)


@trace_graph_diff_on_pass
class RemoveRedundantReshapePattern3(PassBase):
    @staticmethod
    def _aligned_axes(lhs: torch.Size, rhs: torch.Size) -> list[tuple[int, int]]:
        """Ignore only axes known to be singleton on both sides."""
        return [
            (a, b)
            for a, b in zip_longest(reversed(lhs), reversed(rhs), fillvalue=1)
            if not (statically_known_true(a == 1) and statically_known_true(b == 1))
        ]

    def call(self, exported_program: ExportedProgram) -> PassResult:
        """
        [BEFORE]
            (AxBxC) - aten.reshape - (1xAxBxC) - aten.add - (1xAxBxC) - aten.softmax - (1xAxBxC) - aten.reshape - (AxBxC)
                      (reshape_2)                 (add)                 (softmax)                  (reshape_1)
            (AxBxC) - aten.reshape - (1xAxBxC) /
                      (reshape_3)
        [AFTER]
            (AxBxC) - aten.add - (AxBxC) - aten.softmax - (AxBxC)
            (AxBxC) /   (add)                (softmax)
        """
        logger = logging.getLogger(__name__)

        graph_module = exported_program.graph_module
        graph = graph_module.graph
        modified = False
        for reshape_1 in graph.nodes:
            # reshape_1
            if not is_target_node(reshape_1, ops.aten.reshape):
                continue
            reshape_1_args = ReshapeArgs(*reshape_1.args, **reshape_1.kwargs)  # type: ignore[arg-type]
            softmax = reshape_1_args.input

            # softmax
            softmax_args = None
            if not is_target_node(softmax, ops.aten.softmax):
                continue
            if softmax.target == torch.ops.aten._softmax.default:
                softmax_args = SoftmaxArgs(*softmax.args, **softmax.kwargs)  # type: ignore[arg-type, assignment]
            elif softmax.target == torch.ops.aten._safe_softmax.default:
                softmax_args = SafeSoftmaxArgs(*softmax.args, **softmax.kwargs)  # type: ignore[arg-type, assignment]
            else:
                raise RuntimeError("Invalid input")
            assert softmax_args is not None
            add, softmax_dim = (
                softmax_args.input,
                softmax_args.dim,
            )
            softmax_shape = extract_shape(softmax)
            # TODO support other dimension
            if softmax_dim != -1 and softmax_dim != len(softmax_shape) - 1:
                continue

            # add
            if add.target not in ops.aten.add:
                continue
            add_args = AddTensorArgs(*add.args, **add.kwargs)  # type: ignore[arg-type]
            reshape_2, reshape_3 = add_args.input, add_args.other
            assert isinstance(reshape_2, torch.fx.Node), type(reshape_2)
            assert isinstance(reshape_3, torch.fx.Node), type(reshape_3)

            # reshape_2
            if not reshape_2.op == "call_function":
                continue
            if reshape_2.target not in ops.aten.reshape:
                continue
            reshape_2_args = ReshapeArgs(*reshape_2.args, **reshape_2.kwargs)  # type: ignore[arg-type]
            reshape_2_input = reshape_2_args.input
            assert isinstance(reshape_2_input, torch.fx.Node), type(reshape_2_input)
            # reshape_3
            if not reshape_3.op == "call_function":
                continue
            if reshape_3.target not in ops.aten.reshape:
                continue
            reshape_3_args = ReshapeArgs(*reshape_3.args, **reshape_3.kwargs)  # type: ignore[arg-type]
            reshape_3_input = reshape_3_args.input
            assert isinstance(reshape_3_input, torch.fx.Node), type(reshape_3_input)

            # A broadcast-compatible bias can still restore a removed dimension.
            lhs = extract_shape(reshape_2_input)
            rhs = extract_shape(reshape_3_input)
            reshape_1_shape = extract_shape(reshape_1)
            if not broadcastable(lhs, rhs) or not statically_known_true(
                sym_eq(torch.broadcast_shapes(lhs, rhs), reshape_1_shape)
            ):
                continue
            # Equal-sized inputs add elementwise in flat order. With broadcasting,
            # moving a singleton can change which rows receive each bias.
            if not statically_known_true(sym_eq(lhs, rhs)):
                before = self._aligned_axes(
                    extract_shape(reshape_2), extract_shape(reshape_3)
                )
                after = self._aligned_axes(lhs, rhs)
                if not statically_known_true(sym_eq(before, after)):
                    continue
            # Make sure the softmax axis length is unchanged.
            if not statically_known_true(softmax_shape[-1] == reshape_1_shape[-1]):
                continue
            # Assume `aten.add` and `aten.softmax` have only one user.
            if len(add.users) != 1:
                continue
            if len(softmax.users) != 1:
                continue

            # A CPU scalar may be added to a tensor on another device. Removing
            # its reshape can turn it into an invalid non-scalar operand.
            lhs_val, rhs_val = reshape_2_input.meta["val"], reshape_3_input.meta["val"]
            if lhs_val.device != rhs_val.device:
                continue
            # A scalar reshape can also change type promotion.
            if torch.result_type(lhs_val, rhs_val) != extract_torch_dtype(add):
                continue

            # Update add
            add.args = (reshape_2_input, reshape_3_input)
            set_new_meta_val(add)
            # Update softmax
            if softmax_dim == len(softmax_shape) - 1:
                softmax.update_arg(1, -1)  # (index, last_dim)
            set_new_meta_val(softmax)

            reshape_1.replace_all_uses_with(softmax, propagate_meta=False)
            modified = True
            logger.debug(
                f"{reshape_2.name}, {reshape_3.name} and {reshape_1.name} are removed."
            )

        graph.eliminate_dead_code()
        graph.lint()
        graph_module.recompile()

        return PassResult(modified)


@trace_graph_diff_on_pass
class RemoveRedundantReshapePattern4(PassBase):
    def __init__(self):
        super().__init__()

    def call(self, exported_program: ExportedProgram) -> PassResult:
        """
        NOTE: Below graph is just an example. This pattern matches not only for the 3D tensors.
        What this pattern aims to remove is that the consecutive `aten.reshape` ops.
        [BEFORE]
            (AxBxC) - aten.reshape - (AxB'xC') - aten.reshape - (A'xB''xC')
        [AFTER]
            (AxBxC) - aten.reshape - (A'xB''xC')
        """
        logger = logging.getLogger(__name__)

        graph_module = exported_program.graph_module
        graph = graph_module.graph
        modified = False
        for reshape1 in graph.nodes:
            # reshape_1
            if not is_target_node(reshape1, ops.aten.reshape):
                continue

            reshape1_args = ReshapeArgs(*reshape1.args, **reshape1.kwargs)  # type: ignore[arg-type]
            reshape1_input, size = reshape1_args.input, reshape1_args.shape
            assert isinstance(reshape1_input, torch.fx.Node), type(reshape1_input)
            assert isinstance(size, list), type(size)
            # Dynamic-shape graphs carry symbolic sizes (SymInt or sym_size
            # nodes). This static fusion pattern only handles concrete sizes.
            if not all(isinstance(s, int) for s in size):
                continue

            if not len(reshape1.users) == 1:
                continue

            # reshape_2
            reshape2 = next(iter(reshape1.users))
            if not is_target_node(reshape2, ops.aten.reshape):
                continue

            reshape2_args = ReshapeArgs(*reshape2.args, **reshape2.kwargs)  # type: ignore[arg-type]
            reshape2_input, reshape2_size = reshape2_args.input, reshape2_args.shape
            assert isinstance(reshape2_input, torch.fx.Node), type(reshape2_input)
            assert isinstance(reshape2_size, list), type(reshape2_size)
            if not all(isinstance(s, int) for s in reshape2_size):
                continue

            with graph.inserting_before(reshape1):
                fused_reshape = create_node(
                    graph,
                    reshape1.target,
                    (reshape1_input, reshape2_size),
                )

            reshape2.replace_all_uses_with(fused_reshape, propagate_meta=True)

            modified = True
            logger.debug(
                f"{reshape1.name} and {reshape2.name} are fused to {fused_reshape.name}"
            )

        graph.eliminate_dead_code()
        graph.lint()
        graph_module.recompile()

        return PassResult(modified)


@trace_graph_diff_on_pass
class RemoveRedundantReshapePattern5(PassBase):
    def __init__(self):
        super().__init__()

    def call(self, exported_program: ExportedProgram) -> PassResult:
        """
        [BEFORE]
            (AxBxC) - aten.reshape - (AxBxC)
        [AFTER]
            (AxBxC)
        """
        logger = logging.getLogger(__name__)

        graph_module = exported_program.graph_module
        graph = graph_module.graph
        modified = False

        for node in graph.nodes:
            if not is_target_node(node, ops.aten.reshape):
                continue

            args = ReshapeArgs(*node.args, **node.kwargs)  # type: ignore[arg-type]
            output_shape = args.shape
            input_shape = list(extract_shape(args.input))

            if output_shape != input_shape:
                continue

            with graph.inserting_after(node):
                node.replace_all_uses_with(args.input, propagate_meta=False)

            modified = True
            logger.debug(f"{node.name} is replaced with {args.input}")

        graph.eliminate_dead_code()
        graph.lint()
        graph_module.recompile()

        return PassResult(modified)
