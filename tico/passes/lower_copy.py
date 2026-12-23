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
from torch.export import ExportedProgram

from tico.serialize.circle_mapping import extract_shape, extract_torch_dtype
from tico.utils import logging
from tico.utils.graph import (
    create_node,
    eliminate_dead_code_preserving_calls,
    module_call_references,
    replace_node_uses,
)
from tico.utils.passes import PassBase, PassResult
from tico.utils.trace_decorators import trace_graph_diff_on_pass
from tico.utils.utils import set_new_meta_val
from tico.utils.validate_args_kwargs import CopyArgs

_SCATTERS = {
    torch.ops.aten.slice_scatter.default,
    torch.ops.aten.select_scatter.default,
}


@trace_graph_diff_on_pass
class LowerCopy(PassBase):
    """
    This pass lowers `aten.copy.default` to simpler broadcast operations.

    - Cast src to dst's dtype when they differ, preserving copy's conversion.
    - If src and dst shapes are the same, use the dtype-correct source directly.
    - If src and dst shapes differ, expand the dtype-correct source (broadcast).

    Retain a shape- and dtype-normalized copy if its destination is a preserved
    call argument or if replacing it would merge independent mutation outputs.
    """

    def __init__(self, *, scatter_only: bool = False):
        super().__init__()
        self.scatter_only = scatter_only

    def call(self, exported_program: ExportedProgram) -> PassResult:
        logger = logging.getLogger(__name__)

        graph_module = exported_program.graph_module
        graph = graph_module.graph
        modified = False
        signature = exported_program.graph_signature
        mutations = set(signature.user_inputs_to_mutate) | set(
            signature.buffers_to_mutate
        )
        referenced = module_call_references(exported_program)

        for node in graph.nodes:
            if not node.op == "call_function":
                continue

            if node.target != torch.ops.aten.copy.default:
                continue

            args = CopyArgs(*node.args, **node.kwargs)  # type: ignore[arg-type]
            dst = args.dst
            src = args.src

            # Before readback forwarding, expose only the update value and
            # re-exported copy of the scatter itself. Other mutation sources
            # can still become identical when a read is forwarded.
            if self.scatter_only and src.target not in _SCATTERS:
                if node.name in mutations or not any(
                    u.target in _SCATTERS for u in node.users
                ):
                    continue

            dst_shape = list(extract_shape(dst))
            src_shape = list(extract_shape(src))

            dst_dtype = extract_torch_dtype(dst)
            if extract_torch_dtype(src) != dst_dtype:
                with graph.inserting_before(node):
                    src = create_node(
                        graph,
                        torch.ops.aten._to_copy.default,
                        args=(src,),
                        kwargs={"dtype": dst_dtype},
                        origin=node,
                    )
                    set_new_meta_val(src)

            if dst_shape != src_shape:
                with graph.inserting_before(node):
                    src = create_node(
                        graph, torch.ops.aten.expand.default, args=(src, dst_shape)
                    )
                    src.meta.update(node.meta)
                    src.meta.pop("tensor_meta", None)
                    set_new_meta_val(src)

            # FX cannot see uses by preserved calls. Mutation targets are
            # keyed by output name, so a second write needs its own result.
            if (dst.op != "placeholder" and dst.name in referenced) or (
                node.name in mutations and src.name in mutations
            ):
                if src is not args.src:
                    node.replace_input_with(args.src, src)
                    modified = True
                continue

            if node.name in mutations:
                mutations.add(src.name)
            logger.debug(f"{node.name}: replacing copy with {src.name}")
            replace_node_uses(exported_program, node, src)
            modified = True

        eliminate_dead_code_preserving_calls(exported_program)
        graph.lint()
        graph_module.recompile()

        return PassResult(modified)
