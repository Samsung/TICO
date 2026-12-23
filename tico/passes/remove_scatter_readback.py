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

from typing import Any

import torch
from torch.export import ExportedProgram
from torch.fx import Node

from tico.serialize.quant_param import QPARAM_KEY
from tico.utils.passes import PassBase, PassResult
from tico.utils.trace_decorators import trace_graph_diff_on_pass

_ATEN = torch.ops.aten
_READS = {
    _ATEN.slice_scatter.default: _ATEN.slice.Tensor,
    _ATEN.select_scatter.default: _ATEN.select.int,
}


def _region(args: dict[str, Any], shape: torch.Size) -> tuple | None:
    """Canonicalize a static ATen slice or select without specializing SymInts."""
    dim = args["dim"]
    if not isinstance(dim, int) or not -len(shape) <= dim < len(shape):
        return None
    dim %= len(shape)
    size = shape[dim]
    if "index" in args:
        index = args["index"]
        if not isinstance(index, int) or not -size <= index < size:
            return None
        return dim, index % size

    start, end, step = args["start"], args["end"], args["step"]
    if not isinstance(step, int) or step <= 0:
        return None
    if any(i is not None and not isinstance(i, int) for i in (start, end)):
        return None
    return dim, *slice(start, end, step).indices(size)


def _static_tensor(node: Node) -> torch.Tensor | None:
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor) or QPARAM_KEY in node.meta:
        return None
    if not all(isinstance(size, int) for size in val.shape):
        return None
    return val


@trace_graph_diff_on_pass
class RemoveScatterReadback(PassBase):
    """Forward an exact slice/select output of a functional scatter to its source.

    Run before scatter decomposition and quantization annotation. The scatter
    source includes any copy conversion or expansion. Require equal static
    shapes and dtypes for the source and returned view. Other users of the
    updated base retain the write.
    """

    def call(self, exported_program: ExportedProgram) -> PassResult:
        gm = exported_program.graph_module
        modified = False
        for scatter in gm.graph.nodes:
            if scatter.op != "call_function" or scatter.target not in _READS:
                continue
            write = scatter.normalized_arguments(gm, normalize_to_only_use_kwargs=True)
            if write is None:
                continue
            src, base = write.kwargs["src"], write.kwargs["input"]
            if not isinstance(src, Node) or not isinstance(base, Node):
                continue
            original, update, result = map(_static_tensor, (base, src, scatter))
            if original is None or update is None or result is None:
                continue
            if original.shape != result.shape or not (
                original.dtype == update.dtype == result.dtype
            ):
                continue
            region = _region(write.kwargs, result.shape)
            if region is None:
                continue
            for user in list(scatter.users):
                if user.op != "call_function" or user.target != _READS[scatter.target]:
                    continue
                # Circle outputs expose values, but intermediate consumers
                # such as view can depend on the scattered tensor's strides.
                if any(consumer.op != "output" for consumer in user.users):
                    continue
                read = user.normalized_arguments(gm, normalize_to_only_use_kwargs=True)
                if read is None or read.kwargs["input"] is not scatter:
                    continue
                if _region(read.kwargs, result.shape) != region:
                    continue
                value = _static_tensor(user)
                if (
                    value is None
                    or value.shape != update.shape
                    or value.dtype != update.dtype
                ):
                    continue
                user.replace_all_uses_with(src, propagate_meta=False)
                modified = True

        if modified:
            gm.graph.eliminate_dead_code()
            gm.graph.lint()
            gm.recompile()
        return PassResult(modified)
