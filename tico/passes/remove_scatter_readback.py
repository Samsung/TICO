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
from torch.export.graph_signature import OutputKind
from torch.fx import Node

from tico.serialize.quant_param import QPARAM_KEY
from tico.utils.graph import eliminate_dead_code_preserving_calls, replace_node_uses
from tico.utils.passes import PassBase, PassResult
from tico.utils.trace_decorators import trace_graph_diff_on_pass
from tico.utils.utils import set_new_meta_val
from tico.utils.validate_args_kwargs import CopyArgs

_ATEN = torch.ops.aten
_READS = {
    _ATEN.slice_scatter.default: _ATEN.slice.Tensor,
    _ATEN.select_scatter.default: _ATEN.select.int,
}
# A second decomposition for select_scatter preserves FX's custom metadata.
READBACK_QUANTIZE = "tico.readback_quantize"

_LAYOUT_OPS = {
    _ATEN.permute.default,
    _ATEN.transpose.int,
    _ATEN.unsqueeze.default,
    _ATEN.reshape.default,
    _ATEN.view.default,
    _ATEN.clone.default,
    _ATEN.contiguous.default,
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


def _value_users(read: Node) -> set[Node] | None:
    """Prove that no path to a result observes the readback's storage layout."""
    pending = list(read.users)
    users: set[Node] = set()
    while pending:
        node = pending.pop()
        if node.op == "output" or node in users:
            continue
        value = _static_tensor(node)
        if node.op != "call_function" or value is None:
            return None
        if node.target == _ATEN.view.default:
            # Adding/removing singleton axes works with arbitrary strides.
            # Flattening a transposed or broadcast source may not.
            source = _static_tensor(node.all_input_nodes[0])
            if source is None or source.squeeze().shape != value.squeeze().shape:
                return None
        elif node.target not in _LAYOUT_OPS and node.target not in (
            _ATEN.copy.default,
            _ATEN.linear.default,
            torch.ops.quantized_decomposed.quantize_per_tensor.default,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
        ):
            op = node.target
            if not (
                isinstance(op, torch._ops.OpOverload)
                and op.namespace == "aten"
                and torch.Tag.pointwise in op.tags
                and not op._schema.is_mutable
                and not op.is_view
            ):
                return None
        users.add(node)
        # A forced contiguous clone has fresh storage and fixed strides.
        # Pointwise results and preserve-format clones can retain the input
        # strides, so a later view still matters on those paths.
        if (
            node.target == _ATEN.clone.default
            and node.kwargs.get("memory_format") == torch.contiguous_format
        ):
            continue
        pending.extend(node.users)
    return users


def _preserve_readback_quantizers(read: Node) -> None:
    """Follow the written value through layouts and copies that can disappear."""
    pending = [read]
    while pending:
        value = pending.pop()
        for node in value.users:
            if node.target in _LAYOUT_OPS:
                pending.append(node)
            elif node.target == _ATEN.copy.default:
                args = CopyArgs(*node.args, **node.kwargs)  # type: ignore[arg-type]
                if args.src is value:
                    pending.append(node)
            elif (
                node.target
                == torch.ops.quantized_decomposed.quantize_per_tensor.default
            ):
                node.meta["custom"] = {
                    **node.meta.get("custom", {}),
                    READBACK_QUANTIZE: True,
                }


def _drop_unused_writebacks(ep: ExportedProgram, forwarded: dict[Node, Node]) -> bool:
    """Remove only the private input updates made redundant by forwarding."""
    signature = ep.graph_signature
    if not signature.user_inputs_to_mutate:
        return False
    output = next(n for n in ep.graph.nodes if n.op == "output")
    values = output.args[0]
    assert isinstance(values, (tuple, list))
    # FX counts users, not occurrences. The same scatter may also be
    # returned as a user output in another slot of this output node.
    keep = [
        (value, spec)
        for value, spec in zip(values, signature.output_specs, strict=True)
        if not (
            spec.kind == OutputKind.USER_INPUT_MUTATION
            and isinstance(value, Node)
            and value in forwarded
            and forwarded[value].op == "placeholder"
            and forwarded[value].name == spec.target
            and len(value.users) == 1
            and values.count(value) == 1
        )
    ]
    if len(keep) == len(values):
        return False
    output.args = (tuple(value for value, _ in keep),)
    signature.output_specs = [spec for _, spec in keep]
    return True


@trace_graph_diff_on_pass
class RemoveScatterReadback(PassBase):
    """Forward exact, value-only slice/select reads of a scatter to its source.

    Run after LowerCopy and before scatter decomposition and quantization
    annotation. The source includes any cast or expansion. Require equal static
    shapes and dtypes for the source and returned view. Other users of the
    updated base retain the write. Circle exposes only user outputs, so on
    this conversion graph a private input writeback can then be discarded.
    """

    def call(self, exported_program: ExportedProgram) -> PassResult:
        gm = exported_program.graph_module
        forwarded: dict[Node, Node] = {}
        refresh: set[Node] = set()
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
                users = _value_users(user)
                if users is None:
                    continue
                _preserve_readback_quantizers(user)
                replace_node_uses(exported_program, user, src)
                gm.graph.erase_node(user)
                refresh.update(users)
                forwarded[scatter] = base

        if forwarded:
            pruned = _drop_unused_writebacks(exported_program, forwarded)
            eliminate_dead_code_preserving_calls(exported_program)
            for node in gm.graph.nodes:
                if node in refresh:
                    node.meta.pop("tensor_meta", None)
                    set_new_meta_val(node)
            gm.graph.lint()
            gm.recompile()
            if pruned:
                exported_program.validate()
        return PassResult(bool(forwarded))
