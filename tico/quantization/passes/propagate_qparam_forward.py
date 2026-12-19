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
import copy

import torch
from torch.export import ExportedProgram

from tico.passes import ops
from tico.quantization.passes.legalize_quantized_clamp import resolve_clamp_qparam
from tico.quantization.passes.preserve_embedding_quantization import FLOAT_EMBEDDING
from tico.serialize.quant_param import QPARAM_KEY
from tico.utils import logging
from tico.utils.errors import NotYetSupportedError
from tico.utils.mx.dtypes import is_mx_dtype
from tico.utils.passes import PassBase, PassResult
from tico.utils.trace_decorators import trace_graph_diff_on_pass
from tico.utils.validate_args_kwargs import ClampArgs, NegArgs

_QPARAM_FALLBACK_UNARY_SCHEMA_NAMES = frozenset({"circle_custom::maxpool2d"})


def _is_qparam_fallback_unary_target(target: object) -> bool:
    """Return whether ``target`` uses input qparams only as a fallback.

    Custom operators are not guaranteed to be registered when ``tico`` imports
    this module. Inspecting an existing FX target's schema avoids resolving
    ``torch.ops.circle_custom.maxpool2d`` during module import.
    """
    schema = getattr(target, "_schema", None)
    return getattr(schema, "name", None) in _QPARAM_FALLBACK_UNARY_SCHEMA_NAMES


def propagate_arithmetic_domain(node: torch.fx.Node) -> bool:
    """Apply the arithmetic owner's fallback to one node with known inputs.

    The transport resolver also calls this in dependency order, before allowing
    backward requests to fill unassigned producers.
    """
    if node.op != "call_function" or QPARAM_KEY in node.meta:
        return False
    if node.target in ops.aten.clamp:
        args = ClampArgs(*node.args, **node.kwargs)  # type: ignore[arg-type]
        return resolve_clamp_qparam(node, args.input) is not None
    if _is_qparam_fallback_unary_target(node.target):
        source = node.args[0]
        if not isinstance(source, torch.fx.Node):
            return False
    elif node.target == torch.ops.aten.neg.default:
        source = NegArgs(*node.args, **node.kwargs).input  # type: ignore[arg-type]
        if QPARAM_KEY not in source.meta or source.meta[QPARAM_KEY].dtype != "int16":
            return False
    else:
        return False
    # A preserved CPU float tensor owns no integer quantization grid.
    if (
        source.meta.get(FLOAT_EMBEDDING)
        or node.meta.get(FLOAT_EMBEDDING)
        or QPARAM_KEY not in source.meta
    ):
        return False
    source_domain = source.meta[QPARAM_KEY]
    if is_mx_dtype(source_domain.dtype):
        raise NotYetSupportedError(
            f"Cannot infer an MX output domain for arithmetic fallback "
            f"{node.name} ({node.target}); an explicit output quantizer is required."
        )
    node.meta[QPARAM_KEY] = copy.deepcopy(source_domain)
    logging.getLogger(__name__).debug(
        f"{source.name}'s quantparam is propagated to {node.name}."
    )
    return True


@trace_graph_diff_on_pass
class PropagateQParamForward(PassBase):
    """Fill missing domains for Clamp, INT16 negation and custom max-pool outputs.

    Transport inference and conversions belong to ``ResolveTransportDomains``.
    These arithmetic fallbacks never overwrite an established output domain.
    """

    def call(self, exported_program: ExportedProgram) -> PassResult:
        modified = False
        graph_module = exported_program.graph_module
        graph = graph_module.graph
        for node in graph.nodes:
            modified = propagate_arithmetic_domain(node) or modified

        modified = graph.eliminate_dead_code() or modified
        graph.lint()
        graph_module.recompile()
        return PassResult(modified)
