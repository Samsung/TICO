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

from tico.quantization.passes.preserve_embedding_quantization import FLOAT_EMBEDDING
from tico.serialize.quant_param import QPARAM_KEY
from tico.utils import logging
from tico.utils.errors import NotYetSupportedError
from tico.utils.mx.dtypes import is_mx_dtype
from tico.utils.passes import PassBase, PassResult
from tico.utils.trace_decorators import trace_graph_diff_on_pass
from tico.utils.validate_args_kwargs import NegArgs

_QPARAM_FALLBACK_UNARY_SCHEMA_NAMES = frozenset({"circle_custom::maxpool2d"})


def _is_qparam_fallback_unary_target(target: object) -> bool:
    """Return whether ``target`` uses input qparams only as a fallback.

    Custom operators are not guaranteed to be registered when ``tico`` imports
    this module. Inspecting an existing FX target's schema avoids resolving
    ``torch.ops.circle_custom.maxpool2d`` during module import.
    """
    schema = getattr(target, "_schema", None)
    return getattr(schema, "name", None) in _QPARAM_FALLBACK_UNARY_SCHEMA_NAMES


@trace_graph_diff_on_pass
class PropagateQParamForward(PassBase):
    """Fill missing domains for INT16 negation and custom max-pool outputs.

    Transport inference and conversions belong to ``ResolveTransportDomains``.
    These arithmetic fallbacks never overwrite an established output domain.
    """

    def __init__(self):
        super().__init__()

    def call(self, exported_program: ExportedProgram) -> PassResult:
        logger = logging.getLogger(__name__)
        modified = False

        def _propagate_qparam_if_possible(src: torch.fx.Node, dst: torch.fx.Node):
            nonlocal modified
            # A preserved CPU float tensor owns no integer quantization grid.
            if src.meta.get(FLOAT_EMBEDDING) or dst.meta.get(FLOAT_EMBEDDING):
                return
            if QPARAM_KEY not in src.meta:
                return
            if QPARAM_KEY in dst.meta:
                return

            src_qparam = src.meta[QPARAM_KEY]
            if is_mx_dtype(src_qparam.dtype):
                raise NotYetSupportedError(
                    f"Cannot infer an MX output domain for arithmetic fallback "
                    f"{dst.name} ({dst.target}); an explicit output quantizer is required."
                )

            dst.meta[QPARAM_KEY] = copy.deepcopy(src_qparam)
            modified = True

            logger.debug(f"{src.name}'s quantparam is propagated to {dst.name}.")

        graph_module = exported_program.graph_module
        graph: torch.fx.Graph = graph_module.graph
        for node in graph.nodes:
            if node.op != "call_function":
                continue
            if _is_qparam_fallback_unary_target(node.target):
                input_ = node.args[0]
                if isinstance(input_, torch.fx.Node) and QPARAM_KEY not in node.meta:
                    _propagate_qparam_if_possible(input_, node)
            elif node.target == torch.ops.aten.neg.default:
                neg_args = NegArgs(*node.args, **node.kwargs)

                if QPARAM_KEY not in neg_args.input.meta:
                    continue
                # Only support int16 for now
                if neg_args.input.meta[QPARAM_KEY].dtype != "int16":
                    continue

                _propagate_qparam_if_possible(neg_args.input, node)

        modified = graph.eliminate_dead_code() or modified
        graph.lint()
        graph_module.recompile()

        return PassResult(modified)
