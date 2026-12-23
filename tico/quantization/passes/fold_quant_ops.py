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
import operator

import torch
from torch.export import ExportedProgram

from tico.passes.remove_scatter_readback import READBACK_QUANTIZE
from tico.quantization.passes.mx_qparam import remap_mx_qparam
from tico.quantization.passes.preserve_embedding_quantization import (
    EXPLICIT_EMBEDDING,
    FLOAT_EMBEDDING,
)
from tico.serialize.quant_param import QPARAM_KEY, QuantParam
from tico.utils import logging
from tico.utils.mx.dtypes import (
    assert_supported_mx_export_options,
    is_mx_dtype,
    mx_dtype_from_elem_format,
    normalize_mx_axis,
    normalize_mx_elem_format,
)
from tico.utils.passes import PassBase, PassResult
from tico.utils.trace_decorators import trace_graph_diff_on_pass
from tico.utils.utils import get_quant_dtype
from tico.utils.validate_args_kwargs import (
    DequantizePerTensorArgs,
    QuantizePerTensorArgs,
)

_QPARAM_PRESERVING_VIEW_TARGETS = frozenset(
    {
        torch.ops.aten.permute.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.slice.Tensor,
        torch.ops.aten.expand.default,
    }
)


def _inherit_qparam_from_view_chain(node: torch.fx.Node) -> bool:
    """Seed a view chain with its source's affine or remapped MX domain.

    ``FoldQuantOps`` runs before ``PropagateQParamForward``.  A
    requantization after a slice/view chain must therefore discover
    the already-folded producer qparams by walking through the view
    chain, including zero padding and concatenations whose inputs share one
    domain. Otherwise the target Q-DQ pair can be folded into a layout output
    and the required Quantize operation disappears.

    MX views must preserve the shared-exponent blocks. Affine per-channel
    propagation is not handled here.
    """
    if QPARAM_KEY in node.meta:
        return False

    chain: list[torch.fx.Node] = []
    current = node
    while QPARAM_KEY not in current.meta:
        if current.op != "call_function":
            return False
        if current.target == torch.ops.aten.cat.default:
            inputs = current.args[0]
            if not isinstance(inputs, (list, tuple)) or not inputs:
                return False
            sources: list[torch.fx.Node] = []
            for source in inputs:
                if not isinstance(source, torch.fx.Node):
                    return False
                sources.append(source)
            for source in sources:
                _inherit_qparam_from_view_chain(source)
            qparams = [source.meta.get(QPARAM_KEY) for source in sources]
            first_qparam = qparams[0]
            if first_qparam is None or any(qparam is None for qparam in qparams):
                return False
            if is_mx_dtype(first_qparam.dtype):
                current.meta[QPARAM_KEY] = remap_mx_qparam(first_qparam, current)
            else:
                if first_qparam.quantized_dimension is not None or any(
                    qparam != first_qparam for qparam in qparams[1:]
                ):
                    return False
                current.meta[QPARAM_KEY] = copy.deepcopy(first_qparam)
            break
        if current.target == operator.getitem:
            split = current.args[0]
            if (
                not isinstance(split, torch.fx.Node)
                or split.target != torch.ops.aten.split_with_sizes.default
            ):
                return False
            source = split.args[0]
        elif current.target in _QPARAM_PRESERVING_VIEW_TARGETS or current.target == (
            torch.ops.aten.constant_pad_nd.default
        ):
            source = current.args[0]
        else:
            return False
        if not isinstance(source, torch.fx.Node):
            return False
        chain.append(current)
        current = source

    source_qparam: QuantParam = current.meta[QPARAM_KEY]
    if source_qparam.quantized_dimension is not None and not is_mx_dtype(
        source_qparam.dtype
    ):
        return False
    if not is_mx_dtype(source_qparam.dtype):
        for view in chain:
            if view.target == torch.ops.aten.constant_pad_nd.default:
                value = view.kwargs.get(
                    "value", view.args[2] if len(view.args) > 2 else 0
                )
                if value != 0:
                    return False

    for view in reversed(chain):
        if is_mx_dtype(source_qparam.dtype):
            mapped = remap_mx_qparam(source_qparam, view)
            assert mapped is not None
            source_qparam = mapped
        view.meta[QPARAM_KEY] = copy.deepcopy(source_qparam)
    return bool(chain)


def _mx_op_params(node) -> tuple[str, int, str, str]:
    """Return normalized MX quantization parameters from an FX custom op node."""
    assert len(node.args) >= 3
    elem_format = normalize_mx_elem_format(node.args[1])
    axis = node.args[2]
    source = node.args[0]
    assert isinstance(source, torch.fx.Node)
    # DecomposeFakeQuantize may not have refreshed the new Q node's value
    # metadata yet. Q/DQ preserve shape, so use the quantizer's real input.
    if node.target == torch.ops.circle_custom.dequantize_mx.default:
        source = source.args[0]
        assert isinstance(source, torch.fx.Node)
    axis = normalize_mx_axis(axis, source.meta["val"].ndim)
    shared_exp_method = node.kwargs.get(
        "shared_exp_method", node.args[3] if len(node.args) > 3 else "max"
    )
    round_mode = node.kwargs.get(
        "round", node.args[4] if len(node.args) > 4 else "nearest"
    )
    assert isinstance(shared_exp_method, str)
    assert isinstance(round_mode, str)
    return elem_format, axis, shared_exp_method, round_mode


def _mx_qparam_from_quant_node(q) -> QuantParam:
    """Build a QuantParam from a logical MX quantize node."""
    elem_format, axis, shared_exp_method, round_mode = _mx_op_params(q)
    assert_supported_mx_export_options(
        elem_format=elem_format,
        shared_exp_method=shared_exp_method,
        round=round_mode,
    )
    qparam = QuantParam()
    qparam.dtype = mx_dtype_from_elem_format(elem_format)
    qparam.quantized_dimension = axis
    return qparam


def _same_mx_qparam(lhs: QuantParam, rhs: QuantParam) -> bool:
    """Return True when two QuantParams describe the same MX quantization."""
    return (
        lhs.dtype == rhs.dtype
        and is_mx_dtype(lhs.dtype)
        and lhs.quantized_dimension == rhs.quantized_dimension
    )


def _fold_mx_qdq(dq: torch.fx.Node) -> None:
    """Fold an MX pair only after resolving its producer's existing domain."""
    q = dq.args[0]
    if not isinstance(q, torch.fx.Node):
        return
    if q.target != torch.ops.circle_custom.quantize_mx.default:
        return
    op = q.args[0]
    if not isinstance(op, torch.fx.Node):
        return
    if _mx_op_params(q) != _mx_op_params(dq):
        return

    _inherit_qparam_from_view_chain(op)
    qparam = _mx_qparam_from_quant_node(q)
    existing = op.meta.get(QPARAM_KEY)
    if existing is None:
        # Without a proven source domain, an MX layout output cannot adopt
        # qparams safely: its input may use different shared-exponent groups.
        layout_output = op.target in _QPARAM_PRESERVING_VIEW_TARGETS or op.target in {
            torch.ops.aten.cat.default,
            torch.ops.aten.constant_pad_nd.default,
            operator.getitem,
        }
        if layout_output:
            q.meta[QPARAM_KEY] = qparam
            dq.replace_all_uses_with(q, propagate_meta=False)
        else:
            op.meta[QPARAM_KEY] = qparam
            dq.replace_all_uses_with(op, propagate_meta=False)
    elif _same_mx_qparam(existing, qparam):
        dq.replace_all_uses_with(op, propagate_meta=False)
    else:
        # A different axis or element format requires an explicit QUANTIZE,
        # even when both sides use the same MX dtype.
        q.meta[QPARAM_KEY] = qparam
        dq.replace_all_uses_with(q, propagate_meta=False)


@trace_graph_diff_on_pass
class FoldQuantOps(PassBase):
    """
    This pass folds (Q - DQ) pattern to previous op. After quantization from torch, activation ops
     have (op - Q - DQ) pattern.

    To export quantized circle, this pass removes (Q - DQ) nodes and saves those quantization info
     to previous op's metadata.

    ────────────────────────────────────────────────────────────────
    BEFORE                             AFTER
    ────────────────────────────────────────────────────────────────
      op ─ Q ─ DQ ─ …                   op(meta[QPARAM])

      op ─ Q1 ─ DQ1 ─ Q2 ─ DQ2          op(meta[QPARAM]) ─ Q2
                 ▲                                          ▲
                 │ (Q1, DQ1 folded)                         │ (re-quantization kept)

      op ─ Q ─┬─ DQ0                    op(meta[QPARAM])
              ├─ DQ1                    (each DQ* folded, Q dropped when orphaned)
              └─ DQ2
    ────────────────────────────────────────────────────────────────

    Algorithm
    ---------
    1. Iterate over affine and MX Dequantize nodes in graph order, so mixed
       quantization boundaries see the preceding domain.
    2. For each DQ, verify it is driven by a Quantize node `q` and that
       `q` and `dq` share identical (scale, zero-point, dtype).
    3. Give `q` its destination QPARAM independently of its consumer count.
       It may survive because of another DQ or a direct integer consumer.
       a) If the producer op has **no** QPARAM, attach one, then replace
          *this* DQ's usages with the producer op.
       b) If the producer is already quantized with different affine qparams,
          including a different scale or zero point with the same dtype, this
          is a *re-quantization*: attach QPARAM to `q` and keep it, but still
          remove the DQ.
    4. After all replacements, run `graph.eliminate_dead_code()`.
       Any Quantize that became orphaned because *all* its DQs were folded
       is deleted automatically.

    Outside explicitly preserved CPU embedding islands, the first Q-DQ annotates
    a tensor domain, including non-target embedding outputs and shared producers. FX value dtypes are intermediate metadata, not the final
    quantized Circle ABI; no float input bridges are needed for these folds.

    Discover an existing source domain through slices, views, and same-domain
    concatenations before deciding whether a trailing Q is a requantization.
    A slice of a floating input cannot itself quantize its values. Keep
    the explicit Q after a slice without an inherited domain.
    MX keeps an explicit Q after a layout without a proven source domain,
    since shared-exponent grouping must be validated before propagation.
    """

    def __init__(self):
        super().__init__()

    def call(self, exported_program: ExportedProgram) -> PassResult:
        logger = logging.getLogger(__name__)

        graph_module = exported_program.graph_module
        graph: torch.fx.Graph = graph_module.graph
        for dq in graph.nodes:
            if dq.op != "call_function":
                continue
            if dq.target == torch.ops.circle_custom.dequantize_mx.default:
                _fold_mx_qdq(dq)
                continue
            if (
                dq.target
                != torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ):
                continue
            dq_args = DequantizePerTensorArgs(*dq.args, **dq.kwargs)

            q = dq_args.input
            if q.target != torch.ops.quantized_decomposed.quantize_per_tensor.default:
                continue
            q_args = QuantizePerTensorArgs(*q.args, **q.kwargs)  # type: ignore[arg-type]
            op = q_args.tensor

            # Check if Q and DQ have same quant param
            if q_args.scale != dq_args.scale:
                continue
            if q_args.zero_p != dq_args.zero_point:
                continue
            if q_args.dtype != dq_args.dtype:
                continue

            if dq.meta.get(EXPLICIT_EMBEDDING):
                for user in list(dq.users):
                    if not dq.meta.get(FLOAT_EMBEDDING) or not user.meta.get(
                        EXPLICIT_EMBEDDING
                    ):
                        user.replace_input_with(dq, q)
                continue

            _inherit_qparam_from_view_chain(op)

            qdq_dtype = get_quant_dtype(q_args.quant_min, q_args.quant_max)
            qparam = QuantParam(
                scale=[q_args.scale],
                zero_point=[q_args.zero_p],
                dtype=qdq_dtype,
            )
            # A matching DQ establishes the Q output's domain even when other
            # consumers keep Q alive after this DQ is folded. Each DQ is still
            # checked independently before rewiring its consumers.
            if QPARAM_KEY not in q.meta:
                q.meta[QPARAM_KEY] = qparam
            if QPARAM_KEY not in op.meta and (
                op.target in (torch.ops.aten.slice.Tensor, torch.ops.aten.copy.default)
                or q.meta.get("custom", {}).get(READBACK_QUANTIZE)
            ):
                # Slices and identity copies cannot quantize. After forwarding,
                # folding its first Q into the source would also round other
                # branches that consume the original float values.
                dq.replace_all_uses_with(q, propagate_meta=False)
                continue

            # ───────────────────────────────────────────
            # Case 1: op not yet quantized
            # ───────────────────────────────────────────
            if QPARAM_KEY not in op.meta:
                op.meta[QPARAM_KEY] = copy.deepcopy(qparam)

                if q.meta.get("_preserve_affine_clipping"):
                    # Native full-storage rounding followed by an explicit
                    # same-grid narrow clamp equals the original narrow Q.
                    # Keep the producer quantized: this is not a float fallback.
                    dq.replace_all_uses_with(q, propagate_meta=False)
                else:
                    dq.replace_all_uses_with(op, propagate_meta=False)

                logger.debug(f"{q.name} and {dq.name} are folded to {op.name}.")
            # ───────────────────────────────────────────
            # Case 2: op already quantized
            #        2.1 same domain → remove redundant Q-DQ
            #        2.2 different domain → keep Q as requantization
            # ───────────────────────────────────────────
            else:
                op_qparam: QuantParam = op.meta[QPARAM_KEY]
                same_qparams = (
                    op_qparam.dtype == qdq_dtype
                    and op_qparam.scale == [q_args.scale]
                    and op_qparam.zero_point == [q_args.zero_p]
                    and op_qparam.quantized_dimension is None
                )

                # A pre-fold adapter may carry narrower saturation than the
                # source despite identical affine scale/ZP. Keep its executable
                # clipping boundary; Circle lowers it to QUANTIZE + MAXIMUM.
                if q.meta.get("_preserve_affine_clipping"):
                    same_qparams = False

                if not same_qparams:
                    dq.replace_all_uses_with(q, propagate_meta=False)
                    logger.debug(
                        f"{dq.name} is folded as requantization " f"({q.name} is left)."
                    )
                else:
                    dq.replace_all_uses_with(op, propagate_meta=False)
                    logger.debug(f"Removed redundant {dq.name}")

        graph.eliminate_dead_code()
        graph.lint()
        graph_module.recompile()

        # Run only once.
        return PassResult(False)
