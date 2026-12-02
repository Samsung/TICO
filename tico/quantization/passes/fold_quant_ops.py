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

from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import torch.fx

import copy
import math
import operator

import torch
from torch._export.utils import is_buffer, is_lifted_tensor_constant
from torch.export import ExportedProgram

from tico.quantization.passes.mx_qparam import remap_mx_qparam
from tico.quantization.passes.preserve_embedding_quantization import (
    EXPLICIT_EMBEDDING,
    FLOAT_EMBEDDING,
)
from tico.quantization.passes.remove_weight_dequant_op import get_constant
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
    DequantizePerChannelArgs,
    DequantizePerTensorArgs,
    PermuteArgs,
    QuantizePerTensorArgs,
    SliceArgs,
)

_QPARAM_PRESERVING_VIEW_TARGETS = frozenset(
    {
        torch.ops.aten.permute.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.slice.Tensor,
        torch.ops.aten.expand.default,
    }
)

# Logical affine dtypes a per-channel activation observer can emit through the
# current decomposition, mapped to the storage dtype carried by the exported
# Q/DQ pair. Sub-byte widths (uint4/int4) intentionally stay unfolded: their
# conversion support is owned by the uint4 activation work.
_PER_CHANNEL_STORAGE_DTYPES = {
    "uint8": torch.uint8,
    "int8": torch.int8,
    "int16": torch.int16,
}

_AFFINE_AXIS_REMAPPABLE_TARGETS = frozenset(
    {
        torch.ops.aten.permute.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.slice.Tensor,
        torch.ops.aten.expand.default,
        torch.ops.aten.constant_pad_nd.default,
    }
)


def _is_static_dim(size: object) -> bool:
    return type(size) is int


def _schema_argument_values(node: torch.fx.Node) -> tuple:
    """Read schema arguments with defaults without changing node storage."""
    schema = getattr(node.target, "_schema")
    return tuple(
        (
            node.args[index]
            if index < len(node.args)
            else node.kwargs.get(arg.name, arg.default_value)
        )
        for index, arg in enumerate(schema.arguments)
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
    sources are propagated only when every view admits an exact axis remap
    (see ``_remap_affine_qparam``); otherwise nothing is seeded.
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
    is_mx_source = is_mx_dtype(source_qparam.dtype)
    per_channel_affine = (
        not is_mx_source and source_qparam.quantized_dimension is not None
    )
    if not is_mx_source:
        for view in chain:
            if view.target == torch.ops.aten.constant_pad_nd.default:
                value = view.kwargs.get(
                    "value", view.args[2] if len(view.args) > 2 else 0
                )
                if value != 0:
                    return False

    seeded: list[tuple[torch.fx.Node, QuantParam]] = []
    running = source_qparam
    for view in reversed(chain):
        if is_mx_source:
            mapped = remap_mx_qparam(running, view)
            assert mapped is not None
            running = mapped
        elif per_channel_affine:
            mapped = _remap_affine_qparam(running, view)
            if mapped is None:
                # The axis cannot be tracked through this view. Leave the
                # whole chain unseeded so the caller can refuse the fold.
                return False
            running = mapped
        seeded.append((view, running))

    for view, view_qparam in seeded:
        view.meta[QPARAM_KEY] = copy.deepcopy(view_qparam)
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


def _remap_affine_qparam(
    qparam: QuantParam, view: torch.fx.Node
) -> Optional[QuantParam]:
    """
    Remap an affine per-channel qparam forward through one static view op.

    The channel vector must stay intact: its length has to equal the channel
    axis extent of both the view input and the view output. Slicing or
    padding the channel axis and reshapes that move channel boundaries
    return ``None`` so the caller leaves the pair unfolded.
    """
    axis = qparam.quantized_dimension
    channel_len = len(qparam.scale or [])
    if axis is None or channel_len == 0:
        return None
    if not isinstance(view.args[0], torch.fx.Node):
        return None
    src_shape = getattr(view.args[0].meta.get("val"), "shape", None)
    dst_shape = getattr(view.meta.get("val"), "shape", None)
    if src_shape is None or dst_shape is None:
        return None
    src_shape = tuple(src_shape)
    dst_shape = tuple(dst_shape)
    rank = len(src_shape)
    if not -rank <= axis < rank:
        return None
    axis = axis % rank
    if not _is_static_dim(src_shape[axis]) or src_shape[axis] != channel_len:
        return None

    new_axis: Optional[int] = None
    if view.target == torch.ops.aten.permute.default:
        dims = PermuteArgs(*view.args, **view.kwargs).dims  # type: ignore[arg-type]
        if len(dims) != rank or len(set(d % rank for d in dims)) != rank:
            return None
        new_axis = list(d % rank for d in dims).index(axis)
    elif view.target == torch.ops.aten.reshape.default:
        # Accept only reshapes where the channel vector keeps both its extent
        # and its element-contiguous inner-block semantics (equal trailing
        # size), so channel boundaries cannot move.
        if not all(_is_static_dim(size) for size in src_shape + dst_shape):
            return None
        if math.prod(src_shape) != math.prod(dst_shape):
            return None
        trailing = math.prod(src_shape[axis + 1 :])
        for out_axis, size in enumerate(dst_shape):
            if size == channel_len and math.prod(dst_shape[out_axis + 1 :]) == trailing:
                new_axis = out_axis
                break
        if new_axis is None:
            return None
    elif view.target == torch.ops.aten.slice.Tensor:
        dim = SliceArgs(*view.args, **view.kwargs).dim % rank  # type: ignore[arg-type]
        # Slicing the channel axis changes its extent relative to the stored
        # channel vector; only other-axis slices keep the vector valid.
        if dim == axis:
            return None
        new_axis = axis
    elif view.target == torch.ops.aten.expand.default:
        if len(dst_shape) < rank:
            return None
        offset = len(dst_shape) - rank
        for src_dim, src_size in enumerate(src_shape):
            dst_size = dst_shape[src_dim + offset]
            if src_size != 1 and src_size != dst_size:
                return None
        candidate = axis + offset
        # Expanding the channel axis from one entry would shrink the domain
        # to a single shared scale/zero point.
        if (
            not _is_static_dim(dst_shape[candidate])
            or dst_shape[candidate] != channel_len
        ):
            return None
        new_axis = candidate
    elif view.target == torch.ops.aten.constant_pad_nd.default:
        pads = view.args[1] if len(view.args) > 1 else view.kwargs.get("pad")
        value = view.kwargs.get("value", view.args[2] if len(view.args) > 2 else 0)
        if value != 0 or not isinstance(pads, (tuple, list)):
            return None
        pair = rank - 1 - axis
        if pair < len(pads) // 2 and (pads[2 * pair] != 0 or pads[2 * pair + 1] != 0):
            return None
        new_axis = axis
    else:
        return None

    if not _is_static_dim(dst_shape[new_axis]) or dst_shape[new_axis] != channel_len:
        return None
    result = copy.deepcopy(qparam)
    result.quantized_dimension = new_axis
    return result


def _view_chain_existing_domain(node: torch.fx.Node) -> bool:
    """
    Return True if a single-input view chain starting at ``node`` already
    carries a quantization domain (per-tensor, per-channel or MX) that the
    fold could not inherit or remap.
    """
    current: torch.fx.Node = node
    while QPARAM_KEY not in current.meta:
        if current.op != "call_function":
            return False
        if current.target not in _QPARAM_PRESERVING_VIEW_TARGETS | {
            torch.ops.aten.constant_pad_nd.default
        }:
            return False
        if len(current.args) == 0 or not isinstance(current.args[0], torch.fx.Node):
            return False
        current = current.args[0]
    return True


def _read_foldable_constant(
    exported_program: ExportedProgram, node: torch.fx.Node
) -> Optional[torch.Tensor]:
    if not (
        node.name in exported_program.constants
        or is_buffer(exported_program, node)
        or is_lifted_tensor_constant(exported_program, node)
    ):
        return None
    return get_constant(exported_program, node)


def _fold_per_channel_dq(
    exported_program: ExportedProgram,
    dq: torch.fx.Node,
    logger,
    warned: set,
) -> None:
    """
    Fold one adjacent ``quantize_per_channel`` -> ``dequantize_per_channel``
    pair into the producer's qparams. The pair stays unfolded whenever the
    fold would require a per-channel requantization or an unsafe axis remap,
    because per-channel requantization has no serializable form.
    """
    q = dq.args[0]
    if not isinstance(q, torch.fx.Node) or q.op != "call_function":
        return
    if q.target != torch.ops.quantized_decomposed.quantize_per_channel.default:
        return
    # Embedding output must keep its explicit or floating point semantics.
    if any(
        node.meta.get(EXPLICIT_EMBEDDING) or node.meta.get(FLOAT_EMBEDDING)
        for node in (dq, q)
    ):
        return

    # Validate the DQ with the shared wrapper, then read both ops by schema
    # position so defaults on either side are compared consistently.
    DequantizePerChannelArgs(*dq.args, **dq.kwargs)  # type: ignore[arg-type]
    dq_values = _schema_argument_values(dq)
    q_values = _schema_argument_values(q)
    # dq_values: (input, scales, zero_points, axis, quant_min, quant_max,
    #             dtype, out_dtype); out_dtype must stay at its default.
    if len(dq_values) != 8 or dq_values[7] is not None:
        return
    op, scales_node, zeros_node, axis, quant_min, quant_max, dtype = q_values
    if dq_values[0] is not q or dq_values[1:7] != q_values[1:7]:
        return
    if not isinstance(op, torch.fx.Node):
        return
    if op.meta.get(EXPLICIT_EMBEDDING) or op.meta.get(FLOAT_EMBEDDING):
        return

    # Every Q consumer must be a matching DQ; otherwise erasing Q would
    # change the integer domain observed by another branch.
    for user in q.users:
        if (
            user.op != "call_function"
            or user.target
            != torch.ops.quantized_decomposed.dequantize_per_channel.default
        ):
            return
        if _schema_argument_values(user)[1:7] != q_values[1:7]:
            return

    # Accept only the affine widths whose Circle storage dtype equals the
    # exported Q/DQ dtype. A DQ whose declared dtype differs from the range
    # cannot be represented by a single Circle tensor type; leave it to the
    # dtype-mismatch legalization pass instead of guessing a cast.
    try:
        logical_dtype = get_quant_dtype(quant_min, quant_max)
    except ValueError:
        return
    if logical_dtype not in _PER_CHANNEL_STORAGE_DTYPES:
        return
    if dtype != _PER_CHANNEL_STORAGE_DTYPES[logical_dtype]:
        return

    scales_tensor = _read_foldable_constant(exported_program, scales_node)
    zeros_tensor = _read_foldable_constant(exported_program, zeros_node)
    if scales_tensor is None or zeros_tensor is None:
        return
    if scales_tensor.ndim != 1 or zeros_tensor.ndim != 1:
        return
    if not scales_tensor.dtype.is_floating_point:
        return
    scale_list = [float(value) for value in scales_tensor.tolist()]
    if not all(math.isfinite(value) and value > 0 for value in scale_list):
        return
    zeros_values = zeros_tensor.tolist()
    if zeros_tensor.dtype.is_floating_point:
        if not all(float(value).is_integer() for value in zeros_values):
            return
        zero_list = [int(value) for value in zeros_values]
    elif zeros_tensor.dtype.is_signed or zeros_tensor.dtype == torch.uint8:
        zero_list = [int(value) for value in zeros_values]
    else:
        return
    if not all(quant_min <= value <= quant_max for value in zero_list):
        return

    shape = getattr(op.meta.get("val"), "shape", None)
    if shape is None:
        return
    rank = len(shape)
    if not -rank <= axis < rank:
        return
    norm_axis = axis % rank
    channel_len = shape[norm_axis]
    if (
        not _is_static_dim(channel_len)
        or channel_len != len(scale_list)
        or channel_len != len(zero_list)
    ):
        return

    # Seed this node and its upstream views when an existing producer domain
    # can be tracked through them. This must run before matching so a folded
    # producer already holding the same domain is recognized downstream.
    _inherit_qparam_from_view_chain(op)

    def _warn_once(target: torch.fx.Node) -> None:
        key = (target.name, norm_axis)
        if key in warned:
            return
        warned.add(key)
        logger.warning(
            f"Folded a per-channel activation qparam into '{target.name}' "
            f"(axis={norm_axis}, dtype={logical_dtype}). Per-channel "
            "activation qparams may not be supported by all Circle "
            "operators or backends."
        )

    existing = op.meta.get(QPARAM_KEY)
    if existing is None:
        if _view_chain_existing_domain(op):
            # A domain exists somewhere in the view chain but could not be
            # remapped; folding here would silently replace it.
            return
        op.meta[QPARAM_KEY] = QuantParam(
            scale=scale_list,
            zero_point=zero_list,
            quantized_dimension=norm_axis,
            dtype=logical_dtype,
        )
        dq.replace_all_uses_with(op, propagate_meta=False)
        _warn_once(op)
        return

    # The producer is already quantized. Removing the DQ requires an exact
    # match: scale/zero-point equality already forces the same dtype, axis,
    # and channel count, while any different grid would be a per-channel
    # requantization, which cannot be serialized.
    if (
        existing.dtype == logical_dtype
        and existing.quantized_dimension == norm_axis
        and existing.scale == scale_list
        and existing.zero_point == zero_list
    ):
        dq.replace_all_uses_with(op, propagate_meta=False)
        _warn_once(op)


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
    MX keeps an explicit Q after a layout without a proven source domain,
    since shared-exponent grouping must be validated before propagation.

    For affine per-channel, the adjacent pair is (quantize_per_channel,
    dequantize_per_channel). The producer receives the pair's scale, zero
    point, and channel axis. Any producer domain inherited through a view
    chain must match the DQ exactly after the axis remap; otherwise the pair
    stays unfolded, since Circle cannot express a per-channel requantization.
    """

    def __init__(self):
        super().__init__()

    def call(self, exported_program: ExportedProgram) -> PassResult:
        logger = logging.getLogger(__name__)
        # Deduplicate backend-support warnings across folds in this run.
        warned: set = set()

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
                == torch.ops.quantized_decomposed.dequantize_per_channel.default
            ):
                _fold_per_channel_dq(exported_program, dq, logger, warned)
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
