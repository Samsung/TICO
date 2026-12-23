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

import copy
import operator
import os
from typing import Any, Dict, Optional, Tuple

import torch
from torch.export import export, ExportedProgram

from tico.config import CompileConfigBase, get_default_config
from tico.passes.cast_aten_where_arg_type import CastATenWhereArgType
from tico.passes.cast_clamp_mixed_type_args import CastClampMixedTypeArgs
from tico.passes.cast_mixed_type_args import CastMixedTypeArgs
from tico.passes.const_prop_pass import ConstPropPass
from tico.passes.convert_conv1d_to_conv2d import ConvertConv1dToConv2d
from tico.passes.convert_conv3d_to_conv2d import ConvertConv3dToConv2d
from tico.passes.convert_expand_to_slice_cat import ConvertExpandToSliceCat
from tico.passes.convert_gather_to_gather_nd import ConvertGatherToGatherNd
from tico.passes.convert_layout_op_to_reshape import ConvertLayoutOpToReshape
from tico.passes.convert_matmul_to_linear import ConvertMatmulToLinear
from tico.passes.convert_repeat_to_expand_copy import ConvertRepeatToExpandCopy
from tico.passes.convert_sym_size_to_circle_shape import ConvertSymSizeToCircleShape
from tico.passes.convert_to_relu6 import ConvertToReLU6
from tico.passes.decompose_addmm import DecomposeAddmm
from tico.passes.decompose_batch_norm import DecomposeBatchNorm
from tico.passes.decompose_fake_quantize import DecomposeFakeQuantize
from tico.passes.decompose_fake_quantize_tensor_qparams import (
    DecomposeFakeQuantizeTensorQParams,
)
from tico.passes.decompose_group_norm import DecomposeGroupNorm
from tico.passes.decompose_grouped_conv2d import DecomposeGroupedConv2d
from tico.passes.decompose_slice_scatter import DecomposeSliceScatter
from tico.passes.eliminate_rank_round_trip_region import EliminateRankRoundTripRegion
from tico.passes.extract_dtype_kwargs import ExtractDtypeKwargsPass
from tico.passes.fill_meta_val import FillMetaVal
from tico.passes.fuse_leading_unsqueeze_reshape import FuseLeadingUnsqueezeReshape
from tico.passes.fuse_redundant_reshape_to_mean import FuseRedundantReshapeToMean
from tico.passes.legalize_causal_mask_value import LegalizeCausalMaskValue
from tico.passes.legalize_predefined_layout_operators import (
    LegalizePreDefinedLayoutOperators,
)
from tico.passes.lower_copy import LowerCopy
from tico.passes.lower_multi_index_to_gather_nd import LowerMultiIndexToGatherNd
from tico.passes.lower_pow2_to_mul import LowerPow2ToMul
from tico.passes.lower_to_resize_nearest_neighbor import LowerToResizeNearestNeighbor
from tico.passes.lower_to_slice import passes as LowerToSlicePasses
from tico.passes.merge_consecutive_cat import MergeConsecutiveCat
from tico.passes.remove_empty_cat_inputs import RemoveEmptyCatInputs
from tico.passes.remove_nop import RemoveNop
from tico.passes.remove_redundant_assert_nodes import RemoveRedundantAssertionNodes
from tico.passes.remove_redundant_expand import RemoveRedundantExpand
from tico.passes.remove_redundant_permute import passes as RemoveRedundantPermutePasses
from tico.passes.remove_redundant_reshape import passes as RemoveRedundantViewPasses
from tico.passes.remove_redundant_slice import RemoveRedundantSlice
from tico.passes.remove_redundant_to_copy import RemoveRedundantToCopy
from tico.passes.remove_scatter_readback import RemoveScatterReadback
from tico.passes.remove_unused_placeholder import RemoveUnusedPlaceholder
from tico.passes.restore_linear import RestoreLinear
from tico.passes.segment_index_select import SegmentIndexSelectConst
from tico.quantization.passes.fold_quant_ops import FoldQuantOps
from tico.quantization.passes.insert_quantize_on_dtype_mismatch import (
    InsertQuantizeOnDtypeMismatch,
)
from tico.quantization.passes.legalize_mx_affine_domains import LegalizeMxAffineDomains
from tico.quantization.passes.legalize_quantized_clamp import LegalizeQuantizedClamp
from tico.quantization.passes.move_affine_quantize_before_layout import (
    MoveAffineQuantizeBeforeLayout,
)
from tico.quantization.passes.preserve_embedding_quantization import (
    PreserveEmbeddingQuantization,
)
from tico.quantization.passes.propagate_qparam_backward import PropagateQParamBackward
from tico.quantization.passes.propagate_qparam_forward import PropagateQParamForward
from tico.quantization.passes.qparam_safe_const_prop import QParamSafeConstPropPass
from tico.quantization.passes.quantize_bias import QuantizeBias
from tico.quantization.passes.remove_weight_dequant_op import RemoveWeightDequantOp
from tico.quantization.wrapq.utils.check_missing_qparam import check_missing_qparam
from tico.serialize.circle_serializer import build_circle_bytes, build_circle_model
from tico.serialize.operators.node_visitor import get_support_targets
from tico.utils import logging
from tico.utils.errors import NotYetSupportedError
from tico.utils.graph import save_fx_graph_as_png
from tico.utils.model import CircleModel
from tico.utils.passes import PassBase, PassManager
from tico.utils.trace_decorators import (
    trace_const_diff_on_func,
    trace_graph_diff_on_func,
)
from tico.utils.utils import has_quantization_ops, SuppressWarning

# Bound the final inline pack for explicit file conversion. The bytes APIs and
# ordinary Circle document saves retain their existing layout budgets.
_FILE_OUTPUT_INLINE_BUDGET = 64 << 20


@trace_const_diff_on_func
@trace_graph_diff_on_func
def traced_run_decompositions(exported_program: ExportedProgram):
    """
    Let's preserve convolution operators.
    `run_decompositions()` converts all Conv-related Ops to generic `aten.convolution`.
    But, we should re-convert them to specific circle ops such as CircleConv2D, TransposeConv, etc.
    Therefore, we do not decompose Conv-related Ops and convert them directly to circle ops.
    """

    def run_decompositions_v25(ep: ExportedProgram):
        _preserve_ops = (
            torch.ops.aten.conv2d.default,
            torch.ops.aten.conv2d.padding,
            torch.ops.aten.conv1d.default,
            torch.ops.aten.conv1d.padding,
            torch.ops.aten.conv3d.default,
            torch.ops.aten.conv3d.padding,
            torch.ops.aten.conv_transpose2d.input,
            torch.ops.aten.elu.default,
            torch.ops.aten.instance_norm.default,
            torch.ops.aten._safe_softmax.default,
            torch.ops.aten.relu6.default,  # Do not decompose to hardtanh
            torch.ops.aten.prelu.default,
            torch.ops.aten.linear.default,
            torch.ops.aten.upsample_nearest2d.vec,
            torch.ops.aten.rms_norm.default,
        )
        ep = ep.run_decompositions(_preserve_ops=_preserve_ops)

        return ep

    def run_decompositions(ep: ExportedProgram):
        _decomp_table = torch.export.default_decompositions()  # type: ignore[attr-defined]
        _preserve_ops = (
            torch.ops.aten.conv2d.default,
            torch.ops.aten.conv2d.padding,
            torch.ops.aten.conv1d.default,
            torch.ops.aten.conv1d.padding,
            torch.ops.aten.conv3d.default,
            torch.ops.aten.conv3d.padding,
            torch.ops.aten.conv_transpose2d.input,
            torch.ops.aten.elu.default,
            torch.ops.aten.instance_norm.default,
            torch.ops.aten._safe_softmax.default,
            torch.ops.aten.relu6.default,  # Do not decompose to hardtanh
            torch.ops.aten.prelu.default,
            torch.ops.aten.linear.default,
            torch.ops.aten.upsample_nearest2d.vec,
            torch.ops.aten.rms_norm.default,
        )
        for op in _preserve_ops:
            if op in _decomp_table:
                del _decomp_table[op]

        # Functionalization introduces select_scatter, whose default lowering
        # to where would obscure the relationship with the following select.
        select_scatter = torch.ops.aten.select_scatter.default
        select_rule = _decomp_table.pop(select_scatter, None)
        with SuppressWarning(FutureWarning, ".*LeafSpec"):
            ep = ep.run_decompositions(decomp_table=_decomp_table)
            if any(
                n.target in (torch.ops.aten.slice_scatter.default, select_scatter)
                for n in ep.graph.nodes
            ):
                # Expose the final cast/broadcast layout before forwarding
                # reads. Re-export can also wrap an input update in copy.
                PassManager(
                    [LowerCopy(scatter_only=True), RemoveScatterReadback()]
                ).run(ep)
            if select_rule is not None and any(
                node.target == select_scatter for node in ep.graph.nodes
            ):
                _decomp_table[select_scatter] = select_rule
                ep = ep.run_decompositions(decomp_table=_decomp_table)
        return ep

    if torch.__version__.startswith("2.5"):
        return run_decompositions_v25(exported_program)
    elif (
        torch.__version__.startswith("2.6")
        or torch.__version__.startswith("2.7")
        or torch.__version__.startswith("2.8")
        or torch.__version__.startswith("2.9")
        or torch.__version__.startswith("2.10")
        or torch.__version__.startswith("2.11")
        or torch.__version__.startswith("2.12")
        or torch.__version__.startswith("2.13")
        or torch.__version__.startswith("2.14")
        or torch.__version__.startswith("2.15")
        or torch.__version__.startswith("2.16")
    ):
        return run_decompositions(exported_program)
    else:
        raise RuntimeError(f"Unsupported PyTorch version: {torch.__version__}")


def check_unsupported_target(exported_program: ExportedProgram):
    logger = logging.getLogger(__name__)

    supported_target = list(get_support_targets())
    # Ignore `getitem` since it is no-op for multiple outputs.
    supported_target.append(operator.getitem)
    unsupported = []
    for n in exported_program.graph.nodes:
        if n.op != "call_function":
            continue
        if n.target not in supported_target:
            unsupported.append(n)

    if unsupported:
        for node in unsupported:
            logger.error(
                f"NOT SUPPORTED OPERATOR\n\t(op) {node.target.__name__}\n\t(trace) {node.meta.get('stack_trace')}"
            )
        raise NotYetSupportedError("NOT SUPPORTED OPERATOR IN GRAPH MODULE")


def check_training_ops(exported_program: ExportedProgram):
    TRAINING_OPS = {
        torch.ops.aten.dropout.default,
        torch.ops.aten.native_dropout.default,
    }
    found = set()
    for node in exported_program.graph.nodes:
        if node.op == "call_function" and node.target in TRAINING_OPS:
            found.add(node.target)

    if found:
        raise RuntimeError(
            f"Detected training-mode ops {found}. Call `model.eval()` before export."
        )


def _prepare_exported_program(
    exported_program: ExportedProgram,
    config: Optional[CompileConfigBase] = None,
) -> ExportedProgram:
    if not config:
        config = get_default_config()

    assert isinstance(config, CompileConfigBase)

    logger = logging.getLogger(__name__)
    logger.debug("Input ExportedProgram (must be core aten)")
    logger.debug(exported_program)

    # PRE-EDGE PASSES
    #
    # Here are the passes that run before to_edge() conversion.
    # Let's decompose nodes that are not Aten Canonical, which can't be converted to the edge IR.
    decompose_quantize_op = PassManager(
        passes=[
            DecomposeFakeQuantize(),
            DecomposeFakeQuantizeTensorQParams(),
        ]
    )
    decompose_quantize_op.run(exported_program)

    # This pass should be run before 'RestoreLinear' and after 'decompose_quantize_op'.
    # TODO run pass regardless of the orders.
    with (
        SuppressWarning(UserWarning, ".*quantize_per_tensor"),
        SuppressWarning(
            UserWarning,
            ".*TF32 acceleration on top of oneDNN is available for Intel GPUs.*",
        ),
    ):
        # Warning details:
        #   ...site-packages/torch/_subclasses/functional_tensor.py:364
        #   UserWarning: At pre-dispatch tracing, we assume that any custom op marked with
        #     CompositeImplicitAutograd and have functional schema are safe to not decompose.
        exported_program = traced_run_decompositions(exported_program)

    if os.environ.get("TICO_GRAPH_DUMP"):
        save_fx_graph_as_png(exported_program, file_name="1_after_decompose")

    # TODO Distinguish legalize and optimize
    circle_legalize = PassManager(
        passes=[
            FillMetaVal(),
            ExtractDtypeKwargsPass(),
            RemoveNop(),
            LowerCopy(),
            ConvertGatherToGatherNd(),
            LowerMultiIndexToGatherNd(),
            ConvertSymSizeToCircleShape(),
            ConvertLayoutOpToReshape(),
            RestoreLinear(),
            ConvertToReLU6(),
            DecomposeAddmm(),
            DecomposeSliceScatter(),
            DecomposeGroupNorm(),
            DecomposeBatchNorm(),
            DecomposeGroupedConv2d(),
            CastATenWhereArgType(),
            ConvertRepeatToExpandCopy(),
            *RemoveRedundantPermutePasses(),
            RemoveRedundantAssertionNodes(),
            RemoveRedundantExpand(),
            RemoveRedundantSlice(),
            FuseRedundantReshapeToMean(),
            *RemoveRedundantViewPasses(),
            RemoveRedundantToCopy(),
            RemoveEmptyCatInputs(),
            MergeConsecutiveCat(),
            CastMixedTypeArgs(preserve_ep_invariant=True),
            ConstPropPass(),
            SegmentIndexSelectConst(),
            LegalizeCausalMaskValue(enabled=config.get("legalize_causal_mask_value")),
            ConvertExpandToSliceCat(enabled=config.get("convert_expand_to_slice_cat")),
            ConvertMatmulToLinear(
                enable_lhs_const=config.get("convert_lhs_const_mm_to_fc"),
                enable_rhs_const=config.get("convert_rhs_const_mm_to_fc"),
                enable_single_batch_lhs_const_bmm=config.get(
                    "convert_single_batch_lhs_const_bmm_to_fc"
                ),
            ),
            LowerToResizeNearestNeighbor(),
            LegalizePreDefinedLayoutOperators(),
            LowerPow2ToMul(),
            ConvertConv1dToConv2d(),
            ConvertConv3dToConv2d(),
            *LowerToSlicePasses(),
            FuseLeadingUnsqueezeReshape(),
            CastClampMixedTypeArgs(),
            EliminateRankRoundTripRegion(enabled=True),
        ]
    )
    circle_legalize.run(exported_program)

    # After this stage, ExportedProgram invariant is broken, i.e.,
    # graph can have a constant torch.tensor not lifted to a placeholder
    circle_legalize = PassManager(
        passes=[
            FillMetaVal(),
            CastMixedTypeArgs(preserve_ep_invariant=False),
        ]
    )
    circle_legalize.run(exported_program)

    if os.environ.get("TICO_GRAPH_DUMP"):
        save_fx_graph_as_png(exported_program, file_name="2_after_legalize")

    # TODO Give an option to enable quantiztion to user
    enable_quantization = has_quantization_ops(exported_program.graph)
    if enable_quantization:
        pre_fold_passes: list[PassBase] = []
        if config.get("preserve_embedding_quantization") is True:
            pre_fold_passes.append(PreserveEmbeddingQuantization())
        # Commute explicit Q/DQ only after layout normalization and boundary
        # protection, before folding attempts to propagate MX blocks through views.
        if config.get("move_affine_quantize_before_layout") is True:
            pre_fold_passes.append(MoveAffineQuantizeBeforeLayout())
        # Additional native rounding is an opt-in policy. Keep Q/DQ provenance
        # for executable reference semantics, and select activation before bias.
        if config.get("legalize_mx_affine_domains") is True:
            pre_fold_passes.append(LegalizeMxAffineDomains())
        # Complete Q/DQ rewrites before entering the folded representation.
        # Each manager retains RESTART within its phase. A downstream change
        # (e.g. Clamp legalization) must never re-enter pre-fold legalization.
        PassManager(passes=pre_fold_passes).run(exported_program)
        quantize_graph = PassManager(
            passes=[
                FoldQuantOps(),
                RemoveWeightDequantOp(),
                PropagateQParamForward(),
                PropagateQParamBackward(),
                LegalizeQuantizedClamp(),
                QParamSafeConstPropPass(),
                QuantizeBias(),
                RemoveUnusedPlaceholder(),
                InsertQuantizeOnDtypeMismatch(),
            ]
        )
        quantize_graph.run(exported_program)

        # For `torch.ops.aten.split_with_sizes`, the qparam is attached to the corresponding `getitem` nodes.
        check_missing_qparam(
            exported_program,
            strict=False,
            ignore_targets={torch.ops.aten.split_with_sizes.default},
        )

    if os.environ.get("TICO_GRAPH_DUMP"):
        save_fx_graph_as_png(exported_program, file_name="3_after_quantfold")

    logger.debug("Output ExportedProgram")
    logger.debug(exported_program)

    check_unsupported_target(exported_program)
    check_training_ops(exported_program)
    return exported_program


def convert_exported_module_to_circle(
    exported_program: ExportedProgram,
    config: Optional[CompileConfigBase] = None,
) -> bytes:
    if not config:
        config = get_default_config()
    assert isinstance(config, CompileConfigBase)
    exported_program = _prepare_exported_program(exported_program, config)
    logger = logging.getLogger(__name__)
    circle_program = build_circle_bytes(exported_program, config)

    # Keep build_circle_bytes() and CircleModel.save() serialization-only.
    # Bytes-returning entry points optimize after serialization; file output reuses
    # the same O1 document pipeline before final packing.
    if config.get("circle_optimize") is not False:
        from tico.circle.export import optimize_for_export

        circle_program = optimize_for_export(
            circle_program,
            logger=logger,
            dump_directory="." if os.environ.get("TICO_GRAPH_DUMP") else None,
        )

    return circle_program


def convert(
    mod: torch.nn.Module,
    args: Tuple[Any, ...],
    kwargs: Optional[Dict[str, Any]] = None,
    dynamic_shapes: Optional[dict] = None,
    strict: bool = True,
    config: CompileConfigBase = get_default_config(),
) -> CircleModel:
    if hasattr(mod, "training") and mod.training:
        logger = logging.getLogger(__name__)
        logger.fatal(
            "Your model is in TRAINING MODE. PLEASE CHECK IF YOU FORGOT `model.eval()`."
        )

    with torch.no_grad():
        exported_program = export(
            mod, args, kwargs, dynamic_shapes=dynamic_shapes, strict=strict
        )

    with SuppressWarning(FutureWarning, ".*LeafSpec"):
        circle_binary = convert_exported_module_to_circle(
            exported_program, config=config
        )

    return CircleModel(circle_binary)


def _copy_for_conversion(ep: ExportedProgram) -> ExportedProgram:
    # Fake-quant lowering edits the graph before run_decompositions, which
    # can also share constant bindings with later passes. Isolate both while
    # borrowing tensor storage and the (potentially large) example inputs.
    with SuppressWarning(FutureWarning, ".*LeafSpec"):
        return copy.deepcopy(
            ep,
            memo={
                id(ep.state_dict): ep.state_dict.copy(),
                id(ep.constants): ep.constants.copy(),
                id(ep.example_inputs): ep.example_inputs,
            },
        )


def convert_from_exported_program(
    exported_program: ExportedProgram,
    config: CompileConfigBase = get_default_config(),
) -> CircleModel:
    circle_binary = convert_exported_module_to_circle(
        _copy_for_conversion(exported_program), config=config
    )

    return CircleModel(circle_binary)


def convert_from_pt2(
    pt2_path: str | os.PathLike, config: CompileConfigBase = get_default_config()
) -> CircleModel:
    exported_program = torch.export.load(pt2_path)
    circle_binary = convert_exported_module_to_circle(exported_program, config=config)

    return CircleModel(circle_binary)


def convert_to_file(
    mod: torch.nn.Module,
    args: Tuple[Any, ...],
    output_path: str | os.PathLike[str],
    kwargs: Optional[Dict[str, Any]] = None,
    dynamic_shapes: Optional[dict] = None,
    strict: bool = True,
    config: CompileConfigBase = get_default_config(),
) -> None:
    """Convert directly to a file without creating complete Circle bytes.

    Uses the same export, legalization, and configured Circle O1 passes as
    :func:`convert`. The output is saved atomically after successful conversion.
    Source tensors and conversion/pass intermediates still require memory.
    """
    if hasattr(mod, "training") and mod.training:
        logger = logging.getLogger(__name__)
        logger.fatal(
            "Your model is in TRAINING MODE. PLEASE CHECK IF YOU FORGOT `model.eval()`."
        )

    with torch.no_grad():
        exported_program = export(
            mod, args, kwargs, dynamic_shapes=dynamic_shapes, strict=strict
        )
    with SuppressWarning(FutureWarning, ".*LeafSpec"):
        _convert_exported_module_to_file(exported_program, output_path, config)


def convert_from_exported_program_to_file(
    exported_program: ExportedProgram,
    output_path: str | os.PathLike[str],
    config: Optional[CompileConfigBase] = None,
) -> None:
    """Convert an ExportedProgram to a file, retaining no complete binary.

    Constants are borrowed during this call; do not mutate the program or its
    tensor storage concurrently. Failures propagate and preserve existing output.
    """
    _convert_exported_module_to_file(
        _copy_for_conversion(exported_program), output_path, config
    )


def _convert_exported_module_to_file(
    exported_program: ExportedProgram,
    output_path: str | os.PathLike[str],
    config: Optional[CompileConfigBase],
) -> None:
    from tico.circle.document import CircleDocument
    from tico.circle.export import optimize_document_for_export
    from tico.circle.io import save_model

    if not config:
        config = get_default_config()
    assert isinstance(config, CompileConfigBase)
    exported_program = _prepare_exported_program(exported_program, config)
    document = CircleDocument(build_circle_model(exported_program, config))
    if config.get("circle_optimize") is not False:
        optimize_document_for_export(
            document,
            logger=logging.getLogger(__name__),
            dump_directory="." if os.environ.get("TICO_GRAPH_DUMP") else None,
        )
    save_model(document.model, output_path, inline_budget=_FILE_OUTPUT_INLINE_BUDGET)


def convert_from_pt2_to_file(
    pt2_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    config: Optional[CompileConfigBase] = None,
) -> None:
    """Load a saved ExportedProgram and convert directly to an atomic file."""
    exported_program = torch.export.load(pt2_path)
    _convert_exported_module_to_file(exported_program, output_path, config)
