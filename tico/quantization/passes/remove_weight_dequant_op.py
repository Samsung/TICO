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

from typing import Any, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import torch.fx
import torch
from torch._export.utils import (
    get_buffer,
    get_lifted_tensor_constant,
    is_buffer,
    is_lifted_tensor_constant,
)
from torch.export import ExportedProgram

from tico.quantization.passes.preserve_embedding_quantization import EXPLICIT_EMBEDDING
from tico.quantization.passes.transport_domains import constant_tensors, same_domain

from tico.serialize.quant_param import QPARAM_KEY, QuantParam, to_qparam_dtype
from tico.utils import logging
from tico.utils.errors import NotYetSupportedError
from tico.utils.passes import PassBase, PassResult
from tico.utils.trace_decorators import trace_graph_diff_on_pass
from tico.utils.utils import get_quant_dtype
from tico.utils.validate_args_kwargs import (
    DequantizePerChannelArgs,
    DequantizePerTensorArgs,
)


def _get_quantized_decomposed_default_op(op_name: str) -> Any | None:
    """Return a quantized_decomposed default op if it is registered.

    Quantized decomposed ops may not be registered when this module is imported.
    Therefore, all access to torch.ops.quantized_decomposed must be lazy.
    """
    try:
        namespace = torch.ops.quantized_decomposed
    except AttributeError:
        return None

    try:
        overload_packet = getattr(namespace, op_name)
    except AttributeError:
        return None

    try:
        return overload_packet.default
    except AttributeError:
        return None


def _get_dequantize_ops() -> tuple[Any, ...]:
    """Return registered quantized_decomposed dequantize ops."""
    return tuple(
        op
        for op in (
            _get_quantized_decomposed_default_op("dequantize_per_channel"),
            _get_quantized_decomposed_default_op("dequantize_per_tensor"),
        )
        if op is not None
    )


def get_constant(exported_program: ExportedProgram, node: torch.fx.Node):
    """Return constant tensor data represented by a placeholder node."""
    assert isinstance(node, torch.fx.Node)
    if node.name in exported_program.constants:
        return exported_program.constants[node.name]
    elif is_buffer(exported_program, node):
        return get_buffer(exported_program, node)
    elif is_lifted_tensor_constant(exported_program, node):
        return get_lifted_tensor_constant(exported_program, node)
    else:
        raise RuntimeError("NYI constant")


def infer_dtype(quant_min: int, quant_max: int, dtype: torch.dtype) -> str:
    """Infer the logical dtype from the declared quantization range.

    PyTorch stores sub-byte affine tensors in the nearest available integer
    storage type. For example, UINT4 values are represented by ``torch.uint8``.
    The logical dtype must therefore be derived from ``quant_min`` and
    ``quant_max`` rather than from the values that happen to be present in the
    tensor. Inspecting the observed values can incorrectly classify a UINT8
    tensor as UINT4 when all of its codes happen to fall in ``[0, 15]``.
    """
    logical_dtype = get_quant_dtype(quant_min, quant_max)
    storage_dtype = to_qparam_dtype(dtype)
    expected_storage_dtype = {
        "uint4": "uint8",
        "int4": "int8",
    }.get(logical_dtype, logical_dtype)

    if storage_dtype != expected_storage_dtype:
        raise RuntimeError(
            "Quantization range and storage dtype are inconsistent: "
            f"range=({quant_min}, {quant_max}), "
            f"logical_dtype={logical_dtype}, storage_dtype={storage_dtype}."
        )

    return logical_dtype


def _extract_dequantize_args(
    dq: torch.fx.Node,
) -> Optional[DequantizePerChannelArgs | DequantizePerTensorArgs]:
    """Extract typed arguments from a dequantize node."""
    dequantize_per_channel = _get_quantized_decomposed_default_op(
        "dequantize_per_channel"
    )
    dequantize_per_tensor = _get_quantized_decomposed_default_op(
        "dequantize_per_tensor"
    )
    args: tuple[Any, ...] = dq.args
    kwargs: dict[str, Any] = dict(dq.kwargs)
    if kwargs.pop("out_dtype", None) is not None:
        raise NotYetSupportedError(
            f"Weight Dequantize {dq.name}: explicit out_dtype is unsupported; "
            "its dtype conversion cannot be discarded during materialization."
        )

    if dequantize_per_channel is not None and dq.target == dequantize_per_channel:
        return DequantizePerChannelArgs(*args, **kwargs)

    if dequantize_per_tensor is not None and dq.target == dequantize_per_tensor:
        return DequantizePerTensorArgs(*args, **kwargs)

    return None


def _build_quant_param(
    exported_program: ExportedProgram,
    dq: torch.fx.Node,
    dq_args: DequantizePerChannelArgs | DequantizePerTensorArgs,
    storage_dtype: torch.dtype,
) -> QuantParam:
    """Build quantization parameters from a dequantize node."""
    if dq_args.dtype != storage_dtype:
        raise RuntimeError(
            f"{dq.name} declares storage dtype {dq_args.dtype} but its constant "
            f"stores {storage_dtype}; dequantization cannot be removed."
        )

    quant_param = QuantParam()
    if isinstance(dq_args, DequantizePerChannelArgs):
        scales = get_constant(exported_program, dq_args.scales)
        zero_ps = get_constant(exported_program, dq_args.zero_points)

        # Sometimes users can give fp32 zero point. Let's update dtype here.
        zero_ps = zero_ps.to(torch.int64)
        quant_param.scale = scales.tolist()
        quant_param.zero_point = zero_ps.tolist()
        quant_param.quantized_dimension = dq_args.axis
        quant_param.dtype = infer_dtype(
            dq_args.quant_min,
            dq_args.quant_max,
            storage_dtype,
        )
    elif isinstance(dq_args, DequantizePerTensorArgs):
        quant_param.scale = [dq_args.scale]
        quant_param.zero_point = [dq_args.zero_point]
        quant_param.dtype = infer_dtype(
            dq_args.quant_min,
            dq_args.quant_max,
            storage_dtype,
        )
    else:
        raise RuntimeError(f"Invalid DQ target: {dq.target}")

    return quant_param


@trace_graph_diff_on_pass
class RemoveWeightDequantOp(PassBase):
    """Remove dequantize ops associated with quantized weights.

    Since weights are already quantized earlier, the final stage of the
    quantization pipeline typically does not require weight dequantize ops.

    If tied weights share a single quantized placeholder, multiple dequantize
    nodes can point to the same placeholder. In that case, the first dequantize
    node attaches quantization metadata to the weight, and later dequantize
    nodes are removed after verifying that their quantization parameters match.

    Weight and activation qparams describe independent tensor domains. Explicit
    CPU embedding DQs retain their float edges; other users of a shared DQ still
    connect to the original integer weight.

    NOTE Removing a DQ causes a semantic change: f32 -> quantized.

    [BEFORE]
      W (quantized) - Dequantize (float)

    [AFTER]
      W (quantized)
    """

    def __init__(self):
        super().__init__()

    def call(self, exported_program: ExportedProgram) -> PassResult:
        logger = logging.getLogger(__name__)

        graph_module = exported_program.graph_module
        graph: torch.fx.Graph = graph_module.graph
        dequantize_ops = _get_dequantize_ops()
        weights = constant_tensors(exported_program)
        modified = False

        for dq in graph.nodes:
            if not dq.op == "call_function":
                continue

            if dq.target not in dequantize_ops:
                continue

            # Activation Q/DQ and user-input DQ are not weight materialization.
            # Check this before parsing weight-only arguments (e.g. out_dtype).
            q_weight = dq.args[0] if dq.args else dq.kwargs.get("input")
            if (
                not isinstance(q_weight, torch.fx.Node)
                or q_weight.op != "placeholder"
                or q_weight.name in exported_program.graph_signature.user_inputs
                or q_weight not in weights
            ):
                continue

            dq_args = _extract_dequantize_args(dq)
            if dq_args is None:
                raise RuntimeError(f"Invalid DQ target: {dq.target}")

            quant_param = _build_quant_param(
                exported_program, dq, dq_args, weights[q_weight].dtype
            )

            if QPARAM_KEY in q_weight.meta:
                existing_quant_param = q_weight.meta[QPARAM_KEY]
                if not isinstance(existing_quant_param, QuantParam):
                    raise RuntimeError(
                        f"{q_weight.name} has invalid quantization metadata."
                    )

                if not same_domain(existing_quant_param, quant_param):
                    raise RuntimeError(
                        f"{dq.name} cannot be removed because {q_weight.name} "
                        "is already annotated with different quantization parameters."
                    )

            else:
                q_weight.meta[QPARAM_KEY] = quant_param
                modified = True

            if dq.meta.get(EXPLICIT_EMBEDDING):
                # Keep the CPU float edge while shared FC consumers still see
                # the original integer weight and its unchanged grid.
                for user in list(dq.users):
                    if not user.meta.get(EXPLICIT_EMBEDDING):
                        user.replace_input_with(dq, q_weight)
                        modified = True
                continue

            modified = bool(dq.users) or modified
            dq.replace_all_uses_with(q_weight, propagate_meta=False)
            logger.debug(f"{dq.name} is removed.")

        modified = graph.eliminate_dead_code() or modified
        graph.lint()
        graph_module.recompile()

        return PassResult(modified)
