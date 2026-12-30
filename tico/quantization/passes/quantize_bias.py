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

from typing import Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    import torch.fx

import torch
from torch.export import ExportedProgram

from tico.serialize.quant_param import QPARAM_KEY, QuantParam, to_qparam_dtype
from tico.utils import logging
from tico.utils.graph import add_placeholder, get_torch_param_value, is_torch_param
from tico.utils.passes import PassBase, PassResult
from tico.utils.trace_decorators import trace_graph_diff_on_pass
from tico.utils.validate_args_kwargs import (
    Conv2DArgs,
    ConvTranspose2DArgs,
    LinearArgs,
    parse_node_args,
)


def _get_input_weight_bias_for_bias_quantization(
    node: "torch.fx.Node",
) -> Optional[Tuple["torch.fx.Node", "torch.fx.Node", "torch.fx.Node"]]:
    """
    Return input, weight, and bias nodes for operators whose bias can be quantized.

    The returned tuple follows the common bias quantization rule where the bias
    scale is computed from the input scale and the per-output-channel weight scale.
    """

    if node.target == torch.ops.aten.linear.default:
        lin_args = parse_node_args(LinearArgs, node)
        if lin_args.bias is None:
            return None
        return lin_args.input, lin_args.weight, lin_args.bias

    if node.target in [
        torch.ops.circle_custom.conv2d,
        torch.ops.circle_custom.conv2d.padding,
        torch.ops.circle_custom.depthwise_conv2d,
        torch.ops.circle_custom.depthwise_conv2d.padding,
    ]:
        conv_args = parse_node_args(Conv2DArgs, node)
        if conv_args.bias is None:
            return None
        return conv_args.input, conv_args.weight, conv_args.bias

    if node.target == torch.ops.circle_custom.transpose_conv:
        tconv_args = parse_node_args(ConvTranspose2DArgs, node)
        if tconv_args.bias is None:
            return None
        return tconv_args.input, tconv_args.weight, tconv_args.bias

    return None


@trace_graph_diff_on_pass
class QuantizeBias(PassBase):
    """Encode FP32 parameter biases on the folded input and weight grids.

    Round to nearest even in FP32 and saturate to the signed bias dtype.
    Only the quantized consumer gets the new constant, so other users retain
    the original parameter.
    """

    def __init__(self):
        super().__init__()

    def call(self, exported_program: ExportedProgram) -> PassResult:
        logger = logging.getLogger(__name__)

        graph_module = exported_program.graph_module
        graph: torch.fx.Graph = graph_module.graph
        for node in graph.nodes:
            if node.op != "call_function":
                continue

            op_args = _get_input_weight_bias_for_bias_quantization(node)
            if op_args is None:
                continue

            inp, weights, bias = op_args

            # Only support bias is Parameter.
            # TODO Is it possible that bias is not Parameter?
            if not is_torch_param(bias, exported_program):
                continue

            bias_val: torch.Tensor = get_torch_param_value(bias, exported_program)
            if bias_val.dtype != torch.float32:
                continue

            if QPARAM_KEY not in inp.meta:
                continue

            if QPARAM_KEY not in weights.meta:
                continue

            quant_dtype = None
            if inp.meta[QPARAM_KEY].dtype == "int16":
                quant_dtype = torch.int64
            elif inp.meta[QPARAM_KEY].dtype == "uint8":
                quant_dtype = torch.int32
            else:
                continue

            assert quant_dtype is not None
            type_info = torch.iinfo(quant_dtype)

            i_scale = inp.meta[QPARAM_KEY].scale
            w_scale = weights.meta[QPARAM_KEY].scale

            assert i_scale is not None
            assert w_scale is not None
            assert len(i_scale) == 1
            assert len(w_scale) == bias_val.shape[0]

            bias_scale = bias_val.new_tensor(i_scale) * bias_val.new_tensor(w_scale)
            rounded = torch.round(bias_val / bias_scale)
            # FP32 represents the signed minimum exactly, but rounds INT32_MAX
            # and INT64_MAX up to the first out-of-range value. Keep those lanes
            # out of the cast and assign the exact maximum in integer storage.
            at_max = rounded >= type_info.max
            rounded.masked_fill_(at_max, 0)
            q_bias = rounded.clamp_min_(type_info.min).to(quant_dtype)
            q_bias.masked_fill_(at_max, type_info.max)

            q_bias_node = add_placeholder(exported_program, q_bias, bias.name)

            qparam = QuantParam()
            qparam.scale = bias_scale.tolist()
            assert qparam.scale is not None
            qparam.zero_point = [0] * len(qparam.scale)
            qparam.dtype = to_qparam_dtype(quant_dtype)
            qparam.quantized_dimension = 0
            q_bias_node.meta[QPARAM_KEY] = qparam

            node.update_arg(2, q_bias_node)

            logger.debug(f"Bias ({bias.name}) is quantized to {q_bias_node.name}.")

        graph.eliminate_dead_code()
        graph.lint()
        graph_module.recompile()

        # Run only once.
        return PassResult(False)
