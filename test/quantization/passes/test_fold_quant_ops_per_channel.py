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

import unittest

import torch

from tico.quantization.passes.fold_quant_ops import FoldQuantOps
from tico.serialize.quant_param import QPARAM_KEY
from torch.export import export

from test.support.helper import num_of_ops

QUANTIZE_PC = torch.ops.quantized_decomposed.quantize_per_channel.default
DEQUANTIZE_PC = torch.ops.quantized_decomposed.dequantize_per_channel.default


def _export(module: torch.nn.Module, inputs):
    with torch.no_grad():
        return export(module, inputs, strict=False)


def _per_channel_op_count(ep) -> int:
    return num_of_ops(ep, [QUANTIZE_PC, DEQUANTIZE_PC])


def _node(ep, name: str):
    for node in ep.graph.nodes:
        if node.name == name:
            return node
    raise AssertionError(f"node '{name}' not found in graph")


def _activation_qparam_nodes(ep):
    return [
        node
        for node in ep.graph.nodes
        if node.op == "call_function" and QPARAM_KEY in node.meta
    ]


class _PerChannelQDQBase(torch.nn.Module):
    """SiLU producer wrapped in an explicit per-channel Q-DQ pair."""

    def __init__(self, scales, zeros, axis, quant_min=0, quant_max=255, dtype=None):
        super().__init__()
        dtype = dtype if dtype is not None else torch.uint8
        self.axis = axis
        self.quant_min = quant_min
        self.quant_max = quant_max
        self.dtype = dtype
        self.register_buffer("scale", torch.tensor(scales, dtype=torch.float32))
        self.register_buffer("zero", torch.tensor(zeros, dtype=torch.int32))

    def _quantize(self, value):
        q = QUANTIZE_PC(
            value,
            self.scale,
            self.zero,
            self.axis,
            self.quant_min,
            self.quant_max,
            self.dtype,
        )
        return DEQUANTIZE_PC(
            q,
            self.scale,
            self.zero,
            self.axis,
            self.quant_min,
            self.quant_max,
            self.dtype,
        )


class PerChannelQDQ(_PerChannelQDQBase):
    def forward(self, x):
        return self._quantize(torch.nn.functional.silu(x))


class PerChannelDoublePair(_PerChannelQDQBase):
    """Two DQ nodes share one producer and one Q node."""

    def forward(self, x):
        y = torch.nn.functional.silu(x)
        q = QUANTIZE_PC(
            y,
            self.scale,
            self.zero,
            self.axis,
            self.quant_min,
            self.quant_max,
            self.dtype,
        )
        d1 = DEQUANTIZE_PC(
            q,
            self.scale,
            self.zero,
            self.axis,
            self.quant_min,
            self.quant_max,
            self.dtype,
        )
        d2 = DEQUANTIZE_PC(
            q,
            self.scale,
            self.zero,
            self.axis,
            self.quant_min,
            self.quant_max,
            self.dtype,
        )
        return d1 + d2


class PerChannelRequantize(_PerChannelQDQBase):
    """A second pair with a different grid after the same producer."""

    def __init__(self, *args, requant_scales, requant_zeros, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("requant_scale", torch.tensor(requant_scales))
        self.register_buffer(
            "requant_zero", torch.tensor(requant_zeros, dtype=torch.int32)
        )

    def forward(self, x):
        y = torch.nn.functional.silu(x)
        first = self._quantize(y)
        q2 = QUANTIZE_PC(
            y,
            self.requant_scale,
            self.requant_zero,
            self.axis,
            self.quant_min,
            self.quant_max,
            self.dtype,
        )
        second = DEQUANTIZE_PC(
            q2,
            self.requant_scale,
            self.requant_zero,
            self.axis,
            self.quant_min,
            self.quant_max,
            self.dtype,
        )
        return first + second


class PerChannelAfterPermute(_PerChannelQDQBase):
    """Same-grid pair repeated after a permute of the folded producer."""

    def forward(self, x):
        first = self._quantize(torch.nn.functional.silu(x))
        permuted = torch.permute(first, (1, 0))
        axis = 1 - self.axis
        q2 = QUANTIZE_PC(
            permuted,
            self.scale,
            self.zero,
            axis,
            self.quant_min,
            self.quant_max,
            self.dtype,
        )
        return DEQUANTIZE_PC(
            q2,
            self.scale,
            self.zero,
            axis,
            self.quant_min,
            self.quant_max,
            self.dtype,
        )


class PerChannelAfterBoundaryReshape(_PerChannelQDQBase):
    """Same-grid pair after a reshape that moves channel boundaries."""

    def forward(self, x):
        first = self._quantize(torch.nn.functional.silu(x))
        reshaped = torch.reshape(first, (4, 2))
        q2 = QUANTIZE_PC(
            reshaped,
            self.scale,
            self.zero,
            0,
            self.quant_min,
            self.quant_max,
            self.dtype,
        )
        return DEQUANTIZE_PC(
            q2,
            self.scale,
            self.zero,
            0,
            self.quant_min,
            self.quant_max,
            self.dtype,
        )


class PerChannelBranchConsumer(_PerChannelQDQBase):
    """Quantize output also flows into a non-DQ consumer."""

    def forward(self, x):
        y = torch.nn.functional.silu(x)
        q = QUANTIZE_PC(
            y,
            self.scale,
            self.zero,
            self.axis,
            self.quant_min,
            self.quant_max,
            self.dtype,
        )
        dequantized = DEQUANTIZE_PC(
            q,
            self.scale,
            self.zero,
            self.axis,
            self.quant_min,
            self.quant_max,
            self.dtype,
        )
        return dequantized + torch.abs(q)


class FoldQuantOpsPerChannelTest(unittest.TestCase):
    SCALES = [0.01, 0.02, 0.03, 0.04]
    ZEROS = [120, 128, 130, 140]

    @staticmethod
    def _fp32(scales):
        # The qparam stores the float32 buffer values as python floats.
        return torch.tensor(scales, dtype=torch.float32).tolist()

    def _check_folded(self, ep, producer_name, axis, dtype, scales, zeros):
        self.assertEqual(_per_channel_op_count(ep), 0)
        qparam = _node(ep, producer_name).meta[QPARAM_KEY]
        self.assertEqual(qparam.quantized_dimension, axis)
        self.assertEqual(qparam.dtype, dtype)
        self.assertEqual(qparam.scale, self._fp32(scales))
        self.assertEqual(qparam.zero_point, list(zeros))
        ep.graph.lint()

    def _assert_no_qparam(self, ep):
        self.assertEqual(_activation_qparam_nodes(ep), [])

    def test_fold_uint8_per_channel_pair(self):
        model = PerChannelQDQ(self.SCALES, self.ZEROS, axis=1).eval()
        ep = _export(model, (torch.randn(2, 4),))
        self.assertEqual(_per_channel_op_count(ep), 2)

        with self.assertLogs(
            "tico.quantization.passes.fold_quant_ops", level="WARNING"
        ) as logs:
            FoldQuantOps().call(ep)

        self._check_folded(ep, "silu", 1, "uint8", self.SCALES, self.ZEROS)
        messages = [m for m in logs.output if "per-channel" in m]
        self.assertEqual(len(messages), 1)
        self.assertIn("silu", messages[0])
        self.assertIn("axis=1", messages[0])

    def test_fold_int8_and_int16_pairs(self):
        cases = [
            (-128, 127, torch.int8, "int8", [-3, 0, 5, -7]),
            (-32768, 32767, torch.int16, "int16", [-1000, 0, 20, 300]),
        ]
        for qmin, qmax, storage, logical, zeros in cases:
            with self.subTest(dtype=logical):
                model = PerChannelQDQ(
                    self.SCALES,
                    zeros,
                    axis=1,
                    quant_min=qmin,
                    quant_max=qmax,
                    dtype=storage,
                ).eval()
                ep = _export(model, (torch.randn(2, 4),))
                FoldQuantOps().call(ep)
                self._check_folded(ep, "silu", 1, logical, self.SCALES, zeros)

    def test_unsupported_widths_left_unfolded(self):
        # uint4 and uint16 ranges are exported as explicit per-channel Q-DQ
        # pairs but must stay unfolded by this pass.
        for qmin, qmax, storage in [(0, 15, torch.uint8), (0, 65535, torch.uint16)]:
            with self.subTest(quant_max=qmax, storage=storage):
                model = PerChannelQDQ(
                    self.SCALES,
                    self.ZEROS,
                    axis=1,
                    quant_min=qmin,
                    quant_max=qmax,
                    dtype=storage,
                ).eval()
                ep = _export(model, (torch.randn(2, 4),))
                FoldQuantOps().call(ep)
                self.assertEqual(_per_channel_op_count(ep), 2)
                self._assert_no_qparam(ep)

    def test_channel_extent_mismatch_left_unfolded(self):
        model = PerChannelQDQ([0.01, 0.02], [120, 128], axis=1).eval()
        ep = _export(model, (torch.randn(2, 4),))
        FoldQuantOps().call(ep)
        self.assertEqual(_per_channel_op_count(ep), 2)
        self._assert_no_qparam(ep)

    def test_negative_axis_normalized(self):
        model = PerChannelQDQ(self.SCALES, self.ZEROS, axis=-1).eval()
        ep = _export(model, (torch.randn(2, 4),))
        FoldQuantOps().call(ep)
        self._check_folded(ep, "silu", 1, "uint8", self.SCALES, self.ZEROS)

    def test_redundant_pair_on_quantized_producer_removed(self):
        model = PerChannelDoublePair(self.SCALES, self.ZEROS, axis=1).eval()
        ep = _export(model, (torch.randn(2, 4),))

        with self.assertLogs(
            "tico.quantization.passes.fold_quant_ops", level="WARNING"
        ) as logs:
            FoldQuantOps().call(ep)

        self._check_folded(ep, "silu", 1, "uint8", self.SCALES, self.ZEROS)
        # The warning is deduplicated per producer node and axis.
        self.assertEqual(len([m for m in logs.output if "per-channel" in m]), 1)

    def test_requantization_pair_left_unfolded(self):
        model = PerChannelRequantize(
            self.SCALES,
            self.ZEROS,
            axis=1,
            requant_scales=[0.05, 0.06, 0.07, 0.08],
            requant_zeros=[100, 110, 120, 130],
        ).eval()
        ep = _export(model, (torch.randn(2, 4),))
        FoldQuantOps().call(ep)

        # The first pair folds; the second uses a different grid and must
        # survive as an explicit per-channel requantization.
        self.assertEqual(_per_channel_op_count(ep), 2)
        silu_qparam = _node(ep, "silu").meta[QPARAM_KEY]
        self.assertEqual(silu_qparam.scale, self._fp32(self.SCALES))
        remaining_q = [node for node in ep.graph.nodes if node.target == QUANTIZE_PC]
        self.assertEqual(len(remaining_q), 1)
        self.assertIn("requant_scale", remaining_q[0].args[1].name)
        ep.graph.lint()

    def test_axis_remapped_through_permute(self):
        model = PerChannelAfterPermute(self.SCALES, self.ZEROS, axis=1).eval()
        ep = _export(model, (torch.randn(2, 4),))
        FoldQuantOps().call(ep)

        self.assertEqual(_per_channel_op_count(ep), 0)
        silu_qparam = _node(ep, "silu").meta[QPARAM_KEY]
        permute_qparam = _node(ep, "permute").meta[QPARAM_KEY]
        self.assertEqual(silu_qparam.quantized_dimension, 1)
        self.assertEqual(permute_qparam.quantized_dimension, 0)
        self.assertEqual(permute_qparam.scale, silu_qparam.scale)
        self.assertEqual(permute_qparam.zero_point, silu_qparam.zero_point)
        ep.graph.lint()

    def test_unsafe_axis_chain_left_unfolded(self):
        model = PerChannelAfterBoundaryReshape(self.SCALES, self.ZEROS, axis=1).eval()
        ep = _export(model, (torch.randn(2, 4),))
        FoldQuantOps().call(ep)

        # The first pair folds onto silu, but the channel vector cannot be
        # tracked through the (2, 4) -> (4, 2) reshape, so the second pair
        # stays unfolded instead of being silently re-attributed.
        self.assertEqual(_per_channel_op_count(ep), 2)
        self.assertEqual(_node(ep, "silu").meta[QPARAM_KEY].quantized_dimension, 1)
        self.assertFalse(QPARAM_KEY in _node(ep, "reshape").meta)
        ep.graph.lint()

    def test_q_with_non_dq_consumer_left_unfolded(self):
        model = PerChannelBranchConsumer(self.SCALES, self.ZEROS, axis=1).eval()
        ep = _export(model, (torch.randn(2, 4),))
        FoldQuantOps().call(ep)
        self.assertEqual(_per_channel_op_count(ep), 2)
        self._assert_no_qparam(ep)


if __name__ == "__main__":
    unittest.main()
