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

"""Check bias codes and their numerical effect in serialized Circle models."""

import unittest

import numpy as np

import tico
import torch
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode


class _BiasLinear(torch.nn.Module):
    scales: torch.Tensor
    zeros: torch.Tensor

    def __init__(self, qmin, qmax, bias_scale):
        super().__init__()
        self.qmin, self.qmax = qmin, qmax
        # The input scale is 0.5. Zero weights isolate the saved bias, including
        # the last FP32 value below +1 and two interior ties on a coarser grid.
        self.register_buffer("scales", torch.tensor([2 * bias_scale] * 5 + [0.5, 0.5]))
        self.register_buffer("zeros", torch.zeros(7, dtype=torch.int32))
        self.weight = torch.nn.Parameter(torch.zeros(7, 2))
        self.bias = torch.nn.Parameter(
            torch.tensor([1.0, 2.0, -1.0, -2.0, 1.0 - 2.0**-24, 0.375, 0.625])
        )

    def forward(self, x):
        x = torch.fake_quantize_per_tensor_affine(x, 0.5, 0, self.qmin, self.qmax)
        weight = torch.fake_quantize_per_channel_affine(
            self.weight, self.scales, self.zeros, 0, 0, 255
        )
        out = torch.nn.functional.linear(x, weight, self.bias)
        zero_point = 128 if self.qmin == 0 else 0
        return torch.fake_quantize_per_tensor_affine(
            out, 0.125, zero_point, self.qmin, self.qmax
        )


class QuantizeBiasTest(unittest.TestCase):
    def test_signed_saturation_and_rounding_in_circle(self):
        sample = torch.tensor([[0.0, 1.0]])
        for activation_dtype, bias_dtype in (
            (np.uint8, np.int32),
            (np.int16, np.int64),
        ):
            with self.subTest(activation=activation_dtype):
                activation = np.iinfo(activation_dtype)
                limits = np.iinfo(bias_dtype)
                scale = 2.0 ** (1 - limits.bits)
                model = _BiasLinear(activation.min, activation.max, scale).eval()
                converted = tico.convert(model, (sample,))
                document = CircleDocument.from_bytes(converted.circle_binary)
                self.assertTrue(document.verify().ok)
                runtime = CircleReferenceRuntime(document)
                program = runtime.program
                fc = next(
                    op for op in program.operators if op.name == "FULLY_CONNECTED"
                )
                self.assertEqual(program.tensor(fc.inputs[0]).dtype, activation_dtype)
                bias = program.tensor(fc.inputs[2])
                self.assertEqual(bias.dtype, bias_dtype)
                grid = bias.quantization
                assert grid is not None
                self.assertEqual(grid.quantized_dimension, 0)
                self.assertEqual(grid.scale, (scale,) * 5 + (0.25, 0.25))
                self.assertEqual(grid.zero_point, (0,) * 7)
                below_max = int((1.0 - 2.0**-24) / scale)
                expected = np.array(
                    [limits.max, limits.max, limits.min, limits.min, below_max, 2, 2],
                    dtype=bias_dtype,
                )
                np.testing.assert_array_equal(bias.constant, expected)

                result = runtime.run(
                    (sample.numpy(),), mode=ExecutionMode.FAKE_QUANTIZE
                )
                np.testing.assert_array_equal(
                    result.outputs[0], [[1.0, 1.0, -1.0, -1.0, 1.0, 0.5, 0.5]]
                )
