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

"""Quantized Clamp parity through the public Circle export pipeline."""

import unittest

import numpy as np

import tico

import torch
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode


class QuantizedClampCase(torch.nn.Module):
    """Clamp an INT16 input into UINT8, optionally followed by a second grid."""

    lower: torch.Tensor
    upper: torch.Tensor

    def __init__(
        self, lower, upper, *, chain=False, first_scale=0.125, second_scale=0.25
    ):
        super().__init__()
        self.register_buffer("lower", torch.as_tensor(lower, dtype=torch.float32))
        self.register_buffer("upper", torch.as_tensor(upper, dtype=torch.float32))
        self.chain = chain
        self.first_scale = first_scale
        self.second_scale = second_scale

    def forward(self, x):
        fq = torch.fake_quantize_per_tensor_affine
        x = fq(x, 0.125, 0, -32768, 32767)
        x = fq(torch.clamp(x, self.lower, self.upper), self.first_scale, 8, 0, 255)
        if self.chain:
            x = fq(torch.clamp(x, -1.25, 0.5), self.second_scale, 6, 0, 255)
        return x


class QuantizedClampExportTest(unittest.TestCase):
    def _convert(self, model, sample, optimize) -> CircleReferenceRuntime:
        converted = tico.convert(
            model,
            (sample,),
            config=tico.CompileConfigV1(circle_optimize=optimize),
        )
        document = CircleDocument.from_bytes(converted.circle_binary)
        self.assertTrue(document.verify().ok)
        return CircleReferenceRuntime(document)

    def test_fake_quantize_matches_pytorch(self):
        x = torch.tensor([[-2.0, 0.0, 2.0]])
        cases = (
            (
                "full_range_broadcast",
                QuantizedClampCase(torch.full((2, 1), -50.0), torch.full((2, 1), 50.0)),
                x,
            ),
            ("chain", QuantizedClampCase(-50.0, 50.0, chain=True), x),
            ("inverted", QuantizedClampCase(1.0, -1.0), x),
            (
                "independent_axes",
                QuantizedClampCase(
                    torch.tensor([-0.5, 0.5]).reshape(2, 1, 1),
                    torch.tensor([0.0, 0.75, 1.0, 1.25]).reshape(1, 4, 1),
                ),
                x.unsqueeze(0),
            ),
        )
        for name, model, sample in cases:
            expected = model.eval()(sample).detach().numpy()
            for optimize in (False, True):
                with self.subTest(case=name, optimize=optimize):
                    runtime = self._convert(model, sample, optimize)
                    program = runtime.program
                    output = program.tensor(program.outputs[0])
                    self.assertEqual(program.tensor(program.inputs[0]).dtype, np.int16)
                    self.assertEqual(output.dtype, np.uint8)
                    self.assertEqual(output.shape, expected.shape)

                    actual = runtime.run(
                        (sample.numpy(),), mode=ExecutionMode.FAKE_QUANTIZE
                    ).outputs[0]
                    self.assertEqual(actual.dtype, expected.dtype)
                    np.testing.assert_array_equal(actual, expected)

    def test_removed_clamp_preserves_rounding_without_saturation(self):
        sample = torch.tensor([[0.25]], dtype=torch.float32)
        model = QuantizedClampCase(
            -50.0, 50.0, chain=True, first_scale=0.1875, second_scale=0.4375
        ).eval()
        expected = model(sample).numpy()
        # Both clamps leave this input unchanged. Skipping the first UINT8
        # rounding would put it above the next grid's midpoint.
        fq = torch.fake_quantize_per_tensor_affine
        source = fq(sample, 0.125, 0, -32768, 32767)
        bypass = fq(torch.clamp(source, -1.25, 0.5), 0.4375, 6, 0, 255)
        np.testing.assert_array_equal(expected, [[0.0]])
        np.testing.assert_array_equal(bypass.numpy(), [[0.4375]])

        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                runtime = self._convert(model, sample, optimize)
                program = runtime.program
                first, second = [
                    op for op in program.operators if op.name == "QUANTIZE"
                ]
                self.assertEqual(first.inputs, program.inputs)
                self.assertEqual(second.inputs, first.outputs)
                for index, dtype, scale, zp in (
                    (program.inputs[0], np.int16, 0.125, 0),
                    (first.outputs[0], np.uint8, 0.1875, 8),
                    (second.outputs[0], np.uint8, 0.4375, 6),
                    (program.outputs[0], np.uint8, 0.4375, 6),
                ):
                    tensor = program.tensor(index)
                    self.assertEqual(tensor.shape, expected.shape)
                    self.assertEqual(tensor.dtype, dtype)
                    assert tensor.quantization is not None
                    self.assertEqual(tuple(tensor.quantization.scale), (scale,))
                    self.assertEqual(tuple(tensor.quantization.zero_point), (zp,))

                result = runtime.run(
                    (sample.numpy(),), mode=ExecutionMode.FAKE_QUANTIZE, trace=True
                )
                assert result.tensor_values is not None
                np.testing.assert_array_equal(
                    result.tensor_values[first.outputs[0]], [[0.1875]]
                )
                np.testing.assert_array_equal(
                    result.tensor_values[second.outputs[0]], expected
                )
                self.assertEqual(result.outputs[0].dtype, expected.dtype)
                np.testing.assert_array_equal(result.outputs[0], expected)
