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

    def __init__(self, lower, upper, *, chain=False):
        super().__init__()
        self.register_buffer("lower", torch.as_tensor(lower, dtype=torch.float32))
        self.register_buffer("upper", torch.as_tensor(upper, dtype=torch.float32))
        self.chain = chain

    def forward(self, x):
        fq = torch.fake_quantize_per_tensor_affine
        x = fq(x, 0.125, 0, -32768, 32767)
        x = fq(torch.clamp(x, self.lower, self.upper), 0.125, 8, 0, 255)
        if self.chain:
            x = fq(torch.clamp(x, -1.25, 0.5), 0.25, 6, 0, 255)
        return x


class QuantizedClampExportTest(unittest.TestCase):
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
                    converted = tico.convert(
                        model,
                        (sample,),
                        config=tico.CompileConfigV1(circle_optimize=optimize),
                    )
                    document = CircleDocument.from_bytes(converted.circle_binary)
                    self.assertTrue(document.verify().ok)
                    runtime = CircleReferenceRuntime(document)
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
