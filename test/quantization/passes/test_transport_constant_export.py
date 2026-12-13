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

"""Transport grids must describe physically encoded, independently owned literals."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import tico
import torch
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode


class _SharedLiteralConcat(torch.nn.Module):
    literal: torch.Tensor

    def __init__(self, *, signed: bool, transpose: bool):
        super().__init__()
        self.signed = signed
        self.transpose = transpose
        self.register_buffer(
            "literal", torch.tensor([[-0.3, 0.9], [1.7, -2.2]], dtype=torch.float32)
        )

    def forward(self, value, float_offset):
        scale, zero_point = (0.5, 0) if self.signed else (0.25, 17)
        minimum, maximum = (-32768, 32767) if self.signed else (0, 255)
        source = torch.fake_quantize_per_tensor_affine(
            value, scale, zero_point, minimum, maximum
        )
        literal = self.literal.permute(1, 0) if self.transpose else self.literal
        joined = torch.cat((source, literal.reshape(1, 4)), dim=1)
        output = torch.fake_quantize_per_tensor_affine(
            joined, scale, zero_point, minimum, maximum
        )
        return output, self.literal + float_offset, self.literal


class TransportConstantExportTest(unittest.TestCase):
    sample = torch.tensor([[-0.5, 0.0, 1.0, 2.0]], dtype=torch.float32)
    float_offset = torch.tensor([[0.125, -0.25], [0.5, -1.0]], dtype=torch.float32)

    def _check_saved_constant(self, *, signed, transpose, optimize):
        module = _SharedLiteralConcat(signed=signed, transpose=transpose).eval()
        original = module.literal.detach().clone()
        real_literal = original.numpy()
        transported = (real_literal.T if transpose else real_literal).reshape(1, 4)
        scale, zero_point = (0.5, 0) if signed else (0.25, 17)
        dtype = np.dtype(np.int16 if signed else np.uint8)
        limits = np.iinfo(np.int16) if signed else np.iinfo(np.uint8)

        def codes(values):
            # Independent affine formula, including storage rounding and bounds.
            return np.clip(
                np.rint(values / scale) + zero_point, limits.min, limits.max
            ).astype(dtype)

        input_codes = codes(self.sample.numpy())
        literal_codes = codes(transported)
        expected_codes = np.concatenate((input_codes, literal_codes), axis=1)
        expected_real = (expected_codes.astype(np.float32) - zero_point) * scale

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "literal.circle"
            tico.convert_to_file(
                module,
                (self.sample, self.float_offset),
                path,
                config=tico.CompileConfigV1(circle_optimize=optimize),
            )
            document = CircleDocument.load(path)
            document.verify(raise_on_error=True)
            runtime = CircleReferenceRuntime(document)
            graph = document.model.subgraphs[0]
            for tensor in runtime.program.tensors:
                if tensor.is_constant:
                    encoded = graph.tensors[tensor.index]
                    payload = document.model.buffers[encoded.buffer].data
                    self.assertEqual(
                        np.asarray(payload, dtype=np.uint8).nbytes,
                        int(np.prod(tensor.shape)) * tensor.dtype.itemsize,
                        tensor.name,
                    )

            concat = next(
                op for op in runtime.program.operators if op.name == "CONCATENATION"
            )
            literal = runtime.program.tensor(concat.inputs[1])
            self.assertTrue(literal.is_constant)
            self.assertEqual(literal.dtype, dtype)
            self.assertIsNotNone(literal.quantization)
            assert literal.quantization is not None
            self.assertEqual(literal.quantization.scale, (scale,))
            self.assertEqual(literal.quantization.zero_point, (zero_point,))
            np.testing.assert_array_equal(literal.constant, literal_codes)
            for index in (*concat.inputs, *concat.outputs):
                tensor = runtime.program.tensor(index)
                self.assertEqual(tensor.dtype, dtype)
                self.assertEqual(tensor.quantization, literal.quantization)

            raw_output = runtime.output_tensors[2]
            self.assertEqual(raw_output.dtype, np.dtype(np.float32))
            self.assertIsNone(raw_output.quantization)
            np.testing.assert_array_equal(raw_output.constant, real_literal)
            native = runtime.run(
                [input_codes, self.float_offset.numpy()], mode=ExecutionMode.NATIVE
            )
            fake = runtime.run(
                [self.sample.numpy(), self.float_offset.numpy()],
                mode=ExecutionMode.FAKE_QUANTIZE,
            )

        np.testing.assert_array_equal(native.outputs[0], expected_codes)
        np.testing.assert_array_equal(
            (native.outputs[0].astype(np.float32) - zero_point) * scale,
            expected_real,
        )
        np.testing.assert_array_equal(fake.outputs[0], expected_real)
        for result in (native, fake):
            np.testing.assert_array_equal(
                result.outputs[1], real_literal + self.float_offset.numpy()
            )
            np.testing.assert_array_equal(result.outputs[2], real_literal)
        torch.testing.assert_close(module.literal, original, rtol=0, atol=0)

    def test_shared_float_literal_has_encoded_concat_payload(self):
        for signed in (False, True):
            for optimize in (False, True):
                with self.subTest(signed=signed, optimize=optimize):
                    self._check_saved_constant(
                        signed=signed, transpose=False, optimize=optimize
                    )

    def test_constant_layout_keeps_original_float_consumers(self):
        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                self._check_saved_constant(
                    signed=False, transpose=True, optimize=optimize
                )
