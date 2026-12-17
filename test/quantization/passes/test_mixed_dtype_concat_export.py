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

"""Mixed affine concat legalization through the public Circle export pipeline."""

import unittest

import numpy as np

import tico

import torch
from circle_schema import circle
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime

_AFFINE_DTYPES = {
    "uint4": (circle.TensorType.TensorType.UINT4, np.uint8, (0, 15)),
    "uint8": (circle.TensorType.TensorType.UINT8, np.uint8, (0, 255)),
    "int16": (circle.TensorType.TensorType.INT16, np.int16, (-32768, 32767)),
}


def _integer_codes(value, dtype, qparam):
    _, storage_dtype, (minimum, maximum) = _AFFINE_DTYPES[dtype]
    scale, zero_point = qparam
    scaled = value.astype(np.float64) / scale
    # Circle rounds ties away from zero before adding the zero point.
    rounded = np.copysign(np.floor(np.abs(scaled) + 0.5), scaled)
    return np.clip(rounded + zero_point, minimum, maximum).astype(storage_dtype)


class _MixedConcat(torch.nn.Module):
    def __init__(self, input_dtypes, output_dtype):
        super().__init__()
        self.input_dtypes = input_dtypes
        self.output_dtype = output_dtype
        grids = {
            # real = scale * (val - zero_point)
            "uint4": (0.25, 3),  # min -0.75, max 3.0
            "uint8": (0.25, 101),  # min -25.25, max 38.5
            "int16": (0.125, 0),  # min -4096.0, max 4095.875
        }
        self.destination = grids[output_dtype]
        self.sources = tuple(grids[dtype] for dtype in input_dtypes)

    @staticmethod
    def _quantize(
        value: torch.Tensor, dtype: str, qparam: tuple[float, int]
    ) -> torch.Tensor:
        _, _, (minimum, maximum) = _AFFINE_DTYPES[dtype]
        scale, zero_point = qparam
        return torch.fake_quantize_per_tensor_affine(
            value, scale, zero_point, minimum, maximum
        )

    def forward(self, first, second):
        first = self._quantize(first, self.input_dtypes[0], self.sources[0])
        second = self._quantize(second, self.input_dtypes[1], self.sources[1])
        joined = self._quantize(
            torch.cat((first, second), dim=1),
            self.output_dtype,
            self.destination,
        )
        return joined, first, second, second.reshape(3, 1)


class MixedDtypeConcatExportTest(unittest.TestCase):
    def _assert_contract(self, tensor, dtype, qparam, shape):
        tensor_type, storage_dtype, _ = _AFFINE_DTYPES[dtype]
        self.assertEqual(tensor.tensor_type, tensor_type)
        self.assertEqual(tensor.dtype, np.dtype(storage_dtype))
        self.assertEqual(tensor.shape, shape)
        self.assertIsNotNone(tensor.quantization)
        self.assertEqual(tuple(tensor.quantization.scale), (qparam[0],))
        self.assertEqual(tuple(tensor.quantization.zero_point), (qparam[1],))

    def test_concat_requantizes_connections_and_preserves_external_contracts(self):
        samples = {
            "uint8": torch.tensor([[-0.5, 1.5, 2.5]]),
            "uint4": torch.tensor([[0.5, 1.5, 2.5]]),
            # INT16 -> UINT4 codes [15, 0, 4] (first two saturate)
            # INT16 -> UINT8 codes [119, 97, 102] without saturation
            "int16": torch.tensor([[4.5, -1.0, 0.125]]),
        }
        # (UINT4, INT16) -> (UINT4, UINT4*), (INT16*, INT16)
        # (INT16, UINT4) -> (INT16, INT16*), (UINT4*, UINT4)
        # * - requantized input
        for input_dtypes in (
            ("uint8", "int16"),
            ("int16", "uint8"),
            ("uint4", "int16"),
            ("int16", "uint4"),
            ("uint4", "uint8"),
            ("uint8", "uint4"),
        ):
            for output_dtype in input_dtypes:
                for optimize in (False, True):
                    with self.subTest(
                        inputs=input_dtypes, output=output_dtype, optimize=optimize
                    ):
                        module = _MixedConcat(input_dtypes, output_dtype).eval()
                        args = tuple(samples[dtype] for dtype in input_dtypes)
                        converted = tico.convert(
                            module,
                            args,
                            config=tico.CompileConfigV1(circle_optimize=optimize),
                        )
                        document = CircleDocument.from_bytes(converted.circle_binary)
                        self.assertTrue(document.verify().ok)
                        runtime = CircleReferenceRuntime(document)
                        program = runtime.program
                        concat = next(
                            operator
                            for operator in program.operators
                            if operator.name == "CONCATENATION"
                        )
                        self.assertEqual(concat.options.axis, 1)
                        self.assertEqual(concat.outputs, (program.outputs[0],))
                        for index in concat.inputs:
                            self._assert_contract(
                                program.tensor(index),
                                output_dtype,
                                module.destination,
                                (1, 3),
                            )
                        self._assert_contract(
                            program.tensor(program.outputs[0]),
                            output_dtype,
                            module.destination,
                            (1, 6),
                        )

                        producers = {
                            index: operator
                            for operator in program.operators
                            for index in operator.outputs
                        }
                        for position, dtype in enumerate(input_dtypes):
                            source_index = program.inputs[position]
                            self._assert_contract(
                                program.tensor(source_index),
                                dtype,
                                module.sources[position],
                                (1, 3),
                            )
                            self.assertEqual(
                                program.outputs[position + 1], source_index
                            )
                            concat_input = concat.inputs[position]
                            if dtype == output_dtype:
                                self.assertEqual(concat_input, source_index)
                            else:
                                requantize = producers[concat_input]
                                self.assertEqual(requantize.name, "QUANTIZE")
                                self.assertEqual(requantize.inputs, (source_index,))
                                self.assertLess(requantize.index, concat.index)

                        branch = producers[program.outputs[3]]
                        self.assertEqual(branch.name, "RESHAPE")
                        self.assertEqual(branch.inputs[0], program.inputs[1])
                        self._assert_contract(
                            program.tensor(program.outputs[3]),
                            input_dtypes[1],
                            module.sources[1],
                            (3, 1),
                        )

                        # The samples are exactly representable on the source
                        # grids, so encode them directly on the destination grid.
                        real_inputs = tuple(value.numpy() for value in args)
                        inputs = tuple(
                            _integer_codes(value, dtype, qparam)
                            for value, dtype, qparam in zip(
                                real_inputs, input_dtypes, module.sources, strict=True
                            )
                        )
                        expected = np.concatenate(
                            [
                                _integer_codes(value, output_dtype, module.destination)
                                for value in real_inputs
                            ],
                            axis=1,
                        )
                        outputs = converted(
                            *(torch.from_numpy(value) for value in inputs)
                        )
                        np.testing.assert_array_equal(outputs[0], expected)
                        np.testing.assert_array_equal(outputs[1], inputs[0])
                        np.testing.assert_array_equal(outputs[2], inputs[1])
                        np.testing.assert_array_equal(
                            outputs[3], inputs[1].reshape(3, 1)
                        )


if __name__ == "__main__":
    unittest.main()
