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

"""QUANTIZE/DEQUANTIZE kernels, packed constants, and fake-quantize semantics."""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
from circle_schema import circle
from tico.circle.document import CircleDocument
from tico.circle.passes import CanonicalizeEquivalentOpsPass, CirclePassContext
from tico.circle.passes.optimization._utils import operator_builtin_code
from tico.circle.runtime import (
    CircleReferenceRuntime,
    CircleRuntimeValidationError,
    ExecutionMode,
    UnsupportedCircleOperatorError,
)
from tico.circle.runtime.quantization import round_half_away_from_zero

from test.support.circle.builder import CircleModelBuilder

UINT8 = circle.TensorType.TensorType.UINT8
INT8 = circle.TensorType.TensorType.INT8
INT16 = circle.TensorType.TensorType.INT16
INT32 = circle.TensorType.TensorType.INT32
UINT4 = circle.TensorType.TensorType.UINT4
INT4 = circle.TensorType.TensorType.INT4


def _options(name: str, **fields: Any) -> Any:
    options = getattr(getattr(circle, name), f"{name}T")()
    for key, value in fields.items():
        setattr(options, key, value)
    return options


class QuantizationRoundingTest(unittest.TestCase):
    def _assert_rounded(self, value, expected):
        original = value.copy()
        value.setflags(write=False)
        expected = np.asarray(expected, dtype=value.dtype)

        result = round_half_away_from_zero(value)

        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.dtype, value.dtype)
        self.assertEqual(result.shape, value.shape)
        np.testing.assert_array_equal(result, expected)
        zeros = expected == 0
        np.testing.assert_array_equal(
            np.signbit(result[zeros]), np.signbit(expected[zeros])
        )
        np.testing.assert_array_equal(value, original)
        self.assertFalse(value.flags.writeable)
        self.assertFalse(np.shares_memory(result, value))

    def test_values_adjacent_to_half_integers(self):
        for dtype in (np.dtype("float16"), np.dtype("float32"), np.dtype("float64")):
            for integer in (0, 1, 2):
                with self.subTest(dtype=dtype, integer=integer):
                    tie = dtype.type(integer + 0.5)
                    below = np.nextafter(tie, dtype.type(0))
                    above = np.nextafter(tie, dtype.type(np.inf))
                    value = np.array(
                        [below, tie, above, -below, -tie, -above], dtype=dtype
                    )
                    self._assert_rounded(
                        value,
                        [
                            integer,
                            integer + 1,
                            integer + 1,
                            -float(integer),
                            -(integer + 1),
                            -(integer + 1),
                        ],
                    )

    def test_large_representable_integers_remain_unchanged(self):
        for dtype, integer in (
            (np.float16, 1025),
            (np.float32, 8388609),
            (np.float64, 4503599627370497),
        ):
            with self.subTest(dtype=dtype):
                value = np.array([integer, -integer], dtype=dtype)
                self._assert_rounded(value, value)

    def test_special_values_scalar_empty_and_noncontiguous_inputs(self):
        for dtype in (np.float16, np.float32, np.float64):
            with self.subTest(dtype=dtype):
                value: np.ndarray = np.array(
                    [[-0.0, -0.25, -np.inf, np.nan], [0.0, 0.25, np.inf, 1.0]],
                    dtype=dtype,
                )
                expected: np.ndarray = np.array(
                    [[-0.0, -0.0, -np.inf, np.nan], [0.0, 0.0, np.inf, 1.0]],
                    dtype=dtype,
                )
                self._assert_rounded(value.T, expected.T)
                self._assert_rounded(np.array(-0.0, dtype=dtype), -0.0)
                self._assert_rounded(
                    np.empty((0, 2), dtype=dtype), np.empty((0, 2), dtype=dtype)
                )

    def _assert_quantize_roundtrip(
        self, value, expected, *, scales, zero_points, dtype=np.int8, axis=0
    ):
        builder = CircleModelBuilder()
        x = builder.input("x", value.shape)
        qparams = builder.quantization(scales, zero_points, quantized_dimension=axis)
        output = builder.activation("q", value.shape, dtype=dtype, quantization=qparams)
        builder.operator("QUANTIZE", [x], [output], options=_options("QuantizeOptions"))
        builder.set_outputs(output)
        document = CircleDocument.from_bytes(builder.build().to_bytes())
        self.assertTrue(document.verify(raise_on_error=False).ok)
        runtime = CircleReferenceRuntime(document)
        original = value.copy()
        expected = np.asarray(expected, dtype=dtype)
        broadcast_shape = [1] * value.ndim
        broadcast_shape[axis] = len(scales)
        scale = np.asarray(scales, dtype=np.float32).reshape(broadcast_shape)
        zero_point = np.asarray(zero_points, dtype=np.float32).reshape(broadcast_shape)
        expected_fake = (expected.astype(np.float32) - zero_point) * scale
        for mode, target in (
            (ExecutionMode.NATIVE, expected),
            (ExecutionMode.FAKE_QUANTIZE, expected_fake),
        ):
            with self.subTest(mode=mode):
                for _ in range(2):
                    result = runtime.run((value,), mode=mode).outputs[0]
                    np.testing.assert_array_equal(result, target)
                    self.assertEqual(result.dtype, target.dtype)
                    self.assertEqual(result.shape, value.shape)
                    np.testing.assert_array_equal(value, original)

    def test_per_tensor_quantize_distinguishes_neighbors_from_ties(self):
        below = np.nextafter(np.float32(0.5), np.float32(0))
        above = np.nextafter(np.float32(0.5), np.float32(np.inf))
        value = np.array([below, -below, 0.5, -0.5, above, -above], dtype=np.float32)
        self._assert_quantize_roundtrip(
            value, [0, 0, 1, -1, 1, -1], scales=[1.0], zero_points=[0]
        )

    def test_per_channel_quantize_with_nonunit_scales_and_zero_points(self):
        below = np.nextafter(np.float32(0.5), np.float32(0))
        above = np.nextafter(np.float32(0.5), np.float32(np.inf))
        value: np.ndarray = np.array(
            [[below, -below], [0.5, -0.5], [above, -above]], dtype=np.float32
        )
        value *= np.array([0.5, 2.0], dtype=np.float32)
        self._assert_quantize_roundtrip(
            value,
            [[3, -4], [4, -5], [4, -5]],
            scales=[0.5, 2.0],
            zero_points=[3, -4],
            axis=1,
        )

    def test_quantize_preserves_large_integral_float32_values(self):
        value = np.array([8388609, -8388609], dtype=np.float32)
        self._assert_quantize_roundtrip(
            value, [8388609, -8388609], scales=[1.0], zero_points=[0], dtype=np.int32
        )


class QuantizationSaturationTest(unittest.TestCase):
    _types = (
        ("INT4", np.int8, -8, 7),
        ("UINT4", np.uint8, 0, 15),
        *(
            (name, dtype, int(np.iinfo(dtype).min), int(np.iinfo(dtype).max))
            for name, dtype in (
                ("INT8", np.int8),
                ("UINT8", np.uint8),
                ("INT16", np.int16),
                ("UINT16", np.uint16),
                ("INT32", np.int32),
                ("UINT32", np.uint32),
                ("INT64", np.int64),
                ("UINT64", np.uint64),
            )
        ),
    )

    def _runtime(self, builder):
        document = CircleDocument.from_bytes(builder.build().to_bytes())
        self.assertTrue(document.verify(raise_on_error=False).ok)
        return CircleReferenceRuntime(document)

    def _assert_output(self, runtime, value, expected, mode):
        original = value.copy()
        value.setflags(write=False)
        qparams = tuple(tensor.quantization for tensor in runtime.program.tensors)
        for _ in range(2):
            output = runtime.run((value,), mode=mode).outputs[0]
            np.testing.assert_array_equal(output, expected)
            self.assertEqual(output.shape, expected.shape)
            self.assertEqual(output.dtype, expected.dtype)
            self.assertFalse(np.shares_memory(output, value))
            np.testing.assert_array_equal(value, original)
            self.assertFalse(value.flags.writeable)
            self.assertEqual(
                tuple(tensor.quantization for tensor in runtime.program.tensors),
                qparams,
            )

    def _assert_quantize(
        self, name, dtype, value, expected, *, scales=(1.0,), zero_points=(0,), axis=0
    ):
        builder = CircleModelBuilder()
        x = builder.input("x", value.shape)
        output = builder.activation("q", value.shape, dtype=dtype)
        tensor = builder.subgraph.tensors[output]
        tensor.type = getattr(circle.TensorType.TensorType, name)
        tensor.quantization = builder.quantization(
            scales, zero_points, quantized_dimension=axis
        )
        builder.operator("QUANTIZE", [x], [output], options=_options("QuantizeOptions"))
        builder.set_outputs(output)
        runtime = self._runtime(builder)
        expected = np.asarray(expected, dtype=dtype)
        shape = [1] * value.ndim
        if len(scales) > 1:
            shape[axis] = len(scales)
        scale = np.asarray(scales, dtype=np.float32).reshape(shape)
        zero_point = np.asarray(zero_points, dtype=np.float32).reshape(shape)
        expected_fake = (expected.astype(np.float32) - zero_point) * scale
        for mode, target in (
            (ExecutionMode.NATIVE, expected),
            (ExecutionMode.FAKE_QUANTIZE, expected_fake),
        ):
            with self.subTest(mode=mode):
                self._assert_output(runtime, value, target, mode)

    def test_saturation_for_every_integer_storage_type(self):
        for name, dtype, minimum, maximum in self._types:
            with self.subTest(dtype=name):
                value = np.array(
                    [-np.inf, -(2.0**80), -1, 0, 1, 2.0**80, np.inf],
                    dtype=np.float32,
                )
                self._assert_quantize(
                    name,
                    dtype,
                    value,
                    [minimum, minimum, max(minimum, -1), 0, 1, maximum, maximum],
                )

    def test_wide_integer_upper_boundary_and_adjacent_float32_values(self):
        for name, dtype, _, maximum in self._types[6:]:
            with self.subTest(dtype=name):
                boundary = np.float32(maximum)
                below = np.nextafter(boundary, np.float32(0))
                above = np.nextafter(boundary, np.float32(np.inf))
                value = np.array([below, boundary, above], dtype=np.float32)
                self._assert_quantize(
                    name, dtype, value, [int(below), maximum, maximum]
                )

    def test_nonunit_per_channel_scales_and_zero_points(self):
        for name, dtype, minimum, maximum in self._types:
            with self.subTest(dtype=name):
                zero_points = [3, 4] if name.startswith("U") else [3, -4]
                value = np.array([[2.0**80, -(2.0**80)], [0.25, 1]], dtype=np.float32)
                self._assert_quantize(
                    name,
                    dtype,
                    value,
                    [[maximum, minimum], [4, zero_points[1] + 1]],
                    scales=[0.5, 2],
                    zero_points=zero_points,
                    axis=1,
                )

    def test_float32_qparam_arithmetic_is_preserved(self):
        # FLOAT32(0.7) / FLOAT32(0.2) rounds to exactly 3.5. Computing this
        # ratio in FLOAT64 instead would put it below the halfway boundary.
        value = np.array([0.7, -0.7], dtype=np.float32)
        self._assert_quantize(
            "INT32",
            np.int32,
            value,
            [7, -8],
            scales=[0.2, 0.2],
            zero_points=[3, -4],
        )

    def test_scalar_empty_and_noncontiguous_inputs(self):
        for name, dtype, minimum, maximum in self._types[6:]:
            for value, expected in (
                (np.array(np.inf, dtype=np.float32), np.array(maximum, dtype=dtype)),
                (np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=dtype)),
                (
                    np.array([[np.inf, 1], [-np.inf, 0]], dtype=np.float32).T,
                    np.array([[maximum, minimum], [1, 0]], dtype=dtype),
                ),
            ):
                with self.subTest(dtype=name, shape=value.shape):
                    self._assert_quantize(name, dtype, value, expected)

    def test_nan_retains_numpy_float32_to_integer_cast_behavior(self):
        for name, dtype, minimum, maximum in self._types:
            matrix = np.tile([np.nan, 1, np.inf, -np.inf], 8).astype(np.float32)
            matrix_2d = matrix.reshape(4, 8)
            for value in (
                np.array(np.nan, dtype=np.float32),
                np.array([np.nan], dtype=np.float32),
                matrix_2d,
                matrix_2d.T,
                matrix_2d[:, ::2],
            ):
                with self.subTest(dtype=name, shape=value.shape, strides=value.strides):
                    # NumPy's NaN cast can depend on the full array's layout.
                    # Compare with the original full-array clip/cast operation.
                    with np.errstate(invalid="ignore"):
                        expected: np.ndarray = np.asarray(
                            np.clip(value, minimum, maximum).astype(dtype)
                        )
                    expected[value >= maximum] = maximum
                    self._assert_quantize(name, dtype, value, expected)

    def test_requantization_uses_the_output_integer_endpoints(self):
        for name, dtype, minimum, maximum in self._types[6:]:
            with self.subTest(dtype=name):
                value = np.array([maximum, minimum, 1], dtype=dtype)
                builder = CircleModelBuilder()
                x = builder.input("x", value.shape, dtype=dtype)
                builder.subgraph.tensors[x].quantization = builder.quantization(
                    [2], [0]
                )
                output = builder.activation(
                    "q",
                    value.shape,
                    dtype=dtype,
                    quantization=builder.quantization([0.5], [3]),
                )
                builder.operator(
                    "QUANTIZE", [x], [output], options=_options("QuantizeOptions")
                )
                builder.set_outputs(output)
                runtime = self._runtime(builder)
                expected = np.array(
                    [maximum, 3 if minimum == 0 else minimum, 7], dtype=dtype
                )
                self._assert_output(runtime, value, expected, ExecutionMode.NATIVE)
                real_input = value.astype(np.float32) * np.float32(2)
                expected_fake = (
                    expected.astype(np.float32) - np.float32(3)
                ) * np.float32(0.5)
                self._assert_output(
                    runtime, real_input, expected_fake, ExecutionMode.FAKE_QUANTIZE
                )

    def test_native_maximum_requires_one_shared_per_tensor_grid(self):
        codes = np.array([-32768, -32767, 0, 32767], dtype=np.int16)
        for scale, zero in ((0.25, 7), (0.5, 7), (0.25, 8)):
            with self.subTest(scale=scale, zero=zero):
                builder = CircleModelBuilder()
                grid = builder.quantization([0.25], [7])
                x = builder.input("x", codes.shape, dtype=np.int16)
                builder.subgraph.tensors[x].quantization = grid
                bound = builder.quantized_constant(
                    "bound", -32767, tensor_type=INT16, scale=[scale], zero_point=[zero]
                )
                out = builder.activation(
                    "y", codes.shape, dtype=np.int16, quantization=grid
                )
                builder.operator(
                    "MAXIMUM",
                    [x, bound],
                    [out],
                    options=_options("MaximumMinimumOptions"),
                )
                builder.set_outputs(out)
                runtime = self._runtime(builder)
                if (scale, zero) == (0.25, 7):
                    self._assert_output(
                        runtime,
                        codes,
                        np.array([-32767, -32767, 0, 32767], dtype=np.int16),
                        ExecutionMode.NATIVE,
                    )
                else:
                    with self.assertRaisesRegex(
                        UnsupportedCircleOperatorError, "MAXIMUM"
                    ):
                        runtime.run([codes])

    def test_native_maximum_rejects_blockwise_quantization_on_any_operand(self):
        # A block scale of 0.1 makes input code 10 smaller than affine code 2,
        # despite the matching scale and zero point on all three tensors.
        codes = np.array([10], dtype=np.int16)
        for name in ("x", "bound", "out"):
            with self.subTest(blockwise=name):
                builder = CircleModelBuilder()
                x = builder.input("x", codes.shape, dtype=np.int16)
                bound = builder.constant("bound", [2], dtype=np.int16)
                out = builder.activation("out", codes.shape, dtype=np.int16)
                for index in (x, bound, out):
                    builder.subgraph.tensors[index].quantization = builder.quantization(
                        [1.0], [0]
                    )
                target = builder.tensor_index(name)
                grid = builder.subgraph.tensors[target].quantization
                assert grid is not None
                grid.detailsType = (
                    circle.QuantizationDetails.QuantizationDetails.BlockwiseQuantization
                )
                grid.details = _options(
                    "BlockwiseQuantization",
                    scales=builder.const_f32("scales", [0.1]),
                    zeroPoints=-1,
                    blockSize=1,
                )
                builder.operator(
                    "MAXIMUM",
                    [x, bound],
                    [out],
                    options=_options("MaximumMinimumOptions"),
                )
                builder.set_outputs(out)
                runtime = self._runtime(builder)
                with self.assertRaisesRegex(UnsupportedCircleOperatorError, "MAXIMUM"):
                    runtime.run([codes], mode=ExecutionMode.NATIVE)

    def test_quantized_pad_uses_wide_zero_codes_and_keeps_input_codes(self):
        for name, dtype, minimum, maximum in self._types[6:]:
            with self.subTest(dtype=name):
                zero_point = min(maximum, 2**63 - 1)
                # UINT64 zero points are serialized as INT64. Its FLOAT32 qparam
                # rounds this zero point to 2**63, which is still representable.
                zero_code = 2**63 if name == "UINT64" else maximum
                value = np.array([maximum, minimum], dtype=dtype)
                builder = CircleModelBuilder()
                x = builder.input("x", value.shape, dtype=dtype)
                qparams = builder.quantization([1], [zero_point])
                builder.subgraph.tensors[x].quantization = qparams
                paddings = builder.const_i32("paddings", [[1, 1]])
                output = builder.activation(
                    "padded", [4], dtype=dtype, quantization=qparams
                )
                builder.operator(
                    "PAD", [x, paddings], [output], options=_options("PadOptions")
                )
                builder.set_outputs(output)
                runtime = self._runtime(builder)
                expected = np.array(
                    [zero_code, maximum, minimum, zero_code], dtype=dtype
                )
                self._assert_output(runtime, value, expected, ExecutionMode.NATIVE)
                real_input = value.astype(np.float32) - np.float32(zero_point)
                expected_fake = np.array(
                    [0, real_input[0], real_input[1], 0], dtype=np.float32
                )
                self._assert_output(
                    runtime, real_input, expected_fake, ExecutionMode.FAKE_QUANTIZE
                )


class QuantizeDequantizeKernelTest(unittest.TestCase):
    def _quantize_model(
        self, tensor_type: int, scale: float, zero_point: int, count: int
    ):
        builder = CircleModelBuilder()
        x = builder.input("x", [count])
        out = builder.activation("q", [count], dtype=np.uint8)
        tensor = builder.subgraph.tensors[out]
        tensor.type = tensor_type
        tensor.quantization = builder.quantization([scale], [zero_point])
        builder.operator("QUANTIZE", [x], [out], options=_options("QuantizeOptions"))
        builder.set_outputs(out)
        return CircleReferenceRuntime(builder.build())

    def test_quantize_rounds_half_away_from_zero_and_clamps(self):
        runtime = self._quantize_model(UINT8, scale=0.5, zero_point=128, count=6)
        value = np.array([0.25, -0.25, 0.75, 1.25, 100.0, -100.0], dtype=np.float32)
        result = runtime.run((value,)).outputs[0]
        # 0.25/0.5 = 0.5 -> 1, -0.5 -> -1, 1.5 -> 2, 2.5 -> 3, clamps at 255 / 0
        np.testing.assert_array_equal(
            result, np.array([129, 127, 130, 131, 255, 0], dtype=np.uint8)
        )
        self.assertEqual(result.dtype, np.uint8)

    def test_quantize_to_int16_symmetric(self):
        runtime = self._quantize_model(INT16, scale=0.001, zero_point=0, count=3)
        value = np.array([1.0, -1.0, 40.0], dtype=np.float32)
        result = runtime.run((value,)).outputs[0]
        np.testing.assert_array_equal(
            result, np.array([1000, -1000, 32767], dtype=np.int16)
        )

    def test_dequantize_per_tensor_and_per_channel(self):
        builder = CircleModelBuilder()
        per_tensor = builder.quantized_constant(
            "w8",
            [[0, 128], [255, 130]],
            tensor_type=UINT8,
            scale=[0.5],
            zero_point=[128],
        )
        per_channel = builder.quantized_constant(
            "w8c",
            [[0, 128], [255, 130]],
            tensor_type=UINT8,
            scale=[0.5, 0.1],
            zero_point=[128, 130],
            quantized_dimension=1,
        )
        out_a = builder.activation("a", [2, 2])
        out_b = builder.activation("b", [2, 2])
        builder.operator(
            "DEQUANTIZE", [per_tensor], [out_a], options=_options("DequantizeOptions")
        )
        builder.operator(
            "DEQUANTIZE", [per_channel], [out_b], options=_options("DequantizeOptions")
        )
        builder.set_outputs(out_a, out_b)
        result = CircleReferenceRuntime(builder.build()).run(())
        np.testing.assert_allclose(
            result.outputs[0], [[-64.0, 0.0], [63.5, 1.0]], rtol=1e-6
        )
        np.testing.assert_allclose(
            result.outputs[1], [[-64.0, -0.2], [63.5, 0.0]], rtol=1e-5, atol=1e-6
        )

    def test_per_channel_axis_mismatch_is_rejected(self):
        builder = CircleModelBuilder()
        weights = builder.quantized_constant(
            "w",
            [[0, 128, 1]],
            tensor_type=UINT8,
            scale=[0.5, 0.1],
            zero_point=[128, 130],
            quantized_dimension=1,
        )
        out = builder.activation("out", [1, 3])
        builder.operator(
            "DEQUANTIZE", [weights], [out], options=_options("DequantizeOptions")
        )
        builder.set_outputs(out)
        with self.assertRaisesRegex(
            CircleRuntimeValidationError,
            "2 per-channel scales on quantized dimension 1",
        ):
            CircleReferenceRuntime(builder.build()).run(())

    def test_non_positive_scale_is_rejected(self):
        builder = CircleModelBuilder()
        weights = builder.quantized_constant(
            "w", [1, 2], tensor_type=UINT8, scale=[0.0], zero_point=[0]
        )
        out = builder.activation("out", [2])
        builder.operator(
            "DEQUANTIZE", [weights], [out], options=_options("DequantizeOptions")
        )
        builder.set_outputs(out)
        with self.assertRaisesRegex(
            CircleRuntimeValidationError, "non-positive or non-finite"
        ):
            CircleReferenceRuntime(builder.build()).run(())

    def test_dequantize_without_qparams_is_rejected(self):
        builder = CircleModelBuilder()
        x = builder.input("x", [2], dtype=np.int32)
        out = builder.activation("out", [2])
        builder.operator(
            "DEQUANTIZE", [x], [out], options=_options("DequantizeOptions")
        )
        builder.set_outputs(out)
        with self.assertRaisesRegex(
            UnsupportedCircleOperatorError, "carries no quantization parameters"
        ):
            CircleReferenceRuntime(builder.build()).run(
                (np.array([1, 2], dtype=np.int32),)
            )


class QuantizedPadTest(unittest.TestCase):
    def _pad_document(
        self, value, paddings, *, qparams=None, output_qparams=None, constant=None
    ):
        builder = CircleModelBuilder()
        x = builder.input("x", value.shape, dtype=value.dtype)
        builder.subgraph.tensors[x].quantization = qparams
        widths = builder.const_i32("paddings", paddings)
        output_shape = tuple(
            size + before + after
            for size, (before, after) in zip(value.shape, paddings)
        )
        if output_qparams is None:
            output_qparams = qparams
        output = builder.activation(
            "padded", output_shape, dtype=value.dtype, quantization=output_qparams
        )
        inputs = [x, widths]
        if constant is None:
            name, options = "PAD", "PadOptions"
        else:
            name, options = "PADV2", "PadV2Options"
            padding_value = builder.constant("constant", constant, dtype=value.dtype)
            builder.subgraph.tensors[padding_value].quantization = qparams
            inputs.append(padding_value)
        builder.operator(name, inputs, [output], options=_options(options))
        if qparams is None:
            builder.set_outputs(output)
        else:
            dequantized = builder.activation("dequantized", output_shape)
            builder.operator(
                "DEQUANTIZE",
                [output],
                [dequantized],
                options=_options("DequantizeOptions"),
            )
            builder.set_outputs(output, dequantized)
        document = CircleDocument.from_bytes(builder.build().to_bytes())
        self.assertTrue(document.verify(raise_on_error=False).ok)
        return document

    def _assert_quantized_pad(self, document, value, expected_raw, expected_real):
        runtime = CircleReferenceRuntime(document)
        original = value.copy()
        value.setflags(write=False)
        expected_raw = np.asarray(expected_raw, dtype=value.dtype)
        expected_real = np.asarray(expected_real, dtype=np.float32)
        quantization = runtime.program.tensor(0).quantization
        assert quantization is not None
        scale = np.asarray(quantization.scale, dtype=np.float32)
        zero_point = np.asarray(quantization.zero_point, dtype=np.float32)
        real_input = (value.astype(np.float32) - zero_point) * scale
        for _ in range(2):
            native = runtime.run((value,), mode=ExecutionMode.NATIVE)
            np.testing.assert_array_equal(native.outputs[0], expected_raw)
            np.testing.assert_array_equal(native.outputs[1], expected_real)
            self.assertEqual(native.outputs[0].dtype, value.dtype)
            self.assertFalse(np.shares_memory(native.outputs[0], value))
            # These test inputs are exactly representable on their serialized grid.
            fake = runtime.run((real_input,), mode=ExecutionMode.FAKE_QUANTIZE)
            for output in fake.outputs:
                np.testing.assert_array_equal(output, expected_real)
                self.assertEqual(output.dtype, np.float32)
            np.testing.assert_array_equal(value, original)
            self.assertFalse(value.flags.writeable)

    def test_per_tensor_pad_inserts_real_zero(self):
        for dtype, scale, zero_point, raw, real in (
            (np.uint8, 0.5, 128, [130, 132], [1, 2]),
            (np.int8, 1.5, -3, [-1, 1], [3, 6]),
            (np.int8, 0.5, 0, [2, 4], [1, 2]),
        ):
            with self.subTest(dtype=dtype, zero_point=zero_point):
                value = np.asarray(raw, dtype=dtype)
                qparams = CircleModelBuilder.quantization([scale], [zero_point])
                document = self._pad_document(value, [[1, 1]], qparams=qparams)
                self._assert_quantized_pad(
                    document, value, [zero_point, *raw, zero_point], [0, *real, 0]
                )

    def test_per_channel_pad_outside_channel_axis(self):
        source: np.ndarray = np.array([[5, 7], [-3, -2]], dtype=np.int8)
        value = source.T
        self.assertFalse(value.flags.c_contiguous)
        qparams = CircleModelBuilder.quantization(
            [0.5, 2], [3, -4], quantized_dimension=1
        )
        document = self._pad_document(value, [[1, 1], [0, 0]], qparams=qparams)
        self._assert_quantized_pad(
            document,
            value,
            [[3, -4], [5, -3], [7, -2], [3, -4]],
            [[0, 0], [1, 2], [2, 4], [0, 0]],
        )

    def test_channel_axis_padding_uses_aligned_output_qparams(self):
        value = np.array([[5, -3], [7, -2]], dtype=np.int8)
        qparams = CircleModelBuilder.quantization(
            [0.5, 2], [3, -4], quantized_dimension=1
        )
        output_qparams = CircleModelBuilder.quantization(
            [1, 0.5, 2, 1], [9, 3, -4, -8], quantized_dimension=1
        )
        document = self._pad_document(
            value, [[0, 0], [1, 1]], qparams=qparams, output_qparams=output_qparams
        )
        self._assert_quantized_pad(
            document,
            value,
            [[9, 5, -3, -8], [9, 7, -2, -8]],
            [[0, 1, 2, 0], [0, 2, 4, 0]],
        )

    def test_output_channel_count_mismatch_is_rejected(self):
        value = np.array([[5, -3]], dtype=np.int8)
        qparams = CircleModelBuilder.quantization(
            [0.5, 2], [3, -4], quantized_dimension=1
        )
        document = self._pad_document(value, [[0, 0], [1, 1]], qparams=qparams)
        with self.assertRaisesRegex(
            CircleRuntimeValidationError,
            "2 per-channel scales on quantized dimension 1.*does not match shape",
        ):
            CircleReferenceRuntime(document).run((value,))

    def test_dynamic_pad_uses_actual_shape_including_empty_input(self):
        value = np.array([130, 132], dtype=np.uint8)
        qparams = CircleModelBuilder.quantization([0.5], [128])
        document = self._pad_document(value, [[1, 1]], qparams=qparams)
        graph = document.subgraph()
        for index in (*graph.inputs, *graph.outputs):
            graph.tensors[index].shape = [1]
            graph.tensors[index].shapeSignature = [-1]
        document = CircleDocument.from_bytes(document.to_bytes())
        self.assertTrue(document.verify(raise_on_error=False).ok)
        cases: tuple[tuple[list[int], list[int]], ...] = (
            ([], []),
            ([134], [3]),
            ([130, 132], [1, 2]),
        )
        for raw, real in cases:
            with self.subTest(raw=raw):
                self._assert_quantized_pad(
                    document,
                    np.asarray(raw, dtype=np.uint8),
                    [128, *raw, 128],
                    [0, *real, 0],
                )

    def test_scalar_pad_retains_existing_rejection(self):
        value = np.array(130, dtype=np.uint8)
        qparams = CircleModelBuilder.quantization([0.5], [128])
        document = self._pad_document(
            value, np.empty((0, 2), dtype=np.int32), qparams=qparams
        )
        with self.assertRaisesRegex(
            CircleRuntimeValidationError, "pad_width.*must be of integral type"
        ):
            CircleReferenceRuntime(document).run((value,))

    def test_output_dtype_mismatch_is_not_hidden_by_casting(self):
        value = np.array([-1, 1], dtype=np.int8)
        qparams = CircleModelBuilder.quantization([1.5], [-3])
        document = self._pad_document(value, [[1, 1]], qparams=qparams)
        graph = document.subgraph()
        graph.tensors[graph.outputs[0]].type = INT16
        document = CircleDocument.from_bytes(document.to_bytes())
        self.assertTrue(document.verify(raise_on_error=False).ok)
        with self.assertRaisesRegex(
            CircleRuntimeValidationError, "dtype int8.*requires INT16"
        ):
            CircleReferenceRuntime(document).run((value,))

    def test_unquantized_pad_keeps_raw_zero(self):
        for dtype in (np.float32, np.int32):
            with self.subTest(dtype=dtype):
                value: np.ndarray = np.array([1, 2], dtype=dtype)
                original = value.copy()
                runtime = CircleReferenceRuntime(self._pad_document(value, [[1, 1]]))
                for mode in ExecutionMode:
                    result = runtime.run((value,), mode=mode).outputs[0]
                    np.testing.assert_array_equal(
                        result, np.array([0, 1, 2, 0], dtype=dtype)
                    )
                    self.assertEqual(result.dtype, value.dtype)
                    np.testing.assert_array_equal(value, original)

    def test_padv2_keeps_explicit_nonzero_constant(self):
        value = np.array([130, 132], dtype=np.uint8)
        qparams = CircleModelBuilder.quantization([0.5], [128])
        document = self._pad_document(value, [[1, 1]], qparams=qparams, constant=132)
        self._assert_quantized_pad(document, value, [132, 130, 132, 132], [2, 1, 2, 2])

    def test_zero_padv2_canonicalization_preserves_native_values(self):
        value = np.array([130, 132], dtype=np.uint8)
        qparams = CircleModelBuilder.quantization([0.5], [128])
        document = self._pad_document(value, [[1, 1]], qparams=qparams, constant=128)
        self._assert_quantized_pad(document, value, [128, 130, 132, 128], [0, 1, 2, 0])
        result = CanonicalizeEquivalentOpsPass().run(document, CirclePassContext())
        self.assertTrue(result.modified)
        self.assertEqual(
            operator_builtin_code(document.model, document.subgraph().operators[0]),
            circle.BuiltinOperator.BuiltinOperator.PAD,
        )
        optimized = CircleDocument.from_bytes(document.to_bytes())
        self.assertTrue(optimized.verify(raise_on_error=False).ok)
        self._assert_quantized_pad(optimized, value, [128, 130, 132, 128], [0, 1, 2, 0])


class PackedFourBitConstantTest(unittest.TestCase):
    def _packed(self, tensor_type: int, payload: bytes, count: int) -> np.ndarray:
        builder = CircleModelBuilder()
        buffer = circle.Buffer.BufferT()
        setattr(buffer, "data", np.frombuffer(payload, dtype=np.uint8).copy())
        builder.model.buffers.append(buffer)
        dtype = np.uint8 if tensor_type == UINT4 else np.int8
        index = builder._add_tensor(
            "packed", [count], dtype=dtype, buffer_index=len(builder.model.buffers) - 1
        )
        tensor = builder.subgraph.tensors[index]
        tensor.type = tensor_type
        tensor.quantization = builder.quantization([1.0], [0])
        out = builder.activation("out", [count])
        builder.operator(
            "DEQUANTIZE", [index], [out], options=_options("DequantizeOptions")
        )
        builder.set_outputs(out)
        return CircleReferenceRuntime(builder.build()).run(()).outputs[0]

    def test_uint4_low_nibble_first_with_odd_count(self):
        # bytes: 0x21 -> [1, 2], 0x03 -> [3] (upper nibble of the last byte unused)
        result = self._packed(UINT4, bytes([0x21, 0x03]), 3)
        np.testing.assert_array_equal(result, [1.0, 2.0, 3.0])

    def test_int4_sign_extension(self):
        # 0xF8 -> low nibble 8 -> -8, high nibble F -> -1; 0x07 -> 7
        result = self._packed(INT4, bytes([0xF8, 0x07]), 3)
        np.testing.assert_array_equal(result, [-8.0, -1.0, 7.0])

    def test_payload_length_is_validated(self):
        with self.assertRaisesRegex(CircleRuntimeValidationError, "requires 2 bytes"):
            self._packed(UINT4, bytes([0x21]), 3)


class FakeQuantizeModeTest(unittest.TestCase):
    """Compare fake-quantize execution against a hand-written float model."""

    def _quantized_fc(self):
        """x(u8) -> FULLY_CONNECTED(u8 weights, i32 bias) -> y(u8), plus RESHAPE."""

        builder = CircleModelBuilder()
        x = builder.activation(
            "x", [1, 2], dtype=np.uint8, quantization=builder.quantization([0.5], [128])
        )
        builder.subgraph.inputs.append(x)
        # weights [[1, -1], [2, 0]] stored as uint8 with zero point 128 and scale 1.0
        weights = builder.quantized_constant(
            "w",
            [[129, 127], [130, 128]],
            tensor_type=UINT8,
            scale=[1.0],
            zero_point=[128],
        )
        # bias [0.5, -1.0] stored as int32 with scale 0.5 (input scale * weight scale)
        bias = builder.quantized_constant(
            "b", [1, -2], tensor_type=INT32, scale=[0.5], zero_point=[0]
        )
        y = builder.activation(
            "y", [1, 2], dtype=np.uint8, quantization=builder.quantization([0.25], [0])
        )
        builder.operator(
            "FULLY_CONNECTED",
            [x, weights, bias],
            [y],
            options=_options("FullyConnectedOptions", keepNumDims=True),
        )
        shape = builder.const_i32("shape", [2])
        out = builder.activation(
            "out", [2], dtype=np.uint8, quantization=builder.quantization([0.25], [0])
        )
        builder.operator(
            "RESHAPE",
            [y, shape],
            [out],
            options=_options("ReshapeOptions", newShape=[2]),
        )
        builder.set_outputs(out)
        return CircleReferenceRuntime(builder.build())

    def test_fake_quantized_execution_matches_hand_computation(self):
        runtime = self._quantized_fc()
        value = np.array([[1.3, -0.4]], dtype=np.float32)
        result = runtime.run((value,), mode=ExecutionMode.FAKE_QUANTIZE).outputs[0]

        # input fake-quant on grid 0.5: 1.3 -> 1.5, -0.4 -> -0.5
        # FC: [1.5*1 + (-0.5)*(-1) + 0.5, 1.5*2 + (-0.5)*0 - 1.0] = [2.5, 2.0]
        # output grid 0.25 with zero point 0: unchanged; RESHAPE passes through.
        np.testing.assert_array_equal(result, np.array([2.5, 2.0], dtype=np.float32))
        self.assertEqual(result.dtype, np.float32)

    def test_output_is_clamped_to_the_output_grid(self):
        runtime = self._quantized_fc()
        value = np.array([[70.0, 0.0]], dtype=np.float32)
        result = runtime.run((value,), mode=ExecutionMode.FAKE_QUANTIZE).outputs[0]
        # input clamps to (255-128)*0.5 = 63.5; FC -> [64.0, 126.0]; output max = 255*0.25 = 63.75
        np.testing.assert_array_equal(
            result, np.array([63.75, 63.75], dtype=np.float32)
        )

        value = np.array([[60.0, 0.0]], dtype=np.float32)
        result = runtime.run((value,), mode=ExecutionMode.FAKE_QUANTIZE).outputs[0]
        # 60.0 is representable; FC -> [60.5, 119.0]; only the second value clamps.
        np.testing.assert_array_equal(result, np.array([60.5, 63.75], dtype=np.float32))

    def test_fake_quantize_mode_requires_float_inputs_for_quantized_tensors(self):
        runtime = self._quantized_fc()
        with self.assertRaisesRegex(
            CircleRuntimeValidationError, r"FLOAT32 \(dequantized UINT8\)"
        ):
            runtime.run(
                (np.array([[1, 2]], dtype=np.uint8),), mode=ExecutionMode.FAKE_QUANTIZE
            )

    def test_native_mode_rejects_quantized_fc_but_runs_quantize_dequantize(self):
        runtime = self._quantized_fc()
        with self.assertRaisesRegex(
            UnsupportedCircleOperatorError, "FULLY_CONNECTED on integer quantized"
        ):
            runtime.run((np.array([[1, 2]], dtype=np.uint8),))

        builder = CircleModelBuilder()
        x = builder.input("x", [2])
        q = builder.activation(
            "q", [2], dtype=np.uint8, quantization=builder.quantization([0.5], [128])
        )
        builder.operator("QUANTIZE", [x], [q], options=_options("QuantizeOptions"))
        dq = builder.activation("dq", [2])
        builder.operator("DEQUANTIZE", [q], [dq], options=_options("DequantizeOptions"))
        builder.set_outputs(q, dq)
        result = CircleReferenceRuntime(builder.build()).run(
            (np.array([0.3, -70.0], dtype=np.float32),)
        )
        np.testing.assert_array_equal(
            result.outputs[0], np.array([129, 0], dtype=np.uint8)
        )
        np.testing.assert_array_equal(
            result.outputs[1], np.array([0.5, -64.0], dtype=np.float32)
        )

    def test_probe_uses_fake_quantize_mode_for_quantized_models(self):
        runtime = self._quantized_fc()
        self.assertTrue(runtime.has_quantized_activations())
        result = runtime.probe_static_contracts()
        self.assertEqual(result.outputs[0].dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
