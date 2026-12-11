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

"""Hand-computed checks for convolution, pooling, matrix, resize, and norm kernels.

Fixtures use NHWC activations and Circle filter layouts. Expected values are
derived by hand (or with an independent scalar formula written in the test),
never by calling the runtime.
"""

from __future__ import annotations

import math
import unittest
from typing import Any

import numpy as np
from circle_schema import circle
from flatbuffers import flexbuffers
from tico.circle.runtime import (
    CircleReferenceRuntime,
    CircleRuntimeValidationError,
    ExecutionMode,
    UnsupportedCircleOperatorError,
)

from test.support.circle.builder import CircleModelBuilder

SAME = 0
VALID = 1


def _options(name: str, **fields: Any) -> Any:
    options = getattr(getattr(circle, name), f"{name}T")()
    for key, value in fields.items():
        setattr(options, key, value)
    return options


def _run(builder: CircleModelBuilder, *inputs: np.ndarray) -> np.ndarray:
    return CircleReferenceRuntime(builder.build()).run(inputs).outputs[0]


class Conv2DTest(unittest.TestCase):
    def test_valid_conv_with_stride_and_bias(self):
        """3x3 single-channel image, 2x2 filter of ones, stride 2 -> 1x1 output."""

        builder = CircleModelBuilder()
        x = builder.input("x", [1, 3, 3, 1])
        filters = builder.const_f32("filter", np.ones((1, 2, 2, 1), dtype=np.float32))
        bias = builder.const_f32("bias", [0.5])
        out = builder.activation("out", [1, 1, 1, 1])
        builder.operator(
            "CONV_2D",
            [x, filters, bias],
            [out],
            options=_options(
                "Conv2DOptions",
                padding=VALID,
                strideH=2,
                strideW=2,
                dilationHFactor=1,
                dilationWFactor=1,
            ),
        )
        builder.set_outputs(out)
        image = np.arange(9, dtype=np.float32).reshape((1, 3, 3, 1))
        # window [[0,1],[3,4]] -> 8, plus bias 0.5
        np.testing.assert_array_equal(_run(builder, image), [[[[8.5]]]])

    def test_same_padding_puts_extra_padding_at_the_end(self):
        """2x2 image, 2x2 filter, stride 1, SAME: total pad 1 -> bottom/right only."""

        builder = CircleModelBuilder()
        x = builder.input("x", [1, 2, 2, 1])
        filters = builder.const_f32("filter", np.ones((1, 2, 2, 1), dtype=np.float32))
        out = builder.activation("out", [1, 2, 2, 1])
        builder.operator(
            "CONV_2D",
            [x, filters, -1],
            [out],
            options=_options(
                "Conv2DOptions",
                padding=SAME,
                strideH=1,
                strideW=1,
                dilationHFactor=1,
                dilationWFactor=1,
            ),
        )
        builder.set_outputs(out)
        image = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32).reshape(
            (1, 2, 2, 1)
        )
        expected = np.array([[10.0, 6.0], [7.0, 4.0]], dtype=np.float32).reshape(
            (1, 2, 2, 1)
        )
        np.testing.assert_array_equal(_run(builder, image), expected)

    def test_multi_channel_filter_layout_ohwi_and_fused_relu(self):
        builder = CircleModelBuilder()
        x = builder.input("x", [1, 1, 1, 2])
        # Two output channels: [ic0 + 2*ic1, -(ic0 + ic1)]
        filters = builder.const_f32(
            "filter", np.array([[[[1.0, 2.0]]], [[[-1.0, -1.0]]]], dtype=np.float32)
        )
        bias = builder.const_f32("bias", [0.0, 0.0])
        out = builder.activation("out", [1, 1, 1, 2])
        builder.operator(
            "CONV_2D",
            [x, filters, bias],
            [out],
            options=_options(
                "Conv2DOptions",
                padding=VALID,
                strideH=1,
                strideW=1,
                dilationHFactor=1,
                dilationWFactor=1,
                fusedActivationFunction=1,
            ),
        )
        builder.set_outputs(out)
        image = np.array([[[[3.0, 5.0]]]], dtype=np.float32)
        np.testing.assert_array_equal(_run(builder, image), [[[[13.0, 0.0]]]])

    def test_dilation(self):
        builder = CircleModelBuilder()
        x = builder.input("x", [1, 3, 3, 1])
        filters = builder.const_f32("filter", np.ones((1, 2, 2, 1), dtype=np.float32))
        out = builder.activation("out", [1, 1, 1, 1])
        builder.operator(
            "CONV_2D",
            [x, filters, -1],
            [out],
            options=_options(
                "Conv2DOptions",
                padding=VALID,
                strideH=1,
                strideW=1,
                dilationHFactor=2,
                dilationWFactor=2,
            ),
        )
        builder.set_outputs(out)
        image = np.arange(9, dtype=np.float32).reshape((1, 3, 3, 1))
        # corners: 0 + 2 + 6 + 8
        np.testing.assert_array_equal(_run(builder, image), [[[[16.0]]]])

    def test_channel_mismatch_is_rejected(self):
        builder = CircleModelBuilder()
        x = builder.input("x", [1, 2, 2, 3])
        filters = builder.const_f32("filter", np.ones((1, 1, 1, 2), dtype=np.float32))
        out = builder.activation("out", [1, 2, 2, 1])
        builder.operator(
            "CONV_2D",
            [x, filters, -1],
            [out],
            options=_options("Conv2DOptions", padding=VALID, strideH=1, strideW=1),
        )
        builder.set_outputs(out)
        with self.assertRaisesRegex(
            CircleRuntimeValidationError, "filter input channels 2"
        ):
            _run(builder, np.zeros((1, 2, 2, 3), dtype=np.float32))


class DepthwiseConv2DTest(unittest.TestCase):
    def test_depth_multiplier_channel_order(self):
        """Two input channels, multiplier 2: output channel oc = ic * 2 + m."""

        builder = CircleModelBuilder()
        x = builder.input("x", [1, 1, 1, 2])
        # filter [1, 1, 1, 4]: oc0 = ic0*1, oc1 = ic0*10, oc2 = ic1*100, oc3 = ic1*1000
        filters = builder.const_f32(
            "filter", np.array([[[[1.0, 10.0, 100.0, 1000.0]]]], dtype=np.float32)
        )
        bias = builder.const_f32("bias", [0.0, 0.0, 0.0, 0.0])
        out = builder.activation("out", [1, 1, 1, 4])
        builder.operator(
            "DEPTHWISE_CONV_2D",
            [x, filters, bias],
            [out],
            options=_options(
                "DepthwiseConv2DOptions",
                padding=VALID,
                strideH=1,
                strideW=1,
                depthMultiplier=2,
                dilationHFactor=1,
                dilationWFactor=1,
            ),
        )
        builder.set_outputs(out)
        image = np.array([[[[2.0, 3.0]]]], dtype=np.float32)
        np.testing.assert_array_equal(
            _run(builder, image), [[[[2.0, 20.0, 300.0, 3000.0]]]]
        )

    def test_same_padding_spatial_window(self):
        builder = CircleModelBuilder()
        x = builder.input("x", [1, 2, 2, 1])
        filters = builder.const_f32("filter", np.ones((1, 3, 3, 1), dtype=np.float32))
        bias = builder.const_f32("bias", [1.0])
        out = builder.activation("out", [1, 2, 2, 1])
        builder.operator(
            "DEPTHWISE_CONV_2D",
            [x, filters, bias],
            [out],
            options=_options(
                "DepthwiseConv2DOptions",
                padding=SAME,
                strideH=1,
                strideW=1,
                depthMultiplier=1,
            ),
        )
        builder.set_outputs(out)
        image = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32).reshape(
            (1, 2, 2, 1)
        )
        # every 3x3 window covers the whole image (pad 1 on each side): sum 10 + bias 1
        np.testing.assert_array_equal(
            _run(builder, image), np.full((1, 2, 2, 1), 11.0, dtype=np.float32)
        )


class TransposeConvTest(unittest.TestCase):
    def _transpose_conv(
        self,
        image: np.ndarray,
        filters: np.ndarray,
        output_shape: list[int],
        *,
        stride: int,
        padding: int,
        bias: list[float] | None = None,
    ) -> np.ndarray:
        builder = CircleModelBuilder()
        shape = builder.const_i32("output_shape", output_shape)
        weight = builder.const_f32("filter", filters)
        x = builder.input("x", list(image.shape))
        inputs = [shape, weight, x]
        if bias is not None:
            inputs.append(builder.const_f32("bias", bias))
        else:
            inputs.append(-1)
        out = builder.activation("out", output_shape)
        builder.operator(
            "TRANSPOSE_CONV",
            inputs,
            [out],
            options=_options(
                "TransposeConvOptions", padding=padding, strideH=stride, strideW=stride
            ),
        )
        builder.set_outputs(out)
        return _run(builder, image)

    def test_valid_stride_two_scatter(self):
        """1x2 input, 2x2 filter of ones, stride 2 -> each input pixel fills a 2x2 block."""

        image = np.array([[[[1.0], [2.0]]]], dtype=np.float32)  # [1, 1, 2, 1]
        filters = np.ones((1, 2, 2, 1), dtype=np.float32)  # [oc, kh, kw, ic]
        result = self._transpose_conv(
            image, filters, [1, 2, 4, 1], stride=2, padding=VALID, bias=[0.5]
        )
        expected = np.array(
            [[[1.5], [1.5], [2.5], [2.5]], [[1.5], [1.5], [2.5], [2.5]]],
            dtype=np.float32,
        )[None]
        np.testing.assert_array_equal(result, expected)

    def test_same_padding_crops_symmetrically(self):
        """2x2 input, 3x3 filter of ones, stride 1, SAME output 2x2 -> pad 1 on each side."""

        image = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32).reshape(
            (1, 2, 2, 1)
        )
        filters = np.ones((1, 3, 3, 1), dtype=np.float32)
        result = self._transpose_conv(
            image, filters, [1, 2, 2, 1], stride=1, padding=SAME
        )
        # Full 4x4 scatter of a 2x2 image with a 3x3 ones filter, cropped by one
        # on each side, leaves every position covering the entire image: 10.
        np.testing.assert_array_equal(
            result, np.full((1, 2, 2, 1), 10.0, dtype=np.float32)
        )

    def test_output_shape_must_match_batch_and_channels(self):
        image = np.zeros((1, 1, 1, 1), dtype=np.float32)
        filters = np.ones((2, 1, 1, 1), dtype=np.float32)
        with self.assertRaisesRegex(
            CircleRuntimeValidationError,
            "does not match batch 1 and filter output channels 2",
        ):
            self._transpose_conv(image, filters, [1, 1, 1, 1], stride=1, padding=VALID)


class PoolingTest(unittest.TestCase):
    def _pool(
        self, builtin: str, image: np.ndarray, out_shape: list[int], **fields: Any
    ) -> np.ndarray:
        builder = CircleModelBuilder()
        x = builder.input("x", list(image.shape))
        out = builder.activation("out", out_shape)
        builder.operator(
            builtin, [x], [out], options=_options("Pool2DOptions", **fields)
        )
        builder.set_outputs(out)
        return _run(builder, image)

    def test_average_pool_same_padding_excludes_padded_cells(self):
        image = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32).reshape(
            (1, 2, 2, 1)
        )
        result = self._pool(
            "AVERAGE_POOL_2D",
            image,
            [1, 2, 2, 1],
            padding=SAME,
            strideH=1,
            strideW=1,
            filterHeight=2,
            filterWidth=2,
        )
        # windows: {1,2,3,4}->2.5, {2,4}->3, {3,4}->3.5, {4}->4
        expected = np.array([[2.5, 3.0], [3.5, 4.0]], dtype=np.float32).reshape(
            (1, 2, 2, 1)
        )
        np.testing.assert_array_equal(result, expected)

    def test_max_pool_valid_with_stride(self):
        image = np.arange(16, dtype=np.float32).reshape((1, 4, 4, 1))
        result = self._pool(
            "MAX_POOL_2D",
            image,
            [1, 2, 2, 1],
            padding=VALID,
            strideH=2,
            strideW=2,
            filterHeight=2,
            filterWidth=2,
        )
        expected = np.array([[5.0, 7.0], [13.0, 15.0]], dtype=np.float32).reshape(
            (1, 2, 2, 1)
        )
        np.testing.assert_array_equal(result, expected)

    def test_max_pool_same_padding_ignores_padding(self):
        image = np.array([[-1.0, -2.0], [-3.0, -4.0]], dtype=np.float32).reshape(
            (1, 2, 2, 1)
        )
        result = self._pool(
            "MAX_POOL_2D",
            image,
            [1, 1, 1, 1],
            padding=SAME,
            strideH=2,
            strideW=2,
            filterHeight=3,
            filterWidth=3,
        )
        np.testing.assert_array_equal(result, [[[[-1.0]]]])


class MatrixTest(unittest.TestCase):
    def test_fully_connected_keep_num_dims_and_optional_bias(self):
        builder = CircleModelBuilder()
        x = builder.input("x", [2, 1, 2])
        weights = builder.const_f32("weights", [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        out = builder.activation("out", [2, 1, 3])
        builder.operator(
            "FULLY_CONNECTED",
            [x, weights, -1],
            [out],
            options=_options(
                "FullyConnectedOptions", keepNumDims=True, weightsFormat=0
            ),
        )
        builder.set_outputs(out)
        value = np.array([[[1.0, 1.0]], [[0.0, 2.0]]], dtype=np.float32)
        np.testing.assert_array_equal(
            _run(builder, value), [[[3.0, 7.0, 11.0]], [[4.0, 8.0, 12.0]]]
        )

    def test_fully_connected_flattens_without_keep_num_dims(self):
        builder = CircleModelBuilder()
        x = builder.input("x", [1, 2, 2])
        weights = builder.const_f32("weights", [[1.0, 0.0]])
        bias = builder.const_f32("bias", [10.0])
        out = builder.activation("out", [2, 1])
        builder.operator(
            "FULLY_CONNECTED",
            [x, weights, bias],
            [out],
            options=_options("FullyConnectedOptions", keepNumDims=False),
        )
        builder.set_outputs(out)
        value = np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32)
        np.testing.assert_array_equal(_run(builder, value), [[11.0], [13.0]])

    def test_fully_connected_rejects_shuffled_weights_format(self):
        builder = CircleModelBuilder()
        x = builder.input("x", [1, 2])
        weights = builder.const_f32("weights", [[1.0, 0.0]])
        out = builder.activation("out", [1, 1])
        builder.operator(
            "FULLY_CONNECTED",
            [x, weights, -1],
            [out],
            options=_options("FullyConnectedOptions", weightsFormat=1),
        )
        builder.set_outputs(out)
        with self.assertRaisesRegex(UnsupportedCircleOperatorError, "weightsFormat 1"):
            _run(builder, np.zeros((1, 2), dtype=np.float32))

    def test_batch_matmul_with_broadcast_and_adjoint(self):
        builder = CircleModelBuilder()
        lhs = builder.input("lhs", [2, 2, 3])
        rhs = builder.const_f32("rhs", np.arange(6, dtype=np.float32).reshape(1, 2, 3))
        out = builder.activation("out", [2, 2, 2])
        builder.operator(
            "BATCH_MATMUL",
            [lhs, rhs],
            [out],
            options=_options("BatchMatMulOptions", adjointLhs=False, adjointRhs=True),
        )
        builder.set_outputs(out)
        value = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
        expected = np.matmul(
            value, np.swapaxes(np.arange(6, dtype=np.float32).reshape(1, 2, 3), -1, -2)
        )
        np.testing.assert_array_equal(_run(builder, value), expected)

    def test_batch_matmul_contraction_mismatch_is_rejected(self):
        builder = CircleModelBuilder()
        lhs = builder.input("lhs", [2, 3])
        rhs = builder.const_f32("rhs", np.zeros((2, 3), dtype=np.float32))
        out = builder.activation("out", [2, 3])
        builder.operator(
            "BATCH_MATMUL", [lhs, rhs], [out], options=_options("BatchMatMulOptions")
        )
        builder.set_outputs(out)
        with self.assertRaisesRegex(
            CircleRuntimeValidationError, "contraction sizes differ"
        ):
            _run(builder, np.zeros((2, 3), dtype=np.float32))


class ResizeTest(unittest.TestCase):
    def _resize(
        self,
        builtin: str,
        image: np.ndarray,
        size: list[int],
        *,
        align_corners: bool,
        half_pixel: bool,
    ) -> np.ndarray:
        builder = CircleModelBuilder()
        x = builder.input("x", list(image.shape))
        size_tensor = builder.const_i32("size", size)
        out = builder.activation(
            "out", [image.shape[0], size[0], size[1], image.shape[3]]
        )
        options_name = (
            "ResizeBilinearOptions"
            if builtin == "RESIZE_BILINEAR"
            else "ResizeNearestNeighborOptions"
        )
        builder.operator(
            builtin,
            [x, size_tensor],
            [out],
            options=_options(
                options_name, alignCorners=align_corners, halfPixelCenters=half_pixel
            ),
        )
        builder.set_outputs(out)
        return _run(builder, image)

    def test_bilinear_asymmetric_legacy(self):
        image = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32).reshape(
            (1, 2, 2, 1)
        )
        result = self._resize(
            "RESIZE_BILINEAR", image, [4, 4], align_corners=False, half_pixel=False
        )
        # scale 0.5: source coordinate y*0.5 -> rows [1,1.5,2,2] etc.
        expected_row0 = [1.0, 1.5, 2.0, 2.0]
        np.testing.assert_allclose(result[0, 0, :, 0], expected_row0, rtol=1e-6)
        np.testing.assert_allclose(result[0, 1, :, 0], [2.0, 2.5, 3.0, 3.0], rtol=1e-6)
        np.testing.assert_allclose(result[0, 3, :, 0], [3.0, 3.5, 4.0, 4.0], rtol=1e-6)

    def test_bilinear_half_pixel_centers(self):
        image = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32).reshape(
            (1, 2, 2, 1)
        )
        result = self._resize(
            "RESIZE_BILINEAR", image, [4, 4], align_corners=False, half_pixel=True
        )
        # source x = (dst + 0.5) * 0.5 - 0.5 -> [-0.25, 0.25, 0.75, 1.25] clamped to [0, 1]
        np.testing.assert_allclose(
            result[0, 0, :, 0], [1.0, 1.25, 1.75, 2.0], rtol=1e-6
        )

    def test_bilinear_align_corners(self):
        image = np.array([[1.0, 4.0]], dtype=np.float32).reshape((1, 1, 2, 1))
        result = self._resize(
            "RESIZE_BILINEAR", image, [1, 4], align_corners=True, half_pixel=False
        )
        np.testing.assert_allclose(result[0, 0, :, 0], [1.0, 2.0, 3.0, 4.0], rtol=1e-6)

    def test_bilinear_rejects_both_flags(self):
        image = np.zeros((1, 1, 2, 1), dtype=np.float32)
        with self.assertRaisesRegex(
            CircleRuntimeValidationError, "both alignCorners and halfPixelCenters"
        ):
            self._resize(
                "RESIZE_BILINEAR", image, [1, 4], align_corners=True, half_pixel=True
            )

    def test_nearest_neighbor_floor_and_half_pixel(self):
        image = np.array([[10.0, 20.0, 30.0]], dtype=np.float32).reshape((1, 1, 3, 1))
        legacy = self._resize(
            "RESIZE_NEAREST_NEIGHBOR",
            image,
            [1, 5],
            align_corners=False,
            half_pixel=False,
        )
        # floor(x * 0.6): 0,0,1,1,2
        np.testing.assert_array_equal(
            legacy[0, 0, :, 0], [10.0, 10.0, 20.0, 20.0, 30.0]
        )
        half = self._resize(
            "RESIZE_NEAREST_NEIGHBOR",
            image,
            [1, 5],
            align_corners=False,
            half_pixel=True,
        )
        # floor((x + 0.5) * 0.6): 0,0,1,2,2
        np.testing.assert_array_equal(half[0, 0, :, 0], [10.0, 10.0, 20.0, 30.0, 30.0])


class NormalizationTest(unittest.TestCase):
    def test_instance_norm_nhwc(self):
        builder = CircleModelBuilder()
        x = builder.input("x", [1, 1, 4, 1])
        gamma = builder.const_f32("gamma", [2.0])
        beta = builder.const_f32("beta", [1.0])
        out = builder.activation("out", [1, 1, 4, 1])
        builder.operator(
            "INSTANCE_NORM",
            [x, gamma, beta],
            [out],
            options=_options("InstanceNormOptions", epsilon=0.0),
        )
        builder.set_outputs(out)
        value = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32).reshape((1, 1, 4, 1))
        mean, var = 2.5, 1.25
        expected = [
            (v - mean) / math.sqrt(var) * 2.0 + 1.0 for v in [1.0, 2.0, 3.0, 4.0]
        ]
        np.testing.assert_allclose(
            _run(builder, value)[0, 0, :, 0], expected, rtol=1e-6
        )

    def test_rms_norm_last_axis_with_gamma(self):
        builder = CircleModelBuilder()
        x = builder.input("x", [1, 1, 2])
        gamma = builder.const_f32("gamma", [1.0, 2.0])
        out = builder.activation("out", [1, 1, 2])
        builder.operator(
            "RMS_NORM",
            [x, gamma],
            [out],
            options=_options("RmsNormOptions", epsilon=1e-6),
        )
        builder.set_outputs(out)
        value = np.array([[[3.0, 4.0]]], dtype=np.float32)
        rms = math.sqrt((9.0 + 16.0) / 2.0 + 1e-6)
        np.testing.assert_allclose(
            _run(builder, value), [[[3.0 / rms, 8.0 / rms]]], rtol=1e-6
        )

    def test_rms_norm_rejects_rank_2(self):
        builder = CircleModelBuilder()
        x = builder.input("x", [1, 2])
        gamma = builder.const_f32("gamma", [1.0, 1.0])
        out = builder.activation("out", [1, 2])
        builder.operator(
            "RMS_NORM",
            [x, gamma],
            [out],
            options=_options("RmsNormOptions", epsilon=1e-6),
        )
        builder.set_outputs(out)
        with self.assertRaisesRegex(UnsupportedCircleOperatorError, "rank 3 or 4"):
            _run(builder, np.zeros((1, 2), dtype=np.float32))


def _sdpa_options(**fields: Any) -> bytes:
    """Encode SDPA options independently of the serializer helper."""

    fbb = flexbuffers.Builder()
    with fbb.Map():
        for key, value in fields.items():
            fbb.Key(key)
            if isinstance(value, bool):
                fbb.Bool(value)
            elif isinstance(value, int):
                fbb.Int(value)
            else:
                fbb.Float(float(value))
    return bytes(fbb.Finish())


LN3 = math.log(3.0)


class SDPATest(unittest.TestCase):
    """Token-major fused attention: q [B,Sq,Hq,D], k/v [B,Skv,Hkv,D].

    Every case uses D=1 keys ``[0, 1]`` so a query value ``x`` produces logits
    ``[0, x]``; with ``x = ln 3`` the softmax weights are ``[1/4, 3/4]``.
    """

    def _model(
        self,
        q_shape,
        kv_shape,
        *,
        key_valid: bool = False,
        **options: Any,
    ) -> CircleModelBuilder:
        builder = CircleModelBuilder()
        query = builder.input("q", q_shape)
        key = builder.input("k", kv_shape)
        value = builder.input("v", kv_shape)
        valid = (
            builder.input("key_valid", kv_shape[:2], dtype=np.uint8)
            if key_valid
            else -1
        )
        out = builder.activation("out", q_shape)
        builder.custom_operator(
            "SDPA",
            [query, key, value, valid],
            [out],
            custom_options=_sdpa_options(**options),
        )
        builder.set_outputs(out)
        return builder

    @staticmethod
    def _f32(values, shape) -> np.ndarray:
        return np.asarray(values, dtype=np.float32).reshape(shape)

    @staticmethod
    def _affine_qparams(scales=(0.25,), zero_points=(3,), axis=0):
        quantization = circle.QuantizationParameters.QuantizationParametersT()
        quantization.scale = list(scales)
        quantization.zeroPoint = list(zero_points)
        quantization.quantizedDimension = axis
        return quantization

    def _contract_model(self, *, dtype="FLOAT32", quantized=False, key_valid=False):
        builder = self._model([1, 1, 2, 1], [1, 2, 1, 1], key_valid=key_valid)
        operator = builder.subgraph.operators[0]
        for index in list(operator.inputs[:3]) + list(operator.outputs):
            tensor = builder.subgraph.tensors[index]
            tensor.type = getattr(circle.TensorType.TensorType, dtype)
            if quantized:
                tensor.quantization = self._affine_qparams()
        return builder

    def _run_contract_model(self, builder):
        runtime = CircleReferenceRuntime(builder.build())
        inputs = [
            np.zeros(
                tensor.shape,
                dtype=runtime.effective_dtype(tensor, ExecutionMode.FAKE_QUANTIZE),
            )
            for tensor in runtime.input_tensors
        ]
        return runtime.run(inputs, mode=ExecutionMode.FAKE_QUANTIZE)

    def test_serialized_contract_rejects_uint8_in_fake_quantize_mode(self):
        # NumPy operands are FLOAT32 after dequantization; serialized UINT8 is
        # still outside the SDPA ABI.
        builder = self._contract_model(dtype="UINT8", quantized=True)
        with self.assertRaisesRegex(
            CircleRuntimeValidationError, "SDPA query.*FLOAT32 or affine INT16.*UINT8"
        ):
            self._run_contract_model(builder)

    def test_serialized_contract_rejects_mixed_boundary_families(self):
        for name, position in (("key", 1), ("value", 2), ("output", 3)):
            with self.subTest(operand=name):
                builder = self._contract_model()
                tensor = builder.subgraph.tensors[position]
                tensor.type = circle.TensorType.TensorType.INT16
                tensor.quantization = self._affine_qparams()
                with self.assertRaisesRegex(
                    CircleRuntimeValidationError,
                    f"SDPA {name}.*same boundary family.*INT16",
                ):
                    self._run_contract_model(builder)

    def test_serialized_contract_rejects_int16_without_qparams(self):
        for name, position in (("query", 0), ("key", 1), ("value", 2), ("output", 3)):
            with self.subTest(operand=name):
                builder = self._contract_model(dtype="INT16", quantized=True)
                builder.subgraph.tensors[position].quantization = None
                with self.assertRaisesRegex(
                    CircleRuntimeValidationError,
                    f"SDPA {name}.*INT16.*without affine qparams",
                ):
                    self._run_contract_model(builder)

    def test_serialized_contract_rejects_malformed_output_qparams(self):
        # The output has not been quantized before the kernel, so these cases
        # exercise the SDPA metadata checks rather than generic input rounding.
        cases = (
            ((0.0,), (0,), 0),
            ((float("nan"),), (0,), 0),
            ((0.25,), (32768,), 0),
            ((0.25,), (0,), 4),
            ((0.25, 0.5), (0, 0), 1),
        )
        for scales, zero_points, axis in cases:
            with self.subTest(scales=scales, zero_points=zero_points, axis=axis):
                builder = self._contract_model(dtype="INT16", quantized=True)
                builder.subgraph.tensors[3].quantization = self._affine_qparams(
                    scales, zero_points, axis
                )
                with self.assertRaisesRegex(
                    CircleRuntimeValidationError, "SDPA output.*finite positive scales"
                ):
                    self._run_contract_model(builder)

    def test_serialized_contract_rejects_quantized_float32(self):
        builder = self._contract_model()
        builder.subgraph.tensors[0].quantization = self._affine_qparams()
        with self.assertRaisesRegex(
            CircleRuntimeValidationError,
            "SDPA query.*unquantized FLOAT32.*quantization",
        ):
            self._run_contract_model(builder)

    def test_serialized_contract_rejects_incorrect_or_quantized_key_valid(self):
        for dtype, quantized in (("BOOL", False), ("FLOAT32", False), ("UINT8", True)):
            with self.subTest(dtype=dtype, quantized=quantized):
                builder = self._contract_model(key_valid=True)
                tensor = builder.subgraph.tensors[3]
                tensor.type = getattr(circle.TensorType.TensorType, dtype)
                if quantized:
                    tensor.quantization = self._affine_qparams(zero_points=(0,))
                with self.assertRaisesRegex(
                    CircleRuntimeValidationError, "SDPA key_valid.*unquantized UINT8"
                ):
                    self._run_contract_model(builder)

    def test_serialized_contract_accepts_distinct_per_channel_affine_int16(self):
        builder = self._contract_model(dtype="INT16", quantized=True, key_valid=True)
        tensors = builder.subgraph.tensors
        for index, scales, zero_points, axis in (
            (0, (0.25, 0.5), (3, -5), 2),
            (1, (0.5, 1.0), (1, 2), 1),
            (2, (1.0, 2.0), (-1, 4), 1),
            (4, (0.25, 0.5), (5, -3), 2),
        ):
            tensors[index].quantization = self._affine_qparams(
                scales, zero_points, axis
            )
        runtime = CircleReferenceRuntime(builder.build())
        inputs = (
            np.zeros((1, 1, 2, 1), dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32).reshape((1, 2, 1, 1)),
            np.array([10.0, 20.0], dtype=np.float32).reshape((1, 2, 1, 1)),
            np.ones((1, 2), dtype=np.uint8),
        )
        result = runtime.run(inputs, mode=ExecutionMode.FAKE_QUANTIZE)
        np.testing.assert_array_equal(result.outputs[0].reshape(-1), [15.0, 15.0])
        for index in (0, 1, 2, 4):
            tensor = runtime.program.tensor(index)
            self.assertEqual(tensor.tensor_type, circle.TensorType.TensorType.INT16)
            assert tensor.quantization is not None
            self.assertEqual(len(tensor.quantization.scale), 2)
        self.assertFalse(runtime.program.tensor(3).is_quantized)

    def test_unmasked_softmax_weights_values(self):
        builder = self._model([1, 2, 1, 1], [1, 2, 1, 1])
        result = _run(
            builder,
            self._f32([LN3, 0.0], [1, 2, 1, 1]),
            self._f32([0.0, 1.0], [1, 2, 1, 1]),
            self._f32([10.0, 20.0], [1, 2, 1, 1]),
        )
        # query ln3 -> 0.25*10 + 0.75*20; query 0 -> uniform average.
        np.testing.assert_allclose(result.reshape(-1), [17.5, 15.0], rtol=1e-6)

    def test_scale_multiplies_logits(self):
        builder = self._model([1, 1, 1, 1], [1, 2, 1, 1], scale=LN3)
        result = _run(
            builder,
            self._f32([1.0], [1, 1, 1, 1]),
            self._f32([0.0, 1.0], [1, 2, 1, 1]),
            self._f32([10.0, 20.0], [1, 2, 1, 1]),
        )
        np.testing.assert_allclose(result.reshape(-1), [17.5], rtol=1e-6)

    def test_logits_absmax_saturates_scores(self):
        builder = self._model([1, 1, 1, 1], [1, 2, 1, 1], logits_absmax=LN3)
        result = _run(
            builder,
            self._f32([math.log(9.0)], [1, 1, 1, 1]),
            self._f32([0.0, 1.0], [1, 2, 1, 1]),
            self._f32([10.0, 20.0], [1, 2, 1, 1]),
        )
        # ln 9 saturates to ln 3, so the weights stay [1/4, 3/4] instead of [1/10, 9/10].
        np.testing.assert_allclose(result.reshape(-1), [17.5], rtol=1e-6)

    def test_causal_hides_future_keys(self):
        builder = self._model([1, 2, 1, 1], [1, 2, 1, 1], causal=True)
        result = _run(
            builder,
            self._f32([LN3, LN3], [1, 2, 1, 1]),
            self._f32([0.0, 1.0], [1, 2, 1, 1]),
            self._f32([10.0, 20.0], [1, 2, 1, 1]),
        )
        # query 0 sees key 0 only; query 1 sees both.
        np.testing.assert_allclose(result.reshape(-1), [10.0, 17.5], rtol=1e-6)

    def test_diagonal_offset_places_queries_after_past_keys(self):
        builder = self._model(
            [1, 1, 1, 1], [1, 3, 1, 1], causal=True, diagonal_offset=1
        )
        result = _run(
            builder,
            self._f32([LN3], [1, 1, 1, 1]),
            self._f32([0.0, 1.0, 1.0], [1, 3, 1, 1]),
            self._f32([10.0, 20.0, 1000.0], [1, 3, 1, 1]),
        )
        # The query sits at key index 1, so key 2 is in its future.
        np.testing.assert_allclose(result.reshape(-1), [17.5], rtol=1e-6)

    def test_window_keeps_only_recent_keys(self):
        builder = self._model(
            [1, 1, 1, 1], [1, 3, 1, 1], causal=True, diagonal_offset=2, window=2
        )
        result = _run(
            builder,
            self._f32([LN3], [1, 1, 1, 1]),
            self._f32([1.0, 0.0, 1.0], [1, 3, 1, 1]),
            self._f32([1000.0, 10.0, 20.0], [1, 3, 1, 1]),
        )
        # window=2 at position 2 attends keys 1 and 2 only.
        np.testing.assert_allclose(result.reshape(-1), [17.5], rtol=1e-6)

    def test_key_valid_drops_keys_and_empty_row_is_zero(self):
        builder = self._model([1, 1, 1, 1], [1, 2, 1, 1], key_valid=True)
        operands = (
            self._f32([LN3], [1, 1, 1, 1]),
            self._f32([0.0, 1.0], [1, 2, 1, 1]),
            self._f32([10.0, 20.0], [1, 2, 1, 1]),
        )
        only_first = _run(builder, *operands, np.array([[1, 0]], dtype=np.uint8))
        np.testing.assert_allclose(only_first.reshape(-1), [10.0], rtol=1e-6)
        none = _run(builder, *operands, np.array([[0, 0]], dtype=np.uint8))
        np.testing.assert_array_equal(none.reshape(-1), [0.0])

    def test_grouped_query_heads_share_key_value_head(self):
        builder = self._model([1, 1, 4, 1], [1, 2, 2, 1])
        result = _run(
            builder,
            # heads 0,1 read kv head 0; heads 2,3 read kv head 1.
            self._f32([LN3, 0.0, LN3, 0.0], [1, 1, 4, 1]),
            self._f32([[0.0, 0.0], [1.0, 1.0]], [1, 2, 2, 1]),
            self._f32([[10.0, 100.0], [20.0, 200.0]], [1, 2, 2, 1]),
        )
        np.testing.assert_allclose(
            result.reshape(-1), [17.5, 15.0, 175.0, 150.0], rtol=1e-6
        )

    def test_window_without_causal_is_rejected(self):
        builder = self._model([1, 1, 1, 1], [1, 2, 1, 1], window=1)
        operand = self._f32([0.0], [1, 1, 1, 1])
        keys = self._f32([0.0, 1.0], [1, 2, 1, 1])
        with self.assertRaisesRegex(CircleRuntimeValidationError, "requires causal"):
            _run(builder, operand, keys, keys)

    def test_unknown_option_is_rejected(self):
        builder = self._model([1, 1, 1, 1], [1, 2, 1, 1], dropout=0.5)
        operand = self._f32([0.0], [1, 1, 1, 1])
        keys = self._f32([0.0, 1.0], [1, 2, 1, 1])
        with self.assertRaisesRegex(UnsupportedCircleOperatorError, "dropout"):
            _run(builder, operand, keys, keys)

    def test_head_count_mismatch_is_rejected(self):
        builder = self._model([1, 1, 3, 1], [1, 2, 2, 1])
        with self.assertRaisesRegex(CircleRuntimeValidationError, "multiple of"):
            _run(
                builder,
                np.zeros((1, 1, 3, 1), dtype=np.float32),
                np.zeros((1, 2, 2, 1), dtype=np.float32),
                np.zeros((1, 2, 2, 1), dtype=np.float32),
            )


if __name__ == "__main__":
    unittest.main()
