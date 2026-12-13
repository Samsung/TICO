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
from unittest.mock import MagicMock, patch

import tico.utils.register_custom_op as register_custom_op
import torch


class TestRegisterCustomOp(unittest.TestCase):
    """Test cases for tico.utils.register_custom_op module"""

    def setUp(self):
        """Set up test fixtures"""
        # Register all custom ops
        register_custom_op.RegisterOps()

    def _attention_inputs(self) -> tuple[torch.Tensor, ...]:
        """Return tiny inputs matching the Circle attention tensor contract."""
        return (
            torch.randn(1, 2, 8),
            torch.randn(8, 8),
            torch.randn(8, 8),
            torch.randn(8, 8),
            torch.randn(8, 8),
            torch.randn(1, 2, 4),
            torch.randn(1, 2, 4),
            torch.zeros(1, 1, 2, 4),
            torch.randn(1, 2, 2, 4),
            torch.randn(1, 2, 2, 4),
            torch.arange(2, dtype=torch.int64),
        )

    def test_circle_attention_rejects_eager_execution(self):
        """Reject eager attention execution with its documented tracing boundary."""
        with self.assertRaisesRegex(
            NotImplementedError, "Circle attention only supports fake tensor tracing"
        ):
            torch.ops.circle_custom.attention(*self._attention_inputs())

    def test_circle_attention_fake_tensor_preserves_metadata(self):
        """Keep the hidden-state shape and dtype when tracing attention."""
        from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

        with FakeTensorMode():
            inputs = self._attention_inputs()
            output = torch.ops.circle_custom.attention(*inputs)
            self.assertIsInstance(output, FakeTensor)
            self.assertEqual(output.shape, inputs[0].shape)
            self.assertEqual(output.dtype, inputs[0].dtype)

    def test_circle_resize_nearest_neighbor_values(self):
        """Use spatial sizes and resize each NHWC axis independently."""
        for dtype in (torch.float32, torch.float64, torch.float16, torch.uint8):
            input_tensor = torch.arange(24).reshape(2, 2, 3, 2).to(dtype)
            original = input_tensor.clone()
            for height, width in ((4, 6), (4, 9), (1, 2), (3, 5), (1, 1)):
                with self.subTest(dtype=dtype, size=(height, width)):
                    # With both Circle coordinate flags false, output index i
                    # samples floor(i * input_extent / output_extent).
                    rows = torch.arange(height) * 2 // height
                    columns = torch.arange(width) * 3 // width
                    expected = input_tensor[:, rows][:, :, columns]
                    result = torch.ops.circle_custom.resize_nearest_neighbor(
                        input_tensor, [height, width]
                    )
                    self.assertEqual(result.shape, (2, height, width, 2))
                    self.assertEqual(result.dtype, input_tensor.dtype)
                    self.assertEqual(result.device, input_tensor.device)
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    torch.testing.assert_close(input_tensor, original, rtol=0, atol=0)

    def test_circle_resize_nearest_neighbor_strided_input_metadata(self):
        """Lowered NCHW-to-NHWC views have the same eager and fake metadata."""
        source = torch.arange(24, dtype=torch.float32).reshape(1, 4, 2, 3)
        source = source.permute(0, 2, 3, 1)
        result = torch.ops.circle_custom.resize_nearest_neighbor(source, [4, 9])
        self.assertTrue(result.is_contiguous())
        expected = source.repeat_interleave(2, dim=1).repeat_interleave(3, dim=2)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.library.opcheck(
            torch.ops.circle_custom.resize_nearest_neighbor.default,
            (source, [4, 9]),
            test_utils=("test_faketensor",),
        )

    def test_circle_resize_nearest_neighbor_empty_batch(self):
        """An empty batch remains valid when spatial and channel extents are positive."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        source = torch.empty(0, 2, 3, 4)
        result = torch.ops.circle_custom.resize_nearest_neighbor(source, [4, 9])
        self.assertEqual(result.shape, (0, 4, 9, 4))
        self.assertEqual(result.dtype, source.dtype)
        with FakeTensorMode():
            fake = torch.ops.circle_custom.resize_nearest_neighbor(
                torch.empty(source.shape, dtype=source.dtype), [4, 9]
            )
            self.assertEqual(fake.shape, result.shape)
            self.assertEqual(fake.dtype, result.dtype)

    def test_circle_resize_nearest_neighbor_fake_metadata(self):
        """Fake execution preserves batch, channels, dtype and device."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            for device in ("cpu", "meta"):
                with self.subTest(device=device):
                    source = torch.empty(2, 2, 3, 4, dtype=torch.float64, device=device)
                    result = torch.ops.circle_custom.resize_nearest_neighbor(
                        source, [4, 9]
                    )
                    self.assertEqual(result.shape, (2, 4, 9, 4))
                    self.assertEqual(result.dtype, source.dtype)
                    self.assertEqual(result.device, source.device)
                    self.assertIsNot(result, source)

    def test_circle_resize_nearest_neighbor_rejects_invalid_contracts(self):
        """Eager and fake execution reject invalid rank and spatial sizes alike."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        cases = [
            ((2, 3, 1), [4, 6], "rank-4 NHWC"),
            ((1, 2, 3, 1), [], "exactly two"),
            ((1, 2, 3, 1), [4], "exactly two"),
            ((1, 2, 3, 1), [1, 4, 6, 1], "exactly two"),
            ((1, 2, 3, 1), [0, 6], "positive"),
            ((1, 2, 3, 1), [4, -1], "positive"),
            ((1, 0, 3, 2), [4, 6], "input spatial and channel dimensions"),
            ((1, 2, 0, 2), [4, 6], "input spatial and channel dimensions"),
            ((1, 2, 3, 0), [4, 6], "input spatial and channel dimensions"),
        ]
        for shape, size, message in cases:
            with self.subTest(shape=shape, size=size):
                with self.assertRaisesRegex(RuntimeError, message):
                    torch.ops.circle_custom.resize_nearest_neighbor(
                        torch.empty(shape), size
                    )
                with FakeTensorMode():
                    with self.assertRaisesRegex(RuntimeError, message):
                        torch.ops.circle_custom.resize_nearest_neighbor(
                            torch.empty(shape), size
                        )

    def test_circle_conv2d_with_defaults(self):
        """Test CircleConv2d with default parameters"""
        input_tensor = torch.randn(1, 32, 32, 3)  # NHWC
        weight_tensor = torch.randn(16, 3, 3, 3)  # OHWI

        result = torch.ops.circle_custom.conv2d(input_tensor, weight_tensor)

        # Check output shape
        expected_shape = [1, 30, 30, 16]  # NHWC with no padding
        self.assertEqual(list(result.shape), expected_shape)

    def test_circle_conv2d_with_custom_params(self):
        """Test CircleConv2d with custom parameters"""
        input_tensor = torch.randn(1, 32, 32, 3)
        weight_tensor = torch.randn(16, 3, 3, 3)
        bias_tensor = torch.randn(16)
        stride = [2, 2]
        padding = [1, 1]

        result = torch.ops.circle_custom.conv2d(
            input_tensor, weight_tensor, bias_tensor, stride, padding
        )

        # Check output shape with custom params
        expected_shape = [1, 16, 16, 16]  # NHWC with stride=2, padding=1
        self.assertEqual(list(result.shape), expected_shape)

    def test_circle_conv2d_invalid_groups(self):
        """Test CircleConv2d with invalid groups parameter"""
        input_tensor = torch.randn(1, 32, 32, 3)
        weight_tensor = torch.randn(16, 3, 3, 3)

        with self.assertRaises(RuntimeError) as context:
            torch.ops.circle_custom.conv2d(input_tensor, weight_tensor, groups=2)

        self.assertIn("CircleConv2d only supports 1 'groups'", str(context.exception))

    def test_circle_conv2d_padding_with_defaults(self):
        """Test CircleConv2dPadding with default parameters"""
        input_tensor = torch.randn(1, 32, 32, 3)
        weight_tensor = torch.randn(16, 3, 3, 3)

        result = torch.ops.circle_custom.conv2d.padding(input_tensor, weight_tensor)

        # Check output shape
        expected_shape = [1, 30, 30, 16]  # NHWC with "valid" padding
        self.assertEqual(list(result.shape), expected_shape)

    def test_circle_conv2d_padding_with_string_padding(self):
        """Test CircleConv2dPadding with string padding"""
        input_tensor = torch.randn(1, 32, 32, 3)
        weight_tensor = torch.randn(16, 3, 3, 3)

        result = torch.ops.circle_custom.conv2d.padding(
            input_tensor, weight_tensor, padding="same"
        )

        # Check output shape with "same" padding
        expected_shape = [1, 32, 32, 16]  # NHWC with "same" padding
        self.assertEqual(list(result.shape), expected_shape)

    def test_circle_depthwise_conv2d_basic(self):
        """Test CircleDepthwiseConv2d basic functionality"""
        input_tensor = torch.randn(1, 32, 32, 16)  # NHWC, 16 channels
        weight_tensor = torch.randn(1, 3, 3, 16)  # OHWI format
        groups = 16

        result = torch.ops.circle_custom.depthwise_conv2d(
            input_tensor, weight_tensor, groups=groups
        )

        # Check output shape
        expected_shape = [1, 30, 30, 16]  # NHWC with no padding
        self.assertEqual(list(result.shape), expected_shape)

    def test_circle_depthwise_conv2d_with_custom_params(self):
        """Test CircleDepthwiseConv2d with custom parameters"""
        input_tensor = torch.randn(1, 32, 32, 16)
        weight_tensor = torch.randn(1, 3, 3, 16)
        bias_tensor = torch.randn(16)
        stride = [2, 2]
        padding = [1, 1]
        groups = 16

        result = torch.ops.circle_custom.depthwise_conv2d(
            input_tensor, weight_tensor, bias_tensor, stride, padding, None, groups
        )

        # Check output shape with custom params
        expected_shape = [1, 16, 16, 16]  # NHWC with stride=2, padding=1
        self.assertEqual(list(result.shape), expected_shape)

    def test_circle_depthwise_conv2d_invalid_groups_assertion(self):
        """Test CircleDepthwiseConv2d with invalid groups assertion"""
        input_tensor = torch.randn(1, 32, 32, 16)
        weight_tensor = torch.randn(1, 3, 3, 16)

        with self.assertRaises(AssertionError):
            torch.ops.circle_custom.depthwise_conv2d(
                input_tensor, weight_tensor, groups=1
            )

    def test_circle_depthwise_conv2d_padding_basic(self):
        """Test CircleDepthwiseConv2dPadding basic functionality"""
        input_tensor = torch.randn(1, 32, 32, 16)
        weight_tensor = torch.randn(1, 3, 3, 16)
        groups = 16

        result = torch.ops.circle_custom.depthwise_conv2d.padding(
            input_tensor, weight_tensor, groups=groups
        )

        # Check output shape
        expected_shape = [1, 30, 30, 16]  # NHWC with "valid" padding
        self.assertEqual(list(result.shape), expected_shape)

    def test_circle_transpose_conv_basic(self):
        """Test CircleTransposeConv basic functionality"""
        input_tensor = torch.randn(1, 16, 16, 16)  # NHWC
        weight_tensor = torch.randn(16, 3, 3, 16)  # OHWI format

        result = torch.ops.circle_custom.transpose_conv(input_tensor, weight_tensor)

        # Check output shape
        expected_shape = [1, 18, 18, 16]  # NHWC with no padding
        self.assertEqual(list(result.shape), expected_shape)

    def test_circle_transpose_conv_with_custom_params(self):
        """Test CircleTransposeConv with custom parameters"""
        input_tensor = torch.randn(1, 16, 16, 16)
        weight_tensor = torch.randn(16, 3, 3, 16)  # Output channels is 16
        bias_tensor = torch.randn(16)  # Bias size should match output channels
        stride = [2, 2]
        padding = [1, 1]
        output_padding = [1, 1]

        result = torch.ops.circle_custom.transpose_conv(
            input_tensor, weight_tensor, bias_tensor, stride, padding, output_padding
        )

        # Check output shape with custom params
        expected_shape = [
            1,
            32,
            32,
            16,
        ]  # NHWC with stride=2, padding=1, output_padding=1
        self.assertEqual(list(result.shape), expected_shape)

    def test_circle_transpose_conv_invalid_groups(self):
        """Test CircleTransposeConv with invalid groups parameter"""
        input_tensor = torch.randn(1, 16, 16, 16)
        weight_tensor = torch.randn(16, 3, 3, 16)

        with self.assertRaises(RuntimeError) as context:
            torch.ops.circle_custom.transpose_conv(
                input_tensor, weight_tensor, groups=2
            )

        self.assertIn(
            "CircleTransposeConv only supports 1 'groups'", str(context.exception)
        )

    def test_circle_maxpool2d_with_defaults(self):
        """Test CircleMaxPool2D with default parameters"""
        input_tensor = torch.randn(1, 32, 32, 3)
        kernel_size = [2, 2]

        result = torch.ops.circle_custom.maxpool2d(input_tensor, kernel_size)

        # Check output shape
        expected_shape = [1, 16, 16, 3]  # NHWC with kernel_size=2, stride=2
        self.assertEqual(list(result.shape), expected_shape)

    def test_circle_maxpool2d_with_custom_params(self):
        """Test CircleMaxPool2D with custom parameters"""
        input_tensor = torch.randn(1, 32, 32, 3)
        kernel_size = [3, 3]
        stride = [1, 1]
        padding = [1, 1]
        dilation = [1, 1]
        ceil_mode = True

        result = torch.ops.circle_custom.maxpool2d(
            input_tensor, kernel_size, stride, padding, dilation, ceil_mode
        )

        # Check output shape with custom params
        expected_shape = [1, 32, 32, 3]
        self.assertEqual(list(result.shape), expected_shape)

    def test_circle_avgpool2d_with_defaults(self):
        """Test CircleAvgPool2D with default parameters"""
        input_tensor = torch.randn(1, 32, 32, 3)
        kernel_size = [2, 2]

        result = torch.ops.circle_custom.avgpool2d(input_tensor, kernel_size)

        # Check output shape
        expected_shape = [1, 16, 16, 3]  # NHWC with kernel_size=2, stride=2
        self.assertEqual(list(result.shape), expected_shape)

    def test_circle_avgpool2d_with_custom_params(self):
        """Test CircleAvgPool2D with custom parameters"""
        input_tensor = torch.randn(1, 32, 32, 3)
        kernel_size = [3, 3]
        stride = [1, 1]
        padding = [1, 1]
        ceil_mode = True
        count_include_pad = False
        divisor_override = 4

        result = torch.ops.circle_custom.avgpool2d(
            input_tensor,
            kernel_size,
            stride,
            padding,
            ceil_mode,
            count_include_pad,
            divisor_override,
        )

        # Check output shape with custom params
        expected_shape = [1, 32, 32, 3]  # NHWC with kernel_size=3, stride=1, padding=1
        self.assertEqual(list(result.shape), expected_shape)

    def test_circle_instance_norm_basic(self):
        """Test CircleInstanceNorm basic functionality"""
        input_tensor = torch.randn(2, 32, 32, 3)  # NHWC
        weight_tensor = torch.randn(3)
        bias_tensor = torch.randn(3)

        result = torch.ops.circle_custom.instance_norm(
            input_tensor, weight_tensor, bias_tensor
        )

        # Check output shape
        self.assertEqual(list(result.shape), list(input_tensor.shape))

    def test_circle_instance_norm_with_custom_params(self):
        """Test CircleInstanceNorm with custom parameters"""
        input_tensor = torch.randn(2, 32, 32, 3)
        weight_tensor = torch.randn(3)
        bias_tensor = torch.randn(3)
        momentum = 0.2
        eps = 1e-4

        result = torch.ops.circle_custom.instance_norm(
            input_tensor,
            weight_tensor,
            bias_tensor,
            None,
            None,
            False,
            momentum,
            eps,
            False,
        )

        # Check output shape
        self.assertEqual(list(result.shape), list(input_tensor.shape))

    def test_circle_prelu_channelwise(self):
        """Test CirclePReLU with one slope per NHWC channel."""
        input_tensor = torch.randn(2, 4, 5, 3)
        weight_tensor = torch.randn(3)

        result = torch.ops.circle_custom.prelu(input_tensor, weight_tensor)
        expected = torch.where(
            input_tensor >= 0,
            input_tensor,
            input_tensor * weight_tensor.reshape(1, 1, 1, 3),
        )

        torch.testing.assert_close(result, expected)

    def test_circle_prelu_shared_slope(self):
        """Test CirclePReLU with one slope shared by all channels."""
        input_tensor = torch.randn(2, 4, 5, 3)
        weight_tensor = torch.randn(1)

        result = torch.ops.circle_custom.prelu(input_tensor, weight_tensor)
        expected = torch.where(
            input_tensor >= 0,
            input_tensor,
            input_tensor * weight_tensor,
        )

        torch.testing.assert_close(result, expected)

    def test_circle_prelu_rejects_channel_mismatch(self):
        """Test that CirclePReLU rejects an incompatible channel count."""
        with self.assertRaisesRegex(RuntimeError, "match the last input dimension"):
            torch.ops.circle_custom.prelu(torch.randn(1, 4, 5, 3), torch.randn(2))

    def test_circle_mx_fake_quantize_basic(self):
        """Test CircleMXFakeQuantize basic functionality."""
        input_tensor = torch.randn(2, 32, 32, 3)
        result = torch.ops.circle_custom.mx_fake_quantize(input_tensor, "int8", -1)
        self.assertEqual(list(result.shape), list(input_tensor.shape))

    def test_circle_mx_fake_quantize_unsupported_format(self):
        """Test CircleMXFakeQuantize with unsupported format."""
        input_tensor = torch.randn(2, 32, 32, 3)
        with self.assertRaises(RuntimeError) as context:
            torch.ops.circle_custom.mx_fake_quantize(
                input_tensor, "unsupported_format", -1
            )
        self.assertIn(
            "Unsupported elem_format in mx_fake_quantize", str(context.exception)
        )

    def test_circle_mx_fake_quantize_with_custom_params(self):
        """Test CircleMXFakeQuantize with custom parameters."""
        input_tensor = torch.randn(2, 32, 32, 3)
        result = torch.ops.circle_custom.mx_fake_quantize(
            input_tensor, "int8", -1, "max", "nearest"
        )
        self.assertEqual(list(result.shape), list(input_tensor.shape))

    def test_circle_quantize_mx_is_logical_only(self):
        """Test that logical MX quantize is not an eager fake-quant API."""
        input_tensor = torch.randn(2, 32, 32, 3)
        with self.assertRaises(RuntimeError) as context:
            torch.ops.circle_custom.quantize_mx(input_tensor, "int8", -1)
        self.assertIn("internal logical quantize op", str(context.exception))

    def test_mx_fake_kernels_produce_independent_tensor_values(self):
        """MX Q/DQ must not alias or replace a shared input during export."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            source = torch.empty(1, 32)
            for target in (
                torch.ops.circle_custom.mx_fake_quantize.default,
                torch.ops.circle_custom.quantize_mx.default,
                torch.ops.circle_custom.dequantize_mx.default,
            ):
                with self.subTest(target=target):
                    result = target(source, "int8", -1)
                    self.assertIsNot(result, source)
                    self.assertEqual(result.shape, source.shape)
                    self.assertEqual(result.dtype, source.dtype)

        class SharedBoundary(torch.nn.Module):
            def forward(self, value):
                affine = torch.fake_quantize_per_tensor_affine(value, 0.25, 3, 0, 255)
                mx = torch.ops.circle_custom.mx_fake_quantize(affine, "int8", -1)
                return mx, affine

        program = torch.export.export(SharedBoundary(), (torch.ones(1, 32),))
        outputs = next(node for node in program.graph.nodes if node.op == "output")
        mx, affine = outputs.args[0]
        self.assertEqual(mx.target, torch.ops.circle_custom.mx_fake_quantize.default)
        self.assertEqual(
            affine.target, torch.ops.aten.fake_quantize_per_tensor_affine.default
        )
        self.assertIsNot(mx, affine)

    def test_circle_rms_norm_basic(self):
        """Test CircleRMSNorm basic functionality"""
        hidden_states = torch.randn(2, 32, 3)
        weight = torch.randn(3)

        result = torch.ops.circle_custom.rms_norm(hidden_states, weight)

        # Check output shape
        self.assertEqual(list(result.shape), list(hidden_states.shape))

    def test_circle_rms_norm_with_custom_eps(self):
        """Test CircleRMSNorm with custom epsilon"""
        hidden_states = torch.randn(2, 32, 3)
        weight = torch.randn(3)
        eps = 1e-4

        result = torch.ops.circle_custom.rms_norm(hidden_states, weight, eps)

        # Check output shape
        self.assertEqual(list(result.shape), list(hidden_states.shape))

    def test_custom_ops_with_different_tensor_shapes(self):
        """Test custom ops with different tensor shapes"""
        # Test with different batch sizes
        for batch_size in [1, 2, 4]:
            input_tensor = torch.randn(batch_size, 16, 16, 3)
            weight_tensor = torch.randn(8, 3, 3, 3)

            result = torch.ops.circle_custom.conv2d(input_tensor, weight_tensor)
            expected_batch_size = batch_size
            self.assertEqual(result.shape[0], expected_batch_size)

    def test_register_ops_is_idempotent(self):
        """Repeated registration must keep the overload objects used by serializers."""
        from tico.serialize.operators.node_visitor import get_node_visitor

        conv2d_before = torch.ops.circle_custom.conv2d
        register_custom_op.RegisterOps()
        register_custom_op.RegisterOps()
        self.assertIs(torch.ops.circle_custom.conv2d, conv2d_before)
        # The visitor registry is keyed by the overload object; a stale key
        # would make every custom operator "unsupported" after this test.
        get_node_visitor(torch.ops.circle_custom.conv2d)
        get_node_visitor(torch.ops.circle_custom.conv2d.padding)

    def test_custom_ops_with_conv2d_different_data_types(self):
        """Test custom ops with conv2d different data types"""
        # Test with different data types
        for dtype in [torch.float32, torch.float16]:
            input_tensor = torch.randn(1, 16, 16, 3, dtype=dtype)
            weight_tensor = torch.randn(8, 3, 3, 3, dtype=dtype)

            result = torch.ops.circle_custom.conv2d(input_tensor, weight_tensor)
            self.assertEqual(result.dtype, dtype)

    @patch("tico.utils.register_custom_op._quantize_mx")
    def test_circle_quantize_mx_mocked(self, mock_quantize_mx):
        """Test CircleQuantizeMX with mocked _quantize_mx function"""
        mock_quantize_mx.return_value = torch.randn(2, 32, 32, 3)

        input_tensor = torch.randn(2, 32, 32, 3)
        elem_format = "int8"
        axis = -1

        result = torch.ops.circle_custom.mx_fake_quantize(
            input_tensor, elem_format, axis
        )

        # Check that _quantize_mx was called with correct parameters
        mock_quantize_mx.assert_called_once_with(
            input_tensor,
            scale_bits=8,
            elem_format=elem_format,
            axes=[axis],
            block_size=32,
            shared_exp_method="max",
            round="nearest",
        )


if __name__ == "__main__":
    unittest.main()
