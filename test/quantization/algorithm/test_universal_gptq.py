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

"""
Smoke tests for the universal GPTQ quantizer.

This module tests the UniversalGPTQQuantizer from universal_gptq_quantizer.py
which implements a model-agnostic GPTQ quantization approach.
"""

import functools
import types
import unittest
from unittest import mock

import torch
import torch.nn as nn

from tico.quantization.algorithm.gptq.gptq import GPTQ
from tico.quantization.algorithm.universal_gptq.quantizer import (
    _ForwardState,
    find_multicall_modules,
    get_quantizer_configure_kwargs,
    GPTQFactory,
    UniversalGPTQQuantizer,
)
from tico.quantization.config.gptq import UniversalGPTQConfig


def gptaQ_factory_with_native_inputs(layer):
    """
    Mock GPTQ factory that supports native inputs (for GPTAQ testing).

    This factory creates a standard GPTQ instance but adds the native_inp
    attribute expected by GPTAQ implementations.
    """
    gptq = GPTQ(layer)
    gptq.native_inp = None  # type: ignore[attr-defined]
    return gptq


class FiveLinearModel(nn.Module):
    """
    A simple sequential model with 5 Linear layers.
    No residual connections - purely feedforward.
    """

    def __init__(self, hidden_dim: int = 16):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class ResidualBlock(nn.Module):
    """
    A residual block with nested submodules and skip connection.

    Structure:
        input --> [Linear -> ReLU -> Linear] --> + --> output
                     |                        ^
                     +---- identity ----------+
    """

    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        self.linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        residual = x
        out = self.linear1(x)
        out = self.relu(out)
        out = self.linear2(out)
        return out + residual  # Skip connection


class ConvBlock(nn.Module):
    """
    A convolutional block with nested submodules and skip connection.

    Structure:
        input --> [Conv2d -> BN -> ReLU -> Conv2d -> BN] --> + --> output
                           |                              ^
                           +---- identity ----------------+
    """

    def __init__(self, in_channels: int = 16, out_channels: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Projection skip if channels don't match
        self.skip_proj = None
        if in_channels != out_channels:
            self.skip_proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        residual = x
        if self.skip_proj is not None:
            residual = self.skip_proj(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        return out + residual


class MultiBlockModel(nn.Module):
    """
    A complex model with multiple types of blocks:
    - Initial projection
    - Multiple residual blocks (with nested Linear submodules)
    - Multiple conv blocks (with nested Conv2d/BN submodules)
    - Final classification head

    This tests:
    - Residual connections
    - Nested submodules at multiple levels
    - Mixed layer types (Linear, Conv2d, BatchNorm)

    Architecture:
        With conv blocks:
            input -> Linear -> [ResidualBlock]*N -> Linear -> [ConvBlock]*M -> Linear -> output
                              (hidden_dim)         (proj)   (conv_dim=H*W*C)   (pool)
        Without conv blocks:
            input -> Linear -> [ResidualBlock]*N -> Linear -> output
                              (hidden_dim)         (direct)

    Note: conv_dim must be factorable as channels * H * W for the reshape to work.
    """

    def __init__(
        self,
        input_dim: int = 32,
        hidden_dim: int = 64,
        num_residual_blocks: int = 3,
        num_conv_blocks: int = 2,
        conv_dim: int = 64,  # Must be factorable as channels * H * W
        conv_channels: int = 16,  # Number of conv channels
        conv_size: int = 2,  # H = W = conv_size (so conv_dim = channels * size^2)
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.conv_dim = conv_dim
        self.conv_channels = conv_channels
        self.conv_size = conv_size
        self.num_conv_blocks = num_conv_blocks

        # Validate conv_dim = channels * size^2
        assert conv_dim == conv_channels * (
            conv_size**2
        ), f"conv_dim ({conv_dim}) must equal conv_channels * conv_size^2 ({conv_channels} * {conv_size}^2 = {conv_channels * conv_size**2})"

        # Initial projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # Residual blocks (text-like processing)
        self.residual_blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim) for _ in range(num_residual_blocks)]
        )

        # Projection from hidden_dim to conv_dim (only used if conv_blocks > 0)
        self.residual_to_conv = (
            nn.Linear(hidden_dim, conv_dim) if num_conv_blocks > 0 else None
        )

        # Convolutional blocks (vision-like processing)
        self.conv_blocks = nn.ModuleList(
            [ConvBlock(conv_channels, conv_channels) for _ in range(num_conv_blocks)]
        )

        # Global pooling (only used if conv_blocks > 0)
        self.global_pool = nn.AdaptiveAvgPool2d(1) if num_conv_blocks > 0 else None

        # Output projections - different for conv vs non-conv path
        if num_conv_blocks > 0:
            self.output_proj = nn.Linear(conv_channels, input_dim)
        else:
            self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor):
        # Input projection
        x = self.input_proj(x)  # (batch, hidden_dim)

        # Residual blocks
        for block in self.residual_blocks:
            x = block(x)  # Each block has internal skip connection

        # Only do conv path if we have conv blocks
        if self.num_conv_blocks > 0:
            # Project to conv_dim
            if self.residual_to_conv:
                x = self.residual_to_conv(x)  # (batch, conv_dim)

            # Reshape for convolution: (batch, conv_dim) -> (batch, channels, H, W)
            batch_size = x.shape[0]
            x = x.view(batch_size, self.conv_channels, self.conv_size, self.conv_size)

            # Convolutional blocks
            for block in self.conv_blocks:
                x = block(x)  # Each block has internal skip connection

            # Global pooling and output
            if self.global_pool:
                x = (
                    self.global_pool(x).squeeze(-1).squeeze(-1)
                )  # (batch, conv_channels)

        # Output projection (input dim depends on which path was taken)
        x = self.output_proj(x)
        return x


class TestUniversalGPTQ(unittest.TestCase):
    """Smoke tests for universal GPTQ quantizer."""

    @torch.inference_mode()
    def test_universal_gptq_basic(self):
        """
        Test basic GPTQ quantization workflow:
        1. Create a small model with 5 Linear layers
        2. Prepare the model for GPTQ
        3. Run calibration (cache inputs)
        4. Convert the model
        5. Verify quantizers attribute exists with correct count
        """
        input_dim = 16
        samples_per_batch = 2
        num_batches = 4

        # Create model
        model = FiveLinearModel(input_dim)
        model.eval()

        # Create calibration dataset (small batches for smoke test)
        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        # Create GPTQ quantizer
        config = UniversalGPTQConfig(
            weight_bits=8,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            show_progress=False,
            verbose=True,
            debug_mode=True,
            cacheable_modules=["layers.[0-9]+"],
        )
        quantizer = UniversalGPTQQuantizer(config)

        # Prepare: substitutes forward method to cache inputs
        prepared_model = quantizer.prepare(model)

        # Calibration: run batches to cache inputs
        for batch in calibration_data:
            prepared_model(*batch)

        # Convert: runs GPTQ algorithm on cached data
        quantized_model = quantizer.convert(prepared_model)

        # Verify: check that quantizers attribute exists
        self.assertTrue(
            hasattr(quantized_model, "quantizers"),
            "Quantized model should have 'quantizers' attribute",
        )

        # Verify: check correct number of quantizers (5 Linear layers)
        # Note: quantizers is a dict[str, Quantizer] attached as attribute
        quantizers_dict = getattr(quantized_model, "quantizers", {})
        self.assertIsInstance(
            quantizers_dict,
            dict,
            "quantizers should be a dict",
        )
        self.assertEqual(
            len(quantizers_dict),
            5,
            f"Expected 5 quantizers for 5 Linear layers, got {len(quantizers_dict)}",
        )

        # Verify: check quantizer names match expected layer paths
        expected_keys = {
            "layers.0",
            "layers.1",
            "layers.2",
            "layers.3",
            "layers.4",
        }
        actual_keys = set(quantizers_dict.keys())
        self.assertEqual(
            actual_keys,
            expected_keys,
            f"Quantizer keys mismatch. Expected: {expected_keys}, Got: {actual_keys}",
        )

        # Verify: each quantizer should be a Quantizer instance
        from tico.quantization.algorithm.gptq.quant import Quantizer

        for name, q in quantizers_dict.items():
            self.assertIsInstance(
                q,
                Quantizer,
                f"Quantizer '{name}' should be an instance of Quantizer class",
            )

    @torch.inference_mode()
    def test_universal_gptq_weight_update(self):
        """
        Test that GPTQ actually updates the weights.
        """
        input_dim = 16
        samples_per_batch = 2
        num_batches = 8

        # Create model
        model = FiveLinearModel(input_dim)
        model.eval()

        # Save original weights
        original_weights = {
            name: param.clone() for name, param in model.named_parameters()
        }

        # Create calibration dataset
        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        # Create and run GPTQ
        config = UniversalGPTQConfig(
            weight_bits=8,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            show_progress=False,
            verbose=True,
            debug_mode=True,
            cacheable_modules=["layers.[0-9]+"],
        )
        quantizer = UniversalGPTQQuantizer(config)

        prepared_model = quantizer.prepare(model)
        for batch in calibration_data:
            prepared_model(*batch)

        quantized_model = quantizer.convert(prepared_model)

        # Verify: weights should be updated (not equal to original)
        weights_changed = False
        for name, param in quantized_model.named_parameters():
            if name in original_weights:
                if not torch.allclose(param, original_weights[name], atol=1e-6):
                    weights_changed = True
                    break

        self.assertTrue(
            weights_changed,
            "GPTQ should update the weights (quantized weights should differ from original)",
        )

    @torch.inference_mode()
    def test_universal_gptq_output_consistency(self):
        """
        Test that quantized model produces similar outputs to original.
        """
        input_dim = 16
        samples_per_batch = 2
        num_batches = 8

        # Create model
        model = FiveLinearModel(input_dim)
        model.eval()

        # Create test input
        test_input = torch.randn(2, 16)

        # Get original output
        with torch.no_grad():
            original_output = model(test_input)

        # Create calibration dataset
        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        # Run GPTQ
        config = UniversalGPTQConfig(
            weight_bits=8,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            show_progress=False,
            verbose=True,
            debug_mode=True,
            cacheable_modules=["layers.[0-9]+"],
        )
        quantizer = UniversalGPTQQuantizer(config)

        prepared_model = quantizer.prepare(model)
        for batch in calibration_data:
            try:
                prepared_model(*batch)
            except Exception:
                pass

        quantized_model = quantizer.convert(prepared_model)
        quantized_model.eval()

        # Get quantized output
        with torch.no_grad():
            quantized_output = quantized_model(test_input)

        # Verify: outputs should be reasonably close (PEIR < 10% for 8-bit)
        relative_error = torch.norm(quantized_output - original_output) / torch.norm(
            original_output
        )

        self.assertLess(
            relative_error.item(),
            0.1,  # 10% relative error threshold
            f"Quantized output deviates too much from original. Relative error: {relative_error.item():.4f}",
        )

    @torch.inference_mode()
    def test_universal_gptq_with_residual_blocks(self):
        """
        Test GPTQ quantization on a model with residual blocks.

        This test verifies that the universal GPTQ quantizer correctly handles:
        1. Residual/skip connections
        2. Nested submodules within blocks
        3. Multiple block types (Linear-based and Conv2d-based)
        """
        input_dim = 32
        hidden_dim = 64
        num_residual_blocks = 3
        num_conv_blocks = 2
        samples_per_batch = 2
        num_batches = 4

        # Conv params: conv_dim = conv_channels * conv_size^2 = 16 * 2^2 = 64
        conv_dim = 64
        conv_channels = 16
        conv_size = 2

        # Create model
        model = MultiBlockModel(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_residual_blocks=num_residual_blocks,
            num_conv_blocks=num_conv_blocks,
            conv_dim=conv_dim,
            conv_channels=conv_channels,
            conv_size=conv_size,
        )
        model.eval()

        # Create calibration dataset
        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        # Create GPTQ quantizer
        config = UniversalGPTQConfig(
            weight_bits=8,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            show_progress=False,
            verbose=True,
            debug_mode=True,
            cacheable_modules=[".*"],
        )
        quantizer = UniversalGPTQQuantizer(config)

        # Prepare: substitutes forward method to cache inputs
        prepared_model = quantizer.prepare(model)

        # Calibration: run batches to cache inputs
        for batch in calibration_data:
            prepared_model(*batch)

        # Convert: runs GPTQ algorithm on cached data
        quantized_model = quantizer.convert(prepared_model)

        # Verify: check that quantizers attribute exists
        self.assertTrue(
            hasattr(quantized_model, "quantizers"),
            "Quantized model should have 'quantizers' attribute",
        )

        # Verify: check quantizers dict type
        quantizers_dict = getattr(quantized_model, "quantizers", {})
        self.assertIsInstance(
            quantizers_dict,
            dict,
            "quantizers should be a dict",
        )

        # Verify: check that we have quantizers for all Linear and Conv2d layers
        # Expected GPTQ-applicable layers:
        # - input_proj (Linear)
        # - residual_blocks: 3 blocks × 2 Linear each = 6 Linear
        # - conv_blocks: 2 blocks × 2 Conv2d each = 4 Conv2d
        # - output_proj (Linear)
        # Total: 1 + 6 + 4 + 1 = 12 quantizable layers
        # Note: BatchNorm2d and ReLU are not GPTQ-applicable
        expected_min_quantizers = 12
        self.assertGreaterEqual(
            len(quantizers_dict),
            expected_min_quantizers,
            f"Expected at least {expected_min_quantizers} quantizers, got {len(quantizers_dict)}",
        )

        # Verify: check specific layer paths exist
        expected_keys = {
            "input_proj",  # Initial projection
            "output_proj",  # Final projection
        }
        # Add residual block layers
        for i in range(num_residual_blocks):
            expected_keys.add(f"residual_blocks.{i}.linear1")
            expected_keys.add(f"residual_blocks.{i}.linear2")

        # Add conv block layers
        for i in range(num_conv_blocks):
            expected_keys.add(f"conv_blocks.{i}.conv1")
            expected_keys.add(f"conv_blocks.{i}.conv2")

        actual_keys = set(quantizers_dict.keys())
        missing_keys = expected_keys - actual_keys
        self.assertEqual(
            missing_keys,
            set(),
            f"Missing expected quantizer keys: {missing_keys}",
        )

        # Verify: each quantizer should be a Quantizer instance
        from tico.quantization.algorithm.gptq.quant import Quantizer

        for name, q in quantizers_dict.items():
            self.assertIsInstance(
                q,
                Quantizer,
                f"Quantizer '{name}' should be an instance of Quantizer class",
            )

        # Verify: quantized model produces reasonable outputs
        test_input = torch.randn(2, input_dim)

        # Get original output
        with torch.no_grad():
            original_output = model(test_input)

        # Get quantized output
        with torch.no_grad():
            quantized_output = quantized_model(test_input)

        # Verify shapes match
        self.assertEqual(
            original_output.shape,
            quantized_output.shape,
            "Original and quantized model outputs should have same shape",
        )

        # Verify: outputs should be reasonably close (PEIR < 15% for complex model)
        # Complex models with many layers accumulate more quantization error
        relative_error = torch.norm(quantized_output - original_output) / torch.norm(
            original_output
        )

        self.assertLess(
            relative_error.item(),
            0.15,  # 15% relative error threshold for complex models
            f"Quantized output deviates too much from original. Relative error: {relative_error.item():.4f}",
        )

    @torch.inference_mode()
    def test_universal_gptq_nested_submodule_cache_release(self):
        """
        Test that cached outputs of nested submodules are properly handled.

        This test verifies the memory efficiency optimization where:
        1. When a parent block (ResidualBlock/ConvBlock) finishes caching,
           its children's cached outputs can be safely released.
        2. The parent's cached output is sufficient for subsequent replays.

        Test structure:
        - Model with 2 residual blocks
        - Each block has 2 Linear submodules + ReLU
        - When block.0 output is cached, block.0.linear1 and block.0.linear2
          outputs should be releasable
        """
        input_dim = 32
        hidden_dim = 64
        num_residual_blocks = 2
        samples_per_batch = 2
        num_batches = 3

        # For this test, use simple parameters (no conv path)
        # When num_conv_blocks=0, conv params don't matter but must be valid
        conv_dim = 64
        conv_channels = 16
        conv_size = 2

        # Create model
        model = MultiBlockModel(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_residual_blocks=num_residual_blocks,
            num_conv_blocks=0,  # No conv blocks for this simpler test
            conv_dim=conv_dim,
            conv_channels=conv_channels,
            conv_size=conv_size,
        )
        model.eval()

        # Create calibration dataset
        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        # Create GPTQ quantizer
        config = UniversalGPTQConfig(
            weight_bits=8,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            show_progress=False,
            verbose=True,
            debug_mode=True,
            cacheable_modules=[".*"],
        )
        quantizer = UniversalGPTQQuantizer(config)

        # Prepare
        prepared_model = quantizer.prepare(model)

        # Calibration
        for batch in calibration_data:
            prepared_model(*batch)

        # Convert - this is where caching happens
        quantized_model = quantizer.convert(prepared_model)

        # Verify: model should have quantizers
        self.assertTrue(hasattr(quantized_model, "quantizers"))

        # Verify: quantized model should produce valid outputs
        test_input = torch.randn(2, input_dim)
        with torch.no_grad():
            output = quantized_model(test_input)

        # Output should be finite (no NaN/Inf from broken caching)
        self.assertTrue(
            torch.isfinite(output).all(),
            "Quantized model output should be finite (no NaN/Inf)",
        )

        # Output should be non-zero (model is actually computing)
        self.assertTrue(
            torch.any(output != 0),
            "Quantized model output should be non-zero",
        )

    @torch.inference_mode()
    def test_universal_gptq_module_called_twice_same_input(self):
        """
        Test a module called twice with the same input (no circular dependency).

        Structure:
            y = self.M(x)  # invocation 0
            z = self.M(x)  # invocation 1
            return (y, z)

        This module is multiply-invoked but does NOT participate in a circular
        dependency. It should be excluded from GPTQ and handled correctly.
        """
        input_dim = 32
        samples_per_batch = 2
        num_batches = 3

        class DoubleCallModel(nn.Module):
            """Model that calls the same module twice with the same input."""

            def __init__(self, dim: int):
                super().__init__()
                self.multiply_invoked_module = nn.Linear(dim, dim)
                self.tail = nn.Linear(dim * 2, dim)

            def forward(self, x):
                y = self.multiply_invoked_module(x)  # invocation 0
                z = self.multiply_invoked_module(x)  # invocation 1
                return self.tail(torch.cat([y, z], dim=-1))

        model = DoubleCallModel(dim=input_dim)
        model.eval()

        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        config = UniversalGPTQConfig(
            weight_bits=8,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            show_progress=False,
            verbose=True,
            debug_mode=True,
            cacheable_modules=[".*"],
        )
        quantizer = UniversalGPTQQuantizer(config)

        prepared_model = quantizer.prepare(model)

        for batch in calibration_data:
            prepared_model(*batch)

        quantized_model = quantizer.convert(prepared_model)

        test_input = torch.randn(2, input_dim)
        with torch.no_grad():
            output = quantized_model(test_input)

        self.assertTrue(
            torch.isfinite(output).all(),
            "Quantized model output should be finite (no NaN/Inf)",
        )

    @torch.inference_mode()
    def test_universal_gptq_module_called_twice_chained(self):
        """
        Test a module called twice in a chain (circular dependency).

        Structure:
            x = self.M(x)        # invocation 0
            x = self.other(x)
            x = self.M(x)        # invocation 1
            return self.tail(x)

        This is the problematic case where M's second invocation depends on
        intermediate processing. M should be excluded from GPTQ.
        """
        input_dim = 32
        samples_per_batch = 2
        num_batches = 3

        class ChainedCallModel(nn.Module):
            """Model that calls the same module twice in a chain."""

            def __init__(self, dim: int):
                super().__init__()
                self.multiply_invoked_module = nn.Linear(dim, dim)
                self.other_module = nn.Linear(dim, dim)
                self.tail = nn.Linear(dim, dim)

            def forward(self, x):
                x = self.multiply_invoked_module(x)  # invocation 0
                x = self.other_module(x)
                x = self.multiply_invoked_module(x)  # invocation 1
                return self.tail(x)

        model = ChainedCallModel(dim=input_dim)
        model.eval()

        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        config = UniversalGPTQConfig(
            weight_bits=8,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            show_progress=False,
            verbose=True,
            debug_mode=True,
            cacheable_modules=[".*"],
        )
        quantizer = UniversalGPTQQuantizer(config)

        prepared_model = quantizer.prepare(model)

        for batch in calibration_data:
            prepared_model(*batch)

        quantized_model = quantizer.convert(prepared_model)

        test_input = torch.randn(2, input_dim)
        with torch.no_grad():
            output = quantized_model(test_input)

        self.assertTrue(
            torch.isfinite(output).all(),
            "Quantized model output should be finite (no NaN/Inf)",
        )

    @torch.inference_mode()
    def test_universal_gptq_module_called_once_per_batch(self):
        """
        Test a module called once per batch across multiple batches.

        This module should NOT be excluded from GPTQ because it's only
        invoked once per forward pass, even though it's called multiple
        times across different calibration batches.
        """
        input_dim = 32
        samples_per_batch = 2
        num_batches = 5

        class SingleCallPerBatchModel(nn.Module):
            """Model that calls module once per batch."""

            def __init__(self, dim: int):
                super().__init__()
                self.single_call_module = nn.Linear(dim, dim)
                self.tail = nn.Linear(dim, dim)

            def forward(self, x):
                x = self.single_call_module(x)  # Only once per forward
                return self.tail(x)

        model = SingleCallPerBatchModel(dim=input_dim)
        model.eval()

        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        config = UniversalGPTQConfig(
            weight_bits=8,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            show_progress=False,
            verbose=True,
            debug_mode=True,
            cacheable_modules=[".*"],
        )
        quantizer = UniversalGPTQQuantizer(config)

        prepared_model = quantizer.prepare(model)

        for batch in calibration_data:
            prepared_model(*batch)

        quantized_model = quantizer.convert(prepared_model)

        test_input = torch.randn(2, input_dim)
        with torch.no_grad():
            output = quantized_model(test_input)

        self.assertTrue(
            torch.isfinite(output).all(),
            "Quantized model output should be finite (no NaN/Inf)",
        )

    @torch.inference_mode()
    def test_universal_gptq_nested_multiply_invoked_modules(self):
        """
        Test nested modules where both parent and child are multiply-invoked.

        Structure:
            outer(x) calls inner(x) twice
            Model calls outer(x) twice

        Both outer and inner should be excluded from GPTQ.
        """
        input_dim = 32
        samples_per_batch = 2
        num_batches = 3

        class InnerDoubleCall(nn.Module):
            """Inner module that calls its submodule twice."""

            def __init__(self, dim: int):
                super().__init__()
                self.sub_module = nn.Linear(dim, dim)

            def forward(self, x):
                a = self.sub_module(x)  # invocation 0
                b = self.sub_module(x)  # invocation 1
                return a + b

        class OuterDoubleCall(nn.Module):
            """Outer module that calls inner twice."""

            def __init__(self, dim: int):
                super().__init__()
                self.inner = InnerDoubleCall(dim)
                self.tail = nn.Linear(dim, dim)

            def forward(self, x):
                a = self.inner(x)  # invocation 0
                b = self.inner(x)  # invocation 1
                return self.tail(a + b)

        model = OuterDoubleCall(dim=input_dim)
        model.eval()

        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        config = UniversalGPTQConfig(
            weight_bits=8,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            show_progress=False,
            verbose=True,
            debug_mode=True,
            cacheable_modules=[".*"],
        )
        quantizer = UniversalGPTQQuantizer(config)

        prepared_model = quantizer.prepare(model)

        for batch in calibration_data:
            prepared_model(*batch)

        quantized_model = quantizer.convert(prepared_model)

        test_input = torch.randn(2, input_dim)
        with torch.no_grad():
            output = quantized_model(test_input)

        self.assertTrue(
            torch.isfinite(output).all(),
            "Quantized model output should be finite (no NaN/Inf)",
        )

    @torch.inference_mode()
    def test_universal_gptq_multiply_invoked_output_correctness(self):
        """
        Test that multiply-invoked modules produce correct outputs.

        For a module M(x) = 2x called twice:
            y = M(x) = 2x
            z = M(x) = 2x
            tail should receive [2x, 2x] concatenated

        This test verifies the cached outputs are correct for each invocation.
        """
        input_dim = 16
        samples_per_batch = 4
        num_batches = 2

        class DoubleCallWithKnownTransform(nn.Module):
            """Model with known transform for verification."""

            def __init__(self, dim: int):
                super().__init__()
                self.multiply_invoked_module = nn.Linear(dim, dim, bias=False)
                with torch.no_grad():
                    self.multiply_invoked_module.weight.fill_(2.0 / dim)
                self.tail = nn.Linear(dim * 2, dim, bias=False)
                with torch.no_grad():
                    self.tail.weight.fill_(0.5 / dim)

            def forward(self, x):
                y = self.multiply_invoked_module(x)  # invocation 0
                z = self.multiply_invoked_module(x)  # invocation 1
                return self.tail(torch.cat([y, z], dim=-1))

        torch.manual_seed(42)
        model = DoubleCallWithKnownTransform(dim=input_dim)
        model.eval()

        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        test_input = torch.randn(2, input_dim)
        with torch.no_grad():
            original_output = model(test_input)

        config = UniversalGPTQConfig(
            weight_bits=8,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            show_progress=False,
            verbose=True,
            debug_mode=True,
            cacheable_modules=[".*"],
        )
        quantizer = UniversalGPTQQuantizer(config)

        prepared_model = quantizer.prepare(model)

        for batch in calibration_data:
            prepared_model(*batch)

        quantized_model = quantizer.convert(prepared_model)

        with torch.no_grad():
            quantized_output = quantized_model(test_input)

        relative_error = torch.norm(quantized_output - original_output) / torch.norm(
            original_output
        )

        self.assertLess(
            relative_error.item(),
            0.20,
            f"Quantized output deviates too much. Error: {relative_error.item():.4f}",
        )

    def test_find_multiply_invoked_modules_single_call(self):
        """
        Test that modules called once per batch are NOT detected as multi-call.

        Structure:
            Sequential model where each module is called exactly once.

        Expected: Empty set of multi-call modules.
        """
        input_dim = 16
        samples_per_batch = 2
        num_batches = 2

        class SingleCallModel(nn.Module):
            """Model where each module is called exactly once."""

            def __init__(self, dim: int):
                super().__init__()
                self.linear1 = nn.Linear(dim, dim)
                self.relu = nn.ReLU()
                self.linear2 = nn.Linear(dim, dim)

            def forward(self, x):
                x = self.linear1(x)
                x = self.relu(x)
                x = self.linear2(x)
                return x

        model = SingleCallModel(dim=input_dim)
        model.eval()

        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        multiply_invoked = find_multicall_modules(
            model,
            args_dataset=calibration_data,
            kwargs_dataset=[{} for _ in range(num_batches)],
            show_progress=False,
            verbose=True,
        )

        self.assertEqual(
            len(multiply_invoked),
            0,
            f"Expected no multi-call modules, but found: {multiply_invoked}",
        )

    def test_find_multiply_invoked_modules_same_module_twice(self):
        """
        Test detection of a module called twice with the same input.

        Structure:
            y = self.shared(x)  # invocation 0
            z = self.shared(x)  # invocation 1
            return y + z

        Expected: `shared` module detected as multi-call.
        """
        input_dim = 16
        samples_per_batch = 2
        num_batches = 2

        class DoubleCallModel(nn.Module):
            """Model that calls the same module twice."""

            def __init__(self, dim: int):
                super().__init__()
                self.shared = nn.Linear(dim, dim)

            def forward(self, x):
                y = self.shared(x)
                z = self.shared(x)
                return y + z

        model = DoubleCallModel(dim=input_dim)
        model.eval()

        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        multiply_invoked = find_multicall_modules(
            model,
            args_dataset=calibration_data,
            kwargs_dataset=[{} for _ in range(num_batches)],
            show_progress=False,
            verbose=True,
        )

        self.assertEqual(
            len(multiply_invoked),
            1,
            f"Expected 1 multi-call module, but found: {multiply_invoked}",
        )
        self.assertIn(
            model.shared,
            multiply_invoked,
            "shared module should be detected as multi-call",
        )

    def test_find_multiply_invoked_modules_residual_connection(self):
        """
        Test detection of modules in residual connections.

        Structure:
            input --> [Linear -> ReLU -> Linear] --> + --> output
                         |                        ^
                         +---- identity ----------+

        Expected: No multi-call modules (identity is not a module call).
        """
        input_dim = 16
        samples_per_batch = 2
        num_batches = 2

        class ResidualModel(nn.Module):
            """Model with residual connection."""

            def __init__(self, dim: int):
                super().__init__()
                self.linear1 = nn.Linear(dim, dim)
                self.relu = nn.ReLU()
                self.linear2 = nn.Linear(dim, dim)

            def forward(self, x):
                residual = x
                out = self.linear1(x)
                out = self.relu(out)
                out = self.linear2(out)
                return out + residual

        model = ResidualModel(dim=input_dim)
        model.eval()

        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        multiply_invoked = find_multicall_modules(
            model,
            args_dataset=calibration_data,
            kwargs_dataset=[{} for _ in range(num_batches)],
            show_progress=False,
            verbose=True,
        )

        self.assertEqual(
            len(multiply_invoked),
            0,
            f"Expected no multi-call modules in residual model, but found: {multiply_invoked}",
        )

    def test_find_multiply_invoked_modules_nested_multi_call(self):
        """
        Test detection of nested multi-call modules.

        Structure:
            outer(x):
                a = self.inner(x)  # invocation 0
                b = self.inner(x)  # invocation 1
                return a + b

            inner(x):
                y = self.shared(x)  # invocation 0
                z = self.shared(x)  # invocation 1
                return y + z

        Expected: Both `inner` and `shared` detected as multi-call.
        """
        input_dim = 16
        samples_per_batch = 2
        num_batches = 2

        class InnerDoubleCall(nn.Module):
            """Inner module with multi-call."""

            def __init__(self, dim: int):
                super().__init__()
                self.shared = nn.Linear(dim, dim)

            def forward(self, x):
                y = self.shared(x)
                z = self.shared(x)
                return y + z

        class OuterDoubleCall(nn.Module):
            """Outer module with multi-call."""

            def __init__(self, dim: int):
                super().__init__()
                self.inner = InnerDoubleCall(dim)

            def forward(self, x):
                a = self.inner(x)
                b = self.inner(x)
                return a + b

        model = OuterDoubleCall(dim=input_dim)
        model.eval()

        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        multiply_invoked = find_multicall_modules(
            model,
            args_dataset=calibration_data,
            kwargs_dataset=[{} for _ in range(num_batches)],
            show_progress=False,
            verbose=True,
        )

        self.assertEqual(
            len(multiply_invoked),
            2,
            f"Expected 2 multi-call modules, but found: {multiply_invoked}",
        )
        self.assertIn(
            model.inner,
            multiply_invoked,
            "inner module should be detected as multi-call",
        )
        self.assertIn(
            model.inner.shared,
            multiply_invoked,
            "shared module should be detected as multi-call",
        )

    def test_find_multiply_invoked_modules_chained_call(self):
        """
        Test detection of modules in a chained call (circular dependency).

        Structure:
            x = self.M(x)        # invocation 0
            x = self.other(x)
            x = self.M(x)        # invocation 1
            return x

        Expected: `M` module detected as multi-call.
        """
        input_dim = 16
        samples_per_batch = 2
        num_batches = 2

        class ChainedCallModel(nn.Module):
            """Model with chained multi-call."""

            def __init__(self, dim: int):
                super().__init__()
                self.M = nn.Linear(dim, dim)
                self.other = nn.Linear(dim, dim)

            def forward(self, x):
                x = self.M(x)
                x = self.other(x)
                x = self.M(x)
                return x

        model = ChainedCallModel(dim=input_dim)
        model.eval()

        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        multiply_invoked = find_multicall_modules(
            model,
            args_dataset=calibration_data,
            kwargs_dataset=[{} for _ in range(num_batches)],
            show_progress=False,
            verbose=True,
        )

        self.assertEqual(
            len(multiply_invoked),
            1,
            f"Expected 1 multi-call module, but found: {multiply_invoked}",
        )
        self.assertIn(
            model.M,
            multiply_invoked,
            "M module should be detected as multi-call",
        )

    def test_find_multiply_invoked_modules_partial_multi_call(self):
        """
        Test detection when only some modules are multi-call.

        Structure:
            x = self.single1(x)
            y = self.shared(x)  # invocation 0
            z = self.shared(x)  # invocation 1
            w = self.single2(y + z)
            return w

        Expected: Only `shared` detected as multi-call.
        """
        input_dim = 16
        samples_per_batch = 2
        num_batches = 2

        class PartialMultiCallModel(nn.Module):
            """Model with partial multi-call modules."""

            def __init__(self, dim: int):
                super().__init__()
                self.single1 = nn.Linear(dim, dim)
                self.shared = nn.Linear(dim, dim)
                self.single2 = nn.Linear(dim, dim)

            def forward(self, x):
                x = self.single1(x)
                y = self.shared(x)
                z = self.shared(x)
                return self.single2(y + z)

        model = PartialMultiCallModel(dim=input_dim)
        model.eval()

        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        multiply_invoked = find_multicall_modules(
            model,
            args_dataset=calibration_data,
            kwargs_dataset=[{} for _ in range(num_batches)],
            show_progress=False,
            verbose=True,
        )

        self.assertEqual(
            len(multiply_invoked),
            1,
            f"Expected 1 multi-call module, but found: {multiply_invoked}",
        )
        self.assertIn(
            model.shared,
            multiply_invoked,
            "shared module should be detected as multi-call",
        )
        self.assertNotIn(
            model.single1,
            multiply_invoked,
            "single1 module should NOT be detected as multi-call",
        )
        self.assertNotIn(
            model.single2,
            multiply_invoked,
            "single2 module should NOT be detected as multi-call",
        )

    def test_find_multiply_invoked_modules_multiple_batches_consistency(self):
        """
        Test that multi-call detection is consistent across multiple batches.

        A module should be detected as multi-call if it's called multiple times
        in ANY batch, not just on average.
        """
        input_dim = 16
        samples_per_batch = 2
        num_batches = 4

        class ConsistentMultiCallModel(nn.Module):
            """Model consistently calling shared module twice."""

            def __init__(self, dim: int):
                super().__init__()
                self.shared = nn.Linear(dim, dim)

            def forward(self, x):
                y = self.shared(x)
                z = self.shared(x)
                return y + z

        model = ConsistentMultiCallModel(dim=input_dim)
        model.eval()

        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        multiply_invoked = find_multicall_modules(
            model,
            args_dataset=calibration_data,
            kwargs_dataset=[{} for _ in range(num_batches)],
            show_progress=False,
            verbose=True,
        )

        self.assertEqual(
            len(multiply_invoked),
            1,
            f"Expected 1 multi-call module, but found: {multiply_invoked}",
        )
        self.assertIn(
            model.shared,
            multiply_invoked,
            "shared module should be detected as multi-call",
        )

    @torch.inference_mode()
    def test_universal_gptq_v2_collect_native_inputs_config(self):
        """
        Test that collect_native_inputs config option is properly validated.
        """
        # Test 1: Default value is False (GPTQ v1)
        config1 = UniversalGPTQConfig()
        self.assertFalse(config1.collect_native_inputs)

        # Test 2: Can be set to True (GPTQ v2/GPTAQ)
        config2 = UniversalGPTQConfig(collect_native_inputs=True)
        self.assertTrue(config2.collect_native_inputs)

        # Test 3: Validation rejects non-bool values
        with self.assertRaises(TypeError):
            config3 = UniversalGPTQConfig(collect_native_inputs="yes")  # type: ignore[arg-type]
            config3.validate()

        with self.assertRaises(TypeError):
            config4 = UniversalGPTQConfig(collect_native_inputs=1)  # type: ignore[arg-type]
            config4.validate()

    @torch.inference_mode()
    def test_universal_gptq_v2_native_inputs_collected(self):
        """
        Test that native inputs are collected when collect_native_inputs=True.
        """
        input_dim = 32
        samples_per_batch = 2
        num_batches = 2

        class TwoLayerModel(nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.layer1 = nn.Linear(dim, dim, bias=False)
                self.layer2 = nn.Linear(dim, dim, bias=False)
                with torch.no_grad():
                    self.layer1.weight.fill_(1.0 / dim)
                    self.layer2.weight.fill_(1.0 / dim)

            def forward(self, x):
                x = self.layer1(x)
                return self.layer2(x)

        torch.manual_seed(42)
        model = TwoLayerModel(dim=input_dim)
        model.eval()

        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        config = UniversalGPTQConfig(
            weight_bits=8,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            show_progress=False,
            verbose=False,
            collect_native_inputs=True,
            gptq_factory=gptaQ_factory_with_native_inputs,
        )
        quantizer = UniversalGPTQQuantizer(config)

        prepared_model = quantizer.prepare(model)
        for batch in calibration_data:
            prepared_model(*batch)

        quantized_model = quantizer.convert(prepared_model)

        test_input = torch.randn(2, input_dim)
        with torch.no_grad():
            output = quantized_model(test_input)

        self.assertTrue(
            torch.isfinite(output).all(),
            "Quantized model output should be finite",
        )

    @torch.inference_mode()
    def test_universal_gptq_v2_dual_replay_execution(self):
        """
        Test that dual replay (NATIVE + QUANT) executes correctly.
        """
        input_dim = 16
        samples_per_batch = 2
        num_batches = 2

        class ThreeLayerModel(nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.layers = nn.Sequential(
                    nn.Linear(dim, dim, bias=False),
                    nn.ReLU(),
                    nn.Linear(dim, dim, bias=False),
                )
                with torch.no_grad():
                    for m in self.layers.modules():
                        if isinstance(m, nn.Linear):
                            m.weight.fill_(1.0 / dim)

            def forward(self, x):
                return self.layers(x)

        torch.manual_seed(42)
        model = ThreeLayerModel(dim=input_dim)
        model.eval()

        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        config = UniversalGPTQConfig(
            weight_bits=8,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            show_progress=False,
            verbose=False,
            collect_native_inputs=True,
            gptq_factory=gptaQ_factory_with_native_inputs,
            cacheable_modules=[],
        )
        quantizer = UniversalGPTQQuantizer(config)

        prepared_model = quantizer.prepare(model)
        for batch in calibration_data:
            prepared_model(*batch)

        quantized_model = quantizer.convert(prepared_model)

        test_input = torch.randn(2, input_dim)
        with torch.no_grad():
            output = quantized_model(test_input)

        self.assertTrue(
            torch.isfinite(output).all(),
            "Quantized model output should be finite",
        )


class TestGPTQFactoryResolution(unittest.TestCase):
    """Tests for gptq_factory string resolution in UniversalGPTQConfig."""

    def test_gptq_factory_none(self):
        """Test that None factory resolves to None."""
        config = UniversalGPTQConfig()
        factory = config.resolve_gptq_factory()
        self.assertIsNone(factory)

    def test_gptq_factory_string_valid(self):
        """Test that valid string path resolves to callable factory."""
        config = UniversalGPTQConfig(
            gptq_factory="tico.quantization.algorithm.gptq.gptq.GPTQ"
        )
        factory = config.resolve_gptq_factory()
        self.assertIsNotNone(factory)
        self.assertTrue(callable(factory))

        # Test that the factory creates GPTQ instances
        layer = nn.Linear(10, 10)
        gptq = factory(layer)  # type: ignore[misc]
        self.assertEqual(gptq.layer, layer)
        self.assertTrue(hasattr(gptq, "H"))
        self.assertTrue(hasattr(gptq, "add_batch"))

    def test_gptq_factory_callable(self):
        """Test that callable factory is returned as-is."""
        custom_factory = lambda layer: type("MockGPTQ", (), {"layer": layer})()
        config = UniversalGPTQConfig(gptq_factory=custom_factory)
        factory = config.resolve_gptq_factory()
        self.assertIs(factory, custom_factory)

    def test_gptq_factory_string_invalid_module(self):
        """Test that invalid module path raises ImportError."""
        config = UniversalGPTQConfig(gptq_factory="nonexistent.module.path.GPTQ")
        config.validate()
        with self.assertRaises((ImportError, ModuleNotFoundError)):
            config.resolve_gptq_factory()

    def test_gptq_factory_string_invalid_class(self):
        """Test that invalid class name raises AttributeError."""
        config = UniversalGPTQConfig(gptq_factory="torch.nn.NonExistentClass")
        config.validate()
        with self.assertRaises(AttributeError):
            config.resolve_gptq_factory()

    def test_gptq_factory_empty_string(self):
        """Test that empty string raises ValueError during validation."""
        config = UniversalGPTQConfig(gptq_factory="")
        with self.assertRaises(ValueError):
            config.validate()

    def test_gptq_factory_invalid_type(self):
        """Test that invalid type raises TypeError during validation."""
        config = UniversalGPTQConfig(gptq_factory=123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            config.validate()

    def test_gptq_factory_with_collect_native_inputs(self):
        """Test that collect_native_inputs=True requires gptq_factory."""
        # This should fail - no factory provided
        config = UniversalGPTQConfig(collect_native_inputs=True)
        with self.assertRaises(ValueError):
            config.validate()

        # This should fail - GPTQ instance doesn't have 'native_inp' attribute
        config = UniversalGPTQConfig(
            collect_native_inputs=True,
            gptq_factory="tico.quantization.algorithm.gptq.gptq.GPTQ",
        )
        with self.assertRaises(ValueError):
            config.validate()

        # This should fail - GPTQ instance doesn't have 'native_inp' attribute
        config = UniversalGPTQConfig(
            collect_native_inputs=True,
            gptq_factory=lambda layer: GPTQ(layer),  # type: ignore[arg-type, return-value]
        )
        with self.assertRaises(ValueError):
            config.validate()

        # This should pass - GPTQ instance has 'native_inp' attribute
        config = UniversalGPTQConfig(
            collect_native_inputs=True, gptq_factory=gptaQ_factory_with_native_inputs
        )
        config.validate()

    def test_string_factory_forwards_config_kwargs_to_gptq(self):
        """Factory created from a string path must forward config kwargs to GPTQ."""
        cfg = UniversalGPTQConfig(
            gptq_factory="tico.quantization.algorithm.qwen3_vl_gptq.gptq.GPTQ",
            hessian_dtype=torch.float64,
            inp_dtype=torch.float64,
            gptq_v2_alpha=0.5,
            normalize_H=False,
        )

        factory = cfg.resolve_gptq_factory()
        self.assertIsNotNone(factory)
        assert callable(factory)

        layer = nn.Linear(10, 10, bias=False)
        gptq = factory(layer)

        self.assertEqual(getattr(gptq, "hessian_dtype"), torch.float64)
        self.assertEqual(getattr(gptq, "inp_dtype"), torch.float64)
        self.assertEqual(getattr(gptq, "gptq_v2_alpha"), 0.5)
        self.assertEqual(getattr(gptq, "normalize_H"), False)


class TestGPTAQNativeIORegression(unittest.TestCase):
    """
    Regression tests for GPTAQ native I/O caching.
    """

    @torch.inference_mode()
    def test_native_io_chain_three_modules(self):
        """
        Test native I/O collection in a chain of three modules.

        For Linear1 -> ReLU -> Linear2:
        - Linear1's cached native outputs should match Linear1's FP outputs
        - ReLU's cached native outputs should match ReLU's FP outputs

        This tests that the fix works correctly through multiple layers.
        """
        input_dim = 16
        samples_per_batch = 2
        num_batches = 2

        class ThreeLayerModel(nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.layer1 = nn.Linear(dim, dim, bias=False)
                self.relu = nn.ReLU()
                self.layer2 = nn.Linear(dim, dim, bias=False)
                with torch.no_grad():
                    self.layer1.weight.fill_(1.0 / dim)
                    self.layer2.weight.fill_(2.0 / dim)

            def forward(self, x):
                x = self.layer1(x)
                x = self.relu(x)
                return self.layer2(x)

        torch.manual_seed(42)
        model = ThreeLayerModel(dim=input_dim)
        model.eval()

        # Create FP reference
        fp_reference = ThreeLayerModel(dim=input_dim)
        with torch.no_grad():
            fp_reference.layer1.weight.copy_(model.layer1.weight)
            fp_reference.layer2.weight.copy_(model.layer2.weight)
        fp_reference.eval()

        calibration_data = [
            (torch.randn(samples_per_batch, input_dim),) for _ in range(num_batches)
        ]

        # Collect FP reference outputs
        fp_layer1_outputs = []
        fp_relu_outputs = []
        fp_layer2_outputs = []
        for batch in calibration_data:
            with torch.no_grad():
                layer1_out = fp_reference.layer1(batch[0])
                relu_out = fp_reference.relu(layer1_out)
                layer2_out = fp_reference.layer2(relu_out)
            fp_layer1_outputs.append(layer1_out.clone().cpu())
            fp_relu_outputs.append(relu_out.clone().cpu())
            fp_layer2_outputs.append(layer2_out.clone().cpu())

        # Prepare with GPTAQ
        config = UniversalGPTQConfig(
            weight_bits=8,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            show_progress=False,
            verbose=False,
            collect_native_inputs=True,
            gptq_factory=gptaQ_factory_with_native_inputs,
            allow_calls_between_cacheable_modules=True,
            debug_mode=True,
            cacheable_modules=[".*"],
        )
        quantizer = UniversalGPTQQuantizer(config)

        prepared_model: ThreeLayerModel = quantizer.prepare(model)

        # Run calibration
        for batch in calibration_data:
            prepared_model(*batch)

        quantized_model: ThreeLayerModel = quantizer.convert(prepared_model)

        from tico.quantization.algorithm.universal_gptq.quantizer import get_gptq_data

        layer1_gptq_data = get_gptq_data(quantized_model.layer1)
        relu_gptq_data = get_gptq_data(quantized_model.relu)
        layer2_gptq_data = get_gptq_data(quantized_model.layer2)

        def verify_layer_native_outputs(
            gptq_data,
            fp_outputs,
        ):
            self.assertEqual(
                len(gptq_data.cached_native_output),
                num_batches,
            )
            for i in range(num_batches):
                torch.testing.assert_close(
                    gptq_data.cached_native_output[i][0],
                    fp_outputs[i],
                    rtol=1e-5,
                    atol=1e-7,
                    msg=f"Batch {i}: {gptq_data.full_module_name} native output doesn't match its FP output",
                )

        # Verify Liear1's cached native outputs match Linear1's FP outputs
        verify_layer_native_outputs(layer1_gptq_data, fp_layer1_outputs)

        # Verify ReLU's cached native outputs match ReLU's FP outputs
        verify_layer_native_outputs(relu_gptq_data, fp_relu_outputs)

        # Verify Liear2's cached native outputs match Linear2's FP outputs
        verify_layer_native_outputs(layer2_gptq_data, fp_layer2_outputs)

    @torch.inference_mode()
    def test_leading_skip_batch(self):
        """
        Test GPTAQ handling of leading skipped batches.

        Regression test for bug where modules that are skipped in the first batch
        but invoked in subsequent batches would have incorrect batch tracking,
        causing assertion failures during calibration.

        Model: BranchingModel with conditional execution
            - Module 'a': Only executed when all inputs > 0
            - Module 'b': Always executed

        Calibration sequence:
            Batch 0: use_a=False (module 'a' skipped)
            Batch 1: use_a=True  (module 'a' invoked)

        This verifies that:
            1. Module 'a' correctly handles being skipped in the leading batch
            2. Batch counter is only incremented for actually invoked modules
            3. Native outputs are correctly cached for invoked batches only
        """
        input_dim = 3
        samples_per_batch = 2

        class BranchingModel(nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.a = nn.Linear(dim, dim, bias=False)
                self.b = nn.Linear(dim, dim, bias=False)
                with torch.no_grad():
                    self.a.weight.fill_(1.0 / dim)
                    self.b.weight.fill_(2.0 / dim)

            def forward(self, x):
                use_a = torch.all(x > 0).item()
                if use_a:
                    x = self.a(x)
                return self.b(x)

        torch.manual_seed(42)
        model = BranchingModel(dim=input_dim)
        model.eval()

        calibration_data = [
            (torch.zeros([samples_per_batch, input_dim]),),  # use_a=False
            (torch.ones([samples_per_batch, input_dim]),),  # use_a=True
        ]

        # Prepare with GPTAQ
        config = UniversalGPTQConfig(
            weight_bits=8,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            show_progress=False,
            verbose=True,
            collect_native_inputs=True,
            gptq_factory=gptaQ_factory_with_native_inputs,
            allow_calls_between_cacheable_modules=True,
            debug_mode=True,
        )
        quantizer = UniversalGPTQQuantizer(config)

        prepared_model: BranchingModel = quantizer.prepare(model)

        # Run calibration
        for batch in calibration_data:
            prepared_model(*batch)

        # Quantize - should not raise assertion errors
        quantized_model: BranchingModel = quantizer.convert(prepared_model)

    @torch.inference_mode()
    def test_intermediate_skip_batch(self):
        """
        Test GPTAQ handling of intermediate skipped batches.

        Regression test for bug where modules that are skipped in intermediate
        batches would have incorrect batch tracking, causing misalignment between
        batch indices and cached outputs.

        Model: BranchingModel with conditional execution
            - Module 'a': Only executed when all inputs > 0
            - Module 'b': Always executed

        Calibration sequence:
            Batch 0: use_a=True  (module 'a' invoked)
            Batch 1: use_a=False (module 'a' skipped)
            Batch 2: use_a=True  (module 'a' invoked)

        This verifies that:
            1. Module 'a' correctly handles being skipped in intermediate batch
            2. Batch counter synchronization is maintained across skips
            3. Native outputs are correctly cached only for invoked batches
            4. No assertion errors during calibration or conversion
        """
        input_dim = 3
        samples_per_batch = 2

        class BranchingModel(nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.a = nn.Linear(dim, dim, bias=False)
                self.b = nn.Linear(dim, dim, bias=False)
                with torch.no_grad():
                    self.a.weight.fill_(1.0 / dim)
                    self.b.weight.fill_(2.0 / dim)

            def forward(self, x):
                use_a = torch.all(x > 0).item()
                if use_a:
                    x = self.a(x)
                return self.b(x)

        torch.manual_seed(42)
        model = BranchingModel(dim=input_dim)
        model.eval()

        calibration_data = [
            (torch.ones([samples_per_batch, input_dim]),),  # use_a=True
            (torch.zeros([samples_per_batch, input_dim]),),  # use_a=False
            (torch.ones([samples_per_batch, input_dim]),),  # use_a=True
        ]

        # Prepare with GPTAQ
        config = UniversalGPTQConfig(
            weight_bits=8,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            show_progress=False,
            verbose=True,
            collect_native_inputs=True,
            gptq_factory=gptaQ_factory_with_native_inputs,
            allow_calls_between_cacheable_modules=True,
            debug_mode=True,
        )
        quantizer = UniversalGPTQQuantizer(config)

        prepared_model: BranchingModel = quantizer.prepare(model)

        # Run calibration
        for batch in calibration_data:
            prepared_model(*batch)

        # Quantize - should not raise assertion errors
        quantized_model: BranchingModel = quantizer.convert(prepared_model)

    # ------------------------------------------------------------------
    # _ForwardState / forward-restore regression tests
    # ------------------------------------------------------------------

    def test_forward_state_inherited_forward_not_in_dict_after_restore(self):
        """
        _ForwardState must not leave a spurious instance-level ``forward``
        in ``__dict__`` for modules that inherit ``forward`` from their class.

        Modules like ``nn.ModuleList`` inherit ``_forward_unimplemented`` from
        ``nn.Module``.  The old code unconditionally did
        ``module.forward = captured_forward`` on restore, which wrote an
        instance attribute that was never there before.  This polluted the
        pickled state and caused ``AttributeError`` during unpickling.
        """
        module = nn.ModuleList([nn.Linear(4, 4)])
        self.assertNotIn("forward", module.__dict__)

        state = _ForwardState.capture(module)
        # Simulate wrapping: set an instance forward
        setattr(module, "forward", lambda *a, **k: None)
        self.assertIn("forward", module.__dict__)

        # Restore should remove the instance forward, not keep it
        state.restore(module)
        self.assertNotIn(
            "forward",
            module.__dict__,
            "Restore must not leave a spurious instance-level 'forward' "
            "for modules that inherit forward from their class.",
        )

    def test_forward_state_instance_forward_preserved_after_restore(self):
        """
        _ForwardState must preserve a genuine instance-level ``forward``
        that existed before wrapping.
        """
        module = nn.Linear(4, 4)
        custom_forward = lambda self, *a, **k: None  # noqa: E731
        module.forward = types.MethodType(custom_forward, module)  # type: ignore[method-assign]
        self.assertIn("forward", module.__dict__)

        state = _ForwardState.capture(module)
        # Simulate wrapping
        setattr(module, "forward", lambda *a, **k: None)
        state.restore(module)

        self.assertIn("forward", module.__dict__)
        # The restored forward should be the one we captured, not the wrapper
        self.assertIs(module.__dict__["forward"], state.captured_forward)

    def test_forward_state_callable(self):
        """_ForwardState must be callable and delegate to the captured forward."""
        module = nn.Linear(4, 4)
        x = torch.randn(2, 4)
        expected = module(x)

        state = _ForwardState.capture(module)
        result = state(x)
        self.assertTrue(torch.allclose(result, expected))

    @torch.inference_mode()
    def test_prepare_convert_no_spurious_forward_in_dict(self):
        """
        After prepare→calibrate→convert, modules that inherit ``forward``
        (e.g. ``nn.Sequential``, ``nn.ModuleList``) must NOT have a spurious
        instance-level ``forward`` key in ``__dict__``.

        This is the regression test for the unpickling ``AttributeError``.
        """
        input_dim = 16
        model = FiveLinearModel(input_dim)
        model.eval()

        # Record which modules inherit forward (no instance-level forward)
        inherited_forward_modules = [
            m for m in model.modules() if "forward" not in m.__dict__
        ]
        self.assertGreater(
            len(inherited_forward_modules),
            0,
            "Test model should have modules with inherited forward",
        )

        config = UniversalGPTQConfig(
            weight_bits=8,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            show_progress=False,
            verbose=False,
            debug_mode=True,
            cacheable_modules=["layers.[0-9]+"],
        )
        quantizer = UniversalGPTQQuantizer(config)

        prepared_model = quantizer.prepare(model)
        for _ in range(4):
            prepared_model(torch.randn(2, input_dim))

        quantized_model = quantizer.convert(prepared_model)

        for module in quantized_model.modules():
            self.assertNotIn(
                "forward",
                module.__dict__,
                f"Module {type(module).__name__} has spurious instance-level "
                "'forward' after convert. This causes AttributeError during "
                "checkpoint unpickling.",
            )

    @torch.inference_mode()
    def test_quantized_model_picklable_after_convert(self):
        """
        A model that went through prepare→calibrate→convert must be
        picklable and unpicklable without ``AttributeError``.

        This is the end-to-end manifestation of the bug: the spurious
        instance-level ``forward`` attribute (a bound method referencing
        ``_forward_unimplemented``) was pickled and could not be resolved
        during unpickling, raising::

            AttributeError: 'ModuleList' object has no attribute '_forward_unimplemented'
        """
        import io

        input_dim = 16
        model = FiveLinearModel(input_dim)
        model.eval()

        config = UniversalGPTQConfig(
            weight_bits=8,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            show_progress=False,
            verbose=False,
            debug_mode=True,
            cacheable_modules=["layers.[0-9]+"],
        )
        quantizer = UniversalGPTQQuantizer(config)

        prepared_model = quantizer.prepare(model)
        for _ in range(4):
            prepared_model(torch.randn(2, input_dim))

        quantized_model = quantizer.convert(prepared_model)

        # Must not raise
        buffer = io.BytesIO()
        torch.save(quantized_model, buffer)
        buffer.seek(0)
        loaded = torch.load(buffer, weights_only=False)
        self.assertIsInstance(loaded, FiveLinearModel)

        # Loaded model should produce the same output
        test_input = torch.randn(2, input_dim)
        with torch.inference_mode():
            original_output = quantized_model(test_input)
            loaded_output = loaded(test_input)
        self.assertTrue(torch.allclose(original_output, loaded_output))

    def test_find_multicall_modules_no_spurious_forward_in_dict(self):
        """
        After ``find_multicall_modules``, modules that inherit ``forward``
        must NOT have a spurious instance-level ``forward`` in ``__dict__``.
        """
        input_dim = 16
        model = FiveLinearModel(input_dim)
        model.eval()

        calibration_data = [(torch.randn(2, input_dim),) for _ in range(2)]

        find_multicall_modules(
            model,
            args_dataset=calibration_data,
            kwargs_dataset=[{} for _ in range(2)],
            show_progress=False,
            verbose=False,
        )

        for module in model.modules():
            self.assertNotIn(
                "forward",
                module.__dict__,
                f"Module {type(module).__name__} has spurious instance-level "
                "'forward' after find_multicall_modules.",
            )


class TestQuantizerConfigureKwargs(unittest.TestCase):
    """`chunk_size` forwarding from the Universal path to quantizer.configure().

    The Universal path runs the shared core Quantizer (through both the
    default GPTQ and GPTQv2 factories), whose batched GPTQ-adjusted grid
    search reads the `chunk_size` knob. The knob must reach
    `quantizer.configure()` for quantizers that accept it, while custom
    `gptq_factory` quantizers that do not accept it keep their own default
    when the knob is left at its default (no ``TypeError``) and raise
    ``ValueError`` when it is set to a non-default value (reject, don't
    silently ignore).
    """

    def test_shared_quantizer_receives_chunk_size(self):
        from tico.quantization.algorithm.gptq.quant import Quantizer

        config = UniversalGPTQConfig(chunk_size=8)
        quantizer = Quantizer()
        kwargs = get_quantizer_configure_kwargs(
            config, "model.layers.0.mlp.down_proj", None, quantizer
        )
        self.assertEqual(kwargs["chunk_size"], 8)
        # Every forwarded kwarg is accepted by the shared Quantizer.
        quantizer.configure(**kwargs)
        self.assertEqual(quantizer.chunk_size, 8)

    def test_custom_quantizer_default_chunk_size_is_omitted(self):
        class LegacyQuantizer:
            """Quantizer whose configure() predates the chunk_size knob."""

            def __init__(self):
                self.bits = None

            def configure(
                self, bits, perchannel=False, sym=True, mse=None, sensitivity=None
            ):
                self.bits = bits

        # Default chunk_size (None): omit the argument so the legacy
        # quantizer keeps its own default instead of raising TypeError.
        config = UniversalGPTQConfig()
        quantizer = LegacyQuantizer()
        kwargs = get_quantizer_configure_kwargs(config, "model.fc", None, quantizer)
        self.assertNotIn("chunk_size", kwargs)
        # Must be callable without a TypeError from an unknown kwarg.
        quantizer.configure(**kwargs)
        self.assertEqual(quantizer.bits, config.weight_bits)

    def test_custom_quantizer_non_default_chunk_size_raises(self):
        class LegacyQuantizer:
            """Quantizer whose configure() predates the chunk_size knob."""

            def configure(
                self, bits, perchannel=False, sym=True, mse=None, sensitivity=None
            ):
                self.bits = bits

        # Non-default chunk_size on a quantizer that does not accept it:
        # fail loudly instead of silently ignoring (the user may have set
        # the knob precisely to bound peak memory consumption).
        config = UniversalGPTQConfig(chunk_size=8)
        quantizer = LegacyQuantizer()
        with self.assertRaises(ValueError) as cm:
            get_quantizer_configure_kwargs(config, "model.fc", None, quantizer)
        self.assertIn("chunk_size", str(cm.exception))
        self.assertIn("LegacyQuantizer", str(cm.exception))

    def test_custom_quantizer_with_own_chunk_size_default_keeps_it(self):
        class CustomDefaultQuantizer:
            """Quantizer accepting chunk_size with its own non-None default."""

            def __init__(self):
                self.bits = None
                self.chunk_size = 16

            def configure(
                self,
                bits,
                perchannel=False,
                sym=True,
                mse=None,
                sensitivity=None,
                chunk_size=16,
            ):
                self.bits = bits
                self.chunk_size = chunk_size

        quantizer = CustomDefaultQuantizer()
        # Default config: the argument must be omitted ENTIRELY, so the
        # quantizer's own default (16) survives. Explicitly forwarding None
        # here would have silently overridden the quantizer's own default.
        default_config = UniversalGPTQConfig()
        kwargs = get_quantizer_configure_kwargs(
            default_config, "model.fc", None, quantizer
        )
        self.assertNotIn("chunk_size", kwargs)
        quantizer.configure(**kwargs)
        self.assertEqual(quantizer.chunk_size, 16)
        self.assertEqual(quantizer.bits, default_config.weight_bits)

        # A non-default config value is still forwarded on top of it.
        kwargs = get_quantizer_configure_kwargs(
            UniversalGPTQConfig(chunk_size=8), "model.fc", None, quantizer
        )
        self.assertEqual(kwargs["chunk_size"], 8)
        quantizer.configure(**kwargs)
        self.assertEqual(quantizer.chunk_size, 8)

    @torch.inference_mode()
    def test_finish_collection_forwards_chunk_size_end_to_end(self):
        # End-to-end: quantize a small model through the Universal path with
        # mse="mse_for_gptq" and a non-default chunk_size, and verify every
        # configure() call made by finish_collection() received the knob.
        from tico.quantization.algorithm.gptq.quant import Quantizer

        input_dim = 16
        model = FiveLinearModel(input_dim)
        model.eval()
        calibration_data = [(torch.randn(2, input_dim),) for _ in range(2)]

        config = UniversalGPTQConfig(
            weight_bits=8,
            mse="mse_for_gptq",
            chunk_size=3,
            show_progress=False,
        )
        quantizer = UniversalGPTQQuantizer(config)
        prepared_model = quantizer.prepare(model)
        for batch in calibration_data:
            prepared_model(*batch)

        real_configure = Quantizer.configure
        recorded = []

        # functools.wraps keeps the real signature visible: the forwarding
        # helper inspects configure()'s parameters to decide whether to
        # forward chunk_size, and must not see the spy's signature.
        @functools.wraps(real_configure)
        def spy_configure(self, *args, **kwargs):
            recorded.append(kwargs)
            return real_configure(self, *args, **kwargs)

        with mock.patch.object(Quantizer, "configure", spy_configure):
            quantizer.convert(prepared_model)

        self.assertTrue(recorded, "finish_collection() should call configure()")
        for kwargs in recorded:
            self.assertEqual(kwargs.get("chunk_size"), 3)


if __name__ == "__main__":
    unittest.main()
