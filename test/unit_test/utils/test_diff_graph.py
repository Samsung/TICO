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

import tico.utils.diff_graph as diff_graph
import torch
import torch.nn as nn
from torch.export import export


class TestDiffGraph(unittest.TestCase):
    """Test cases for tico.utils.diff_graph module"""

    def test_strdiff_with_identical_strings(self):
        """Test strdiff function with identical strings"""
        str1 = "line1\nline2\nline3\n"
        str2 = "line1\nline2\nline3\n"

        result = diff_graph.strdiff(str1, str2)
        self.assertEqual(result, "")

    def test_strdiff_with_different_strings(self):
        """Test strdiff function with different strings"""
        str1 = "line1\nline2\nline3\n"
        str2 = "line1\nmodified_line2\nline3\nline4\n"

        result = diff_graph.strdiff(str1, str2)

        # Should show the differences
        # ndiff output includes a space after the symbol
        self.assertIn("- line2", result)
        self.assertIn("+ modified_line2", result)
        self.assertIn("+ line4", result)

    def test_strdiff_with_empty_strings(self):
        """Test strdiff function with empty strings"""
        result = diff_graph.strdiff("", "")
        self.assertEqual(result, "")

        result = diff_graph.strdiff("line1\n", "")
        # ndiff output includes a space after the symbol
        self.assertIn("- line1", result)

        result = diff_graph.strdiff("", "line1\n")
        # ndiff output includes a space after the symbol
        self.assertIn("+ line1", result)

    def test_strdiff_type_assertion(self):
        """Test strdiff function type assertions"""
        with self.assertRaises(AssertionError):
            diff_graph.strdiff(123, "string")  # type: ignore[arg-type]

        with self.assertRaises(AssertionError):
            diff_graph.strdiff("string", 123)  # type: ignore[arg-type]

    def test_disable_when_decorator_with_true_predicate(self):
        """Test disable_when decorator with True predicate"""

        @diff_graph.disable_when(True)
        def test_function():
            return "should_not_be_called"

        # Function should be disabled and return None
        result = test_function()
        self.assertIsNone(result)

    def test_disable_when_decorator_with_false_predicate(self):
        """Test disable_when decorator with False predicate"""

        @diff_graph.disable_when(False)
        def test_function():
            return "should_be_called"

        # Function should be enabled and return the expected value
        result = test_function()
        self.assertEqual(result, "should_be_called")

    def test_get_const_size_with_simple_model(self):
        """Count the weight matrix and bias of a linear layer."""
        model = nn.Linear(3, 2, dtype=torch.float32)
        ep = export(model, (torch.zeros(1, 3, dtype=torch.float32),))

        size = diff_graph.get_const_size(ep)
        self.assertIsInstance(size, int)
        self.assertEqual(size, (3 * 2 + 2) * 4)

    def test_get_const_size_with_model_having_state_dict(self):
        """Include running statistics and the int64 batch counter."""
        model = nn.BatchNorm1d(2, dtype=torch.float32)
        ep = export(model, (torch.zeros(2, 2, dtype=torch.float32),))

        # Two parameters and two running statistics, each with two channels.
        size = diff_graph.get_const_size(ep)
        self.assertIsInstance(size, int)
        self.assertEqual(size, 4 * 2 * 4 + 8)

    def test_get_const_size_with_scalar_tensors(self):
        """Count both a scalar buffer and a lifted tensor constant."""

        class Affine(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("scale", torch.tensor(2.0, dtype=torch.float32))

            def forward(self, x):
                return x * self.scale + torch.tensor([1.0, 2.0], dtype=torch.float32)

        ep = export(Affine(), (torch.zeros(2, dtype=torch.float32),))

        size = diff_graph.get_const_size(ep)
        self.assertIsInstance(size, int)
        self.assertEqual(size, 4 + 2 * 4)
