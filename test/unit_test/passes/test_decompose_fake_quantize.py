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

import torch
import torch.ao.quantization.fx._decomposed  # Register explicit Q/DQ.
from tico.passes.decompose_fake_quantize import (
    DecomposeFakeQuantize,
    FROM_FAKE_QUANTIZE,
)
from tico.utils.convert import traced_run_decompositions

from test.support.helper import num_of_ops
from test.support.pass_value_test import SinglePassValueTest


class DecomposeFakeQuantizePerTensor(unittest.TestCase):
    def test_only_original_fake_quantizer_retains_its_rounding_origin(self):
        class Parallel(torch.nn.Module):
            def forward(self, value):
                fake = torch.fake_quantize_per_tensor_affine(
                    value, 0.03, 0, -32768, 32767
                )
                qd = torch.ops.quantized_decomposed
                args = (0.03, 0, -32768, 32767, torch.int16)
                codes = qd.quantize_per_tensor.default(value, *args)
                return fake, qd.dequantize_per_tensor.default(codes, *args)

        ep = torch.export.export(Parallel(), (torch.tensor([-0.555, 0.555]),))
        decompose = DecomposeFakeQuantize()
        with ep.graph_module._set_replace_hook(ep.graph_signature.get_replace_hook()):
            self.assertTrue(decompose.call(ep).modified)
            self.assertFalse(decompose.call(ep).modified)

        ep = traced_run_decompositions(ep)
        output = next(node for node in ep.graph.nodes if node.op == "output")
        fake, explicit = (dq.args[0] for dq in output.all_input_nodes)
        self.assertEqual(
            fake.target, torch.ops.quantized_decomposed.quantize_per_tensor.default
        )
        self.assertEqual(fake.target, explicit.target)
        self.assertEqual(fake.args, explicit.args)
        self.assertTrue(fake.meta["custom"][FROM_FAKE_QUANTIZE])
        self.assertNotIn(FROM_FAKE_QUANTIZE, explicit.meta.get("custom", {}))


class FakeQuantizePerChannel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.channel = 10
        self.register_buffer("s", torch.tensor([1.0] * self.channel))
        self.register_buffer("zp", torch.zeros(self.channel))

    def forward(self, input):
        axis = 1
        qmin = 0
        qmax = 255

        assert isinstance(self.s, torch.Tensor)
        assert isinstance(self.zp, torch.Tensor)
        return torch.fake_quantize_per_channel_affine(
            input, self.s, self.zp, axis, qmin, qmax
        )

    def get_example_inputs(self):
        return (torch.randn(1, self.channel, 64, 64),), {}


class DecomposeFakeQuantizePerChannel(SinglePassValueTest):
    def test_pass(self):
        self.setup(FakeQuantizePerChannel())
        self.assertEqual(
            num_of_ops(
                self.exported_program(),
                [torch.ops.aten.fake_quantize_per_channel_affine.default],
            ),
            1,
        )

        self.run_value_test(DecomposeFakeQuantize())
        self.assertEqual(
            num_of_ops(
                self.exported_program(),
                [torch.ops.aten.fake_quantize_per_channel_affine.default],
            ),
            0,
        )
        self.assertEqual(
            num_of_ops(
                self.exported_program(),
                [torch.ops.quantized_decomposed.quantize_per_channel.default],
            ),
            1,
        )
        self.assertEqual(
            num_of_ops(
                self.exported_program(),
                [torch.ops.quantized_decomposed.dequantize_per_channel.default],
            ),
            1,
        )


class MXFakeQuantize(torch.nn.Module):
    """Simple module with MX fake quantization."""

    def __init__(self):
        super().__init__()

    def forward(self, input):
        return torch.ops.circle_custom.mx_fake_quantize(input, "int8", -1)

    def get_example_inputs(self):
        return (torch.randn(2, 32),), {}


class DecomposeMXFakeQuantizeTest(SinglePassValueTest):
    """Tests MX fake quant decomposition into logical Q-DQ."""

    def test_pass(self):
        self.setup(MXFakeQuantize())
        self.assertEqual(
            num_of_ops(
                self.exported_program(),
                [torch.ops.circle_custom.mx_fake_quantize.default],
            ),
            1,
        )

        DecomposeFakeQuantize().call(self.exported_program())
        self.assertEqual(
            num_of_ops(
                self.exported_program(),
                [torch.ops.circle_custom.mx_fake_quantize.default],
            ),
            0,
        )
        self.assertEqual(
            num_of_ops(
                self.exported_program(), [torch.ops.circle_custom.quantize_mx.default]
            ),
            1,
        )
        self.assertEqual(
            num_of_ops(
                self.exported_program(), [torch.ops.circle_custom.dequantize_mx.default]
            ),
            1,
        )
