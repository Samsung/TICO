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

import unittest

import numpy as np
import tico
import torch
from circle_schema import circle
from tico.circle import CircleDocument
from tico.circle.io import model_from_bytes
from tico.passes.lower_to_resize_nearest_neighbor import LowerToResizeNearestNeighbor


class _Interpolate(torch.nn.Module):
    def __init__(self, scales):
        super().__init__()
        self.scales = scales

    def forward(self, x):
        return torch.nn.functional.interpolate(
            x, scale_factor=self.scales, mode="nearest"
        )


class LowerToResizeNearestNeighborTest(unittest.TestCase):
    def test_lowered_graph_and_circle_preserve_spatial_resize(self):
        x = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
        for scales, output_size in (
            ((2.0, 2.0), (6, 8)),
            ((2.0, 3.0), (6, 12)),
            ((1.0, 0.5), (3, 2)),
        ):
            with self.subTest(scales=scales):
                module = _Interpolate(scales).eval()
                expected = module(x)
                exported = torch.export.export(module, (x,))
                with exported.graph_module._set_replace_hook(
                    exported.graph_signature.get_replace_hook()
                ):
                    self.assertTrue(
                        LowerToResizeNearestNeighbor().call(exported).modified
                    )
                actual = exported.module()(x)
                self.assertEqual(actual.dtype, x.dtype)
                self.assertEqual(tuple(actual.shape), (1, 2, *output_size))
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

                converted = tico.convert(module, (x,))
                document = CircleDocument.from_bytes(converted.circle_binary)
                self.assertTrue(document.verify().ok)
                model = model_from_bytes(converted.circle_binary)
                graph = model.subgraphs[0]
                resize = [
                    op
                    for op in graph.operators
                    if model.operatorCodes[op.opcodeIndex].builtinCode
                    == circle.BuiltinOperator.BuiltinOperator.RESIZE_NEAREST_NEIGHBOR
                ]
                self.assertEqual(len(resize), 1)
                operator = resize[0]
                self.assertFalse(operator.builtinOptions.alignCorners)
                self.assertFalse(operator.builtinOptions.halfPixelCenters)
                size = graph.tensors[operator.inputs[1]]
                self.assertEqual(size.type, circle.TensorType.TensorType.INT32)
                np.testing.assert_array_equal(
                    np.frombuffer(model.buffers[size.buffer].data, dtype="<i4"),
                    output_size,
                )
                for index, shape in (
                    (graph.inputs[0], x.shape),
                    (graph.outputs[0], expected.shape),
                ):
                    tensor = graph.tensors[index]
                    self.assertEqual(tensor.type, circle.TensorType.TensorType.FLOAT32)
                    self.assertEqual(list(tensor.shape), list(shape))
                    self.assertIsNone(tensor.quantization)
                np.testing.assert_array_equal(converted(x), expected.numpy())


if __name__ == "__main__":
    unittest.main()
