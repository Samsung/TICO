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

import tico
import torch
from tico.passes.cast_mixed_type_args import CastMixedTypeArgs


class _LessThan(torch.nn.Module):
    def forward(self, x):
        return x < 256, x < 0.5


class CastMixedTypeArgsTest(unittest.TestCase):
    def test_lt_scalar_promotion(self):
        for x in (
            torch.tensor(0, dtype=torch.uint8),
            torch.tensor([0, 256], dtype=torch.int32),
        ):
            with self.subTest(dtype=x.dtype):
                model = _LessThan().eval()
                ep = torch.export.export(model, (x,))
                comparisons = {
                    n.args[1]: n
                    for n in ep.graph.nodes
                    if n.target == torch.ops.aten.lt.Scalar
                }
                integer, fractional = comparisons[256], comparisons[0.5]
                source = integer.args[0]

                # Strict export must keep the integer literal. Only the fractional
                # comparison needs a cast of the shared input.
                CastMixedTypeArgs().call(ep)
                ep.validate()
                self.assertIs(integer.args[0], source)
                self.assertEqual(integer.args[1], 256)
                cast = fractional.args[0]
                self.assertEqual(cast.target, torch.ops.aten._to_copy.default)
                self.assertIs(cast.args[0], source)
                self.assertEqual(cast.meta["val"].dtype, torch.get_default_dtype())

                relaxed = CastMixedTypeArgs(preserve_ep_invariant=False)
                self.assertTrue(relaxed.call(ep).modified)
                self.assertEqual(integer.target, torch.ops.aten.lt.Tensor)
                self.assertIs(integer.args[0], source)
                self.assertEqual(integer.args[1].dtype, x.dtype)
                self.assertEqual(integer.args[1].shape, ())
                self.assertEqual(integer.meta["val"].dtype, torch.bool)
                self.assertEqual(integer.meta["val"].shape, x.shape)
                self.assertEqual(fractional.target, torch.ops.aten.lt.Scalar)
                self.assertEqual(fractional.args[1], 0.5)
                self.assertFalse(relaxed.call(ep).modified)
                actual = torch.fx.Interpreter(ep.graph_module).run(x)
                torch.testing.assert_close(actual, model(x), atol=0, rtol=0)

    def test_lt_float_threshold_with_nondefault_dtype(self):
        class Threshold(torch.nn.Module):
            def forward(self, x):
                return x < 0.5001

        model = Threshold().eval()
        x = torch.tensor([0.5, 0.5001, 0.6], dtype=torch.float32)
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        for dtype in (torch.float64, torch.float16):
            with self.subTest(default_dtype=dtype):
                torch.set_default_dtype(dtype)
                ep = torch.export.export(model, (x,))
                self.assertFalse(CastMixedTypeArgs().call(ep).modified)
                # A float16 intermediate would round the threshold down to 0.5.
                converted = tico.convert(model, (x,))
                torch.testing.assert_close(
                    torch.from_numpy(converted(x)), model(x), atol=0, rtol=0
                )
