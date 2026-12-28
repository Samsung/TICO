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

COMPARISONS = ("eq", "ne", "lt", "le", "gt", "ge")


class _Compare(torch.nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, x):
        return self.op(x, 256), self.op(x, 0.5)


class CastMixedTypeArgsTest(unittest.TestCase):
    def test_scalar_promotion(self):
        for name in COMPARISONS:
            with self.subTest(op=name):
                self._check_promotion(
                    getattr(torch, name), getattr(torch.ops.aten, name)
                )

    def _check_promotion(self, op, overloads):
        for x in (
            torch.tensor(0, dtype=torch.uint8),
            torch.tensor([0, 256], dtype=torch.int32),
        ):
            with self.subTest(dtype=x.dtype):
                model = _Compare(op).eval()
                ep = torch.export.export(model, (x,))
                comparisons = {
                    n.args[1]: n for n in ep.graph.nodes if n.target == overloads.Scalar
                }
                integer, fractional = comparisons[256], comparisons[0.5]
                source = integer.args[0]

                # Strict export must keep the integer literal. Only the fractional
                # comparison needs a cast of the shared input.
                CastMixedTypeArgs().call(ep)
                ep.validate()
                self.assertEqual(integer.target, overloads.Scalar)
                self.assertEqual(fractional.target, overloads.Scalar)
                self.assertIs(integer.args[0], source)
                self.assertEqual(integer.args[1], 256)
                cast = fractional.args[0]
                self.assertEqual(cast.target, torch.ops.aten._to_copy.default)
                self.assertIs(cast.args[0], source)
                self.assertEqual(cast.meta["val"].dtype, torch.get_default_dtype())

                relaxed = CastMixedTypeArgs(preserve_ep_invariant=False)
                self.assertTrue(relaxed.call(ep).modified)
                self.assertEqual(integer.target, overloads.Tensor)
                self.assertIs(integer.args[0], source)
                self.assertEqual(integer.args[1].dtype, x.dtype)
                self.assertEqual(integer.args[1].shape, ())
                self.assertEqual(integer.meta["val"].dtype, torch.bool)
                self.assertEqual(integer.meta["val"].shape, x.shape)
                self.assertEqual(fractional.target, overloads.Scalar)
                self.assertEqual(fractional.args[1], 0.5)
                self.assertFalse(relaxed.call(ep).modified)
                actual = torch.fx.Interpreter(ep.graph_module).run(x)
                torch.testing.assert_close(actual, model(x), atol=0, rtol=0)

    def test_same_dtype_tensor_comparisons_are_unchanged(self):
        class CompareTensors(torch.nn.Module):
            def forward(self, x, y):
                return tuple(getattr(torch, name)(x, y) for name in COMPARISONS)

        args = (torch.tensor([1, 2]), torch.tensor([2, 2]))
        ep = torch.export.export(CompareTensors(), args)
        before = str(ep.graph)
        for strict in (True, False):
            self.assertFalse(CastMixedTypeArgs(strict).call(ep).modified)
            self.assertEqual(str(ep.graph), before)
            ep.validate()

    def test_float_threshold_with_nondefault_dtype(self):
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        for name in COMPARISONS:
            with self.subTest(op=name):
                self._check_threshold(getattr(torch, name))

    def _check_threshold(self, op):
        class Threshold(torch.nn.Module):
            def forward(self, x):
                return op(x, 0.5001)

        model = Threshold().eval()
        x = torch.tensor([0.5, 0.5001, 0.6], dtype=torch.float32)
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
