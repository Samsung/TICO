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


class _CompareTensors(torch.nn.Module):
    def forward(self, x, y):
        return tuple(getattr(torch, name)(x, y) for name in COMPARISONS)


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

    def test_both_tensor_operands_need_casts(self):
        args = (
            torch.tensor([-1, 0, 1, 127], dtype=torch.int8),
            torch.tensor([0, 0, 1, 255], dtype=torch.uint8),
        )
        model = _CompareTensors()
        for strict in (True, False):
            with self.subTest(strict=strict):
                ep = torch.export.export(model, args)
                cast = CastMixedTypeArgs(strict)
                self.assertTrue(cast.call(ep).modified)
                ep.validate()
                inputs = [n for n in ep.graph.nodes if n.op == "placeholder"]
                for name in COMPARISONS:
                    with self.subTest(op=name):
                        target = getattr(torch.ops.aten, name).Tensor
                        comparison = next(
                            n for n in ep.graph.nodes if n.target == target
                        )
                        for i, operand in enumerate(comparison.args):
                            self.assertEqual(
                                operand.target, torch.ops.aten._to_copy.default
                            )
                            self.assertIs(operand.args[0], inputs[i])
                            self.assertEqual(operand.meta["val"].dtype, torch.int16)
                        self.assertEqual(comparison.meta["val"].dtype, torch.bool)
                self.assertFalse(cast.call(ep).modified)
                torch.testing.assert_close(
                    ep.module()(*args), model(*args), atol=0, rtol=0
                )

    def test_maximum_promotes_only_mixed_operands(self):
        class Maximum(torch.nn.Module):
            def forward(self, x, y, z):
                return torch.maximum(x, y), torch.maximum(x, z)

        model = Maximum().eval()
        args = (
            torch.tensor([[-1], [127]], dtype=torch.int8),
            torch.tensor([0, 255], dtype=torch.uint8),
            torch.tensor([0, 1], dtype=torch.int8),
        )
        ep = torch.export.export(model, args)
        x, y, z = (n for n in ep.graph.nodes if n.op == "placeholder")
        cast = CastMixedTypeArgs()
        self.assertTrue(cast.call(ep).modified)
        ep.validate()
        output = next(n for n in ep.graph.nodes if n.op == "output")
        mixed, same = output.args[0]
        self.assertEqual(mixed.target, torch.ops.aten.maximum.default)
        self.assertEqual(same.target, torch.ops.aten.maximum.default)
        for operand, source in zip(mixed.args, (x, y)):
            self.assertEqual(operand.target, torch.ops.aten._to_copy.default)
            self.assertIs(operand.args[0], source)
            self.assertEqual(operand.meta["val"].dtype, torch.int16)
        self.assertEqual(mixed.meta["val"].dtype, torch.int16)
        self.assertEqual(mixed.meta["val"].shape, (2, 2))
        self.assertEqual(same.args, (x, z))
        self.assertFalse(cast.call(ep).modified)
        torch.testing.assert_close(ep.module()(*args), model(*args), atol=0, rtol=0)

    def test_equal_integer_true_division_casts_only_div_inputs(self):
        class Divide(torch.nn.Module):
            def forward(self, x, y, z):
                return x / y, x + y, z / z

        args = (
            torch.tensor([[-3], [3]], dtype=torch.int32),
            torch.tensor([2, -4], dtype=torch.int32),
            torch.tensor([1.0, 2.0]),
        )
        model = Divide().eval()
        ep = torch.export.export(model, args)
        x, y, z = (n for n in ep.graph.nodes if n.op == "placeholder")
        cast = CastMixedTypeArgs()
        self.assertTrue(cast.call(ep).modified)
        ep.validate()
        output = next(n for n in ep.graph.nodes if n.op == "output")
        quotient, total, floating = output.args[0]
        self.assertEqual(quotient.target, torch.ops.aten.div.Tensor)
        for operand, source in zip(quotient.args, (x, y)):
            self.assertEqual(operand.target, torch.ops.aten._to_copy.default)
            self.assertIs(operand.args[0], source)
            self.assertEqual(operand.meta["val"].dtype, quotient.meta["val"].dtype)
        self.assertEqual(quotient.meta["val"].shape, (2, 2))
        self.assertEqual(total.args, (x, y))
        self.assertEqual(floating.args, (z, z))
        self.assertFalse(cast.call(ep).modified)
        torch.testing.assert_close(ep.module()(*args), model(*args), atol=0, rtol=0)

    def test_integer_division_literals(self):
        class Divide(torch.nn.Module):
            def forward(self, x):
                return x / 2, torch.div(2, x)

        x = torch.tensor([-3, 3], dtype=torch.int64)
        model = Divide().eval()
        ep = torch.export.export(model, (x,))
        strict = CastMixedTypeArgs()
        self.assertTrue(strict.call(ep).modified)
        self.assertFalse(strict.call(ep).modified)
        ep.validate()
        output = next(n for n in ep.graph.nodes if n.op == "output")
        left, right = output.args[0]
        self.assertEqual((left.args[1], right.args[0]), (2, 2))
        relaxed = CastMixedTypeArgs(preserve_ep_invariant=False)
        self.assertTrue(relaxed.call(ep).modified)
        self.assertFalse(relaxed.call(ep).modified)
        for literal in (left.args[1], right.args[0]):
            self.assertEqual(literal.shape, ())
            self.assertEqual(literal.dtype, torch.get_default_dtype())
        actual = torch.fx.Interpreter(ep.graph_module).run(x)
        torch.testing.assert_close(actual, model(x), atol=0, rtol=0)

    def test_true_division_rejects_integral_result_metadata(self):
        class Divide(torch.nn.Module):
            def forward(self, x):
                return x / 2

        ep = torch.export.export(Divide(), (torch.tensor([1, 3]),))
        div = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.div.Tensor)
        div.meta["val"] = div.meta["val"].to(torch.int64)
        with self.assertRaisesRegex(RuntimeError, "True division.*dtype"):
            CastMixedTypeArgs().call(ep)

    def test_mixed_integer_true_division(self):
        class Divide(torch.nn.Module):
            def forward(self, x, y):
                return x / y

        model = Divide().eval()
        x = torch.tensor([-3, 3], dtype=torch.int8)
        y = torch.tensor([2, 2], dtype=torch.uint8)
        expected = model(x, y)
        converted = tico.convert(model, (x, y))
        actual = torch.from_numpy(converted(x, y))
        self.assertEqual(actual.dtype, expected.dtype)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_mixed_dtype_constant_buffers(self):
        class CompareBuffers(torch.nn.Module):
            a: torch.Tensor
            b: torch.Tensor

            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "a", torch.tensor([-1, 0, 1, 127], dtype=torch.int8)
                )
                self.register_buffer(
                    "b", torch.tensor([0, 0, 1, 255], dtype=torch.uint8)
                )

            def forward(self, x):
                return x * (self.a < self.b).float()

        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        converted = tico.convert(CompareBuffers().eval(), (x,))
        torch.testing.assert_close(
            torch.from_numpy(converted(x)),
            torch.tensor([1.0, 0.0, 0.0, 4.0]),
            atol=0,
            rtol=0,
        )

    def test_same_dtype_tensor_comparisons_are_unchanged(self):
        args = (torch.tensor([1, 2]), torch.tensor([2, 2]))
        ep = torch.export.export(_CompareTensors(), args)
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
