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

"""Check accumulation dtypes on the serialized reduction edge."""

import unittest
from collections.abc import Callable

import numpy as np
import tico
import torch
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from torch.export import Dim


class _Reduce(torch.nn.Module):
    def __init__(self, op, **kwargs):
        super().__init__()
        self.op = op
        self.kwargs = kwargs

    def forward(self, x):
        return self.op(x, **self.kwargs)


class _SharedInput(torch.nn.Module):
    def forward(self, x):
        return x.sum(dim=-1), x.sum(dim=-1, dtype=torch.int32)


class ReductionSerializationTest(unittest.TestCase):
    def test_reduction_cast_precedes_accumulation(self):
        x = torch.tensor([[1, -1], [1, 0], [0, 0]], dtype=torch.int32)
        cases: tuple[
            tuple[Callable[..., torch.Tensor], torch.Tensor, dict[str, object], str],
            ...,
        ] = (
            (torch.sum, x[0, 0], {"dim": 0}, "SUM"),
            (torch.mean, x[0, 0], {"dim": -1, "dtype": torch.float32}, "MEAN"),
            (torch.sum, x.bool(), {"dim": -1}, "SUM"),
            (torch.sum, x, {"dim": None, "keepdim": True}, "SUM"),
            (torch.sum, x, {"dim": 1, "dtype": torch.float32}, "SUM"),
            (torch.sum, x, {"dim": 1, "dtype": torch.bool}, "REDUCE_ANY"),
            (torch.sum, x.float() * 0.75, {"dim": 0, "dtype": torch.int32}, "SUM"),
            (torch.cumsum, x.to(torch.int8), {"dim": -1}, "CUMSUM"),
            (torch.cumsum, x, {"dim": 0, "dtype": torch.int32}, "CUMSUM"),
            (torch.mean, x, {"dim": None, "dtype": torch.float32}, "MEAN"),
            (torch.mean, x, {"dtype": torch.float32}, "MEAN"),
            (torch.mean, x.float(), {}, "MEAN"),
        )
        for op, value, kwargs, name in cases:
            with self.subTest(op=name, dtype=value.dtype, kwargs=kwargs):
                module = _Reduce(op, **kwargs).eval()
                expected = module(value)
                model = tico.convert(module, (value,))
                doc = CircleDocument.from_bytes(model.circle_binary)
                self.assertTrue(doc.verify().ok)
                rt = CircleReferenceRuntime(doc)
                ops = rt.program.operators
                names = [name] if value.dtype == expected.dtype else ["CAST", name]
                self.assertEqual([op.name for op in ops], names)
                self.assertEqual(rt.input_tensors[0].dtype, value.numpy().dtype)
                operand = rt.program.tensors[ops[-1].inputs[0]]
                self.assertEqual(operand.dtype, expected.numpy().dtype)
                self.assertEqual(rt.output_tensors[0].dtype, operand.dtype)
                torch.testing.assert_close(
                    torch.from_numpy(model(value)), expected, rtol=0, atol=0
                )

    def test_scalar_cumsum_only_converts_dtype(self):
        x = torch.tensor(-3, dtype=torch.int32)
        for dim, dtype in ((0, None), (-1, torch.float32), (0, torch.int32)):
            with self.subTest(dim=dim, dtype=dtype):
                module = _Reduce(torch.cumsum, dim=dim, dtype=dtype).eval()
                model = tico.convert(module, (x,))
                doc = CircleDocument.from_bytes(model.circle_binary)
                self.assertTrue(doc.verify().ok)
                rt = CircleReferenceRuntime(doc)
                names = [op.name for op in rt.program.operators]
                self.assertNotIn("CUMSUM", names)
                if dtype != x.dtype:
                    self.assertEqual(names, ["CAST"])
                torch.testing.assert_close(
                    torch.from_numpy(model(x)), module(x), rtol=0, atol=0
                )

    def test_scalar_cumsum_converts_quantized_values(self):
        class Scalar(torch.nn.Module):
            def forward(self, x):
                fq = torch.fake_quantize_per_tensor_affine
                value = fq(x, 0.125, 4, 0, 255)
                return (
                    value.cumsum(0),
                    value.cumsum(-1, dtype=torch.int32),
                    fq(value.cumsum(-1), 0.5, 0, -32768, 32767),
                )

        x = torch.tensor(1.375)
        module = Scalar().eval()
        model = tico.convert(module, (x,))
        doc = CircleDocument.from_bytes(model.circle_binary)
        self.assertTrue(doc.verify().ok)
        rt = CircleReferenceRuntime(doc)
        self.assertNotIn("CUMSUM", [op.name for op in rt.program.operators])
        self.assertEqual(rt.input_tensors[0].dtype, np.dtype("uint8"))
        result = rt.run([x.numpy()], mode=ExecutionMode.FAKE_QUANTIZE)
        self.assertEqual(len(result.outputs), 3)
        for actual, expected in zip(result.outputs, module(x)):
            torch.testing.assert_close(
                torch.from_numpy(actual), expected, rtol=0, atol=0
            )

    def test_integer_reductions_cast_dequantized_values(self):
        class IntegerReductions(torch.nn.Module):
            def forward(self, x):
                value = torch.fake_quantize_per_tensor_affine(x, 0.125, 4, 0, 255)
                return (
                    value.cumsum(-1, dtype=torch.int32),
                    value.sum(-1, dtype=torch.bool),
                )

        x = torch.tensor([[1.375, 1.75, -0.5], [0.0, 0.0, 0.0]])
        module = IntegerReductions().eval()
        model = tico.convert(module, (x,))
        doc = CircleDocument.from_bytes(model.circle_binary)
        self.assertTrue(doc.verify().ok)
        rt = CircleReferenceRuntime(doc)
        names = [op.name for op in rt.program.operators]
        self.assertIn("CUMSUM", names)
        self.assertIn("REDUCE_ANY", names)
        self.assertIn("DEQUANTIZE", names)
        for op in rt.program.operators:
            if op.name == "CAST":
                self.assertEqual(
                    rt.program.tensors[op.inputs[0]].dtype, np.dtype("float32")
                )
        result = rt.run([x.numpy()], mode=ExecutionMode.FAKE_QUANTIZE)
        self.assertEqual(len(result.outputs), 2)
        for actual, expected in zip(result.outputs, module(x)):
            torch.testing.assert_close(
                torch.from_numpy(actual), expected, rtol=0, atol=0
            )

    def test_output_grid_preserves_float_accumulation(self):
        class OutputGrid(_Reduce):
            def forward(self, x):
                value = self.op(x, dim=-1, dtype=torch.float32)
                return torch.fake_quantize_per_tensor_affine(
                    value, 0.5, 0, -32768, 32767
                )

        x = torch.tensor([[1, 2, -3], [0, 0, 1]], dtype=torch.int32)
        for op, value, name in (
            (torch.sum, x.bool(), "SUM"),
            (torch.mean, x, "MEAN"),
            (torch.cumsum, x, "CUMSUM"),
            (torch.cumsum, x.short(), "CUMSUM"),
            (torch.cumsum, x[0, 0], "QUANTIZE"),
        ):
            with self.subTest(op=op, dtype=value.dtype, shape=value.shape):
                module = OutputGrid(op).eval()
                model = tico.convert(module, (value,))
                doc = CircleDocument.from_bytes(model.circle_binary)
                self.assertTrue(doc.verify().ok)
                rt = CircleReferenceRuntime(doc)
                ops = rt.program.operators
                self.assertEqual([op.name for op in ops], ["CAST", name])
                self.assertEqual(rt.input_tensors[0].dtype, value.numpy().dtype)
                operand = rt.program.tensors[ops[-1].inputs[0]]
                self.assertEqual(operand.dtype, np.dtype("float32"))
                self.assertEqual(rt.output_tensors[0].dtype, np.dtype("int16"))
                result = rt.run([value.numpy()], mode=ExecutionMode.FAKE_QUANTIZE)
                torch.testing.assert_close(
                    torch.from_numpy(result.outputs[0]), module(value), rtol=0, atol=0
                )

    def test_sum_does_not_cast_quantized_storage_codes(self):
        class QuantizedSum(torch.nn.Module):
            def forward(self, x):
                fq = torch.fake_quantize_per_tensor_affine
                x = fq(x, 0.25, 4, 0, 255)
                return fq(x.sum(dim=1), 0.5, 0, -32768, 32767)

        x = torch.tensor([[1.25, 0.75], [-0.5, -0.5]])
        module = QuantizedSum().eval()
        model = tico.convert(module, (x,))
        rt = CircleReferenceRuntime(model.circle_binary)
        self.assertEqual([op.name for op in rt.program.operators], ["SUM"])
        self.assertEqual(rt.input_tensors[0].dtype, np.dtype("uint8"))
        self.assertEqual(rt.output_tensors[0].dtype, np.dtype("int16"))
        result = rt.run([x.numpy()], mode=ExecutionMode.FAKE_QUANTIZE)
        torch.testing.assert_close(
            torch.from_numpy(result.outputs[0]), module(x), rtol=0, atol=0
        )

    def test_sum_shared_input_preserves_explicit_dtype_and_dynamic_shape(self):
        x = torch.tensor([[2**31 - 1, 1], [-(2**31), -1]], dtype=torch.int32)
        module = _SharedInput().eval()
        model = tico.convert(
            module,
            (x,),
            dynamic_shapes=({0: Dim("batch", min=1, max=8)},),  # type: ignore[arg-type]
        )
        doc = CircleDocument.from_bytes(model.circle_binary)
        self.assertTrue(doc.verify().ok)
        rt = CircleReferenceRuntime(doc)
        source = rt.input_tensors[0]
        ops = rt.program.operators
        self.assertCountEqual([op.name for op in ops], ["CAST", "SUM", "SUM"])
        cast = next(op for op in ops if op.name == "CAST")
        self.assertEqual(cast.inputs[0], source.index)
        self.assertEqual(rt.program.tensors[cast.outputs[0]].shape_signature, (-1, 2))
        self.assertCountEqual(
            [op.inputs[0] for op in ops if op.name == "SUM"],
            [source.index, cast.outputs[0]],
        )
        for value in (x, x[:1], x.repeat(2, 1)):
            results = model(value)
            self.assertEqual(len(results), 2)
            for actual, expected in zip(results, module(value)):
                torch.testing.assert_close(
                    torch.from_numpy(actual), expected, rtol=0, atol=0
                )
