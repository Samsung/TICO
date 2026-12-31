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
        cases = (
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
