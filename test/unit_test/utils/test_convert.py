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

import copy
import tempfile
import unittest
from pathlib import Path

import tico
import torch
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime
from tico.utils.convert import _prepare_exported_program, traced_run_decompositions
from torch.export import export, save

from test.modules.op.add import SimpleAdd


class ConvertTest(unittest.TestCase):
    def test_args(self):
        m = SimpleAdd()
        args, kwargs = m.get_example_inputs()
        tico.convert(m.eval(), args, kwargs)

    def test_kwargs(self):
        m = SimpleAdd()
        args, _ = m.get_example_inputs()
        kwargs = {"x": args[0], "y": args[1]}
        tico.convert(m.eval(), tuple(), kwargs)

    def test_args_kwargs(self):
        m = SimpleAdd()
        args, _ = m.get_example_inputs()
        x, y = args
        tico.convert(m.eval(), (x,), {"y": y})


class ConvertFromExportedProgramTest(unittest.TestCase):
    def _check_circle(self, doc, inputs, expected):
        doc.verify()
        runtime = CircleReferenceRuntime(doc)
        self.assertEqual(len(runtime.input_tensors), len(inputs))
        (actual,) = runtime.run([t.numpy().copy() for t in inputs]).outputs
        torch.testing.assert_close(
            torch.from_numpy(actual.copy()), expected, rtol=0, atol=0
        )

    def test_preserve_submodule_signature(self):
        class WriteView(torch.nn.Module):
            def forward(self, x, src):
                view = x if slice_in_parent else x[..., 1:4]
                return view.copy_(src)

        class PreserveCall(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.c = WriteView()

            def forward(self, x, src):
                return self.c(x[..., 1:4] if slice_in_parent else x, src).relu()

        x = torch.arange(12.0).reshape(2, 6)
        src = torch.tensor([[0.2, -0.3, 1.2], [-2.9, 5.8, 1.1]])
        expected = src.relu()
        updated = x.clone()
        updated[..., 1:4] = src
        for slice_in_parent in (False, True):
            with self.subTest(slice_in_parent=slice_in_parent):
                ep = export(
                    PreserveCall().eval(),
                    (x.clone(), src.clone()),
                    preserve_module_call_signature=("c",),
                )
                ep.validate()
                calls = copy.deepcopy(ep.module_call_graph)
                lowered = traced_run_decompositions(ep)
                lowered.graph.lint()
                lowered.validate()
                call = next(
                    e.signature for e in lowered.module_call_graph if e.fqn == "c"
                )
                assert call is not None
                self.assertEqual(len(call.inputs), 2)
                self.assertEqual(len(call.outputs), 1)
                torch.testing.assert_close(
                    lowered.module()(x.clone(), src.clone()), expected, rtol=0, atol=0
                )

                artifact = tico.convert_from_exported_program(ep)
                self._check_circle(
                    CircleDocument.from_bytes(artifact.circle_binary),
                    (x, src),
                    expected,
                )
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "write.circle"
                    tico.convert_from_exported_program_to_file(ep, path)
                    self._check_circle(CircleDocument.load(path), (x, src), expected)
                ep.validate()
                self.assertEqual(ep.module_call_graph, calls)
                x_arg = x.clone()
                torch.testing.assert_close(
                    ep.module()(x_arg, src.clone()), expected, rtol=0, atol=0
                )
                torch.testing.assert_close(x_arg, updated, rtol=0, atol=0)

    def test_independent_writes_from_one_source(self):
        class ThreeWrites(torch.nn.Module):
            def forward(self, x, y, z, src):
                y.copy_(src)
                if via_readback:
                    written = x[..., ::2].copy_(src)
                    z.copy_(written)
                    return written.relu()
                z.copy_(src)
                return x[..., 1:4].copy_(src).relu()

        src = torch.tensor([[0.2, -0.3, 1.2], [-2.9, 5.8, 1.1]])
        args = (
            torch.arange(12.0).reshape(2, 6),
            torch.zeros_like(src),
            torch.ones_like(src),
            src,
        )
        model = ThreeWrites().eval()
        for via_readback in (False, True):
            with self.subTest(via_readback=via_readback):
                for lower in (traced_run_decompositions, _prepare_exported_program):
                    ep = export(model, tuple(t.clone() for t in args))
                    lowered = lower(ep)
                    lowered.graph.lint()
                    lowered.validate()
                    mutations = lowered.graph_signature.user_inputs_to_mutate
                    self.assertIn("y", mutations.values())
                    self.assertIn("z", mutations.values())
                    inputs = tuple(t.clone() for t in args)
                    actual = lowered.module()(*inputs)
                    torch.testing.assert_close(actual, src.relu(), rtol=0, atol=0)
                    for changed in inputs[1:3]:
                        torch.testing.assert_close(changed, src, rtol=0, atol=0)

                circle = tico.convert(model, tuple(t.clone() for t in args))
                self._check_circle(
                    CircleDocument.from_bytes(circle.circle_binary), args, src.relu()
                )

    def test_input_writeback_survives_circle_conversion(self):
        class Write(torch.nn.Module):
            def forward(self, x):
                view = x[..., ::2]
                return view.copy_(
                    torch.fake_quantize_per_tensor_affine(view + 1.0, 0.5, 0, 0, 255)
                )

        sample = torch.arange(12.0).reshape(2, 6)
        expected_input = sample.clone()
        expected = Write()(expected_input).clone()
        for decomposed in (False, True):
            with self.subTest(decomposed=decomposed):
                ep = export(Write().eval(), (sample.clone(),))
                if decomposed:
                    ep = ep.run_decompositions({})
                graph = str(ep.graph)
                circle = tico.convert_from_exported_program(ep)
                CircleDocument.from_bytes(circle.circle_binary).verify()
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "write.circle"
                    tico.convert_from_exported_program_to_file(ep, path)
                    CircleDocument.load(path).verify()
                ep.validate()
                self.assertEqual(str(ep.graph), graph)
                x = sample.clone()
                torch.testing.assert_close(ep.module()(x), expected, rtol=0, atol=0)
                torch.testing.assert_close(x, expected_input, rtol=0, atol=0)

    def test_args(self):
        m = SimpleAdd()
        args, kwargs = m.get_example_inputs()
        with torch.no_grad():
            ep = export(m.eval(), args, kwargs)

        tico.convert_from_exported_program(ep)


class ConvertFromPt2Test(unittest.TestCase):
    def test_args(self):
        m = SimpleAdd()
        args, kwargs = m.get_example_inputs()
        with torch.no_grad():
            ep = export(m.eval(), args, kwargs)

        file_name: str = "ConvertFromPt2Test.test_args.pt2"
        with tempfile.TemporaryDirectory() as tmp:
            file_path = Path(tmp) / file_name
            save(ep, file_path)
            tico.convert_from_pt2(file_path)
