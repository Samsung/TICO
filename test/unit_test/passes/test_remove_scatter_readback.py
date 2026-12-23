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
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.passes.remove_scatter_readback import RemoveScatterReadback
from tico.serialize.quant_param import QPARAM_KEY, QuantParam
from tico.utils.convert import traced_run_decompositions
from torch import nn
from torch.export.graph_signature import OutputKind

_ATEN = torch.ops.aten


class _Strided(nn.Module):
    def forward(self, x, src):
        return torch.slice_scatter(x, src, dim=-1, step=2)[..., ::2]


class _Selected(nn.Module):
    def forward(self, x, src):
        return torch.select_scatter(x, src, dim=-1, index=-2).select(1, 4)


class _Shared(nn.Module):
    def __init__(self, select):
        super().__init__()
        self.select = select

    def forward(self, x, src):
        if self.select:
            updated = torch.select_scatter(x, src, dim=1, index=2)
            return updated.select(1, 2), updated, updated.select(1, 1)
        updated = torch.slice_scatter(x, src, dim=1, start=-5, end=-2)
        return updated[..., 1:4], updated, updated[..., 2:5]


class RemoveScatterReadbackTest(unittest.TestCase):
    def setUp(self):
        self.x = torch.arange(12.0).reshape(2, 6)
        self.src = torch.arange(20.0, 26.0).reshape(2, 3)

    def _rewrite(self, ep, expected):
        graph = str(ep.graph)
        with ep.graph_module._set_replace_hook(ep.graph_signature.get_replace_hook()):
            self.assertEqual(RemoveScatterReadback().call(ep).modified, expected)
        if not expected:
            self.assertEqual(str(ep.graph), graph)
        ep.graph.lint()
        ep.validate()
        self.assertFalse(RemoveScatterReadback().call(ep).modified)

    def test_matching_negative_and_default_bounds(self):
        for model, src in ((_Strided(), self.src), (_Selected(), self.src[:, 0])):
            with self.subTest(model=model):
                ep = torch.export.export(model, (self.x, src))
                self._rewrite(ep, True)
                self.assertEqual(
                    [n.op for n in ep.graph.nodes],
                    ["placeholder", "placeholder", "output"],
                )
                torch.testing.assert_close(
                    ep.module()(self.x, src), src, rtol=0, atol=0
                )

    def test_other_reads_and_updated_base_survive(self):
        for select in (False, True):
            with self.subTest(select=select):
                model = _Shared(select).eval()
                src = self.src[:, 0] if select else self.src
                inputs = (self.x, src)
                expected = self.x.clone()
                if select:
                    expected[:, 2] = src
                    other = expected[:, 1]
                else:
                    expected[:, 1:4] = src
                    other = expected[:, 2:5]
                ep = torch.export.export(model, inputs)
                self._rewrite(ep, True)
                outputs = list(ep.graph.nodes)[-1].args[0]
                self.assertIs(outputs[0], list(ep.graph.nodes)[1])
                self.assertEqual(
                    outputs[1].target,
                    (
                        _ATEN.select_scatter.default
                        if select
                        else _ATEN.slice_scatter.default
                    ),
                )
                self.assertIs(outputs[2].args[0], outputs[1])
                torch.testing.assert_close(
                    ep.module()(*inputs), (src, expected, other), atol=0, rtol=0
                )

                doc = CircleDocument.from_bytes(
                    tico.convert(model, inputs).circle_binary
                )
                doc.verify()
                runtime = CircleReferenceRuntime(doc)
                results = runtime.run([t.numpy() for t in inputs]).outputs
                self.assertEqual(len(results), 3)
                for actual, target in zip(results, (src, expected, other)):
                    np.testing.assert_array_equal(actual, target.numpy())

    def test_different_strided_region_still_requires_scatter(self):
        class ReadOdd(nn.Module):
            def forward(self, x, src):
                return torch.slice_scatter(x, src, dim=1, step=2)[..., 1::2]

        inputs = (self.x, self.src)
        model = ReadOdd().eval()
        self._rewrite(torch.export.export(model, inputs), False)
        with self.assertRaisesRegex(RuntimeError, "slice_scatter with step > 1"):
            tico.convert(model, inputs)

    def test_strided_source_does_not_replace_a_contiguous_intermediate(self):
        class Flatten(nn.Module):
            def forward(self, x, src):
                updated = torch.slice_scatter(x, src, dim=0, start=0, end=2)
                return updated[:2].view(-1)

        inputs = (self.x.reshape(4, 3), torch.arange(6.0).reshape(3, 2).t())
        ep = torch.export.export(Flatten(), inputs).run_decompositions({})
        self._rewrite(ep, False)
        torch.testing.assert_close(
            ep.module()(*inputs), inputs[1].flatten(), rtol=0, atol=0
        )

    def test_copy_cast_and_broadcast_are_retained(self):
        class Write(nn.Module):
            def forward(self, x, src):
                return x.clone()[..., ::2].copy_(src)

        x = self.x.int()
        src = torch.tensor([1.75, 2.25, -3.5])
        ep = torch.export.export(Write(), (x, src)).run_decompositions({})
        self._rewrite(ep, True)
        self.assertIn(_ATEN.copy.default, [n.target for n in ep.graph.nodes])
        actual = ep.module()(x, src)
        torch.testing.assert_close(actual, src.int().expand(2, 3), rtol=0, atol=0)

    def test_value_users_preserve_copy_cast_and_broadcast(self):
        class Write(nn.Module):
            def forward(self, x, src):
                view = x.clone()[..., ::2].copy_(src)
                return view.transpose(0, 1), view.relu()

        inputs = self.x.int(), torch.tensor([1.75, 2.25, -3.5])
        model = Write().eval()
        ep = torch.export.export(model, inputs).run_decompositions({})
        self._rewrite(ep, True)
        self.assertNotIn(
            _ATEN.slice_scatter.default, [n.target for n in ep.graph.nodes]
        )
        expected = model(*inputs)
        torch.testing.assert_close(ep.module()(*inputs), expected, atol=0, rtol=0)
        lowered = traced_run_decompositions(torch.export.export(model, inputs))
        lowered.validate()
        values = list(lowered.graph.nodes)[-1].args[0]
        actual = lowered.module()(*inputs)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        for node, result in zip(values, actual):
            self.assertEqual(node.meta["val"].stride(), result.stride())
        doc = CircleDocument.from_bytes(tico.convert(model, inputs).circle_binary)
        doc.verify()
        outputs = CircleReferenceRuntime(doc).run([a.numpy() for a in inputs]).outputs
        self.assertEqual(len(outputs), 2)
        for output, target in zip(outputs, expected):
            np.testing.assert_array_equal(output, target.numpy())

    def test_layout_sensitive_use_after_unsqueeze(self):
        class Flatten(nn.Module):
            def forward(self, x, src):
                view = torch.slice_scatter(x, src, dim=0, end=2)[:2]
                return view.relu(), view.unsqueeze(0).view(-1)

        inputs = self.x.reshape(4, 3), torch.arange(6.0).reshape(3, 2).t()
        ep = torch.export.export(Flatten(), inputs).run_decompositions({})
        self._rewrite(ep, False)
        torch.testing.assert_close(
            ep.module()(*inputs), Flatten()(*inputs), atol=0, rtol=0
        )

    def test_pointwise_or_preserve_format_can_retain_transposed_strides(self):
        class Flatten(nn.Module):
            def forward(self, x, src):
                view = torch.slice_scatter(x, src, dim=0, end=2)[:2]
                value = (
                    view.clone(memory_format=torch.preserve_format)
                    if clone
                    else view + 1
                )
                return value.view(-1)

        inputs = self.x.reshape(4, 3), torch.arange(6.0).reshape(3, 2).t()
        for clone in (False, True):
            with self.subTest(clone=clone):
                ep = torch.export.export(Flatten(), inputs).run_decompositions({})
                self._rewrite(ep, False)
                torch.testing.assert_close(
                    ep.module()(*inputs), Flatten()(*inputs), atol=0, rtol=0
                )

    def test_quantization_stays_on_written_branch(self):
        class SharedProducer(nn.Module):
            def forward(self, x, src):
                s = src.relu()
                if variant == "direct":
                    written = x.clone()[..., ::2].copy_(s).transpose(0, 1)
                else:
                    written = x.clone()[..., 1:4].copy_(s)
                    if variant == "copy":
                        written = src.clone().copy_(written)
                q = torch.fake_quantize_per_tensor_affine(written, 0.5, 5, 0, 255)
                return (s if variant == "direct" else s + 10.0), q

        src = torch.tensor([[0.2, -0.3, 1.2], [-2.9, 5.8, 1.1]])
        for variant in ("add", "direct", "copy"):
            model = SharedProducer().eval()
            expected = tuple(t.clone() for t in model(self.x.clone(), src.clone()))
            for optimize in (False, True):
                with self.subTest(variant=variant, optimize=optimize):
                    artifact = tico.convert(
                        model,
                        (self.x.clone(), src.clone()),
                        config=tico.CompileConfigV1(circle_optimize=optimize),
                    )
                    doc = CircleDocument.from_bytes(artifact.circle_binary)
                    doc.verify()
                    rt = CircleReferenceRuntime(doc)
                    self.assertEqual(
                        [t.dtype for t in rt.input_tensors], [np.float32, np.float32]
                    )
                    plain, quantized = rt.output_tensors
                    self.assertEqual(plain.dtype, np.float32)
                    self.assertFalse(plain.is_quantized)
                    self.assertEqual(quantized.dtype, np.uint8)
                    grid = quantized.quantization
                    assert grid is not None
                    self.assertEqual((grid.scale, grid.zero_point), ((0.5,), (5,)))
                    self.assertIn("QUANTIZE", [op.name for op in rt.program.operators])
                    result = rt.run(
                        [self.x.numpy().copy(), src.numpy().copy()],
                        mode=ExecutionMode.FAKE_QUANTIZE,
                    )
                    for actual, target in zip(result.outputs, expected, strict=True):
                        np.testing.assert_array_equal(actual, target.numpy())

    def test_contiguous_clone_materializes_before_flatten(self):
        class Flatten(nn.Module):
            def forward(self, x, src):
                view = torch.slice_scatter(x, src, dim=0, end=2)[:2]
                return view.clone(memory_format=torch.contiguous_format).view(-1)

        inputs = self.x.reshape(4, 3), torch.arange(6.0).reshape(3, 2).t()
        ep = torch.export.export(Flatten(), inputs).run_decompositions({})
        self._rewrite(ep, True)
        torch.testing.assert_close(
            ep.module()(*inputs), inputs[1].flatten(), atol=0, rtol=0
        )

    def test_visible_input_update_and_overlapping_read(self):
        class Update(nn.Module):
            def forward(self, x, src):
                view = x[..., 1:4].copy_(src)
                return view.transpose(0, 1), x, x[..., 2:5]

        model = Update().eval()
        ep = torch.export.export(model, (self.x, self.src)).run_decompositions({})
        self._rewrite(ep, True)
        self.assertEqual(len(ep.graph_signature.user_inputs_to_mutate), 1)
        self.assertIn(_ATEN.slice_scatter.default, [n.target for n in ep.graph.nodes])
        expected = model(self.x.clone(), self.src)
        doc = CircleDocument.from_bytes(
            tico.convert(model, (self.x.clone(), self.src)).circle_binary
        )
        doc.verify()
        runtime = CircleReferenceRuntime(doc)
        outputs = runtime.run([self.x.numpy().copy(), self.src.numpy().copy()]).outputs
        self.assertEqual(len(outputs), 3)
        for output, target in zip(outputs, expected):
            np.testing.assert_array_equal(output, target.numpy())

    def test_strided_writeback_required_by_user_output_or_alias(self):
        class Update(nn.Module):
            def forward(self, x, src):
                view = x[..., ::2].copy_(src)
                return view, x if return_base else x[..., 1:4]

        for return_base in (True, False):
            with self.subTest(return_base=return_base):
                with self.assertRaisesRegex(
                    RuntimeError, "slice_scatter with step > 1"
                ):
                    tico.convert(Update().eval(), (self.x.clone(), self.src))

    def test_only_private_input_writeback_is_removed(self):
        class Mixed(nn.Module):
            count: torch.Tensor

            def __init__(self):
                super().__init__()
                self.register_buffer("count", torch.zeros(2, 6))

            def forward(self, x, y):
                self.count.add_(y)
                view = x[..., ::2].copy_(x[..., ::2] + 1)
                other = y[..., 1:4].copy_(self.count[..., 1:4] + 2)
                return self.count + 1, view, y, other

        y = torch.ones_like(self.x)
        expected = Mixed()(self.x.clone(), y.clone())
        ep = torch.export.export(Mixed(), (self.x, y)).run_decompositions({})
        signature = ep.graph_signature
        bindings = tuple(signature.input_specs)
        self._rewrite(ep, True)
        self.assertEqual(tuple(signature.input_specs), bindings)
        self.assertEqual(
            [(s.kind, s.target) for s in signature.output_specs],
            [
                (OutputKind.BUFFER_MUTATION, "count"),
                (OutputKind.USER_INPUT_MUTATION, "y"),
            ]
            + [(OutputKind.USER_OUTPUT, None)] * 4,
        )
        x_arg, y_arg = self.x.clone(), y.clone()
        torch.testing.assert_close(ep.module()(x_arg, y_arg), expected, rtol=0, atol=0)
        torch.testing.assert_close(x_arg, self.x, rtol=0, atol=0)
        torch.testing.assert_close(y_arg, expected[2], rtol=0, atol=0)
        torch.testing.assert_close(ep.state_dict["count"], y, rtol=0, atol=0)

        doc = CircleDocument.from_bytes(
            tico.convert(Mixed().eval(), (self.x.clone(), y.clone())).circle_binary
        )
        doc.verify()
        runtime = CircleReferenceRuntime(doc)
        self.assertEqual(len(runtime.input_tensors), 2)
        outputs = runtime.run([self.x.numpy().copy(), y.numpy().copy()]).outputs
        self.assertEqual(len(outputs), len(expected))
        for output, target in zip(outputs, expected):
            np.testing.assert_array_equal(output, target.numpy())

    def test_skip_dtype_change_or_established_quantization(self):
        inputs = (self.x, self.src.int())
        ep = torch.export.export(_Strided(), inputs)
        self._rewrite(ep, False)

        for position in range(4):
            with self.subTest(position=position):
                ep = torch.export.export(_Strided(), (self.x, self.src))
                node = list(ep.graph.nodes)[position]
                node.meta[QPARAM_KEY] = QuantParam(
                    dtype="uint8", scale=[0.5], zero_point=[3]
                )
                self._rewrite(ep, False)

    def test_symbolic_dimensions_are_not_specialized(self):
        rows = torch.export.Dim("rows", min=2, max=6)
        ep = torch.export.export(
            _Strided(), (self.x, self.src), dynamic_shapes=({0: rows}, {0: rows})
        )
        self._rewrite(ep, False)
