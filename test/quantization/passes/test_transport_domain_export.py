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

"""Saved transport domains, native codes, and arithmetic fake-quantize parity."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import tico
import torch
import torch.ao.quantization.fx._decomposed  # Register explicit Quantize.
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.passes.decompose_fake_quantize import DecomposeFakeQuantize
from tico.quantization.passes.resolve_transport_domains import ResolveTransportDomains
from tico.utils.errors import NotYetSupportedError


class _TransportSiblings(torch.nn.Module):
    def __init__(
        self,
        kind: str,
        *,
        direct_first: bool = False,
        grid: tuple[float, int] = (0.125, 128),
    ) -> None:
        super().__init__()
        self.kind = kind
        self.direct_first = direct_first
        self.grid = grid

    def _transport(self, value):
        if self.kind == "reshape":
            return value.reshape(2, 2)
        if self.kind == "permute":
            return value.permute(1, 0)
        if self.kind == "slice":
            return value[:, :2]
        if self.kind == "expand":
            return value.expand(2, 4)
        if self.kind == "pad":
            return torch.nn.functional.pad(value, (1, 1))
        if self.kind == "split":
            # The unused first segment still has a serialized SplitV tensor.
            return torch.split(value, 2, dim=1)[1]
        if self.kind == "cat":
            return torch.cat((value, value), dim=1)
        if self.kind == "chain":
            selected = value[:, :2].reshape(2, 1).permute(1, 0)
            return torch.nn.functional.pad(selected, (1, 1)).expand(2, 4)
        raise AssertionError(self.kind)

    def forward(self, value):
        if self.direct_first:
            direct = torch.fake_quantize_per_tensor_affine(value, 0.5, 128, 0, 255)
            transported = torch.fake_quantize_per_tensor_affine(
                self._transport(value), self.grid[0], self.grid[1], 0, 255
            )
        else:
            transported = torch.fake_quantize_per_tensor_affine(
                self._transport(value), self.grid[0], self.grid[1], 0, 255
            )
            direct = torch.fake_quantize_per_tensor_affine(value, 0.5, 128, 0, 255)
        return transported, direct


class _MixedGridConcat(torch.nn.Module):
    def __init__(self, *, reshape, int16=False, first=None, code_scale=None):
        super().__init__()
        self.reshape = reshape
        self.int16 = int16
        self.first = first
        self.code_scale = code_scale

    def _quantize(self, value, scale):
        if self.int16:
            return torch.fake_quantize_per_tensor_affine(value, scale, 0, -32768, 32767)
        return torch.fake_quantize_per_tensor_affine(value, scale, 128, 0, 255)

    def _request(self, value, scale):
        if self.code_scale == scale:
            return torch.ops.quantized_decomposed.quantize_per_tensor.default(
                value, scale, 128, 0, 255, torch.uint8
            )
        return self._quantize(value, scale)

    def forward(self, x, y):
        joined = torch.cat((self._quantize(x, 0.125), self._quantize(y, 0.5)), dim=1)
        fine_input = joined.reshape(2, 2) if self.reshape else joined
        if self.first == "coarse":
            coarse = self._request(joined, 0.5)
            return self._request(fine_input, 0.125), coarse
        fine = self._request(fine_input, 0.125)
        if self.first is None:
            return (fine,)
        return fine, self._request(joined, 0.5)


class _SlicedConcat(torch.nn.Module):
    def __init__(self, sibling):
        super().__init__()
        self.sibling = sibling

    def forward(self, x, y):
        a = torch.fake_quantize_per_tensor_affine(x, 0.125, 0, -32768, 32767)
        b = torch.fake_quantize_per_tensor_affine(y, 0.5, 0, -32768, 32767)
        joined = torch.cat((a, b), dim=1)
        if self.sibling == "raw_only":
            return (joined,)
        if self.sibling == "neg":
            first, last = joined.reshape(2, 2).split(1, dim=0)
            sibling = -last
        else:
            sibling = joined
            if self.sibling == "codes":
                sibling = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                    joined, 0.5, 0, -32768, 32767, torch.int16
                )
            first = joined[:, :2]
        return sibling, torch.fake_quantize_per_tensor_affine(first, 0.5, 128, 0, 255)


class _UnanchoredSiblings(torch.nn.Module):
    def forward(self, value):
        left = torch.fake_quantize_per_tensor_affine(
            value.reshape(2, 2), 0.125, 128, 0, 255
        )
        right = torch.fake_quantize_per_tensor_affine(
            value.permute(1, 0), 0.5, 128, 0, 255
        )
        return left, right


class _SequentialTransport(torch.nn.Module):
    def forward(self, value):
        source = torch.fake_quantize_per_tensor_affine(value, 0.125, 128, 0, 255)
        # This boundary clips -16 to -1. Retargeting it to the final grid
        # would incorrectly retain -16, even though both sides use uint8.
        clipped = torch.fake_quantize_per_tensor_affine(source, 0.5, 2, 0, 255)
        result = torch.fake_quantize_per_tensor_affine(
            clipped.reshape(2, 2), 0.25, 128, 0, 255
        )
        return result, source


class _SharedNeg(torch.nn.Module):
    def __init__(self, *, transport_before=False, fallback_chain=False):
        super().__init__()
        self.transport_before = transport_before
        self.fallback_chain = fallback_chain

    def forward(self, value):
        source = torch.fake_quantize_per_tensor_affine(value, 0.125, 0, -32768, 32767)
        if self.transport_before:
            source = source.reshape(4)
        negative = -source
        if self.fallback_chain:
            positive = -negative.reshape(2, 2)
            negative = -positive.reshape(4)
        requested = torch.fake_quantize_per_tensor_affine(
            negative.reshape(2, 2), 0.5, 128, 0, 255
        )
        return negative, requested


class _SharedNegAfterLiteralConcat(torch.nn.Module):
    literal: torch.Tensor

    def __init__(self):
        super().__init__()
        self.register_buffer("literal", torch.tensor([[0.625, 1.625, -0.625, -1.625]]))

    def forward(self, value):
        source = torch.fake_quantize_per_tensor_affine(value, 0.125, 0, -32768, 32767)
        negative = -torch.cat((source, self.literal), dim=0)
        requested = torch.fake_quantize_per_tensor_affine(
            negative.reshape(4, 2), 0.5, 128, 0, 255
        )
        return negative, requested


class _SharedNegWithInferredSource(torch.nn.Module):
    def forward(self, value):
        source = value.reshape(2, 2)
        anchor = torch.fake_quantize_per_tensor_affine(source, 0.125, 0, -32768, 32767)
        negative = -source
        requested = torch.fake_quantize_per_tensor_affine(
            negative.reshape(4), 0.5, 128, 0, 255
        )
        other = torch.fake_quantize_per_tensor_affine(
            negative.permute(1, 0), 0.0625, 128, 0, 255
        )
        return negative, requested, anchor, other


class TransportDomainExportTest(unittest.TestCase):
    sample = torch.tensor([[-1.0, -0.5, 0.5, 1.0]])
    source_codes = np.array([[126, 127, 129, 130]], dtype=np.uint8)
    expected_real = {
        "reshape": [[-1.0, -0.5], [0.5, 1.0]],
        "permute": [[-1.0], [-0.5], [0.5], [1.0]],
        "slice": [[-1.0, -0.5]],
        "expand": [[-1.0, -0.5, 0.5, 1.0], [-1.0, -0.5, 0.5, 1.0]],
        "pad": [[0.0, -1.0, -0.5, 0.5, 1.0, 0.0]],
        "split": [[0.5, 1.0]],
        "cat": [[-1.0, -0.5, 0.5, 1.0, -1.0, -0.5, 0.5, 1.0]],
        "chain": [[0.0, -1.0, -0.5, 0.0], [0.0, -1.0, -0.5, 0.0]],
    }
    transport_names = {
        "RESHAPE",
        "TRANSPOSE",
        "STRIDED_SLICE",
        "SLICE",
        "BROADCAST_TO",
        "PAD",
        "SPLIT",
        "SPLIT_V",
        "CONCATENATION",
    }

    def _saved_runtime(self, model, *samples, optimize, file_api=False):
        config = tico.CompileConfigV1(circle_optimize=optimize)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "transport.circle"
            if file_api:
                tico.convert_to_file(model, samples, path, config=config)
            else:
                converted = tico.convert(model, samples, config=config)
                converted.save(path)
            self.assertGreater(path.stat().st_size, 0)
            document = CircleDocument.load(path)
            document.verify(raise_on_error=True)
            return CircleReferenceRuntime(document)

    def _assert_grid(self, tensor, grid, dtype=np.uint8):
        self.assertEqual(tensor.dtype, dtype)
        self.assertIsNotNone(tensor.quantization)
        self.assertEqual(tensor.quantization.scale, (grid[0],))
        self.assertEqual(tensor.quantization.zero_point, (grid[1],))

    def _check_mixed_concat(self, model, optimize):
        x, y = torch.tensor([[0.125, 0.0]]), torch.tensor([[0.5, 0.0]])
        runtime = self._saved_runtime(model.eval(), x, y, optimize=optimize)
        program = runtime.program
        dtype, zp = (np.int16, 0) if model.int16 else (np.uint8, 128)
        grids = (0.125, 0.5)
        for index, scale in zip(program.inputs, grids, strict=True):
            self._assert_grid(program.tensor(index), (scale, zp), dtype)
        self.assertEqual(len(program.outputs), 1 if model.first is None else 2)
        for slot, index in enumerate(program.outputs):
            self._assert_grid(program.tensor(index), (grids[slot], zp), dtype)
        for op in program.operators:
            if op.name == "CONCATENATION":
                output = program.tensor(op.outputs[0])
                for index in op.inputs:
                    self.assertEqual(program.tensor(index).dtype, output.dtype)
                    self.assertEqual(
                        program.tensor(index).quantization, output.quantization
                    )

        # Reuse the saved graph. Coarse rounding loses .125, while fine
        # saturation loses 20.0. Neither branch can feed the other.
        for tail in ((0.0,) if model.first is None else (0.0, 20.0)):
            with self.subTest(tail=tail):
                inputs = [x.numpy(), np.array([[0.5, tail]], np.float32)]
                codes = [
                    (value / scale + zp).astype(dtype)
                    for value, scale in zip(inputs, grids, strict=True)
                ]
                native = runtime.run(codes, mode=ExecutionMode.NATIVE).outputs
                fake = runtime.run(inputs, mode=ExecutionMode.FAKE_QUANTIZE).outputs
                fine = (
                    [1, 0, 4, 0]
                    if model.int16
                    else [129, 128, 132, 255 if tail else 128]
                )
                expected = [
                    np.array(fine, dtype=dtype).reshape(
                        (2, 2) if model.reshape else (1, 4)
                    )
                ]
                if model.first is not None:
                    expected.append(
                        np.array([[128, 128, 129, 168 if tail else 128]], dtype=dtype)
                    )
                for slot, reference in enumerate(expected):
                    np.testing.assert_array_equal(native[slot], reference)
                    real = (reference.astype(np.float32) - zp) * grids[slot]
                    np.testing.assert_array_equal(fake[slot], real)

    def test_mixed_concat_respects_direct_and_reshaped_requests(self):
        for optimize in (False, True):
            for int16 in (False, True):
                for reshape in (False, True):
                    with self.subTest(optimize=optimize, int16=int16, reshape=reshape):
                        self._check_mixed_concat(
                            _MixedGridConcat(reshape=reshape, int16=int16), optimize
                        )

    def test_shared_mixed_concat_preserves_independent_requests_in_both_orders(self):
        for optimize in (False, True):
            for first in ("fine", "coarse"):
                for reshape in (False, True):
                    with self.subTest(optimize=optimize, first=first, reshape=reshape):
                        self._check_mixed_concat(
                            _MixedGridConcat(reshape=reshape, first=first), optimize
                        )

    def _check_concat_clamp_order(
        self, *, step, coarse_scale, limit, raw_scale, reshape=False, nested=False
    ):
        class ConcatOrder(torch.nn.Module):
            def __init__(self, fine_first):
                super().__init__()
                self.fine_first = fine_first

            def forward(self, x, y):
                a = torch.fake_quantize_per_tensor_affine(x, 2 * step, 128, 0, 255)
                b = torch.fake_quantize_per_tensor_affine(y, step, 128, 0, 255)
                joined = torch.cat((a, b), dim=1)

                def request(scale):
                    return torch.fake_quantize_per_tensor_affine(
                        joined, scale, 0, -32768, 32767
                    )

                if self.fine_first:
                    fine, coarse = request(0.125), request(coarse_scale)
                else:
                    coarse, fine = request(coarse_scale), request(0.125)
                value = joined.reshape(2, 2) if reshape else joined
                if nested:
                    value = torch.cat((value, value), dim=0)
                return torch.clamp(value, -limit, limit), fine, coarse

        x, y = torch.tensor([[1.0, -1.0]]), torch.tensor([[2.0, -2.0]])
        scales = (raw_scale, 0.125, coarse_scale)
        for optimize in (False, True):
            for fine_first in (True, False):
                with self.subTest(
                    limit=limit, optimize=optimize, fine_first=fine_first, nested=nested
                ):
                    model = ConcatOrder(fine_first).eval()
                    if not optimize and nested:
                        exported = torch.export.export(model, (x, y))
                        DecomposeFakeQuantize().call(exported)
                        resolver = ResolveTransportDomains()
                        resolver.call(exported)
                        self.assertFalse(resolver.call(exported).modified)
                    runtime = self._saved_runtime(model, x, y, optimize=optimize)
                    for tensor, scale in zip(
                        runtime.input_tensors, (2 * step, step), strict=True
                    ):
                        self._assert_grid(tensor, (scale, 128))
                    # NATIVE does not define integer MINIMUM/MAXIMUM.
                    outputs = runtime.run(
                        [x.numpy(), y.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                    ).outputs
                    program = runtime.program
                    for index, actual, expected, scale in zip(
                        program.outputs, outputs, model(x, y), scales, strict=True
                    ):
                        np.testing.assert_array_equal(actual, expected.numpy())
                        self._assert_grid(program.tensor(index), (scale, 0), np.int16)

    def test_concat_request_order_preserves_raw_clamp(self):
        # Both requests represent every input code. Only the fine grid in
        # the first case and the coarse grid in the second preserve the bounds.
        self._check_concat_clamp_order(
            step=0.25, coarse_scale=0.25, limit=0.625, raw_scale=0.125
        )
        self._check_concat_clamp_order(
            step=0.375,
            coarse_scale=0.1875,
            limit=0.5625,
            raw_scale=0.1875,
            reshape=True,
        )

    def test_nested_concat_preserves_clamp_execution_candidates(self):
        for nested in (False, True):
            self._check_concat_clamp_order(
                step=0.375,
                coarse_scale=0.1875,
                limit=0.5625,
                raw_scale=0.1875,
                nested=nested,
            )

    def test_nested_concat_checks_each_input_and_literal(self):
        class Outer(torch.nn.Module):
            literal: torch.Tensor

            def __init__(self):
                super().__init__()
                self.register_buffer("literal", torch.tensor([[8190.0, -8190.0]]))

            def forward(self, x, y, z=None):
                a = torch.fake_quantize_per_tensor_affine(x, 0.5, 128, 0, 255)
                b = torch.fake_quantize_per_tensor_affine(y, 0.25, 128, 0, 255)
                inner = torch.cat((a, b), dim=1)
                operands = [inner.reshape(1, 2, 2), self.literal.reshape(1, 1, 2)]
                if z is not None:
                    extra = torch.fake_quantize_per_tensor_affine(z, 0.125, 128, 0, 255)
                    operands.append(extra.reshape(1, 1, 2))
                outer = torch.cat(operands, dim=1)
                coarse = torch.fake_quantize_per_tensor_affine(
                    outer, 0.25, 0, -32768, 32767
                )
                fine = torch.fake_quantize_per_tensor_affine(
                    inner, 0.125, 0, -32768, 32767
                )
                return outer, fine, coarse

        model = Outer().eval()
        x, y = torch.tensor([[1.0, -1.0]]), torch.tensor([[2.0, -2.0]])
        codes = [np.array([[130, 126]], np.uint8), np.array([[136, 120]], np.uint8)]
        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                runtime = self._saved_runtime(model, x, y, optimize=optimize)
                for tensor, scale in zip(
                    runtime.input_tensors, (0.5, 0.25), strict=True
                ):
                    self._assert_grid(tensor, (scale, 128))
                outputs = runtime.run(codes, mode=ExecutionMode.NATIVE).outputs
                for tensor, output, ref, scale in zip(
                    runtime.output_tensors,
                    outputs,
                    model(x, y),
                    (0.25, 0.125, 0.25),
                    strict=True,
                ):
                    self._assert_grid(tensor, (scale, 0), np.int16)
                    np.testing.assert_array_equal(
                        output, (ref.numpy() / scale).astype(np.int16)
                    )
                    np.testing.assert_array_equal(
                        output.astype(np.float32) * scale, ref.numpy()
                    )
                # The extra input can contain odd .125 codes. Only the inner
                # concat has proof that its .125 values also fit the .25 grid.
                with self.assertRaisesRegex(NotYetSupportedError, "no safe domain"):
                    self._saved_runtime(model, x, y, x.clone(), optimize=optimize)

    def test_standalone_quantize_and_fake_quantize_keep_independent_concat_grids(self):
        for optimize in (False, True):
            for first in ("fine", "coarse"):
                for code_scale in (0.125, 0.5):
                    with self.subTest(optimize=optimize, first=first, codes=code_scale):
                        model = _MixedGridConcat(
                            reshape=False, first=first, code_scale=code_scale
                        )
                        self._check_mixed_concat(model, optimize)

    def test_nested_concat_preserves_independent_inner_paths(self):
        class Nested(torch.nn.Module):
            literal: torch.Tensor

            def __init__(self):
                super().__init__()
                self.register_buffer("literal", torch.zeros(2, 1))

            def forward(self, x, y):
                def u8(value, scale):
                    return torch.fake_quantize_per_tensor_affine(
                        value, scale, 128, 0, 255
                    )

                inner = torch.cat((u8(x, 0.125), u8(y, 0.5)), dim=1)
                outer = torch.cat((inner.reshape(2, 2), self.literal), dim=1)
                return u8(outer, 0.125), u8(outer, 0.5)

        x, y = torch.tensor([[0.125, 0.0]]), torch.tensor([[0.5, 20.0]])
        codes = [np.array([[129, 128]], np.uint8), np.array([[129, 168]], np.uint8)]
        # Zero fits either grid, but the inner concat loses 20 on the fine
        # grid and 0.125 on the coarse grid. Both paths must reach the outer cat.
        model = Nested().eval()
        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                runtime = self._saved_runtime(model, x, y, optimize=optimize)
                fine, coarse = runtime.run(codes, mode=ExecutionMode.NATIVE).outputs
                np.testing.assert_array_equal(fine, [[129, 128, 128], [132, 255, 128]])
                np.testing.assert_array_equal(
                    coarse, [[128, 128, 128], [129, 168, 128]]
                )
                fake = runtime.run(
                    [x.numpy(), y.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                ).outputs
                for tensor, scale, actual, expected in zip(
                    runtime.output_tensors, (0.125, 0.5), fake, model(x, y), strict=True
                ):
                    self._assert_grid(tensor, (scale, 128))
                    np.testing.assert_array_equal(actual, expected.numpy())

    def test_concat_slice_request_preserves_other_consumers(self):
        # The requested UINT8 slice excludes 100, which would saturate to
        # 63.5 if the request were applied to the sibling's concat as well.
        x, y = torch.tensor([[0.5, 1.5]]), torch.tensor([[100.0, 20.0]])
        codes = [np.array([[4, 12]], np.int16), np.array([[200, 40]], np.int16)]
        for optimize in (False, True):
            for sibling in ("raw_only", "raw", "codes", "neg"):
                with self.subTest(optimize=optimize, sibling=sibling):
                    runtime = self._saved_runtime(
                        _SlicedConcat(sibling).eval(), x, y, optimize=optimize
                    )
                    program = runtime.program
                    fake = runtime.run(
                        [x.numpy(), y.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                    ).outputs
                    self.assertEqual(len(fake), 1 if sibling == "raw_only" else 2)
                    if sibling != "raw_only":
                        self._assert_grid(
                            program.tensor(program.outputs[1]), (0.5, 128)
                        )
                        np.testing.assert_array_equal(fake[1], [[0.5, 1.5]])
                    if sibling == "neg":
                        # Integer NEG has backend-defined arithmetic.
                        np.testing.assert_array_equal(fake[0], [[-100.0, -20.0]])
                    else:
                        native = runtime.run(codes, mode=ExecutionMode.NATIVE).outputs
                        if sibling != "raw_only":
                            np.testing.assert_array_equal(native[1], [[129, 131]])
                        np.testing.assert_array_equal(native[0], [[1, 3, 200, 40]])
                        np.testing.assert_array_equal(
                            fake[0], [[0.5, 1.5, 100.0, 20.0]]
                        )
                    self._assert_grid(
                        program.tensor(program.outputs[0]), (0.5, 0), np.int16
                    )

    def test_shared_concat_keeps_narrow_clipping_local_to_one_request(self):
        class Parallel(torch.nn.Module):
            def forward(self, x, y):
                def quantize(value, scale, minimum=-32768):
                    return torch.fake_quantize_per_tensor_affine(
                        value, scale, 0, minimum, 32767
                    )

                cat = torch.cat((quantize(x, 0.125), quantize(y, 0.5)), dim=1)
                return (
                    quantize(cat, 0.5),
                    quantize(cat, 0.125, -32767),
                    quantize(cat, 0.125),
                )

        x, y = torch.tensor([[-4096.0, 0.125]]), torch.tensor([[0.5, 10000.0]])
        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                runtime = self._saved_runtime(
                    Parallel().eval(), x, y, optimize=optimize
                )
                # The narrow bound uses MAXIMUM, whose integer arithmetic is
                # backend-defined. Only the narrow request clips -32768.
                coarse, narrow, full = runtime.run(
                    [x.numpy(), y.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                ).outputs
                np.testing.assert_array_equal(coarse, [[-4096.0, 0.0, 0.5, 10000.0]])
                np.testing.assert_array_equal(
                    narrow, [[-4095.875, 0.125, 0.5, 4095.875]]
                )
                np.testing.assert_array_equal(full, [[-4096.0, 0.125, 0.5, 4095.875]])

    def test_raw_mixed_uint8_concat_requires_a_lossless_shared_grid(self):
        class Raw(torch.nn.Module):
            def __init__(self, wide):
                super().__init__()
                self.wide = wide

            def forward(self, x, y):
                a = torch.fake_quantize_per_tensor_affine(x, 0.125, 128, 0, 255)
                b = torch.fake_quantize_per_tensor_affine(y, 0.5, 128, 0, 255)
                cat = torch.cat((a, b), dim=1)
                params = (0, -32768, 32767) if self.wide else (128, 0, 255)
                return cat, torch.fake_quantize_per_tensor_affine(cat, 0.125, *params)

        x, y = torch.tensor([[0.125, 0.0]]), torch.tensor([[0.5, 20.0]])
        # A fine UINT8 grid would silently clip 20 to 15.875. An INT16
        # request at the same scale can carry every code from both inputs.
        with self.assertRaisesRegex(NotYetSupportedError, "no safe domain"):
            tico.convert(Raw(False).eval(), (x, y))
        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                runtime = self._saved_runtime(Raw(True).eval(), x, y, optimize=optimize)
                inputs = [
                    np.array([[129, 128]], np.uint8),
                    np.array([[129, 168]], np.uint8),
                ]
                raw, requested = runtime.run(inputs, mode=ExecutionMode.NATIVE).outputs
                np.testing.assert_array_equal(raw, [[1, 0, 4, 160]])
                np.testing.assert_array_equal(requested, raw)

    def _check_siblings(self, kind, *, direct_first, optimize, grid, file_api=False):
        model = _TransportSiblings(kind, direct_first=direct_first, grid=grid).eval()
        runtime = self._saved_runtime(
            model, self.sample, optimize=optimize, file_api=file_api
        )
        program = runtime.program
        self._assert_grid(program.tensor(program.inputs[0]), (0.5, 128))
        self._assert_grid(program.tensor(program.outputs[0]), grid)
        self._assert_grid(program.tensor(program.outputs[1]), (0.5, 128))
        # The direct branch retains its source ABI and graph-output identity.
        self.assertEqual(program.outputs[1], program.inputs[0])
        transports = [op for op in program.operators if op.name in self.transport_names]
        self.assertTrue(transports)
        for operator in transports:
            # Shape/axis/padding operands are semantic integers. All tensor
            # outputs, including an unused split slot, preserve the input grid.
            input_index = (
                operator.inputs[1] if operator.name == "SPLIT" else operator.inputs[0]
            )
            input_grid = program.tensor(input_index).quantization
            for index in operator.outputs:
                self.assertEqual(program.tensor(index).quantization, input_grid)
        quantizes = [op for op in program.operators if op.name == "QUANTIZE"]
        self.assertEqual(len(quantizes), int(grid != (0.5, 128)))
        self.assertFalse(any(op.name == "DEQUANTIZE" for op in program.operators))
        native = runtime.run([self.source_codes], mode=ExecutionMode.NATIVE)
        fake = runtime.run([self.sample.numpy()], mode=ExecutionMode.FAKE_QUANTIZE)
        expected = np.asarray(self.expected_real[kind], dtype=np.float32)
        # Independent affine formula; inputs and binary-exact grids avoid ties.
        expected_codes = (expected / grid[0] + grid[1]).astype(np.uint8)
        np.testing.assert_array_equal(native.outputs[0], expected_codes)
        np.testing.assert_array_equal(
            (native.outputs[0].astype(np.float32) - grid[1]) * grid[0], expected
        )
        np.testing.assert_array_equal(fake.outputs[0], expected)
        np.testing.assert_array_equal(model(self.sample)[0].numpy(), expected)
        np.testing.assert_array_equal(native.outputs[1], self.source_codes)
        np.testing.assert_array_equal(fake.outputs[1], self.sample.numpy())

    def _check_shared_neg(self, *, transport_before, fallback_chain=False):
        sample = torch.tensor([[0.625, 1.625, -0.625, -1.625]])
        expected_negative = np.array([[-0.625, -1.625, 0.625, 1.625]], np.float32)
        if transport_before or fallback_chain:
            expected_negative = expected_negative.reshape(4)
        expected_requested = np.array([[-0.5, -1.5], [0.5, 1.5]], np.float32)
        model = _SharedNeg(
            transport_before=transport_before, fallback_chain=fallback_chain
        ).eval()
        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                runtime = self._saved_runtime(model, sample, optimize=optimize)
                program = runtime.program
                # Arithmetic parity uses the serialized grids in FAKE_QUANTIZE;
                # this does not establish native integer backend execution.
                result = runtime.run([sample.numpy()], mode=ExecutionMode.FAKE_QUANTIZE)
                np.testing.assert_array_equal(result.outputs[0], expected_negative)
                np.testing.assert_array_equal(result.outputs[1], expected_requested)
                negative = program.tensor(program.outputs[0])
                self.assertEqual(negative.dtype, np.int16)
                self.assertEqual(negative.quantization.scale, (0.125,))
                self.assertEqual(negative.quantization.zero_point, (0,))
                self._assert_grid(program.tensor(program.outputs[1]), (0.5, 128))
                neg = [op for op in program.operators if op.name == "NEG"]
                self.assertEqual(len(neg), 3 if fallback_chain else 1)
                quantizes = [op for op in program.operators if op.name == "QUANTIZE"]
                self.assertEqual(len(quantizes), 1)
                conversion = quantizes[0]
                self._assert_grid(program.tensor(conversion.outputs[0]), (0.5, 128))
                # Follow either legal placement: NEG -> Q -> RESHAPE or
                # NEG -> RESHAPE -> Q. O1 can also move the first reshape after
                # NEG; the raw output must still have no conversion on its path.
                producers = {
                    output: op for op in program.operators for output in op.outputs
                }
                current = program.outputs[0]
                while current != neg[-1].outputs[0]:
                    self.assertIn(current, producers)
                    op = producers[current]
                    self.assertEqual(op.name, "RESHAPE")
                    current = op.inputs[0]
                path = []
                current = program.outputs[1]
                while current != neg[-1].outputs[0]:
                    self.assertIn(current, producers)
                    op = producers[current]
                    self.assertIn(op.name, ("RESHAPE", "QUANTIZE"))
                    path.append(op)
                    current = op.inputs[0]
                self.assertIn(conversion, path)

    def test_shared_neg_preserves_its_input_derived_domain(self):
        self._check_shared_neg(transport_before=False)

    def test_transport_before_shared_neg_preserves_its_input_derived_domain(self):
        self._check_shared_neg(transport_before=True)

    def test_shared_neg_fallback_chain_preserves_its_input_derived_domain(self):
        self._check_shared_neg(transport_before=True, fallback_chain=True)

    def test_literal_concat_domain_precedes_shared_neg_backward_demand(self):
        sample = torch.tensor([[0.625, 1.625, -0.625, -1.625]])
        expected = np.array([[-0.625, -1.625, 0.625, 1.625]] * 2, np.float32)
        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                runtime = self._saved_runtime(
                    _SharedNegAfterLiteralConcat().eval(), sample, optimize=optimize
                )
                result = runtime.run([sample.numpy()], mode=ExecutionMode.FAKE_QUANTIZE)
                np.testing.assert_array_equal(result.outputs[0], expected)
                np.testing.assert_array_equal(
                    result.outputs[1],
                    np.array([[-0.5, -1.5], [0.5, 1.5]] * 2, np.float32),
                )
                output = runtime.program.tensor(runtime.program.outputs[0])
                self.assertEqual(output.dtype, np.int16)
                self.assertEqual(output.quantization.scale, (0.125,))
                self.assertEqual(output.quantization.zero_point, (0,))
                self._assert_grid(
                    runtime.program.tensor(runtime.program.outputs[1]), (0.5, 128)
                )

    def test_inferred_source_enables_fallback_before_competing_neg_demands(self):
        sample = torch.tensor([[0.625, 1.625, -0.625, -1.625]])
        expected = np.array([[-0.625, -1.625], [0.625, 1.625]], np.float32)
        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                runtime = self._saved_runtime(
                    _SharedNegWithInferredSource().eval(), sample, optimize=optimize
                )
                result = runtime.run([sample.numpy()], mode=ExecutionMode.FAKE_QUANTIZE)
                np.testing.assert_array_equal(result.outputs[0], expected)
                np.testing.assert_array_equal(
                    result.outputs[1], np.array([-0.5, -1.5, 0.5, 1.5], np.float32)
                )
                np.testing.assert_array_equal(
                    result.outputs[2], sample.numpy().reshape(2, 2)
                )
                np.testing.assert_array_equal(
                    result.outputs[3],
                    np.array([[-0.625, 0.625], [-1.625, 1.625]], np.float32),
                )
                for index in (0, 2):
                    output = runtime.program.tensor(runtime.program.outputs[index])
                    self.assertEqual(output.dtype, np.int16)
                    self.assertEqual(output.quantization.scale, (0.125,))
                    self.assertEqual(output.quantization.zero_point, (0,))
                self._assert_grid(
                    runtime.program.tensor(runtime.program.outputs[1]), (0.5, 128)
                )
                self._assert_grid(
                    runtime.program.tensor(runtime.program.outputs[3]), (0.0625, 128)
                )

    def test_sibling_requests_preserve_native_domains_in_both_orders(self):
        for kind in self.expected_real:
            for direct_first in (False, True):
                for optimize in (False, True):
                    with self.subTest(
                        kind=kind, direct_first=direct_first, optimize=optimize
                    ):
                        self._check_siblings(
                            kind,
                            direct_first=direct_first,
                            optimize=optimize,
                            grid=(0.125, 128),
                        )

    def test_identical_domains_remove_redundant_quantizers(self):
        for kind in self.expected_real:
            with self.subTest(kind=kind):
                self._check_siblings(
                    kind, direct_first=False, optimize=True, grid=(0.5, 128)
                )

    def test_same_scale_different_zero_point_is_a_domain_change(self):
        for direct_first in (False, True):
            with self.subTest(direct_first=direct_first):
                self._check_siblings(
                    "reshape",
                    direct_first=direct_first,
                    optimize=True,
                    grid=(0.5, 96),
                )

    def test_file_conversion_enforces_the_same_transport_contract(self):
        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                self._check_siblings(
                    "reshape",
                    direct_first=False,
                    optimize=optimize,
                    grid=(0.125, 128),
                    file_api=True,
                )

    def test_conflicting_unanchored_requests_reject_before_file_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "transport.circle"
            path.write_bytes(b"existing artifact")
            with self.assertRaisesRegex(
                NotYetSupportedError, "Ambiguous transport source"
            ):
                tico.convert_to_file(_UnanchoredSiblings().eval(), (self.sample,), path)
            self.assertEqual(path.read_bytes(), b"existing artifact")

    def test_transport_preserves_sequential_rounding_and_saturation(self):
        sample = torch.tensor([[-16.0, -0.625, 0.625, 1.625]])
        input_codes = np.array([[0, 123, 133, 141]], dtype=np.uint8)
        expected_codes = np.array([[124, 126], [130, 134]], dtype=np.uint8)
        expected_real = np.array([[-1.0, -0.5], [0.5, 1.5]], dtype=np.float32)
        model = _SequentialTransport().eval()
        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                runtime = self._saved_runtime(model, sample, optimize=optimize)
                native = runtime.run([input_codes], mode=ExecutionMode.NATIVE)
                fake = runtime.run([sample.numpy()], mode=ExecutionMode.FAKE_QUANTIZE)
                np.testing.assert_array_equal(native.outputs[0], expected_codes)
                np.testing.assert_array_equal(
                    (native.outputs[0].astype(np.float32) - 128) * 0.25,
                    expected_real,
                )
                np.testing.assert_array_equal(fake.outputs[0], expected_real)
                np.testing.assert_array_equal(model(sample)[0].numpy(), expected_real)
                np.testing.assert_array_equal(native.outputs[1], input_codes)
                quantizes = [
                    op for op in runtime.program.operators if op.name == "QUANTIZE"
                ]
                self.assertEqual(len(quantizes), 2)
                self.assertTrue(
                    any(
                        runtime.program.tensor(op.outputs[0]).quantization.zero_point
                        == (2,)
                        for op in quantizes
                    )
                )


if __name__ == "__main__":
    unittest.main()
