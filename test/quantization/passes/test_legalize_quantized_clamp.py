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

"""Tests for quantized Clamp operand legalization."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import tico
import torch
import torch.ao.quantization.fx._decomposed  # Register standalone Quantize.

from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.circle.runtime.program import RuntimeTensor, tensor_type_name
from tico.passes import ops
from tico.passes.decompose_fake_quantize import DecomposeFakeQuantize
from tico.passes.remove_unused_placeholder import RemoveUnusedPlaceholder
from tico.quantization.passes.legalize_quantized_clamp import LegalizeQuantizedClamp
from tico.quantization.passes.resolve_transport_domains import ResolveTransportDomains
from tico.quantization.wrapq.utils.check_missing_qparam import check_missing_qparam
from tico.serialize.quant_param import QPARAM_KEY, QuantParam
from tico.utils.errors import NotYetSupportedError
from tico.utils.validate_args_kwargs import ClampArgs
from torch._export.utils import get_lifted_tensor_constant


class _SharedClamp(torch.nn.Module):
    def __init__(self, *, inferred: bool = False, explicit: bool = False) -> None:
        super().__init__()
        self.inferred = inferred
        self.explicit = explicit

    def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
        source = value.reshape(1, 4) if self.inferred else value
        anchor = torch.fake_quantize_per_tensor_affine(source, 0.125, 0, -32768, 32767)
        # In the inferred case the sibling anchor establishes the input domain
        # only when backward proposals are applied to the reshape's source.
        clamped = torch.clamp(source if self.inferred else anchor, -2.0, 2.0)
        part = torch.fake_quantize_per_tensor_affine(clamped[:, :2], 0.5, 128, 0, 255)
        if self.explicit:
            clamped = torch.fake_quantize_per_tensor_affine(
                clamped, 0.5, 0, -32768, 32767
            )
        if self.inferred:
            return clamped, part, anchor
        return clamped, part


class _RequestedClamp(torch.nn.Module):
    def __init__(self, *, uint4: bool, reshape: bool, inferred: bool = False) -> None:
        super().__init__()
        self.uint4 = uint4
        self.reshape = reshape
        self.inferred = inferred

    def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
        source = value.reshape(1, 4) if self.inferred else value
        if self.uint4:
            anchor = torch.fake_quantize_per_tensor_affine(source, 0.125, 8, 0, 15)
            limit = 0.5
        else:
            anchor = torch.fake_quantize_per_tensor_affine(source, 0.5, 128, 0, 255)
            limit = 0.625
        clamped = torch.clamp(source if self.inferred else anchor, -limit, limit)
        if self.reshape:
            clamped = clamped.reshape(2, 2)
        params = (128, 0, 255) if self.uint4 else (0, -32768, 32767)
        result = torch.fake_quantize_per_tensor_affine(clamped, 0.125, *params)
        return (result, anchor) if self.inferred else (result,)


class _ClampPaths(torch.nn.Module):
    def __init__(
        self,
        step: float | None,
        limit: float,
        requests: tuple[tuple[str, float], ...],
        reshape: tuple[int, int] | None,
        *,
        reverse_requests: bool = False,
    ) -> None:
        super().__init__()
        self.step = step
        self.limit = limit
        self.requests = requests
        self.reshape = reshape
        self.reverse_requests = reverse_requests

    def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if self.step is not None:
            value = torch.fake_quantize_per_tensor_affine(value, self.step, 128, 0, 255)
        y = torch.clamp(value, -self.limit, self.limit)
        if self.reshape is not None:
            y = y.reshape(self.reshape)
        outputs = []
        requests = self.requests[::-1] if self.reverse_requests else self.requests
        for kind, scale in requests:
            if kind in ("codes", "qdq"):
                result = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                    y, scale, 0, -32768, 32767, torch.int16
                )
                if kind == "qdq":
                    result = (
                        torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                            result, scale, 0, -32768, 32767, torch.int16
                        )
                    )
            else:
                params = (128, 0, 255) if kind == "uint8" else (0, -32768, 32767)
                result = torch.fake_quantize_per_tensor_affine(y, scale, *params)
            outputs.append(result)
        # Keep the output contract fixed when swapping declaration order.
        return tuple(outputs[::-1] if self.reverse_requests else outputs)


class _TensorBoundClamp(torch.nn.Module):
    """Clamp between different INT16 fake-quantization domains."""

    lower: torch.Tensor
    upper: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("lower", torch.tensor(-1.25))
        self.register_buffer("upper", torch.tensor(1.75))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = torch.fake_quantize_per_tensor_affine(
            inputs,
            0.125,
            0,
            -32768,
            32767,
        )
        outputs = torch.clamp(inputs, self.lower, self.upper)
        return torch.fake_quantize_per_tensor_affine(
            outputs,
            0.25,
            0,
            -32768,
            32767,
        )


class _IdentityTensorBoundClamp(torch.nn.Module):
    """Clamp UINT8 activations by the complete real range."""

    lower: torch.Tensor
    upper: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("lower", torch.tensor(-float("inf")))
        self.register_buffer("upper", torch.tensor(float("inf")))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = torch.fake_quantize_per_tensor_affine(inputs, 0.1, 128, 0, 255)
        outputs = torch.clamp(inputs, self.lower, self.upper)
        return torch.fake_quantize_per_tensor_affine(outputs, 0.1, 128, 0, 255)


class _ScalarBoundClamp(torch.nn.Module):
    """Use the scalar Clamp overload around UINT8 activations."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = torch.fake_quantize_per_tensor_affine(inputs, 0.1, 128, 0, 255)
        outputs = torch.clamp(inputs, min=-1.0, max=1.0)
        return torch.fake_quantize_per_tensor_affine(outputs, 0.1, 128, 0, 255)


class _DynamicBoundClamp(torch.nn.Module):
    """Expose unsupported floating-point runtime Clamp bounds."""

    def forward(
        self,
        inputs: torch.Tensor,
        lower: torch.Tensor,
        upper: torch.Tensor,
    ) -> torch.Tensor:
        outputs = torch.clamp(inputs, lower, upper)
        return torch.fake_quantize_per_tensor_affine(
            outputs,
            0.25,
            0,
            -32768,
            32767,
        )


def _saved_runtime(
    model: torch.nn.Module, value: torch.Tensor, optimize: bool
) -> CircleReferenceRuntime:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "clamp.circle"
        config = tico.CompileConfigV1(circle_optimize=optimize)
        tico.convert(model.eval(), (value,), config=config).save(path)
        document = CircleDocument.load(path)
        document.verify(raise_on_error=True)
        return CircleReferenceRuntime(document)


def _fold_fake_quant(
    module: torch.nn.Module,
    args: tuple[torch.Tensor, ...],
) -> torch.export.ExportedProgram:
    """Export a module and fold its Q-DQ pairs to qparam metadata."""
    exported_program = torch.export.export(module.eval(), args)
    DecomposeFakeQuantize().call(exported_program)
    ResolveTransportDomains().call(exported_program)
    return exported_program


def _clamp_nodes(
    exported_program: torch.export.ExportedProgram,
) -> list[torch.fx.Node]:
    """Return all remaining ATen Clamp nodes."""
    return [
        node
        for node in exported_program.graph.nodes
        if node.op == "call_function" and node.target in ops.aten.clamp
    ]


class TestLegalizeQuantizedClamp(unittest.TestCase):
    """Validate qparam alignment and offline bound quantization."""

    def _assert_grid(
        self, tensor: RuntimeTensor, dtype: str, scale: float, zp: int
    ) -> None:
        self.assertEqual(tensor_type_name(tensor.tensor_type), dtype)
        assert tensor.quantization is not None
        self.assertEqual(tensor.quantization.scale, (float(np.float32(scale)),))
        self.assertEqual(tensor.quantization.zero_point, (zp,))

    def test_clamp_requests_over_all_uint8_codes(self) -> None:
        for step, limit, requests in (
            (0.5, 0.625, (("int16", 0.125),)),
            (0.5, 0.625, (("uint8", 0.125),)),
            (0.5, 0.625, (("int16", 0.125), ("int16", 0.0625))),
            (0.2, 0.35, (("int16", 0.05),)),
            (0.5, 0.625, (("codes", 0.125),)),
            # The .25 observer rounds the reachable bound 2.5 to even.
            # Requantizing the .125 result in Circle would round it away.
            (0.5, 0.625, (("int16", 0.125), ("int16", 0.25))),
            # Neither grid can feed the other. INT16 rounds .5 to .375,
            # while UINT8 clips .625 below .5, changing its INT16 code.
            (0.5, 0.625, (("int16", 0.375), ("uint8", 1 / 256))),
        ):
            value = torch.arange(-128, 128, dtype=torch.float32).reshape(1, 256) * step
            for reshape in (None, (16, 16)):
                model = _ClampPaths(step, limit, requests, reshape).eval()
                expected = model(value)
                with self.subTest(requests=requests, reshape=reshape, replay=True):
                    exported = _fold_fake_quant(model, (value,))
                    self.assertFalse(ResolveTransportDomains().call(exported).modified)
                for optimize in (False, True):
                    with self.subTest(
                        requests=requests, reshape=reshape, optimize=optimize
                    ):
                        runtime = _saved_runtime(model, value, optimize)
                        outputs = runtime.run(
                            [value.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                        ).outputs
                        program = runtime.program
                        self._assert_grid(
                            program.tensor(program.inputs[0]), "UINT8", step, 128
                        )
                        for slot, result, ref, (kind, scale) in zip(
                            program.outputs, outputs, expected, requests, strict=True
                        ):
                            # FAKE_QUANTIZE also returns standalone codes as reals.
                            if kind == "codes":
                                ref = ref.float() * scale
                            np.testing.assert_array_equal(result, ref.numpy())
                            dtype, zp = (
                                ("UINT8", 128) if kind == "uint8" else ("INT16", 0)
                            )
                            self._assert_grid(program.tensor(slot), dtype, scale, zp)

    def test_decimal_clamp_preserves_quantizer_rounding(self) -> None:
        value = torch.tensor([[-1.0, -0.5, 0.5, 1.0]])
        # The two eager quantizers can round the same bound to different
        # codes on the same grid. On either side of it they agree.
        limit = np.float32(0.555)
        pair = ("int16", "codes")
        for bound, kinds, reverse, reshape in (
            (0.555, ("int16",), False, None),
            (0.555, ("codes",), False, None),
            (0.555, pair, False, None),
            (0.555, pair, True, None),
            (0.555, ("int16", "qdq"), False, (2, 2)),
            (float(np.nextafter(limit, np.float32(0))), pair, False, None),
            (float(np.nextafter(limit, np.float32(1))), pair, False, None),
        ):
            requests = tuple((kind, 0.03) for kind in kinds)
            model = _ClampPaths(
                0.05, bound, requests, reshape, reverse_requests=reverse
            ).eval()
            expected = [
                (
                    (ref, ref.float() * 0.03)
                    if ref.dtype == torch.int16
                    else (torch.round(ref / 0.03).short(), ref)
                )
                for ref in model(value)
            ]
            with self.subTest(
                bound=bound, kinds=kinds, reverse=reverse, reshape=reshape
            ):
                exported = _fold_fake_quant(model, (value,))
                self.assertFalse(ResolveTransportDomains().call(exported).modified)
                if len(expected) == 2 and torch.equal(expected[0][0], expected[1][0]):
                    self.assertEqual(len(_clamp_nodes(exported)), 1)
                for optimize in (False, True):
                    with self.subTest(optimize=optimize):
                        runtime = _saved_runtime(model, value, optimize)
                        self._assert_grid(runtime.input_tensors[0], "UINT8", 0.05, 128)
                        outputs = runtime.run(
                            [value.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                        ).outputs
                        for tensor, output, (codes, ref) in zip(
                            runtime.output_tensors, outputs, expected, strict=True
                        ):
                            self._assert_grid(tensor, "INT16", 0.03, 0)
                            np.testing.assert_array_equal(
                                np.rint(output / np.float32(0.03)).astype(np.int16),
                                codes.numpy(),
                            )
                            np.testing.assert_array_equal(output, ref.numpy())

    def test_standalone_quantize_leaves_float_clamp_in_float(self) -> None:
        value = torch.arange(-128, 128, dtype=torch.float32).reshape(1, 256) * 0.125
        for reshape in (None, (16, 16)):
            model = _ClampPaths(None, 0.625, (("codes", 0.125),), reshape).eval()
            exported = _fold_fake_quant(model, (value,))
            self.assertNotIn(QPARAM_KEY, _clamp_nodes(exported)[0].meta)
            for optimize in (False, True):
                with self.subTest(reshape=reshape, optimize=optimize):
                    runtime = _saved_runtime(model, value, optimize)
                    program = runtime.program
                    self.assertEqual(
                        program.tensor(program.inputs[0]).dtype, np.float32
                    )
                    self._assert_grid(
                        program.tensor(program.outputs[0]), "INT16", 0.125, 0
                    )
                    # The arithmetic is floating point here, so NATIVE can check the codes.
                    outputs = runtime.run(
                        [value.numpy()], mode=ExecutionMode.NATIVE
                    ).outputs
                    np.testing.assert_array_equal(outputs[0], model(value)[0].numpy())

    def test_single_request_preserves_bounds_and_input_storage(self) -> None:
        for uint4 in (False, True):
            sample = torch.tensor(
                [[-0.875, -0.125, 0.125, 0.875]] if uint4 else [[-1.0, -0.5, 0.5, 1.0]]
            )
            source = ("UINT4", 0.125, 8) if uint4 else ("UINT8", 0.5, 128)
            target = ("UINT8", 0.125, 128) if uint4 else ("INT16", 0.125, 0)
            for reshape, inferred in ((False, False), (True, False), (True, True)):
                model = _RequestedClamp(uint4=uint4, reshape=reshape, inferred=inferred)
                value = sample.flatten() if inferred else sample
                for optimize in (False, True):
                    with self.subTest(
                        uint4=uint4,
                        reshape=reshape,
                        inferred=inferred,
                        optimize=optimize,
                    ):
                        runtime = _saved_runtime(model, value, optimize)
                        outputs = runtime.run(
                            [value.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                        ).outputs
                        for result, reference in zip(
                            outputs, model(value), strict=True
                        ):
                            np.testing.assert_array_equal(result, reference.numpy())
                        program = runtime.program
                        self._assert_grid(program.tensor(program.inputs[0]), *source)
                        self._assert_grid(program.tensor(program.outputs[0]), *target)

    def test_coarse_request_keeps_exact_clamp_input_domain(self) -> None:
        class CoarseRequest(torch.nn.Module):
            def forward(self, value):
                x = torch.fake_quantize_per_tensor_affine(
                    value, 0.125, 0, -32768, 32767
                )
                result = torch.clamp(x, -0.625, 0.625).reshape(2, 2)
                return torch.fake_quantize_per_tensor_affine(result, 0.5, 128, 0, 255)

        value = torch.tensor([[-1.0, -0.125, 0.125, 1.0]])
        exported = _fold_fake_quant(CoarseRequest(), (value,))
        self.assertEqual(
            _clamp_nodes(exported)[0].meta[QPARAM_KEY],
            QuantParam(scale=[0.125], zero_point=[0], dtype="int16"),
        )
        self.assertFalse(ResolveTransportDomains().call(exported).modified)

    def test_sliced_request_preserves_shared_clamp_domain(self) -> None:
        sample = torch.tensor([[0.625, 1.625, -0.625, -1.625]])
        for model in (
            _SharedClamp(),
            _SharedClamp(inferred=True),
            _SharedClamp(explicit=True),
        ):
            value = sample.flatten() if model.inferred else sample
            scale = 0.5 if model.explicit else 0.125
            expected = [[0.5, 1.5, -0.5, -1.5]] if model.explicit else sample.numpy()
            # Check the producer itself, before a later conversion can mask it.
            exported = _fold_fake_quant(model, (value,))
            self.assertEqual(
                _clamp_nodes(exported)[0].meta[QPARAM_KEY],
                QuantParam(scale=[scale], zero_point=[0], dtype="int16"),
            )
            self.assertFalse(ResolveTransportDomains().call(exported).modified)
            for optimize in (False, True):
                with self.subTest(
                    inferred=model.inferred, explicit=model.explicit, optimize=optimize
                ):
                    runtime = _saved_runtime(model, value, optimize)
                    outputs = runtime.run(
                        [value.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                    ).outputs
                    np.testing.assert_array_equal(outputs[0], expected)
                    np.testing.assert_array_equal(outputs[1], [[0.5, 1.5]])
                    if model.inferred:
                        np.testing.assert_array_equal(outputs[2], sample.numpy())
                    program = runtime.program
                    for index, dtype, output_scale, zp in (
                        (0, np.int16, scale, 0),
                        (1, np.uint8, 0.5, 128),
                    ):
                        tensor = program.tensor(program.outputs[index])
                        self.assertEqual(tensor.dtype, dtype)
                        assert tensor.quantization is not None
                        self.assertEqual(tensor.quantization.scale, (output_scale,))
                        self.assertEqual(tensor.quantization.zero_point, (zp,))

    def test_int16_bounds_share_output_domain_and_input_is_requantized(self) -> None:
        """Finite tensor bounds should become INT16 constants in the Clamp domain."""
        exported_program = _fold_fake_quant(
            _TensorBoundClamp(),
            (torch.randn(2, 3),),
        )

        target_pass = LegalizeQuantizedClamp()
        self.assertTrue(target_pass.call(exported_program).modified)
        self.assertFalse(target_pass.call(exported_program).modified)
        RemoveUnusedPlaceholder().call(exported_program)

        clamps = _clamp_nodes(exported_program)
        self.assertEqual(len(clamps), 1)
        clamp = clamps[0]
        clamp_args = ClampArgs(*clamp.args, **clamp.kwargs)  # type: ignore[arg-type]

        self.assertEqual(
            clamp_args.input.target,
            torch.ops.quantized_decomposed.quantize_per_tensor.default,
        )
        self.assertEqual(clamp_args.input.meta[QPARAM_KEY], clamp.meta[QPARAM_KEY])

        self.assertIsInstance(clamp_args.min, torch.fx.Node)
        self.assertIsInstance(clamp_args.max, torch.fx.Node)
        assert isinstance(clamp_args.min, torch.fx.Node)
        assert isinstance(clamp_args.max, torch.fx.Node)
        lower = get_lifted_tensor_constant(exported_program, clamp_args.min)
        upper = get_lifted_tensor_constant(exported_program, clamp_args.max)
        self.assertIsNotNone(lower)
        self.assertIsNotNone(upper)
        assert lower is not None and upper is not None
        self.assertEqual(lower.dtype, torch.int16)
        self.assertEqual(upper.dtype, torch.int16)
        self.assertEqual(lower.item(), -5)
        self.assertEqual(upper.item(), 7)
        self.assertEqual(clamp_args.min.meta[QPARAM_KEY], clamp.meta[QPARAM_KEY])
        self.assertEqual(clamp_args.max.meta[QPARAM_KEY], clamp.meta[QPARAM_KEY])

        self.assertEqual(exported_program.graph_signature.inputs_to_buffers, {})
        check_missing_qparam(exported_program, strict=True)

    def test_full_uint8_range_removes_clamp_and_original_buffers(self) -> None:
        """Infinite bounds should collapse to the UINT8 dtype range and disappear."""
        exported_program = _fold_fake_quant(
            _IdentityTensorBoundClamp(),
            (torch.randn(2, 3),),
        )

        self.assertTrue(LegalizeQuantizedClamp().call(exported_program).modified)
        RemoveUnusedPlaceholder().call(exported_program)

        self.assertEqual(_clamp_nodes(exported_program), [])
        self.assertEqual(exported_program.graph_signature.inputs_to_buffers, {})
        check_missing_qparam(exported_program, strict=True)

    def test_scalar_overload_is_normalized_to_quantized_tensor_bounds(self) -> None:
        """Scalar literals should become UINT8 tensor constants with shared qparams."""
        exported_program = _fold_fake_quant(
            _ScalarBoundClamp(),
            (torch.randn(2, 3),),
        )

        LegalizeQuantizedClamp().call(exported_program)
        RemoveUnusedPlaceholder().call(exported_program)

        clamp = _clamp_nodes(exported_program)[0]
        self.assertEqual(clamp.target, torch.ops.aten.clamp.Tensor)
        args = ClampArgs(*clamp.args, **clamp.kwargs)  # type: ignore[arg-type]
        assert isinstance(args.min, torch.fx.Node)
        assert isinstance(args.max, torch.fx.Node)
        lower = get_lifted_tensor_constant(exported_program, args.min)
        upper = get_lifted_tensor_constant(exported_program, args.max)
        assert lower is not None and upper is not None
        self.assertEqual(lower.dtype, torch.uint8)
        self.assertEqual(upper.dtype, torch.uint8)
        self.assertEqual(lower.item(), 118)
        self.assertEqual(upper.item(), 138)
        check_missing_qparam(exported_program, strict=True)

    def test_dynamic_fp_bounds_are_rejected_instead_of_silently_mixed(self) -> None:
        """A quantized Clamp must not retain unquantized runtime bound tensors."""
        exported_program = _fold_fake_quant(
            _DynamicBoundClamp(),
            (
                torch.randn(2, 3),
                torch.tensor(-1.0),
                torch.tensor(1.0),
            ),
        )

        with self.assertRaisesRegex(NotYetSupportedError, "must be a constant"):
            LegalizeQuantizedClamp().call(exported_program)


if __name__ == "__main__":
    unittest.main()
