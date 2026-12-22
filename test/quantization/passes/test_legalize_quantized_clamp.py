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

import unittest

import numpy as np
import tico
import torch
from circle_schema import circle

from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.passes import ops
from tico.passes.decompose_fake_quantize import DecomposeFakeQuantize
from tico.passes.remove_unused_placeholder import RemoveUnusedPlaceholder
from tico.quantization.passes.fold_quant_ops import FoldQuantOps
from tico.quantization.passes.legalize_quantized_clamp import LegalizeQuantizedClamp
from tico.quantization.wrapq.utils.check_missing_qparam import check_missing_qparam
from tico.serialize.quant_param import QPARAM_KEY, QuantParam
from tico.utils.errors import NotYetSupportedError
from tico.utils.validate_args_kwargs import ClampArgs
from torch._export.utils import get_lifted_tensor_constant

from test.quantization.passes.test_quantized_clamp_export import QuantizedClampCase


class _TensorBoundClamp(torch.nn.Module):
    """Clamp between different input and output quantization domains."""

    lower: torch.Tensor
    upper: torch.Tensor

    def __init__(
        self,
        output_grid: tuple[float, int, int, int],
        input_grid: tuple[float, int, int, int] = (0.125, 0, -32768, 32767),
    ) -> None:
        super().__init__()
        self.input_grid = input_grid
        self.output_grid = output_grid
        self.register_buffer("lower", torch.tensor(-1.25))
        self.register_buffer("upper", torch.tensor(1.75))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = torch.fake_quantize_per_tensor_affine(inputs, *self.input_grid)
        outputs = torch.clamp(inputs, self.lower, self.upper)
        return torch.fake_quantize_per_tensor_affine(outputs, *self.output_grid)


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


def _fold_fake_quant(
    module: torch.nn.Module,
    args: tuple[torch.Tensor, ...],
) -> torch.export.ExportedProgram:
    """Export a module and fold its Q-DQ pairs to qparam metadata."""
    exported_program = torch.export.export(module.eval(), args)
    DecomposeFakeQuantize().call(exported_program)
    FoldQuantOps().call(exported_program)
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

    def _legalize_twice(self, program: torch.export.ExportedProgram) -> None:
        target_pass = LegalizeQuantizedClamp()
        self.assertTrue(target_pass.call(program).modified)
        nodes = tuple(program.graph.nodes)
        self.assertFalse(target_pass.call(program).modified)
        self.assertEqual(tuple(program.graph.nodes), nodes)
        RemoveUnusedPlaceholder().call(program)
        self.assertEqual(program.graph_signature.inputs_to_buffers, {})
        check_missing_qparam(program, strict=True)

    def test_uint4_requantization_and_tensor_bounds_use_uint8_storage(self) -> None:
        for lower, zp, codes in (
            (-1.25, 6, (1, 13)),
            # Round ties to even before adding the zero point.
            (-1.125, 7, (3, 14)),  # -4.5 rounds to -4
            (-1.375, 7, (1, 14)),  # -5.5 rounds to -6
        ):
            with self.subTest(lower=lower, zero_point=zp):
                module = _TensorBoundClamp(output_grid=(0.25, zp, 0, 15))
                module.lower.fill_(lower)
                ep = _fold_fake_quant(module, (torch.tensor([[-2.0, 0.0, 2.0]]),))
                self._assert_uint4_clamp(ep, zp, codes)

    def _assert_uint4_clamp(
        self, ep: torch.export.ExportedProgram, zp: int, codes: tuple[int, int]
    ) -> None:
        self._legalize_twice(ep)
        [clamp] = _clamp_nodes(ep)
        requantize, lower, upper = clamp.args
        assert isinstance(requantize, torch.fx.Node)
        assert isinstance(lower, torch.fx.Node)
        assert isinstance(upper, torch.fx.Node)
        self.assertEqual(
            requantize.target,
            torch.ops.quantized_decomposed.quantize_per_tensor.default,
        )
        self.assertEqual(requantize.args[1:], (0.25, zp, 0, 15, torch.uint8))
        self.assertEqual(requantize.meta["val"].dtype, torch.uint8)
        expected = QuantParam(dtype="uint4", scale=[0.25], zero_point=[zp])
        for node in (requantize, lower, upper, clamp):
            self.assertEqual(node.meta[QPARAM_KEY], expected)
        for bound, code in zip((lower, upper), codes):
            value = get_lifted_tensor_constant(ep, bound)
            assert value is not None
            self.assertEqual(value.dtype, torch.uint8)
            self.assertEqual(value.item(), code)

    def test_uint4_clamp_circle_export(self) -> None:
        module = _TensorBoundClamp(output_grid=(0.25, 6, 0, 15)).eval()
        x = torch.tensor([[-2.0, -0.5, 0.0, 0.75, 2.0]])
        expected = module(x).numpy()
        converted = tico.convert(module, (x,))
        document = CircleDocument.from_bytes(converted.circle_binary)
        document.verify(raise_on_error=True)
        runtime = CircleReferenceRuntime(document)
        program = runtime.program

        quantize, *comparisons = program.operators
        self.assertEqual(quantize.name, "QUANTIZE")
        self.assertCountEqual([op.name for op in comparisons], ["MINIMUM", "MAXIMUM"])
        for tensor in program.tensors:
            if tensor.index in program.inputs:
                self.assertEqual(tensor.tensor_type, circle.TensorType.TensorType.INT16)
                continue
            self.assertEqual(tensor.tensor_type, circle.TensorType.TensorType.UINT4)
            self.assertEqual(tensor.dtype, np.dtype(np.uint8))
            assert tensor.quantization is not None
            self.assertEqual(tensor.quantization.scale, (0.25,))
            self.assertEqual(tensor.quantization.zero_point, (6,))
        for op in comparisons:
            bound = program.tensor(op.inputs[1])
            np.testing.assert_array_equal(
                bound.constant, 1 if op.name == "MAXIMUM" else 13
            )

        result = runtime.run((x.numpy(),), mode=ExecutionMode.FAKE_QUANTIZE)
        np.testing.assert_array_equal(result.outputs[0], expected)

    def test_uint8_to_uint4_requantizes_with_same_scale_and_zero_point(self) -> None:
        ep = _fold_fake_quant(
            _TensorBoundClamp(
                input_grid=(0.125, 7, 0, 255), output_grid=(0.125, 7, 0, 15)
            ),
            (torch.tensor([[-0.5, 0.0, 2.0]]),),
        )
        # Both bounds cover the UINT4 range, but the input still needs requantization.
        self._legalize_twice(ep)
        self.assertEqual(_clamp_nodes(ep), [])
        [requantize] = ep.graph.output_node().all_input_nodes
        self.assertEqual(
            requantize.target,
            torch.ops.quantized_decomposed.quantize_per_tensor.default,
        )
        self.assertEqual(requantize.args[1:], (0.125, 7, 0, 15, torch.uint8))
        [source] = requantize.all_input_nodes
        self.assertEqual(source.meta[QPARAM_KEY].dtype, "uint8")
        self.assertEqual(requantize.meta[QPARAM_KEY].dtype, "uint4")

    def test_invalid_uint4_domain_is_rejected(self) -> None:
        # Subtests can reuse this graph because validation fails before any rewrite.
        ep = _fold_fake_quant(_ScalarBoundClamp(), (torch.zeros(1, 2),))
        [clamp] = _clamp_nodes(ep)
        for scale, zp, axis, error, message in (
            (0.25, -1, None, ValueError, r"outside \[0, 15\]"),
            (0.25, 16, None, ValueError, r"outside \[0, 15\]"),
            (0.0, 6, None, ValueError, "invalid scale"),
            (0.25, 6, 0, NotYetSupportedError, "per-tensor"),
        ):
            with self.subTest(scale=scale, zero_point=zp, axis=axis):
                clamp.meta[QPARAM_KEY] = QuantParam(
                    dtype="uint4",
                    scale=[scale],
                    zero_point=[zp],
                    quantized_dimension=axis,
                )
                with self.assertRaisesRegex(error, message):
                    LegalizeQuantizedClamp().call(ep)

    def test_int16_bounds_share_output_domain_and_input_is_requantized(self) -> None:
        """Finite tensor bounds should become INT16 constants in the Clamp domain."""
        exported_program = _fold_fake_quant(
            _TensorBoundClamp(output_grid=(0.25, 0, -32768, 32767)),
            (torch.randn(2, 3),),
        )

        self._legalize_twice(exported_program)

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

    def test_full_range_bounds_preserve_broadcast_shape(self) -> None:
        """Expand dimensions or rank even when all bound values are identities."""
        sample = torch.tensor([[-2.0, 0.0, 2.0]])
        for lower, upper, keep_min, keep_max in (
            ((2, 1), (2, 1), True, True),
            ((1, 1, 1), (), True, False),
            ((3,), (2, 1), False, True),
            ((1, 3), (), False, False),
        ):
            with self.subTest(lower=lower, upper=upper):
                model = QuantizedClampCase(
                    torch.full(lower, -50.0), torch.full(upper, 50.0)
                )
                program = _fold_fake_quant(model, (sample,))
                self._legalize_twice(program)

                (quantize,) = program.graph.find_nodes(
                    op="call_function",
                    target=torch.ops.quantized_decomposed.quantize_per_tensor.default,
                )
                self.assertEqual(quantize.args[1:], (0.125, 8, 0, 255, torch.uint8))
                self.assertEqual(len(program.constants), keep_min + keep_max)
                clamps = _clamp_nodes(program)
                if not (keep_min or keep_max):
                    self.assertEqual(clamps, [])
                    continue

                (clamp,) = clamps
                args = ClampArgs(*clamp.args, **clamp.kwargs)  # type: ignore[arg-type]
                self.assertIs(args.input, quantize)
                self.assertEqual(clamp.meta["val"].shape, model(sample).shape)
                for bound, keep, shape, code in (
                    (args.min, keep_min, lower, 0),
                    (args.max, keep_max, upper, 255),
                ):
                    if not keep:
                        self.assertIsNone(bound)
                        continue
                    assert isinstance(bound, torch.fx.Node)
                    self.assertEqual(bound.meta[QPARAM_KEY], quantize.meta[QPARAM_KEY])
                    value = get_lifted_tensor_constant(program, bound)
                    assert value is not None
                    expected = torch.full(shape, code, dtype=torch.uint8)
                    torch.testing.assert_close(value, expected, rtol=0, atol=0)

    def test_removed_clamp_preserves_both_requantizations(self) -> None:
        """The first UINT8 domain saturates -2 to -1 before the second Clamp."""
        sample = torch.tensor([[-2.0, 0.0, 2.0]])
        model = QuantizedClampCase(-50.0, 50.0, chain=True)
        program = _fold_fake_quant(model, (sample,))
        first_clamp, second_clamp = _clamp_nodes(program)
        source = first_clamp.args[0]
        self._legalize_twice(program)

        first, second, clamp = [
            node for node in program.graph.nodes if node.op == "call_function"
        ]
        self.assertEqual(_clamp_nodes(program), [clamp])
        self.assertIs(clamp.args[0], second)
        self.assertEqual(clamp.meta[QPARAM_KEY], second.meta[QPARAM_KEY])
        for node, parent, scale, zp, original in (
            (first, source, 0.125, 8, first_clamp),
            (second, first, 0.25, 6, second_clamp),
        ):
            self.assertEqual(
                node.target, torch.ops.quantized_decomposed.quantize_per_tensor.default
            )
            self.assertEqual(node.args, (parent, scale, zp, 0, 255, torch.uint8))
            self.assertEqual(node.meta["val"].shape, sample.shape)
            self.assertEqual(node.meta["val"].dtype, torch.uint8)
            self.assertEqual(
                node.meta["nn_module_stack"], original.meta["nn_module_stack"]
            )
            self.assertEqual(
                node.meta[QPARAM_KEY],
                QuantParam(scale=[scale], zero_point=[zp], dtype="uint8"),
            )

    def test_full_uint8_range_removes_clamp_and_original_buffers(self) -> None:
        """Infinite bounds should collapse to the UINT8 dtype range and disappear."""
        exported_program = _fold_fake_quant(
            _IdentityTensorBoundClamp(),
            (torch.randn(2, 3),),
        )

        self._legalize_twice(exported_program)

        self.assertEqual(_clamp_nodes(exported_program), [])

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
