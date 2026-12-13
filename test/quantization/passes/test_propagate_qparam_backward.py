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
import unittest
from typing import List

import torch
import torch.ao.quantization.fx._decomposed  # register `quantize_per_tensor`
from tico.passes.convert_layout_op_to_reshape import ConvertLayoutOpToReshape
from tico.quantization.passes.resolve_transport_domains import ResolveTransportDomains
from tico.quantization.passes.transport_domains import validate_transport_domains
from tico.serialize.quant_param import QPARAM_KEY, QuantParam
from tico.utils.errors import NotYetSupportedError
from tico.utils.validate_args_kwargs import (
    CatArgs,
    PermuteArgs,
    QuantizePerTensorArgs,
    ReshapeArgs,
)


class SingleOpBackwardTransportTest(unittest.TestCase):
    """
    How to use?

    Example)

    class DummyTest(SingleOpBackwardTransportTest):
        def test_pass(self):
            self.setup(DummyNet(), target_op=torch.ops.aten.reshape.default, dtype="uint8")

            inputs = [self.target.args[0]]

            self.run_test(inputs)
    """

    initialized: bool = False

    def setup(self, mod: torch.nn.Module, target_op, scale=1.0, zp=0, dtype="uint8"):
        assert hasattr(mod, "get_example_inputs")
        self.args, self.kwargs = mod.get_example_inputs()  # type: ignore[operator]
        self.scale = scale
        self.zp = zp
        self.dtype = dtype

        with torch.no_grad():
            self.ep = torch.export.export(
                mod.eval(),
                self.args,
                self.kwargs,
            )

        # This is necessary for testing Reshape on torch 2.5
        ConvertLayoutOpToReshape().call(self.ep)

        # Find target node
        target_node = None
        for node in self.ep.graph.nodes:
            if node.op != "call_function":
                continue
            if node.target == target_op:
                target_node = node
                break

        assert target_node is not None
        self.target = target_node

        # Set qparam to all input nodes
        qparam = QuantParam()
        qparam.scale = [self.scale]
        qparam.zero_point = [self.zp]
        qparam.dtype = self.dtype

        self.target.meta[QPARAM_KEY] = qparam

        self.initialized = True

    def run_test(self, inputs: List[torch.fx.Node]):
        assert self.initialized, "setup() must be called first"

        # Before pass
        for input_ in inputs:
            self.assertFalse(QPARAM_KEY in input_.meta)

        target_pass = ResolveTransportDomains()
        target_pass.call(self.ep)

        # After pass
        for input_ in inputs:
            self.assertTrue(QPARAM_KEY in input_.meta)
            self.assertTrue(input_.meta[QPARAM_KEY].scale == [self.scale])
            self.assertTrue(input_.meta[QPARAM_KEY].zero_point == [self.zp])
            self.assertTrue(input_.meta[QPARAM_KEY].dtype == self.dtype)


class ReshapeModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.ops.aten.reshape.default(x, (3, 2))

    def get_example_inputs(self):
        return (torch.randn(2, 3),), {}


class ReshapeTest(SingleOpBackwardTransportTest):
    def test_u8(self):
        self.setup(ReshapeModule(), torch.ops.aten.reshape.default, dtype="uint8")
        args = ReshapeArgs(*self.target.args)
        inputs = [args.input]
        self.run_test(inputs)

    def test_s16(self):
        self.setup(ReshapeModule(), torch.ops.aten.reshape.default, dtype="int16")
        args = ReshapeArgs(*self.target.args)
        inputs = [args.input]
        self.run_test(inputs)


class CatModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return torch.cat([x, y])

    def get_example_inputs(self):
        return (torch.randn(2, 3), torch.randn(2, 3)), {}


class CatTest(SingleOpBackwardTransportTest):
    def test_u8(self):
        self.setup(CatModule(), torch.ops.aten.cat.default, dtype="uint8")
        args = CatArgs(*self.target.args)
        inputs = args.tensors
        self.run_test(inputs)

    def test_s16(self):
        self.setup(CatModule(), torch.ops.aten.cat.default, dtype="int16")
        args = CatArgs(*self.target.args)
        inputs = args.tensors
        self.run_test(inputs)


class PermuteModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.ops.aten.permute.default(x, (0, 1))

    def get_example_inputs(self):
        return (torch.randn(2, 3),), {}


class PermuteTest(SingleOpBackwardTransportTest):
    def test_u8(self):
        self.setup(PermuteModule(), torch.ops.aten.permute.default, dtype="uint8")
        args = PermuteArgs(*self.target.args)
        inputs = [args.input]
        self.run_test(inputs)

    def test_s16(self):
        self.setup(PermuteModule(), torch.ops.aten.permute.default, dtype="int16")
        args = PermuteArgs(*self.target.args)
        inputs = [args.input]
        self.run_test(inputs)


class ExplicitQuantizeConcatModule(torch.nn.Module):
    def __init__(self, dtype=torch.uint8, view_chain=False, multiple_users=False):
        super().__init__()
        self.dtype = dtype
        self.view_chain = view_chain
        self.multiple_users = multiple_users

    def forward(self, x):
        quant_min, quant_max = (
            (0, 255) if self.dtype == torch.uint8 else (-32767, 32767)
        )
        quantized = torch.ops.quantized_decomposed.quantize_per_tensor.default(
            x, 0.125, 17, quant_min, quant_max, self.dtype
        )
        concat_input = quantized
        if self.view_chain:
            concat_input = quantized.reshape(3, 2).permute(1, 0)
        result = torch.cat((concat_input, concat_input), dim=0)
        if self.multiple_users:
            return result, quantized
        return result


class ExplicitQuantizeTransportTest(unittest.TestCase):
    """A downstream grid must never retarget an existing integer boundary."""

    def _export(self, *, view_chain=False, multiple_users=False):
        module = ExplicitQuantizeConcatModule(
            view_chain=view_chain, multiple_users=multiple_users
        )
        exported = torch.export.export(
            module.eval(), (torch.arange(6, dtype=torch.float32).reshape(2, 3),)
        )
        ConvertLayoutOpToReshape().call(exported)
        quantize = next(
            node
            for node in exported.graph.nodes
            if node.target == torch.ops.quantized_decomposed.quantize_per_tensor.default
        )
        concat = next(
            node
            for node in exported.graph.nodes
            if node.target == torch.ops.aten.cat.default
        )
        quantize.meta[QPARAM_KEY] = QuantParam(
            scale=[0.125], zero_point=[17], dtype="uint8"
        )
        concat.meta[QPARAM_KEY] = QuantParam(
            scale=[0.25], zero_point=[29], dtype="uint8"
        )
        return exported, quantize, concat

    def _assert_preserved_boundary(self, exported, quantize, concat, original_args):
        self.assertEqual(quantize.args, original_args)
        source_domain = QuantParam(scale=[0.125], zero_point=[17], dtype="uint8")
        destination = QuantParam(scale=[0.25], zero_point=[29], dtype="uint8")
        self.assertEqual(quantize.meta[QPARAM_KEY], source_domain)
        # The concat copies existing integer codes; the requested output
        # conversion belongs after it, rather than inside the original Q.
        self.assertEqual(concat.meta[QPARAM_KEY], source_domain)
        quantizes = [
            node
            for node in exported.graph.nodes
            if node.target == torch.ops.quantized_decomposed.quantize_per_tensor.default
        ]
        self.assertEqual(len(quantizes), 2)
        conversion = next(node for node in quantizes if node is not quantize)
        self.assertIs(conversion.args[0], concat)
        self.assertEqual(conversion.meta[QPARAM_KEY], destination)
        args = QuantizePerTensorArgs(*conversion.args, **conversion.kwargs)
        self.assertEqual((args.scale, args.zero_p, args.dtype), (0.25, 29, torch.uint8))
        output = next(node for node in exported.graph.nodes if node.op == "output")
        self.assertIs(output.args[0][0], conversion)
        validate_transport_domains(exported)

    def test_private_quantizer_keeps_arguments_and_rounding_grid(self):
        exported, quantize, concat = self._export()
        original_args = quantize.args
        quantize.meta["retained_metadata"] = {"value": [42]}
        ResolveTransportDomains().call(exported)
        self._assert_preserved_boundary(exported, quantize, concat, original_args)
        self.assertEqual(quantize.meta["retained_metadata"], {"value": [42]})

    def test_existing_boundary_is_preserved_through_views_and_shared_users(self):
        for view_chain in (False, True):
            for multiple_users in (False, True):
                with self.subTest(view_chain=view_chain, multiple_users=multiple_users):
                    exported, quantize, concat = self._export(
                        view_chain=view_chain, multiple_users=multiple_users
                    )
                    original_args = quantize.args
                    ResolveTransportDomains().call(exported)
                    self._assert_preserved_boundary(
                        exported, quantize, concat, original_args
                    )
                    for node in exported.graph.nodes:
                        if node.target in (
                            torch.ops.aten.reshape.default,
                            torch.ops.aten.permute.default,
                        ):
                            self.assertEqual(
                                node.meta[QPARAM_KEY], quantize.meta[QPARAM_KEY]
                            )
                    if multiple_users:
                        output = next(
                            node for node in exported.graph.nodes if node.op == "output"
                        )
                        self.assertIs(output.args[0][1], quantize)
                    graph = str(exported.graph)
                    qparams = {
                        node: copy.deepcopy(node.meta[QPARAM_KEY])
                        for node in exported.graph.nodes
                        if QPARAM_KEY in node.meta
                    }
                    ResolveTransportDomains().call(exported)
                    self.assertEqual(str(exported.graph), graph)
                    for node, qparam in qparams.items():
                        self.assertEqual(node.meta[QPARAM_KEY], qparam)

    def test_keyword_quantizer_keeps_its_original_arguments(self):
        exported, quantize, concat = self._export()
        original = QuantizePerTensorArgs(*quantize.args)
        quantize.args = (original.tensor,)
        quantize.kwargs = {
            "scale": original.scale,
            "zero_point": original.zero_p,
            "quant_min": original.quant_min,
            "quant_max": original.quant_max,
            "dtype": original.dtype,
        }
        original_kwargs = dict(quantize.kwargs)
        ResolveTransportDomains().call(exported)
        self.assertEqual(quantize.kwargs, original_kwargs)
        self._assert_preserved_boundary(exported, quantize, concat, (original.tensor,))

    def test_dtype_conversion_does_not_retarget_the_source_boundary(self):
        exported, quantize, concat = self._export()
        concat.meta[QPARAM_KEY] = QuantParam(
            scale=[0.25], zero_point=[0], dtype="int16"
        )
        original_args = quantize.args
        ResolveTransportDomains().call(exported)
        self.assertEqual(quantize.args, original_args)
        self.assertEqual(quantize.meta[QPARAM_KEY].dtype, "uint8")
        self.assertEqual(concat.meta[QPARAM_KEY].dtype, "uint8")
        output = next(node for node in exported.graph.nodes if node.op == "output")
        self.assertEqual(output.args[0][0].meta[QPARAM_KEY].dtype, "int16")
        validate_transport_domains(exported)

    def test_quantizer_argument_metadata_conflict_is_rejected(self):
        exported, quantize, _ = self._export()
        quantize.update_arg(5, torch.int16)
        original_args = quantize.args
        with self.assertRaisesRegex(NotYetSupportedError, "Transport domain.*Quantize"):
            validate_transport_domains(exported)
        self.assertEqual(quantize.args, original_args)

    def test_invalid_quantizer_domains_are_rejected_without_retargeting(self):
        invalid_qparams = (
            QuantParam(scale=None, zero_point=[17], dtype="uint8"),
            QuantParam(scale=[], zero_point=[17], dtype="uint8"),
            QuantParam(scale=[0.0], zero_point=[17], dtype="uint8"),
            QuantParam(scale=[float("nan")], zero_point=[17], dtype="uint8"),
            QuantParam(scale=[0.125, 0.5], zero_point=[17], dtype="uint8"),
            QuantParam(scale=[0.125], zero_point=None, dtype="uint8"),
            QuantParam(scale=[0.125], zero_point=[], dtype="uint8"),
            QuantParam(scale=[0.125], zero_point=[17, 31], dtype="uint8"),
            QuantParam(
                scale=[0.125], zero_point=[17], quantized_dimension=0, dtype="uint8"
            ),
            QuantParam(scale=[0.125], zero_point=[17], dtype="mxint8"),
        )
        for qparam in invalid_qparams:
            with self.subTest(qparam=qparam):
                exported, quantize, _ = self._export()
                quantize.meta[QPARAM_KEY] = copy.deepcopy(qparam)
                original_args = quantize.args
                with self.assertRaisesRegex(NotYetSupportedError, "Transport domain"):
                    validate_transport_domains(exported)
                self.assertEqual(quantize.args, original_args)

    def test_missing_concat_request_inherits_existing_quantizer_domain(self):
        exported, quantize, concat = self._export()
        del concat.meta[QPARAM_KEY]
        original_args = quantize.args
        ResolveTransportDomains().call(exported)
        self.assertEqual(quantize.args, original_args)
        self.assertEqual(concat.meta[QPARAM_KEY], quantize.meta[QPARAM_KEY])
        self.assertEqual(
            sum(
                node.target
                == torch.ops.quantized_decomposed.quantize_per_tensor.default
                for node in exported.graph.nodes
            ),
            1,
        )
        validate_transport_domains(exported)
