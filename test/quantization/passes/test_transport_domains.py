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

"""Storage-domain mapping and an independent final graph consistency check."""

from __future__ import annotations

import copy
import math
import operator
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np

import tico
import torch
import torch.ao.quantization.fx._decomposed  # register Q/DQ
from circle_schema import circle

from tico.circle import CircleDocument, extract_by_operator_indices
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.circle.runtime.errors import UnsupportedCircleOperatorError
from tico.quantization.passes.preserve_embedding_quantization import (
    EXPLICIT_EMBEDDING,
    FLOAT_EMBEDDING,
)
from tico.quantization.passes.qparam_safe_const_prop import QParamSafeConstPropPass
from tico.quantization.passes.remove_weight_dequant_op import RemoveWeightDequantOp
from tico.quantization.passes.resolve_transport_domains import ResolveTransportDomains
from tico.quantization.passes.transport_domains import (
    can_represent_domain,
    constant_tensors,
    is_transport,
    map_transport_domain,
    same_domain,
    TensorDomain,
    transport_inputs,
    validate_transport_domains,
)
from tico.serialize.circle_serializer import build_circle_model
from tico.serialize.quant_param import QPARAM_KEY, QuantParam
from tico.utils.errors import NotYetSupportedError
from tico.utils.mx.mx_ops import quantize_mx  # register MX Q/DQ
from torch.export import ExportedProgram


def _affine(scale=0.125, zero_point=128, *, axis=None):
    return QuantParam(
        dtype="uint8", scale=[scale], zero_point=[zero_point], quantized_dimension=axis
    )


def _channel():
    return QuantParam(
        dtype="uint8",
        scale=[0.5, 1.0, 2.0],
        zero_point=[0, 0, 0],
        quantized_dimension=1,
    )


def _layout(shape, target, args, kwargs=None):
    graph = torch.fx.Graph()
    source = graph.placeholder("value")
    source.meta["val"] = torch.arange(math.prod(shape), dtype=torch.float32).reshape(
        shape
    )
    node = graph.call_function(target, (source, *args), kwargs or {})
    node.meta["val"] = target(source.meta["val"], *args, **(kwargs or {}))
    graph.output(node)
    return source, node


def _validate(node):
    # The checker only reads the public ExportedProgram.graph interface.
    validate_transport_domains(
        cast(
            ExportedProgram,
            SimpleNamespace(
                graph=node.graph,
                graph_module=SimpleNamespace(graph=node.graph),
                graph_signature=SimpleNamespace(
                    inputs_to_parameters={},
                    inputs_to_buffers={},
                    inputs_to_lifted_tensor_constants={},
                ),
            ),
        )
    )


class TransportDomainMappingTest(unittest.TestCase):
    def test_exact_domain_equality_excludes_observer_statistics(self):
        lhs, rhs = _affine(), _affine()
        rhs.min, rhs.max = [-10.0], [20.0]
        self.assertTrue(same_domain(lhs, rhs))
        for name, value in (
            ("scale", [math.nextafter(0.125, math.inf)]),
            ("zero_point", [127]),
            ("dtype", "int16"),
            ("quantized_dimension", 0),
        ):
            changed = copy.deepcopy(rhs)
            setattr(changed, name, value)
            with self.subTest(field=name):
                self.assertFalse(same_domain(lhs, changed))

    def test_lossless_grid_uses_serialized_steps_and_full_code_range(self):
        wide = QuantParam(scale=[0.3], zero_point=[0], dtype="int16")
        # Although 0.9 / 0.3 == 3, code 1 loses precision after serialization.
        self.assertNotEqual(np.float32(0.9), np.float32(0.3) * np.float32(3))
        self.assertFalse(can_represent_domain(_affine(0.9), wide))
        self.assertTrue(can_represent_domain(_affine(0.6), wide))
        self.assertFalse(can_represent_domain(_affine(0.6), _affine(0.3)))

    def test_domain_snapshot_is_immutable_and_detached(self):
        qparam = _affine()
        domain = TensorDomain.from_qparam(qparam)
        qparam.scale[0] = 0.5
        self.assertEqual(domain.scale, (0.125,))
        with self.assertRaises(FrozenInstanceError):
            setattr(domain, "dtype", "int16")

    def test_per_tensor_mapping_is_pure_and_round_trips(self):
        cases = (
            (torch.ops.aten.reshape.default, ([3, 2],)),
            (torch.ops.aten.permute.default, ([1, 0],)),
            (torch.ops.aten.slice.Tensor, (1, 1, 3)),
            (torch.ops.aten.expand.default, ([4, 2, 3],)),
            (torch.ops.aten.constant_pad_nd.default, ([0, 1],)),
        )
        for target, args in cases:
            with self.subTest(target=target):
                source, node = _layout((2, 3), target, args)
                qparam = _affine()
                source.meta[QPARAM_KEY] = qparam
                before = copy.deepcopy(source.meta[QPARAM_KEY])
                self.assertTrue(is_transport(node))
                self.assertEqual(transport_inputs(node), [source])
                mapped = map_transport_domain(qparam, node)
                self.assertEqual(mapped, qparam)
                self.assertIsNot(mapped, qparam)
                self.assertEqual(
                    map_transport_domain(mapped, node, backward=True), qparam
                )
                assert mapped.scale is not None
                mapped.scale[0] = 0.25
                self.assertEqual(source.meta[QPARAM_KEY], before)
                self.assertNotIn(QPARAM_KEY, node.meta)

    def test_channel_permutation_preserves_element_grid_numerically(self):
        source, node = _layout((2, 3), torch.ops.aten.permute.default, ([1, 0],))
        qparam = _channel()
        mapped = map_transport_domain(qparam, node)
        self.assertEqual(mapped.quantized_dimension, 0)
        codes = torch.tensor([[1, 2, 3], [4, 5, 6]])
        real = codes * torch.tensor([0.5, 1.0, 2.0]).reshape(1, 3)
        represented = codes.permute(1, 0) * torch.tensor(mapped.scale).reshape(3, 1)
        torch.testing.assert_close(represented, real.permute(1, 0), rtol=0, atol=0)
        self.assertEqual(map_transport_domain(mapped, node, backward=True), qparam)
        self.assertEqual(source.meta["val"].shape, (2, 3))

    def test_channel_reshape_requires_same_channel_partition(self):
        _, safe = _layout((2, 3, 4), torch.ops.aten.reshape.default, ([1, 2, 3, 4],))
        mapped = map_transport_domain(_channel(), safe)
        self.assertEqual(mapped.quantized_dimension, 2)
        self.assertEqual(map_transport_domain(mapped, safe, backward=True), _channel())
        _, regroup = _layout((2, 3, 4), torch.ops.aten.reshape.default, ([3, 8],))
        with self.assertRaisesRegex(NotYetSupportedError, "channel partition"):
            map_transport_domain(_channel(), regroup)

    def test_channel_expand_maps_axis_without_expanding_scale_vector(self):
        _, node = _layout((2, 3), torch.ops.aten.expand.default, ([4, 2, 3],))
        self.assertEqual(map_transport_domain(_channel(), node).quantized_dimension, 2)
        _, changed = _layout((2, 1), torch.ops.aten.expand.default, ([2, 3],))
        with self.assertRaisesRegex(NotYetSupportedError, "new scale vector"):
            map_transport_domain(_affine(axis=1), changed)

    def test_channel_slice_and_padding_require_unchanged_vector(self):
        for target, args, error in (
            (torch.ops.aten.slice.Tensor, (1, 1, 3), "scale-vector slicing"),
            (torch.ops.aten.constant_pad_nd.default, ([1, 0],), "new scale vector"),
        ):
            with self.subTest(target=target):
                _, node = _layout((2, 3), target, args)
                with self.assertRaisesRegex(NotYetSupportedError, error):
                    map_transport_domain(_channel(), node)
        _, nonchannel = _layout((2, 3), torch.ops.aten.slice.Tensor, (0, 0, 1))
        self.assertEqual(map_transport_domain(_channel(), nonchannel), _channel())

    def test_nonzero_padding_is_not_treated_as_a_zero_transport(self):
        _, node = _layout((2, 3), torch.ops.aten.constant_pad_nd.default, ([1, 0], 1))
        with self.assertRaisesRegex(NotYetSupportedError, "zero padding"):
            map_transport_domain(_affine(), node)

    def test_invalid_affine_domains_are_rejected(self):
        _, node = _layout((2, 3), torch.ops.aten.reshape.default, ([3, 2],))
        for qparam in (
            _affine(0),
            _affine(-1),
            _affine(float("inf")),
            _affine(float("nan")),
            QuantParam(dtype="uint8", scale=[0.125], zero_point=None),
            _affine(axis=2),
            _affine(zero_point=256),
            QuantParam(dtype="float32", scale=[0.125], zero_point=[0]),
            _channel(),
        ):
            # _channel is valid for this input; use a mismatched vector extent.
            if qparam == _channel():
                qparam.scale = [0.5, 1.0]
                qparam.zero_point = [0, 0]
            with self.subTest(qparam=qparam):
                with self.assertRaises(NotYetSupportedError):
                    map_transport_domain(qparam, node)

    def test_mx_remaps_axis_and_rejects_regrouping(self):
        _, node = _layout((2, 64), torch.ops.aten.permute.default, ([1, 0],))
        qparam = QuantParam(dtype="mxint8", quantized_dimension=-1)
        mapped = map_transport_domain(qparam, node)
        self.assertEqual(mapped.quantized_dimension, 0)
        self.assertEqual(
            map_transport_domain(mapped, node, backward=True).quantized_dimension, 1
        )
        _, regroup = _layout((4, 8), torch.ops.aten.reshape.default, ([2, 16],))
        with self.assertRaisesRegex(NotYetSupportedError, "changes the groups"):
            map_transport_domain(qparam, regroup)

    def test_concat_connections_retain_repeated_operands(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("value")
        source.meta["val"] = torch.zeros(2, 3)
        cat = graph.call_function(torch.ops.aten.cat.default, ([source, source], 0))
        cat.meta["val"] = torch.zeros(4, 3)
        self.assertEqual(transport_inputs(cat), [source, source])
        self.assertEqual(map_transport_domain(_channel(), cat), _channel())
        cat.args = ([source, source], 1)
        cat.meta["val"] = torch.zeros(2, 6)
        with self.assertRaisesRegex(NotYetSupportedError, "new scale vector"):
            map_transport_domain(_channel(), cat)

    def test_split_result_uses_tensor_source_not_tuple_container(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("value")
        source.meta["val"] = torch.zeros(2, 3)
        split = graph.call_function(
            torch.ops.aten.split_with_sizes.default, (source, [1, 2], 1)
        )
        output = graph.call_function(operator.getitem, (split, -1))
        output.meta["val"] = torch.zeros(2, 2)
        self.assertFalse(is_transport(split))
        self.assertEqual(transport_inputs(output), [source])
        self.assertEqual(map_transport_domain(_affine(), output), _affine())
        with self.assertRaisesRegex(NotYetSupportedError, "per-channel split"):
            map_transport_domain(_channel(), output)
        output.args = (split, 2)
        with self.assertRaisesRegex(NotYetSupportedError, "valid static slot"):
            map_transport_domain(_affine(), output)
        arithmetic = graph.call_function(torch.ops.aten.add.Tensor, (source, source))
        self.assertFalse(is_transport(arithmetic))
        self.assertEqual(transport_inputs(arithmetic), [])


class TransportDomainValidationTest(unittest.TestCase):
    def test_validates_exact_domains_read_only_and_skips_float(self):
        source, node = _layout((2, 3), torch.ops.aten.reshape.default, ([3, 2],))
        _validate(node)
        source.meta[QPARAM_KEY], node.meta[QPARAM_KEY] = _affine(), _affine()
        node.meta[QPARAM_KEY].min = [-10.0]
        before = (
            str(node.graph),
            copy.deepcopy(source.meta[QPARAM_KEY]),
            copy.deepcopy(node.meta[QPARAM_KEY]),
        )
        _validate(node)
        _validate(node)
        self.assertEqual(
            before, (str(node.graph), source.meta[QPARAM_KEY], node.meta[QPARAM_KEY])
        )
        self._assert_constant_storage_is_authoritative()

    def _assert_constant_storage_is_authoritative(self):
        class Carriers(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.parameter = torch.nn.Parameter(torch.ones(2, 2))
                self.register_buffer("persistent", torch.zeros(2, 2))
                self.register_buffer(
                    "transient",
                    torch.tensor([1, 2], dtype=torch.uint8),
                    persistent=False,
                )

            def forward(self, value):
                literal = torch.tensor([-1, 2], dtype=torch.int8)
                return self.parameter, self.persistent, self.transient, literal, value

        exported = torch.export.export(Carriers().eval(), (torch.zeros(1),))
        tensors = constant_tensors(exported)
        self.assertEqual(len(tensors), 4)
        signature = exported.graph_signature
        targets = {
            **signature.inputs_to_parameters,
            **signature.inputs_to_buffers,
            **signature.inputs_to_lifted_tensor_constants,
        }
        for node, value in tensors.items():
            target = targets[node.name]
            actual = (
                exported.state_dict[target]
                if target in exported.state_dict
                else exported.constants[target]
            )
            self.assertIs(value, actual)
            self.assertNotIn(node.name, signature.user_inputs)
        parameter = next(
            node for node in tensors if node.name in signature.inputs_to_parameters
        )
        parameter.meta[QPARAM_KEY] = QuantParam(
            dtype="int16", scale=[1.0], zero_point=[0]
        )
        with self.assertRaisesRegex(NotYetSupportedError, "constant storage dtype"):
            validate_transport_domains(exported)
        del parameter.meta[QPARAM_KEY]
        for node, value in tensors.items():
            if value.dtype in (torch.uint8, torch.int8):
                node.meta[QPARAM_KEY] = QuantParam(
                    dtype="uint4" if value.dtype == torch.uint8 else "int4",
                    scale=[1.0],
                    zero_point=[0],
                )
        validate_transport_domains(exported)

    def test_same_dtype_different_scale_is_a_final_edge_error(self):
        source, node = _layout((1, 4), torch.ops.aten.reshape.default, ([2, 2],))
        source.meta[QPARAM_KEY], node.meta[QPARAM_KEY] = _affine(0.5), _affine(0.125)
        with self.assertRaisesRegex(
            NotYetSupportedError, "incompatible edge value -> reshape"
        ):
            _validate(node)

    def test_partial_annotation_and_protected_float_cannot_assert_a_grid(self):
        for input_domain, output_domain, protected in (
            (_affine(), None, False),
            (None, _affine(), False),
            (_affine(), _affine(), True),
        ):
            with self.subTest(
                input=input_domain, output=output_domain, protected=protected
            ):
                source, node = _layout(
                    (2, 3), torch.ops.aten.reshape.default, ([3, 2],)
                )
                if input_domain:
                    source.meta[QPARAM_KEY] = input_domain
                if output_domain:
                    node.meta[QPARAM_KEY] = output_domain
                if protected:
                    source.meta[FLOAT_EMBEDDING] = True
                with self.assertRaisesRegex(
                    NotYetSupportedError, "incomplete or protected-float"
                ):
                    _validate(node)

    def test_concat_checks_every_input_connection(self):
        graph = torch.fx.Graph()
        sources = [graph.placeholder("lhs"), graph.placeholder("rhs")]
        for source in sources:
            source.meta["val"] = torch.zeros(1, 3)
            source.meta[QPARAM_KEY] = _affine()
        cat = graph.call_function(
            torch.ops.aten.cat.default, ([*sources, sources[0]], 0)
        )
        cat.meta["val"], cat.meta[QPARAM_KEY] = torch.zeros(3, 3), _affine()
        graph.output(cat)
        _validate(cat)
        sources[1].meta[QPARAM_KEY].zero_point = [127]
        with self.assertRaisesRegex(
            NotYetSupportedError, "incompatible edge rhs -> cat"
        ):
            _validate(cat)

    def test_validates_channel_permutation_instead_of_copying_axis(self):
        source, node = _layout((2, 3), torch.ops.aten.permute.default, ([1, 0],))
        source.meta[QPARAM_KEY] = _channel()
        node.meta[QPARAM_KEY] = map_transport_domain(_channel(), node)
        _validate(node)
        node.meta[QPARAM_KEY].quantized_dimension = 1
        with self.assertRaisesRegex(NotYetSupportedError, "channel extent"):
            _validate(node)

    def _quantize(self, *, minimum=0, maximum=255, dtype=torch.uint8, kwargs=False):
        graph = torch.fx.Graph()
        source = graph.placeholder("value")
        source.meta["val"] = torch.zeros(1, 4)
        target = torch.ops.quantized_decomposed.quantize_per_tensor.default
        if kwargs:
            node = graph.call_function(
                target,
                (),
                {
                    "input": source,
                    "scale": 0.125,
                    "zero_point": 128,
                    "quant_min": minimum,
                    "quant_max": maximum,
                    "dtype": dtype,
                },
            )
        else:
            node = graph.call_function(
                target, (source, 0.125, 128, minimum, maximum, dtype)
            )
        node.meta["val"] = torch.zeros(1, 4, dtype=dtype)
        node.meta[QPARAM_KEY] = _affine()
        graph.output(node)
        return node

    def test_quantize_arguments_and_output_metadata_must_agree(self):
        for kwargs in (False, True):
            node = self._quantize(kwargs=kwargs)
            _validate(node)
            node.meta[QPARAM_KEY].scale = [0.25]
            with self.assertRaisesRegex(
                NotYetSupportedError, "Quantize arguments disagree"
            ):
                _validate(node)
        node = self._quantize()
        del node.meta[QPARAM_KEY]
        with self.assertRaisesRegex(
            NotYetSupportedError, "no destination storage domain"
        ):
            _validate(node)
        node = self._quantize(dtype=torch.int16)
        with self.assertRaisesRegex(
            NotYetSupportedError, "dtype disagrees with its range"
        ):
            _validate(node)

        class Boundary(torch.nn.Module):
            def __init__(self, dtype):
                super().__init__()
                self.dtype = dtype

            def forward(self, value):
                codes = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                    value, 0.125, 128, 0, 255, self.dtype
                )
                return torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                    codes, 0.125, 128, 0, 255, self.dtype
                )

        # A folded Q disappears before final validation. Reject invalid args
        # while that evidence still exists, including already annotated Q.
        for dtype, negative_scale, message in (
            (torch.int16, False, "storage dtype disagrees with its range"),
            (torch.uint8, True, "affine"),
        ):
            for preannotated in (False, True):
                with self.subTest(
                    dtype=dtype,
                    negative_scale=negative_scale,
                    preannotated=preannotated,
                ):
                    exported = torch.export.export(
                        Boundary(dtype).eval(), (torch.zeros(1, 4),)
                    )
                    for boundary in exported.graph.nodes:
                        if boundary.target not in {
                            torch.ops.quantized_decomposed.quantize_per_tensor.default,
                            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
                        }:
                            continue
                        if negative_scale:
                            args = list(boundary.args)
                            args[1] = -0.125
                            boundary.args = tuple(args)
                        if (
                            preannotated
                            and boundary.target
                            == torch.ops.quantized_decomposed.quantize_per_tensor.default
                        ):
                            boundary.meta[QPARAM_KEY] = _affine()
                    with self.assertRaisesRegex(NotYetSupportedError, message):
                        ResolveTransportDomains().call(exported)
                    self.assertTrue(
                        any(
                            boundary.target
                            == torch.ops.quantized_decomposed.quantize_per_tensor.default
                            for boundary in exported.graph.nodes
                        )
                    )
                    source = next(
                        boundary
                        for boundary in exported.graph.nodes
                        if boundary.op == "placeholder"
                    )
                    self.assertNotIn(QPARAM_KEY, source.meta)

    def test_narrow_range_obligation_is_preserved_not_encoded_as_grid_equality(self):
        node = self._quantize(minimum=-32767, maximum=32767, dtype=torch.int16)
        args = list(node.args)
        args[2] = 0
        node.args = tuple(args)
        node.meta[QPARAM_KEY] = QuantParam(dtype="int16", scale=[0.125], zero_point=[0])
        node.meta["_preserve_affine_clipping"] = True
        before = dict(node.meta), tuple(node.args)
        _validate(node)
        self.assertEqual(before, (dict(node.meta), tuple(node.args)))
        del node.meta["_preserve_affine_clipping"]
        with self.assertRaisesRegex(
            NotYetSupportedError, "lacks its clipping obligation"
        ):
            _validate(node)
        source = node.args[0]
        assert isinstance(source, torch.fx.Node)
        source.meta["_embedding_range_clamp_"] = True
        _validate(node)

    def test_unlowered_tensor_and_channel_quantizers_are_explicit_errors(self):
        node = self._quantize()
        node.target = torch.ops.quantized_decomposed.quantize_per_tensor.tensor
        source = node.args[0]
        with node.graph.inserting_before(node):
            scale = node.graph.call_function(torch.ops.aten.mean.default, (source,))
        args = list(node.args)
        args[1] = scale
        node.args = tuple(args)
        with self.assertRaisesRegex(NotYetSupportedError, "valid affine grid"):
            _validate(node)
        node.target = torch.ops.quantized_decomposed.quantize_per_channel.default
        with self.assertRaisesRegex(NotYetSupportedError, "no final Circle lowering"):
            _validate(node)

    def test_mx_quantize_requires_matching_format_and_axis(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("value")
        source.meta["val"] = torch.zeros(2, 64)
        node = graph.call_function(
            torch.ops.circle_custom.quantize_mx.default, (source, "int8", -1)
        )
        node.meta["val"] = torch.zeros(2, 64)
        node.meta[QPARAM_KEY] = QuantParam(dtype="mxint8", quantized_dimension=1)
        graph.output(node)
        _validate(node)
        node.meta[QPARAM_KEY].quantized_dimension = 0
        with self.assertRaisesRegex(
            NotYetSupportedError, "Quantize arguments disagree"
        ):
            _validate(node)


class TransportResolverSemanticsTest(unittest.TestCase):
    def test_protected_float_concat_materializes_before_neg_fallback(self):
        class ProtectedConcat(torch.nn.Module):
            def forward(self, value, protected):
                codes = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                    value, 0.125, 0, -32768, 32767, torch.int16
                )
                source = torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                    codes, 0.125, 0, -32768, 32767, torch.int16
                )
                negative = -torch.cat((source, protected), dim=0)
                output_codes = (
                    torch.ops.quantized_decomposed.quantize_per_tensor.default(
                        negative.reshape(4, 2), 0.5, 128, 0, 255, torch.uint8
                    )
                )
                requested = (
                    torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                        output_codes, 0.5, 128, 0, 255, torch.uint8
                    )
                )
                return negative, requested, protected

        sample = torch.tensor([[0.625, 1.625, -0.625, -1.625]])
        exported = torch.export.export(ProtectedConcat().eval(), (sample, sample))
        protected = next(
            node
            for node in exported.graph.nodes
            if node.op == "placeholder" and node.name == "protected"
        )
        protected.meta[FLOAT_EMBEDDING] = True
        resolver = ResolveTransportDomains()
        with exported.graph_module._set_replace_hook(
            exported.graph_signature.get_replace_hook()
        ):
            resolver.call(exported)
            self.assertFalse(resolver.call(exported).modified)
        self.assertNotIn(QPARAM_KEY, protected.meta)
        self.assertTrue(protected.meta[FLOAT_EMBEDDING])
        negative = next(
            node
            for node in exported.graph.nodes
            if node.target == torch.ops.aten.neg.default
        )
        self.assertEqual(
            negative.meta[QPARAM_KEY],
            QuantParam(dtype="int16", scale=[0.125], zero_point=[0]),
        )
        conversions = [
            node
            for node in exported.graph.nodes
            if node.target == torch.ops.quantized_decomposed.quantize_per_tensor.default
        ]
        materialized = next(node for node in conversions if node.args[0] is protected)
        self.assertEqual(materialized.args[1:3], (0.125, 0))
        self.assertNotIn(FLOAT_EMBEDDING, materialized.meta)
        validate_transport_domains(exported)
        runtime = CircleReferenceRuntime(CircleDocument(build_circle_model(exported)))
        outputs = runtime.run(
            [sample.numpy(), sample.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
        ).outputs
        np.testing.assert_array_equal(
            outputs[0], np.array([[-0.625, -1.625, 0.625, 1.625]] * 2, np.float32)
        )
        np.testing.assert_array_equal(
            outputs[1], np.array([[-0.5, -1.5], [0.5, 1.5]] * 2, np.float32)
        )
        np.testing.assert_array_equal(outputs[2], sample.numpy())

    def test_shared_neg_fallback_chain_resolver_replay_is_idempotent(self):
        class FallbackChain(torch.nn.Module):
            def forward(self, value):
                codes = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                    value, 0.125, 0, -32768, 32767, torch.int16
                )
                source = torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                    codes, 0.125, 0, -32768, 32767, torch.int16
                )
                first = -source.reshape(4)
                second = -first.reshape(2, 2)
                negative = -second.reshape(4)
                requested_codes = (
                    torch.ops.quantized_decomposed.quantize_per_tensor.default(
                        negative.reshape(2, 2), 0.5, 128, 0, 255, torch.uint8
                    )
                )
                requested = (
                    torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                        requested_codes, 0.5, 128, 0, 255, torch.uint8
                    )
                )
                return negative, requested

        exported = torch.export.export(
            FallbackChain().eval(), (torch.tensor([[0.625, 1.625, -0.625, -1.625]]),)
        )
        resolver = ResolveTransportDomains()
        with exported.graph_module._set_replace_hook(
            exported.graph_signature.get_replace_hook()
        ):
            self.assertTrue(resolver.call(exported).modified)
            validate_transport_domains(exported)
            source_domain = QuantParam(dtype="int16", scale=[0.125], zero_point=[0])
            source = next(
                node for node in exported.graph.nodes if node.op == "placeholder"
            )
            self.assertEqual(source.meta[QPARAM_KEY], source_domain)
            negatives = [
                node
                for node in exported.graph.nodes
                if node.target == torch.ops.aten.neg.default
            ]
            self.assertEqual(len(negatives), 3)
            for node in negatives:
                self.assertEqual(node.meta[QPARAM_KEY], source_domain)
            outputs = list(exported.graph.nodes)[-1].args[0]
            self.assertIs(outputs[0], negatives[-1])
            self.assertEqual(outputs[1].meta[QPARAM_KEY], _affine(0.5, 128))
            quantizers = [
                node
                for node in exported.graph.nodes
                if node.target
                == torch.ops.quantized_decomposed.quantize_per_tensor.default
            ]
            self.assertEqual(len(quantizers), 1)
            self.assertIs(outputs[1], quantizers[0])
            snapshot = str(exported.graph), copy.deepcopy(
                {node.name: node.meta.get(QPARAM_KEY) for node in exported.graph.nodes}
            )
            for _ in range(3):
                self.assertFalse(resolver.call(exported).modified)
                validate_transport_domains(exported)
                self.assertEqual(
                    (
                        str(exported.graph),
                        {
                            node.name: node.meta.get(QPARAM_KEY)
                            for node in exported.graph.nodes
                        },
                    ),
                    snapshot,
                )

    def test_explicit_neg_output_domain_remains_authoritative_in_resolver(self):
        class ExplicitNeg(torch.nn.Module):
            def __init__(self, direct_request):
                super().__init__()
                self.direct_request = direct_request

            def forward(self, value):
                codes = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                    value, 0.125, 0, -32768, 32767, torch.int16
                )
                source = torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                    codes, 0.125, 0, -32768, 32767, torch.int16
                )
                negative = -source.reshape(4)
                if self.direct_request:
                    output_codes = (
                        torch.ops.quantized_decomposed.quantize_per_tensor.default(
                            negative, 0.25, 0, -32768, 32767, torch.int16
                        )
                    )
                    negative = (
                        torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                            output_codes, 0.25, 0, -32768, 32767, torch.int16
                        )
                    )
                requested_codes = (
                    torch.ops.quantized_decomposed.quantize_per_tensor.default(
                        negative.reshape(2, 2), 0.5, 128, 0, 255, torch.uint8
                    )
                )
                requested = (
                    torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                        requested_codes, 0.5, 128, 0, 255, torch.uint8
                    )
                )
                return negative, requested

        domain = QuantParam(dtype="int16", scale=[0.25], zero_point=[0])
        for direct_request in (False, True):
            with self.subTest(direct_request=direct_request):
                exported = torch.export.export(
                    ExplicitNeg(direct_request).eval(), (torch.zeros(1, 4),)
                )
                negative = next(
                    node
                    for node in exported.graph.nodes
                    if node.target == torch.ops.aten.neg.default
                )
                if not direct_request:
                    negative.meta[QPARAM_KEY] = copy.deepcopy(domain)
                resolver = ResolveTransportDomains()
                with exported.graph_module._set_replace_hook(
                    exported.graph_signature.get_replace_hook()
                ):
                    resolver.call(exported)
                    validate_transport_domains(exported)
                    self.assertEqual(negative.meta[QPARAM_KEY], domain)
                    outputs = list(exported.graph.nodes)[-1].args[0]
                    self.assertIs(outputs[0], negative)
                    self.assertEqual(outputs[1].meta[QPARAM_KEY], _affine(0.5, 128))
                    self.assertFalse(resolver.call(exported).modified)
                    self.assertEqual(negative.meta[QPARAM_KEY], domain)

    def test_integer_scale_is_normalized_for_inserted_conversion_serialization(self):
        class ConcatCodes(torch.nn.Module):
            def forward(self, value):
                codes = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                    value, 0.125, 17, 0, 255, torch.uint8
                )
                return torch.cat((codes, codes), dim=0)

        exported = torch.export.export(
            ConcatCodes().eval(), (torch.tensor([[0.625, 1.625]]),)
        )
        quantize_target = torch.ops.quantized_decomposed.quantize_per_tensor.default
        source = next(
            node for node in exported.graph.nodes if node.target == quantize_target
        )
        concat = next(
            node
            for node in exported.graph.nodes
            if node.target == torch.ops.aten.cat.default
        )
        source.meta[QPARAM_KEY] = _affine(0.125, 17)
        concat.meta[QPARAM_KEY] = _affine(1, 29)
        with exported.graph_module._set_replace_hook(
            exported.graph_signature.get_replace_hook()
        ):
            ResolveTransportDomains().call(exported)
        validate_transport_domains(exported)
        document = CircleDocument(build_circle_model(exported))
        quantizers = [
            node for node in exported.graph.nodes if node.target == quantize_target
        ]
        self.assertEqual(len(quantizers), 2)
        conversion = next(node for node in quantizers if node is not source)
        self.assertIs(conversion.args[0], concat)
        self.assertIs(type(conversion.args[1]), float)
        self.assertEqual(conversion.args[1:3], (1.0, 29))
        self.assertEqual(conversion.meta[QPARAM_KEY], _affine(1, 29))
        self.assertEqual(source.args[1:3], (0.125, 17))
        self.assertEqual(source.meta[QPARAM_KEY], _affine(0.125, 17))
        self.assertEqual(concat.meta[QPARAM_KEY], _affine(0.125, 17))

        document.verify(raise_on_error=True)
        runtime = CircleReferenceRuntime(document)
        self.assertEqual(
            [op.name for op in runtime.program.operators],
            ["QUANTIZE", "CONCATENATION", "QUANTIZE"],
        )
        source_tensor = runtime.program.tensor(runtime.program.operators[0].outputs[0])
        output_tensor = runtime.program.tensor(runtime.program.outputs[0])
        assert source_tensor.quantization is not None
        assert output_tensor.quantization is not None
        self.assertEqual(source_tensor.quantization.scale, (0.125,))
        self.assertEqual(source_tensor.quantization.zero_point, (17,))
        self.assertEqual(output_tensor.quantization.scale, (1.0,))
        self.assertEqual(output_tensor.quantization.zero_point, (29,))
        result = runtime.run(
            [np.array([[0.625, 1.625]], dtype=np.float32)],
            mode=ExecutionMode.FAKE_QUANTIZE,
        ).outputs[0]
        np.testing.assert_array_equal(result, np.array([[1.0, 2.0], [1.0, 2.0]]))

    def test_dequantize_out_dtype_cannot_be_silently_discarded(self):
        class HalfDequantize(torch.nn.Module):
            def forward(self, value):
                codes = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                    value, 0.125, 128, 0, 255, torch.uint8
                )
                return torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                    codes, 0.125, 128, 0, 255, torch.uint8, out_dtype=torch.float16
                )

        exported = torch.export.export(HalfDequantize().eval(), (torch.zeros(1, 4),))
        before = str(exported.graph)
        RemoveWeightDequantOp().call(exported)
        self.assertEqual(str(exported.graph), before)
        with self.assertRaisesRegex(NotYetSupportedError, "out_dtype"):
            ResolveTransportDomains().call(exported)
        self._assert_weight_eligibility_and_protected_replay()

    def _assert_weight_eligibility_and_protected_replay(self):
        class InputDequantize(torch.nn.Module):
            def forward(self, codes):
                return torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                    codes, 0.125, 128, 0, 255, torch.uint8, out_dtype=torch.float16
                )

        dynamic = torch.export.export(
            InputDequantize().eval(), (torch.tensor([128, 130], dtype=torch.uint8),)
        )
        before = str(dynamic.graph)
        self.assertFalse(RemoveWeightDequantOp().call(dynamic).modified)
        self.assertEqual(str(dynamic.graph), before)
        self.assertTrue(
            all(QPARAM_KEY not in node.meta for node in dynamic.graph.nodes)
        )

        class ProtectedEmbedding(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "codes", torch.tensor([[128, 130], [132, 134]], dtype=torch.uint8)
                )

            def forward(self):
                table = torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                    self.codes, 0.125, 128, 0, 255, torch.uint8
                )
                return torch.nn.functional.embedding(torch.tensor([0, 1]), table)

        protected = torch.export.export(ProtectedEmbedding().eval(), ())
        dq = next(
            node
            for node in protected.graph.nodes
            if node.target
            == torch.ops.quantized_decomposed.dequantize_per_tensor.default
        )
        embedding = next(
            node
            for node in protected.graph.nodes
            if node.target == torch.ops.aten.embedding.default
        )
        dq.meta[EXPLICIT_EMBEDDING] = True
        embedding.meta[EXPLICIT_EMBEDDING] = True
        dq.kwargs = {**dq.kwargs, "out_dtype": None}
        source = dq.args[0]
        assert isinstance(source, torch.fx.Node)
        source.meta["val"] = torch.empty_like(source.meta["val"], dtype=torch.float32)
        discover = RemoveWeightDequantOp()
        with protected.graph_module._set_replace_hook(
            protected.graph_signature.get_replace_hook()
        ):
            self.assertTrue(discover.call(protected).modified)
            self.assertFalse(discover.call(protected).modified)
        self.assertIn(dq, list(protected.graph.nodes))
        torch.testing.assert_close(
            protected.module()(),
            torch.tensor([[0.0, 0.25], [0.5, 0.75]]),
            rtol=0,
            atol=0,
        )
        validate_transport_domains(protected)
        self.assertEqual(source.meta[QPARAM_KEY].dtype, "uint8")
        dq.kwargs = {**dq.kwargs, "out_dtype": torch.float16}
        with self.assertRaisesRegex(NotYetSupportedError, "out_dtype"):
            discover.call(protected)
        dq.kwargs = {**dq.kwargs, "out_dtype": None}
        args = list(dq.args)
        args[5] = torch.int16
        dq.args = tuple(args)
        with self.assertRaisesRegex(RuntimeError, "declares storage dtype"):
            discover.call(protected)

    def test_incompatible_unanchored_descendant_requests_are_ambiguous(self):
        class Branches(torch.nn.Module):
            def forward(self, value):
                lhs = value.reshape(2, 2)
                rhs = value.permute(1, 0)
                lhs_codes = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                    lhs, 0.125, 128, 0, 255, torch.uint8
                )
                rhs_codes = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                    rhs, 0.5, 128, 0, 255, torch.uint8
                )
                return (
                    torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                        lhs_codes, 0.125, 128, 0, 255, torch.uint8
                    ),
                    torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                        rhs_codes, 0.5, 128, 0, 255, torch.uint8
                    ),
                )

        exported = torch.export.export(Branches().eval(), (torch.zeros(1, 4),))
        with self.assertRaisesRegex(
            NotYetSupportedError, "Ambiguous transport source.*incompatible unanchored"
        ):
            ResolveTransportDomains().call(exported)

    def test_schema_kwargs_qdq_keep_actual_and_requested_grids(self):
        class Boundaries(torch.nn.Module):
            def forward(self, value):
                source_codes = (
                    torch.ops.quantized_decomposed.quantize_per_tensor.default(
                        value, 0.125, 128, 0, 255, torch.uint8
                    )
                )
                source = torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                    source_codes, 0.125, 128, 0, 255, torch.uint8
                )
                destination_codes = (
                    torch.ops.quantized_decomposed.quantize_per_tensor.default(
                        source.reshape(2, 2), 0.5, 2, 0, 255, torch.uint8
                    )
                )
                return torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                    destination_codes, 0.5, 2, 0, 255, torch.uint8
                )

        exported = torch.export.export(Boundaries().eval(), (torch.zeros(1, 4),))
        for node in exported.graph.nodes:
            schema = getattr(node.target, "_schema", None)
            if schema is None or schema.name not in {
                "quantized_decomposed::quantize_per_tensor",
                "quantized_decomposed::dequantize_per_tensor",
            }:
                continue
            kwargs = dict(node.kwargs)
            kwargs.update(
                (schema.arguments[index].name, argument)
                for index, argument in enumerate(node.args)
            )
            node.args, node.kwargs = (), kwargs
        resolver = ResolveTransportDomains()
        self.assertTrue(resolver.call(exported).modified)
        validate_transport_domains(exported)
        source = next(node for node in exported.graph.nodes if node.op == "placeholder")
        reshape = next(
            node
            for node in exported.graph.nodes
            if node.target == torch.ops.aten.reshape.default
        )
        quantizers = [
            node
            for node in exported.graph.nodes
            if node.target == torch.ops.quantized_decomposed.quantize_per_tensor.default
        ]
        self.assertEqual(len(quantizers), 1)
        self.assertEqual(source.meta[QPARAM_KEY], _affine())
        self.assertEqual(reshape.meta[QPARAM_KEY], _affine())
        self.assertEqual(quantizers[0].meta[QPARAM_KEY], _affine(0.5, 2))
        self.assertEqual(quantizers[0].kwargs["scale"], 0.5)
        self.assertEqual(quantizers[0].kwargs["zero_point"], 2)
        self.assertIs(quantizers[0].kwargs["input"], reshape)
        self.assertFalse(
            any(
                node.target
                == torch.ops.quantized_decomposed.dequantize_per_tensor.default
                for node in exported.graph.nodes
            )
        )
        self.assertFalse(resolver.call(exported).modified)
        self._assert_constant_weight_boundaries()

    def _assert_constant_weight_boundaries(self):
        # Constant materialization may remap a scale vector, but must not erase
        # the downstream affine request while its source DQ is unresolved.
        class ConstantGrid(torch.nn.Module):
            def __init__(self, permute):
                super().__init__()
                self.permute = permute
                self.register_buffer(
                    "codes",
                    torch.tensor([[1, 2, 3], [64, 128, 255]], dtype=torch.uint8),
                )
                self.register_buffer("scales", torch.tensor([0.5, 1.0]))
                self.register_buffer("zeros", torch.tensor([0, 0], dtype=torch.int64))

            def forward(self):
                weight = torch.ops.quantized_decomposed.dequantize_per_channel.default(
                    self.codes, self.scales, self.zeros, 0, 0, 255, torch.uint8
                )
                value = weight.permute(1, 0) if self.permute else weight
                return torch.fake_quantize_per_tensor_affine(value, 0.125, 128, 0, 255)

        unrounded = np.array([[0.5, 1.0, 1.5], [64.0, 128.0, 255.0]])
        expected_codes = np.clip(np.rint(unrounded / 0.125) + 128, 0, 255).astype(
            np.uint8
        )
        expected_real = (expected_codes.astype(np.float32) - 128) * 0.125
        for permute in (False, True):
            for optimize in (False, True):
                with self.subTest(constant_permute=permute, optimize=optimize):
                    model = ConstantGrid(permute).eval()
                    converted = tico.convert(
                        model,
                        (),
                        config=tico.CompileConfigV1(circle_optimize=optimize),
                    )
                    with tempfile.TemporaryDirectory() as directory:
                        path = Path(directory) / "constant_grid.circle"
                        converted.save(path)
                        document = CircleDocument.load(path)
                        document.verify(raise_on_error=True)
                        runtime = CircleReferenceRuntime(document)
                    self.assertEqual(
                        [op.name for op in runtime.program.operators], ["QUANTIZE"]
                    )
                    output = runtime.program.tensor(runtime.program.outputs[0])
                    assert output.quantization is not None
                    self.assertEqual(output.dtype, np.dtype(np.uint8))
                    self.assertEqual(output.quantization.scale, (0.125,))
                    self.assertEqual(output.quantization.zero_point, (128,))
                    constant = runtime.program.tensor(
                        runtime.program.operators[0].inputs[0]
                    )
                    assert constant.quantization is not None
                    self.assertEqual(constant.quantization.scale, (0.5, 1.0))
                    self.assertEqual(
                        constant.quantization.quantized_dimension, 1 if permute else 0
                    )
                    codes = expected_codes.T if permute else expected_codes
                    real = expected_real.T if permute else expected_real
                    native = runtime.run([], mode=ExecutionMode.NATIVE).outputs[0]
                    fake = runtime.run([], mode=ExecutionMode.FAKE_QUANTIZE).outputs[0]
                    np.testing.assert_array_equal(native, codes)
                    np.testing.assert_array_equal(fake, real)
                    np.testing.assert_array_equal(model().numpy(), real)
        self._assert_literal_quantization_materializes_codes()
        self._assert_constant_channel_slice_is_independent_of_clamp()
        self._assert_shared_constant_quantize_rejects_mismatched_dq()

    def _assert_constant_channel_slice_is_independent_of_clamp(self):
        class SliceAndClamp(torch.nn.Module):
            def __init__(self, with_clamp):
                super().__init__()
                self.with_clamp = with_clamp
                self.register_buffer(
                    "codes",
                    torch.tensor([[1, 2], [64, 128], [100, 200]], dtype=torch.uint8),
                )
                self.register_buffer("scales", torch.tensor([0.5, 1.0, 2.0]))
                self.register_buffer("zeros", torch.zeros(3, dtype=torch.int64))

            def forward(self, value):
                weight = torch.ops.quantized_decomposed.dequantize_per_channel.default(
                    self.codes, self.scales, self.zeros, 0, 0, 255, torch.uint8
                )
                sliced = torch.ops.aten.slice.Tensor(weight, 0, 0, 2)
                requested = torch.fake_quantize_per_tensor_affine(
                    sliced, 0.125, 128, 0, 255
                )
                activation = torch.fake_quantize_per_tensor_affine(
                    value, 0.125, 128, 0, 255
                )
                other = (
                    torch.clamp(activation, -0.5, 0.5)
                    if self.with_clamp
                    else activation
                )
                return requested, torch.fake_quantize_per_tensor_affine(
                    other, 0.25, 128, 0, 255
                )

        sample = torch.tensor([[-1.0, -0.5, 0.5, 1.0]])
        expected_codes = np.array([[132, 136], [255, 255]], dtype=np.uint8)
        expected_real = (expected_codes.astype(np.float32) - 128) * 0.125
        for with_clamp in (False, True):
            for optimize in (False, True):
                with self.subTest(
                    constant_channel_slice=True,
                    unrelated_clamp=with_clamp,
                    optimize=optimize,
                ):
                    model = SliceAndClamp(with_clamp).eval()
                    converted = tico.convert(
                        model,
                        (sample,),
                        config=tico.CompileConfigV1(circle_optimize=optimize),
                    )
                    with tempfile.TemporaryDirectory() as directory:
                        path = Path(directory) / "constant_slice.circle"
                        converted.save(path)
                        document = CircleDocument.load(path)
                        document.verify(raise_on_error=True)
                        runtime = CircleReferenceRuntime(document)
                    output = runtime.program.tensor(runtime.program.outputs[0])
                    assert output.quantization is not None
                    self.assertEqual(output.dtype, np.dtype(np.uint8))
                    self.assertEqual(output.quantization.scale, (0.125,))
                    self.assertEqual(output.quantization.zero_point, (128,))
                    index = next(
                        index
                        for index, op in enumerate(runtime.program.operators)
                        if runtime.program.outputs[0] in op.outputs
                    )
                    operation = runtime.program.operators[index]
                    self.assertEqual(operation.name, "QUANTIZE")
                    constant = runtime.program.tensor(operation.inputs[0])
                    assert (
                        constant.constant is not None
                        and constant.quantization is not None
                    )
                    self.assertEqual(constant.quantization.scale, (0.5, 1.0))
                    self.assertEqual(constant.quantization.quantized_dimension, 0)
                    prefix = extract_by_operator_indices(document, [index]).document
                    native = (
                        CircleReferenceRuntime(prefix)
                        .run([], mode=ExecutionMode.NATIVE)
                        .outputs[0]
                    )
                    np.testing.assert_array_equal(native, expected_codes)
                    fake = runtime.run(
                        [sample.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                    ).outputs
                    np.testing.assert_array_equal(fake[0], expected_real)
                    np.testing.assert_array_equal(
                        model(sample)[0].numpy(), expected_real
                    )
                    np.testing.assert_array_equal(fake[1], model(sample)[1].numpy())

    def _assert_shared_constant_quantize_rejects_mismatched_dq(self):
        class SharedLiteral(torch.nn.Module):
            def __init__(self, mismatch_first):
                super().__init__()
                self.mismatch_first = mismatch_first
                self.register_buffer("literal", torch.tensor([-1.0, 0.5, 1.0]))

            def forward(self):
                codes = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                    self.literal, 0.125, 128, 0, 255, torch.uint8
                )
                first_scale, second_scale = (
                    (0.5, 0.125) if self.mismatch_first else (0.125, 0.5)
                )
                return (
                    torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                        codes, first_scale, 128, 0, 255, torch.uint8
                    ),
                    torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                        codes, second_scale, 128, 0, 255, torch.uint8
                    ),
                )

        for mismatch_first in (False, True):
            with self.subTest(shared_constant_q=True, mismatch_first=mismatch_first):
                exported = torch.export.export(SharedLiteral(mismatch_first).eval(), ())
                quantizer = next(
                    node
                    for node in exported.graph.nodes
                    if node.target
                    == torch.ops.quantized_decomposed.quantize_per_tensor.default
                )
                quantizer.meta[QPARAM_KEY] = _affine()
                with exported.graph_module._set_replace_hook(
                    exported.graph_signature.get_replace_hook()
                ):
                    QParamSafeConstPropPass().call(exported)
                carrier = next(
                    node
                    for node in constant_tensors(exported)
                    if QPARAM_KEY in node.meta
                )
                with self.assertRaisesRegex(
                    RuntimeError, "different quantization parameters"
                ):
                    RemoveWeightDequantOp().call(exported)
                self.assertEqual(carrier.meta[QPARAM_KEY], _affine())

    def _assert_literal_quantization_materializes_codes(self):
        class Literal(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "literal", torch.tensor([[-3.0, -0.625, 0.625, 1.625]])
                )

            def forward(self):
                codes = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                    self.literal, 0.5, 2, 0, 255, torch.uint8
                )
                return codes, self.literal

        exported = torch.export.export(Literal().eval(), ())
        source, original = next(iter(constant_tensors(exported).items()))
        quantizer = next(
            node
            for node in exported.graph.nodes
            if node.target == torch.ops.quantized_decomposed.quantize_per_tensor.default
        )
        quantizer.meta[QPARAM_KEY] = _affine(0.5, 2)
        materialize = QParamSafeConstPropPass()
        with exported.graph_module._set_replace_hook(
            exported.graph_signature.get_replace_hook()
        ):
            self.assertTrue(materialize.call(exported).modified)
            self.assertFalse(materialize.call(exported).modified)
        self.assertFalse(
            any(
                node.target
                == torch.ops.quantized_decomposed.quantize_per_tensor.default
                for node in exported.graph.nodes
            )
        )
        tensors = constant_tensors(exported)
        self.assertIs(tensors[source], original)
        self.assertEqual(original.dtype, torch.float32)
        self.assertNotIn(QPARAM_KEY, source.meta)
        encoded = next(
            value for node, value in tensors.items() if QPARAM_KEY in node.meta
        )
        torch.testing.assert_close(
            encoded, torch.tensor([[0, 1, 3, 5]], dtype=torch.uint8), rtol=0, atol=0
        )
        validate_transport_domains(exported)
        exported.validate()

        # Integer code storage is authoritative even with a float FX value.
        integer = torch.export.export(Literal().eval(), ())
        source = next(iter(constant_tensors(integer)))
        target = integer.graph_signature.inputs_to_buffers[source.name]
        integer.state_dict[target] = torch.tensor(
            [[0, 123, 133, 141]], dtype=torch.uint8
        )
        source.meta[QPARAM_KEY] = _affine()
        quantizer = next(
            node
            for node in integer.graph.nodes
            if node.target == torch.ops.quantized_decomposed.quantize_per_tensor.default
        )
        quantizer.meta[QPARAM_KEY] = _affine(0.5, 2)
        self.assertEqual(source.meta["val"].dtype, torch.float32)
        before = str(integer.graph)
        with integer.graph_module._set_replace_hook(
            integer.graph_signature.get_replace_hook()
        ):
            self.assertFalse(materialize.call(integer).modified)
        self.assertEqual(str(integer.graph), before)
        self.assertIn(quantizer, list(integer.graph.nodes))
        self.assertEqual(integer.state_dict[target].dtype, torch.uint8)
        validate_transport_domains(integer)

    def test_mx_request_after_unanchored_layout_keeps_float_input_and_explicit_q(self):
        class LayoutMX(torch.nn.Module):
            def forward(self, value):
                layout = value.reshape(2, 32)
                codes = torch.ops.circle_custom.quantize_mx.default(layout, "int8", -1)
                return torch.ops.circle_custom.dequantize_mx.default(codes, "int8", -1)

        sample = torch.linspace(-2.0, 2.0, 64).reshape(1, 64)
        exported = torch.export.export(LayoutMX().eval(), (sample,))
        resolver = ResolveTransportDomains()
        self.assertTrue(resolver.call(exported).modified)
        validate_transport_domains(exported)
        source = next(node for node in exported.graph.nodes if node.op == "placeholder")
        layout = next(
            node
            for node in exported.graph.nodes
            if node.target == torch.ops.aten.reshape.default
        )
        quantizer = next(
            node
            for node in exported.graph.nodes
            if node.target == torch.ops.circle_custom.quantize_mx.default
        )
        self.assertNotIn(QPARAM_KEY, source.meta)
        self.assertNotIn(QPARAM_KEY, layout.meta)
        self.assertIs(quantizer.args[0], layout)
        self.assertEqual(
            quantizer.meta[QPARAM_KEY],
            QuantParam(dtype="mxint8", quantized_dimension=1),
        )
        self.assertFalse(resolver.call(exported).modified)
        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                model = tico.convert(
                    LayoutMX().eval(),
                    (sample,),
                    config=tico.CompileConfigV1(circle_optimize=optimize),
                )
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "unanchored_mx.circle"
                    model.save(path)
                    document = CircleDocument.load(path)
                    document.verify(raise_on_error=True)
                graph = document.model.subgraphs[0]
                input_tensor = graph.tensors[graph.inputs[0]]
                self.assertEqual(
                    input_tensor.type, circle.TensorType.TensorType.FLOAT32
                )
                self.assertIsNone(input_tensor.quantization)
                self.assertEqual(
                    [
                        document.model.operatorCodes[op.opcodeIndex].builtinCode
                        for op in graph.operators
                    ],
                    [
                        circle.BuiltinOperator.BuiltinOperator.RESHAPE,
                        circle.BuiltinOperator.BuiltinOperator.QUANTIZE,
                    ],
                )
                layout_tensor = graph.tensors[graph.operators[0].outputs[0]]
                self.assertIsNone(layout_tensor.quantization)
                output_tensor = graph.tensors[graph.outputs[0]]
                self.assertEqual(
                    output_tensor.type, circle.TensorType.TensorType.MXINT8
                )
                self.assertEqual(output_tensor.quantization.quantizedDimension, 1)


class NarrowInt16ExportTest(unittest.TestCase):
    def test_equal_grid_narrowing_keeps_endpoint_clipping_in_saved_artifact(self):
        class Narrow(torch.nn.Module):
            def __init__(self, raw_output=False):
                super().__init__()
                self.raw_output = raw_output

            def forward(self, value):
                full = torch.fake_quantize_per_tensor_affine(
                    value, 1.0, 0, -32768, 32767
                )
                if self.raw_output:
                    narrow = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                        full, 1.0, 0, -32767, 32767, torch.int16
                    )
                else:
                    narrow = torch.fake_quantize_per_tensor_affine(
                        full, 1.0, 0, -32767, 32767
                    )
                return narrow, full

        values = np.array([[-32768, -32767, 0, 32767]], dtype=np.int16)
        expected = np.maximum(values, -32767)
        sample = torch.from_numpy(values.astype(np.float32))
        for optimize, raw in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            with self.subTest(optimize=optimize, raw_output=raw):
                model = Narrow(raw_output=raw).eval()
                converted = tico.convert(
                    model,
                    (sample,),
                    config=tico.CompileConfigV1(circle_optimize=optimize),
                )
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "narrow.circle"
                    converted.save(path)
                    document = CircleDocument.load(path)
                    document.verify(raise_on_error=True)
                    runtime = CircleReferenceRuntime(document)
                self.assertIn("MAXIMUM", [op.name for op in runtime.program.operators])
                for index in runtime.program.outputs:
                    tensor = runtime.program.tensor(index)
                    assert tensor.quantization is not None
                    self.assertEqual(tensor.quantization.scale, (1.0,))
                    self.assertEqual(tensor.quantization.zero_point, (0,))
                clamp = next(
                    op for op in runtime.program.operators if op.name == "MAXIMUM"
                )
                bound = runtime.program.tensor(clamp.inputs[1])
                assert bound.constant is not None
                np.testing.assert_array_equal(bound.constant, np.int16(-32767))
                for index in (*clamp.inputs, *clamp.outputs):
                    self.assertEqual(
                        runtime.program.tensor(index).quantization,
                        bound.quantization,
                    )
                quantize_index = next(
                    index
                    for index, op in enumerate(runtime.program.operators)
                    if clamp.inputs[0] in op.outputs
                )
                self.assertEqual(
                    runtime.program.operators[quantize_index].name, "QUANTIZE"
                )
                prefix = extract_by_operator_indices(
                    document, [quantize_index]
                ).document
                full_codes = (
                    CircleReferenceRuntime(prefix)
                    .run([values], mode=ExecutionMode.NATIVE)
                    .outputs[0]
                )
                np.testing.assert_array_equal(full_codes, values)
                np.testing.assert_array_equal(
                    np.maximum(full_codes, bound.constant), expected
                )
                # MAXIMUM is intentionally outside native arithmetic support.
                # The artifact's exact clamp contract and native Q prefix are
                # checked above; full numerical parity uses its explicit mode.
                with self.assertRaisesRegex(UnsupportedCircleOperatorError, "MAXIMUM"):
                    runtime.run([values], mode=ExecutionMode.NATIVE)
                fake = runtime.run(
                    [sample.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                ).outputs
                np.testing.assert_array_equal(fake[0], expected.astype(np.float32))
                np.testing.assert_array_equal(fake[1], sample.numpy())
                np.testing.assert_array_equal(model(sample)[0].numpy(), fake[0])

        # A late refresh may also insert a conversion at a graph output. Its
        # replacement hook must keep the ExportedProgram signature aligned.
        class OutputLayout(torch.nn.Module):
            def forward(self, value):
                return value.reshape(2, 2)

        exported = torch.export.export(OutputLayout().eval(), (torch.zeros(1, 4),))
        source = next(node for node in exported.graph.nodes if node.op == "placeholder")
        layout = next(
            node
            for node in exported.graph.nodes
            if node.target == torch.ops.aten.reshape.default
        )
        source.meta[QPARAM_KEY], layout.meta[QPARAM_KEY] = _affine(), _affine()
        resolver = ResolveTransportDomains()
        self.assertFalse(resolver.call(exported).modified)
        source.meta[QPARAM_KEY] = _affine(0.5)
        with exported.graph_module._set_replace_hook(
            exported.graph_signature.get_replace_hook()
        ):
            self.assertTrue(resolver.call(exported).modified)
        validate_transport_domains(exported)
        exported.validate()
        output = next(node for node in exported.graph.nodes if node.op == "output")
        outputs = output.args[0]
        assert isinstance(outputs, tuple)
        conversion = outputs[0]
        assert isinstance(conversion, torch.fx.Node)
        self.assertEqual(
            conversion.target,
            torch.ops.quantized_decomposed.quantize_per_tensor.default,
        )
        self.assertEqual(exported.graph_signature.user_outputs, (conversion.name,))
        self.assertEqual(conversion.meta[QPARAM_KEY], _affine())
        self.assertEqual(layout.meta[QPARAM_KEY], _affine(0.5))


if __name__ == "__main__":
    unittest.main()
