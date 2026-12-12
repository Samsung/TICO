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

"""Embedding grids cover normalized weights without changing native mutation timing."""

import copy
import io
import unittest

import numpy as np
import tico

import torch
from circle_schema import circle
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode

from tico.quantization import calibrate, convert, prepare
from tico.quantization.config import affine, no_quant, PTQConfig
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.observers.base import ObserverNotReadyError
from tico.quantization.wrapq.observers.dataset_mse import DatasetMSEObserver
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.nn.quant_embedding import QuantEmbedding
from torch import nn


def _embedding(**kwargs):
    module = nn.Embedding(3, 2, **kwargs).eval()
    with torch.no_grad():
        module.weight.copy_(
            torch.tensor([[10000.0, 20000.0], [30000.0, 40000.0], [3.0, -4.0]])
        )
    return module


def _config():
    return PTQConfig(activation=no_quant(), weight=affine(DType.uint(8)))


def _wrapper(prepared):
    return next(
        module for module in prepared.modules() if isinstance(module, QuantEmbedding)
    )


class QuantEmbeddingMaxNormTest(unittest.TestCase):
    def test_public_manual_calibration_observes_normalized_unvisited_rows(self):
        source = _embedding(max_norm=1.0)
        expected = copy.deepcopy(source)(torch.arange(3))
        prepared = prepare(source, _config(), inplace=False)
        original = _wrapper(prepared).module.weight.detach().clone()
        torch.testing.assert_close(original, source.weight, rtol=0, atol=0)
        torch.testing.assert_close(
            prepared(torch.tensor([0])), expected[:1], rtol=0, atol=0
        )
        wrapper = _wrapper(prepared)
        # Only row zero was looked up. Its siblings still need normalized grids.
        torch.testing.assert_close(
            wrapper.module.weight[1:], original[1:], rtol=0, atol=0
        )
        torch.testing.assert_close(
            wrapper.weight_obs.max_val, expected.amax(dim=1), rtol=0, atol=0
        )
        quantized = convert(prepared)
        actual = quantized(torch.arange(3))
        torch.testing.assert_close(actual, expected, rtol=0, atol=1 / 255)
        self.assertGreater(actual.abs().min().item(), 0.0)

    def test_runner_replays_normalized_weight_collection(self):
        for norm_type in (1.0, 2.0, float("inf")):
            with self.subTest(norm_type=norm_type):
                source = _embedding(max_norm=1.0, norm_type=norm_type, padding_idx=1)
                expected = copy.deepcopy(source)(torch.arange(3))
                prepared = prepare(source, _config(), inplace=False)
                report = calibrate(
                    prepared,
                    data_factory=lambda: [torch.tensor([0])],
                    forward_fn=lambda model, ids: model(ids),
                )
                self.assertEqual(report.runtime_passes, 1)
                quantized = convert(prepared)
                actual = quantized(torch.arange(3))
                torch.testing.assert_close(actual, expected, rtol=0, atol=1 / 255)

    def test_two_step_weight_observer_receives_runtime_delivery(self):
        source = _embedding(max_norm=1.0, norm_type=1.0)
        expected = copy.deepcopy(source)(torch.arange(3))
        config = PTQConfig(
            activation=no_quant(),
            weight=affine(
                DType.uint(8),
                observer=DatasetMSEObserver,
                num_grid=4,
                search_chunk_size=4,
            ),
        )
        prepared = prepare(source, config, inplace=False)
        report = calibrate(
            prepared,
            data_factory=lambda: [torch.tensor([0]), torch.tensor([0])],
            forward_fn=lambda model, ids: model(ids),
        )
        self.assertEqual(report.runtime_passes, 2)
        self.assertEqual([entry.items for entry in report.passes], [2, 2])
        actual = convert(prepared)(torch.arange(3))
        torch.testing.assert_close(actual, expected, rtol=0, atol=1 / 255)

    def test_imported_grid_checks_known_vocabulary_geometry_before_forward(self):
        prepared = prepare(_embedding(max_norm=1.0), _config(), inplace=False)
        with self.assertRaisesRegex(RuntimeError, "channel|extent|shape"):
            _wrapper(prepared).weight_obs.load_qparams(
                torch.ones(4), torch.zeros(4, dtype=torch.int32)
            )

    def test_compatible_locked_grid_converts_without_calibration_forward(self):
        source = _embedding(max_norm=1.0)
        normalized = copy.deepcopy(source)(torch.arange(3))
        prepared = prepare(source, _config(), inplace=False)
        observer = _wrapper(prepared).weight_obs
        scale = torch.full((3,), 0.125)
        zp = torch.full((3,), 8, dtype=torch.int32)
        observer.load_qparams(scale, zp)
        before = _wrapper(prepared).module.weight.detach().clone()
        quantized = convert(prepared)
        state = _wrapper(quantized).weight_obs.require_frozen()
        self.assertTrue(state.locked)
        self.assertEqual(state.provenance, "imported")
        torch.testing.assert_close(state.scale, scale, rtol=0, atol=0)
        expected = (
            (normalized / scale[:, None] + zp[:, None]).round().clamp(0, 255)
            - zp[:, None]
        ) * scale[:, None]
        torch.testing.assert_close(quantized(torch.arange(3)), expected, rtol=0, atol=0)
        torch.testing.assert_close(
            _wrapper(quantized).module.weight, before, rtol=0, atol=0
        )

    def test_locked_import_remains_authoritative_for_normalized_weight(self):
        source = _embedding(max_norm=1.0)
        expected = copy.deepcopy(source)(torch.arange(3))
        prepared = prepare(source, _config(), inplace=False)
        observer = _wrapper(prepared).weight_obs
        scale = torch.tensor([0.125, 0.125, 0.125])
        zp = torch.tensor([8, 8, 8], dtype=torch.int32)
        observer.load_qparams(scale, zp)
        prepared(torch.tensor([0]))
        converted = convert(prepared)
        state = _wrapper(converted).weight_obs.require_frozen()
        torch.testing.assert_close(state.scale, scale, rtol=0, atol=0)
        torch.testing.assert_close(state.zero_point, zp, rtol=0, atol=0)
        self.assertTrue(state.locked)
        self.assertEqual(state.provenance, "imported")
        expected = (
            (expected / scale[:, None] + zp[:, None]).round().clamp(0, 255)
            - zp[:, None]
        ) * scale[:, None]
        before = _wrapper(converted).module.weight.detach().clone()
        for _ in range(2):
            torch.testing.assert_close(
                converted(torch.arange(3)), expected, rtol=0, atol=0
            )
            torch.testing.assert_close(
                _wrapper(converted).module.weight, before, rtol=0, atol=0
            )

    def test_zero_bound_and_empty_lookup(self):
        prepared = prepare(_embedding(max_norm=0.0), _config(), inplace=False)
        output = prepared(torch.empty(0, dtype=torch.int64))
        self.assertEqual(output.shape, (0, 2))
        actual = convert(prepared)(torch.arange(3))
        torch.testing.assert_close(actual, torch.zeros(3, 2), rtol=0, atol=0)

    def test_max_norm_conversion_requires_runtime_weight_collection(self):
        prepared = prepare(_embedding(max_norm=1.0), _config(), inplace=False)
        with self.assertRaises(ObserverNotReadyError):
            convert(prepared)

    def test_unsupported_normalization_policies_reject_at_preparation(self):
        for bound, norm in (
            (-1.0, 2.0),
            (float("nan"), 2.0),
            (float("inf"), 2.0),
            (1.0, 0.0),
            (1.0, float("nan")),
        ):
            with self.subTest(bound=bound, norm=norm):
                with self.assertRaisesRegex(
                    ValueError, "finite nonnegative max_norm.*nonzero norm_type"
                ):
                    prepare(
                        _embedding(max_norm=bound, norm_type=norm),
                        _config(),
                        inplace=False,
                    )

    def test_frozen_checkpoint_preserves_policy_and_rejects_legacy_max_norm(self):
        prepared = prepare(_embedding(max_norm=1.0), _config(), inplace=False)
        prepared(torch.tensor([0]))
        converted = convert(prepared)
        expected = converted(torch.arange(3))
        state = copy.deepcopy(converted.state_dict())
        restored = prepare(_embedding(max_norm=1.0), _config(), inplace=False)
        restored.load_state_dict(state)
        torch.testing.assert_close(restored(torch.arange(3)), expected, rtol=0, atol=0)
        incompatible = prepare(_embedding(max_norm=2.0), _config(), inplace=False)
        with self.assertRaisesRegex(RuntimeError, "checkpoint max_norm/norm_type"):
            incompatible.load_state_dict(state)
        for value in state.values():
            if isinstance(value, dict):
                value.pop("embedding_weight_policy", None)
        with self.assertRaisesRegex(RuntimeError, "reprepare and recalibrate"):
            prepare(_embedding(max_norm=1.0), _config(), inplace=False).load_state_dict(
                state
            )
        legacy = copy.deepcopy(converted)
        del _wrapper(legacy)._embedding_weight_policy
        stream = io.BytesIO()
        torch.save(legacy, stream)
        stream.seek(0)
        legacy = torch.load(stream, weights_only=False)
        with self.assertRaisesRegex(RuntimeError, "legacy max_norm state"):
            legacy(torch.arange(3))

    def test_ordinary_embedding_legacy_checkpoints_remain_compatible(self):
        prepared = prepare(_embedding(), _config(), inplace=False)
        converted = convert(prepared)
        expected = converted(torch.arange(3))
        state = copy.deepcopy(converted.state_dict())
        for value in state.values():
            if isinstance(value, dict):
                value.pop("embedding_weight_policy", None)
        restored = prepare(_embedding(), _config(), inplace=False)
        restored.load_state_dict(state)
        torch.testing.assert_close(restored(torch.arange(3)), expected, rtol=0, atol=0)
        del _wrapper(converted)._embedding_weight_policy
        stream = io.BytesIO()
        torch.save(converted, stream)
        stream.seek(0)
        restored = torch.load(stream, weights_only=False)
        torch.testing.assert_close(restored(torch.arange(3)), expected, rtol=0, atol=0)

    def test_per_tensor_circle_exports_folded_normalized_integer_table(self):
        # A single weight grid isolates normalization from the existing Circle
        # Gather limitation for independently quantized per-channel rows.
        config = PTQConfig(
            overrides={
                "weight": affine(DType.uint(8), qscheme=QScheme.PER_TENSOR_ASYMM)
            }
        )
        prepared = prepare(_embedding(max_norm=1.0), config, inplace=False)
        ids = torch.arange(3)
        prepared(ids)
        quantized = convert(prepared).eval()
        expected = quantized(ids).detach()
        before = _wrapper(quantized).module.weight.detach().clone()
        converted = tico.convert(quantized, (ids,))
        document = CircleDocument.from_bytes(converted.circle_binary)
        self.assertTrue(document.verify().ok)
        graph = document.model.subgraphs[0]
        opcodes = [
            document.model.operatorCodes[operator.opcodeIndex].builtinCode
            for operator in graph.operators
        ]
        self.assertEqual(opcodes, [circle.BuiltinOperator.BuiltinOperator.GATHER])
        self.assertEqual(
            graph.tensors[graph.inputs[0]].type, circle.TensorType.TensorType.INT64
        )
        output = graph.tensors[graph.outputs[0]]
        self.assertEqual(output.type, circle.TensorType.TensorType.UINT8)
        np.testing.assert_array_equal(output.shape, [3, 2])
        self.assertIsNotNone(output.quantization)
        integer_tables = [
            tensor
            for tensor in graph.tensors
            if tensor.buffer
            and tuple(tensor.shape) == (3, 2)
            and tensor.type == circle.TensorType.TensorType.UINT8
        ]
        self.assertEqual(len(integer_tables), 1)
        table = integer_tables[0]
        self.assertIs(graph.tensors[graph.operators[0].inputs[0]], table)
        np.testing.assert_array_equal(
            output.quantization.scale, table.quantization.scale
        )
        np.testing.assert_array_equal(
            output.quantization.zeroPoint, table.quantization.zeroPoint
        )
        frozen = _wrapper(quantized).weight_obs.require_frozen()
        np.testing.assert_array_equal(
            table.quantization.scale, frozen.scale.detach().numpy().reshape(-1)
        )
        np.testing.assert_array_equal(
            table.quantization.zeroPoint, frozen.zero_point.detach().numpy().reshape(-1)
        )
        result = CircleReferenceRuntime(document).run(
            [ids.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
        )
        torch.testing.assert_close(
            torch.from_numpy(result.outputs[0]), expected, rtol=0, atol=0
        )
        torch.testing.assert_close(
            _wrapper(quantized).module.weight, before, rtol=0, atol=0
        )

    def test_policy_mutation_requires_recalibration(self):
        prepared = prepare(_embedding(max_norm=1.0), _config(), inplace=False)
        prepared(torch.tensor([0]))
        _wrapper(prepared).module.max_norm = 2.0
        with self.assertRaisesRegex(RuntimeError, "max_norm/norm_type changed"):
            prepared(torch.tensor([0]))
        with self.assertRaisesRegex(RuntimeError, "reprepare and recalibrate"):
            convert(prepared)

    def test_negative_norms_keep_native_effective_weights(self):
        for norm in (-1.0, -2.0, -float("inf")):
            with self.subTest(norm_type=norm):
                source = _embedding(max_norm=1.0, norm_type=norm)
                with torch.no_grad():
                    source.weight[1] = torch.tensor([0.0, 10000.0])
                expected = copy.deepcopy(source)(torch.arange(3))
                prepared = prepare(source, _config(), inplace=False)
                prepared(torch.tensor([0]))
                wrapper = _wrapper(prepared)
                torch.testing.assert_close(
                    wrapper.weight_obs.max_val, expected.amax(dim=1), rtol=0, atol=0
                )
                converted = convert(prepared)
                expected = copy.deepcopy(wrapper.module)(torch.arange(3))
                state = wrapper.weight_obs.require_frozen()
                scale = state.scale[:, None]
                zp = state.zero_point[:, None]
                expected = ((expected / scale + zp).round().clamp(0, 255) - zp) * scale
                torch.testing.assert_close(
                    converted(torch.arange(3)), expected, rtol=0, atol=0
                )

    def test_bypassed_weight_keeps_native_parameter_mutation_after_conversion(self):
        for policy in (
            "identity",
            "bypass",
            "disabled_import",
            "mx_disabled",
            "disabled_after",
        ):
            with self.subTest(policy=policy):
                from tico.quantization.config import mx

                weight = (
                    no_quant()
                    if policy == "identity"
                    else mx() if policy == "mx_disabled" else affine(DType.uint(8))
                )
                prepared = prepare(
                    _embedding(max_norm=1.0),
                    PTQConfig(activation=no_quant(), weight=weight),
                    inplace=False,
                )
                observer = _wrapper(prepared).weight_obs
                if policy not in {"identity", "disabled_after"}:
                    observer.disable_fake_quant()
                if policy == "disabled_import":
                    observer.load_qparams(
                        torch.full((3,), 0.125), torch.zeros(3, dtype=torch.int32)
                    )
                prepared(torch.tensor([0]))
                converted = convert(prepared)
                if policy == "disabled_after":
                    observer.disable_fake_quant()
                module = _wrapper(converted).module
                native = copy.deepcopy(module)
                tied = nn.Linear(2, 3, bias=False)
                tied.weight = module.weight
                for ids in (torch.tensor([1]), torch.tensor([2]), torch.tensor([1, 2])):
                    torch.testing.assert_close(
                        converted(ids), native(ids), rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        tied.weight, native.weight, rtol=0, atol=0
                    )
                    self.assertIs(tied.weight, module.weight)

    def test_low_precision_float_and_calibration_keep_native_renormalization(self):
        # This row changes on repeated native BF16 renormalization. Floating and
        # calibration modes must preserve that behavior rather than normalize all
        # original rows early or assume the effective table is exactly static.
        for calibration in (False, True):
            with self.subTest(calibration=calibration):
                source = nn.Embedding(2, 7, max_norm=1.0, dtype=torch.bfloat16).eval()
                with torch.no_grad():
                    source.weight.copy_(
                        torch.tensor(
                            [
                                [
                                    -0.26171875,
                                    -1.2421875,
                                    -0.02331543,
                                    -0.22558594,
                                    -0.6796875,
                                    1.109375,
                                    0.412109375,
                                ],
                                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                            ],
                            dtype=torch.bfloat16,
                        )
                    )
                native = copy.deepcopy(source)
                wrapper = QuantEmbedding(source)
                if calibration:
                    wrapper.enable_calibration()
                for ids in (torch.tensor([0]), torch.tensor([0]), torch.tensor([1])):
                    actual = wrapper(ids)
                    expected = native(ids)
                    self.assertEqual(actual.dtype, torch.bfloat16)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(
                        source.weight, native.weight, rtol=0, atol=0
                    )

    def test_native_calibration_mutates_only_accessed_tied_rows(self):
        source = _embedding(max_norm=1.0)
        native = copy.deepcopy(source)
        tied = nn.Linear(2, 3, bias=False)
        prepared = prepare(source, _config(), inplace=False)
        wrapper = _wrapper(prepared)
        tied.weight = wrapper.module.weight
        ids = torch.tensor([0, 0])
        torch.testing.assert_close(prepared(ids), native(ids), rtol=0, atol=0)
        torch.testing.assert_close(tied.weight, native.weight, rtol=0, atol=0)
        self.assertIs(tied.weight, wrapper.module.weight)
        for _ in range(3):
            torch.testing.assert_close(prepared(ids), native(ids), rtol=0, atol=0)
            torch.testing.assert_close(tied.weight, native.weight, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
