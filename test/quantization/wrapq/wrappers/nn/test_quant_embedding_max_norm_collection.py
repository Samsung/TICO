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

"""Construct normalized tables only when weight statistics consume their values."""

import copy
import unittest
from unittest.mock import patch

import torch

from tico.quantization import calibrate, convert, prepare
from tico.quantization.config import affine, mx, no_quant, PTQConfig, QuantSpec
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.observers.base import ObserverNotReadyError
from tico.quantization.wrapq.observers.dataset_mse import DatasetMSEObserver
from tico.quantization.wrapq.observers.identity import IdentityObserver
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.observers.mx import MXObserver
from tico.quantization.wrapq.wrappers.nn.quant_embedding_base import QuantEmbeddingBase
from torch import nn
from torch.nn import functional as F


def _has_gemma4():
    try:
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4TextScaledWordEmbedding,
        )
    except ImportError:
        return False
    return Gemma4TextScaledWordEmbedding is not None


class _NumericIdentityObserver(IdentityObserver):
    """A stateless execution extension with numerical calibration diagnostics."""

    @property
    def collection_required(self) -> bool:
        return True

    def _update_stats(self, x: torch.Tensor) -> None:
        self.minimum = x.min()
        self.maximum = x.max()


class _NumericMXObserver(MXObserver):
    @property
    def collection_required(self) -> bool:
        return True

    def _update_stats(self, x: torch.Tensor) -> None:
        self.minimum = x.min()
        self.maximum = x.max()


class _EmbeddingCollectionChecks(unittest.TestCase):
    family = "nn"

    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())

    def _prepared(self, weight=None, activation=None):
        source: nn.Embedding
        if self.family == "gemma4":
            from transformers.models.gemma4.modeling_gemma4 import (
                Gemma4TextScaledWordEmbedding,
            )

            source = Gemma4TextScaledWordEmbedding(3, 2, padding_idx=1, embed_scale=0.5)
            source.max_norm = 1.0
            source.norm_type = 1.0
        else:
            source = nn.Embedding(3, 2, padding_idx=1, max_norm=1.0, norm_type=1.0)
        with torch.no_grad():
            source.weight.copy_(torch.tensor([[3.0, 4.0], [8.0, 6.0], [2.0, -1.0]]))
        source.eval()
        native = copy.deepcopy(source)
        initial = source.weight.detach().clone()
        prepared = prepare(
            source,
            PTQConfig(
                weight=affine(DType.uint(8)) if weight is None else weight,
                activation=affine(DType.uint(8)) if activation is None else activation,
            ),
            inplace=False,
        )
        wrapper = next(
            module
            for module in prepared.modules()
            if isinstance(module, QuantEmbeddingBase)
        )
        observers = {
            observer.name: observer
            for _, observer in wrapper.named_observers(recurse=False)
        }
        return (
            prepared,
            wrapper,
            observers["weight"],
            observers["act_out"],
            native,
            initial,
        )

    def _forward(self, prepared, wrapper, native, initial):
        ids = torch.tensor([0])
        actual = prepared(ids)
        expected = native(ids)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(wrapper.module.weight, native.weight, rtol=0, atol=0)
        torch.testing.assert_close(
            wrapper.module.weight[1:], initial[1:], rtol=0, atol=0
        )
        self.assertFalse(torch.equal(wrapper.module.weight[0], initial[0]))
        activation = next(
            observer
            for _, observer in wrapper.named_observers(recurse=False)
            if observer.name == "act_out"
        )
        torch.testing.assert_close(activation.min_val, expected.amin(), rtol=0, atol=0)
        torch.testing.assert_close(activation.max_val, expected.amax(), rtol=0, atol=0)
        return actual

    def _assert_state_equal(self, before, after):
        self.assertEqual(before.keys(), after.keys())
        for key, value in before.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(after[key], value, rtol=0, atol=0)
            else:
                self.assertEqual(after[key], value)


class QuantEmbeddingCollectionWorkTest(_EmbeddingCollectionChecks):
    def test_active_weight_and_manual_fake_quant_disabled_still_normalize(self):
        for fake_quant in (True, False):
            with self.subTest(fake_quant=fake_quant):
                prepared, wrapper, weight, activation, native, initial = (
                    self._prepared()
                )
                if not fake_quant:
                    weight.disable_fake_quant()
                reference = copy.deepcopy(native)
                normalized = F.embedding(
                    torch.arange(3), reference.weight, max_norm=1.0, norm_type=1.0
                )
                with patch.object(
                    wrapper,
                    "_effective_embedding_weight",
                    wraps=wrapper._effective_embedding_weight,
                ) as normalize:
                    self._forward(prepared, wrapper, native, initial)
                self.assertEqual(normalize.call_count, 1)
                self.assertEqual(weight.step_observations, 1)
                self.assertEqual(activation.step_observations, 1)
                self.assertIsInstance(weight, MinMaxObserver)
                torch.testing.assert_close(
                    weight.max_val, normalized.amax(dim=1), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    weight.min_val, normalized.amin(dim=1), rtol=0, atol=0
                )

    def test_stateless_weights_do_not_normalize_while_activations_collect(self):
        for policy in (no_quant(), mx()):
            with self.subTest(policy=policy):
                prepared, wrapper, weight, activation, native, initial = self._prepared(
                    weight=policy
                )
                with patch.object(
                    wrapper,
                    "_effective_embedding_weight",
                    wraps=wrapper._effective_embedding_weight,
                ) as normalize:
                    self._forward(prepared, wrapper, native, initial)
                self.assertEqual(normalize.call_count, 0)
                self.assertEqual(weight.step_observations, 1)
                self.assertEqual(activation.step_observations, 1)

    def test_disabled_collection_and_locked_import_do_not_normalize(self):
        for state in ("disabled", "locked"):
            with self.subTest(state=state):
                prepared, wrapper, weight, activation, native, initial = (
                    self._prepared()
                )
                if state == "disabled":
                    weight.enabled = False
                else:
                    weight.load_qparams(
                        torch.full((3,), 0.125), torch.zeros(3, dtype=torch.int32)
                    )
                before = copy.deepcopy(weight.state_dict())
                with patch.object(
                    wrapper,
                    "_effective_embedding_weight",
                    wraps=wrapper._effective_embedding_weight,
                ) as normalize:
                    self._forward(prepared, wrapper, native, initial)
                self.assertEqual(normalize.call_count, 0)
                self.assertEqual(activation.step_observations, 1)
                self._assert_state_equal(before, weight.state_dict())

    def test_runner_bypass_avoids_normalization_and_preserves_settled_state(self):
        prepared, wrapper, weight, activation, native, initial = self._prepared()
        weight.disable_fake_quant()
        with patch.object(
            wrapper,
            "_effective_embedding_weight",
            wraps=wrapper._effective_embedding_weight,
        ) as normalize:
            report = calibrate(
                prepared,
                data_factory=lambda: [torch.tensor([0])],
                forward_fn=lambda model, ids: self._forward(
                    model, wrapper, native, initial
                ),
            )
            before = copy.deepcopy(weight.state_dict())
            self._forward(prepared, wrapper, native, initial)
        self.assertEqual(report.runtime_passes, 1)
        self.assertEqual(normalize.call_count, 0)
        self.assertEqual(activation.step_observations, 1)
        self._assert_state_equal(before, weight.state_dict())

    def test_custom_stateless_execution_observers_still_collect_normalized_values(self):
        for observer_type in (_NumericIdentityObserver, _NumericMXObserver):
            with self.subTest(observer=observer_type):
                prepared, wrapper, weight, activation, native, initial = self._prepared(
                    weight=QuantSpec(observer=observer_type)
                )
                reference = copy.deepcopy(native)
                normalized = F.embedding(
                    torch.arange(3), reference.weight, max_norm=1.0, norm_type=1.0
                )
                with patch.object(
                    wrapper,
                    "_effective_embedding_weight",
                    wraps=wrapper._effective_embedding_weight,
                ) as normalize:
                    self._forward(prepared, wrapper, native, initial)
                self.assertEqual(normalize.call_count, 1)
                self.assertEqual(weight.step_observations, 1)
                torch.testing.assert_close(
                    weight.minimum, normalized.amin(), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    weight.maximum, normalized.amax(), rtol=0, atol=0
                )

    def test_dataset_mse_active_steps_normalize_and_manual_completion_does_not(self):
        prepared, wrapper, weight, activation, native, initial = self._prepared(
            weight=affine(
                DType.uint(8),
                observer=DatasetMSEObserver,
                num_grid=3,
                search_chunk_size=4,
            )
        )
        reference = copy.deepcopy(weight)
        with patch.object(
            wrapper,
            "_effective_embedding_weight",
            wraps=wrapper._effective_embedding_weight,
        ) as normalize:
            for step in weight.collection_plan():
                weight.begin_step(step)
                reference.begin_step(step)
                table = wrapper.module.weight.detach().clone()
                normalized = F.embedding(
                    torch.arange(3), table, max_norm=1.0, norm_type=1.0
                )
                reference.collect(normalized)
                calls_before = normalize.call_count
                self._forward(prepared, wrapper, native, initial)
                self.assertEqual(normalize.call_count - calls_before, 1)
                weight.end_step(step)
                reference.end_step(step)
                self._assert_state_equal(reference.state_dict(), weight.state_dict())
            before = copy.deepcopy(weight.state_dict())
            calls_before = normalize.call_count
            self._forward(prepared, wrapper, native, initial)
            self.assertEqual(normalize.call_count - calls_before, 0)
        self.assertEqual(activation.step_observations, 3)
        self._assert_state_equal(before, weight.state_dict())

    def test_inactive_explicit_steps_preserve_protocol_errors_without_normalizing(self):
        for phase in ("pending", "between"):
            with self.subTest(phase=phase):
                prepared, wrapper, weight, activation, native, initial = self._prepared(
                    weight=affine(
                        DType.uint(8),
                        observer=DatasetMSEObserver,
                        num_grid=3,
                        search_chunk_size=4,
                    )
                )
                if phase == "between":
                    weight.begin_step("range")
                    self._forward(prepared, wrapper, native, initial)
                    weight.end_step("range")
                before = copy.deepcopy(weight.state_dict())
                activation_before = copy.deepcopy(activation.state_dict())
                parameter_before = wrapper.module.weight.detach().clone()
                with patch.object(
                    wrapper,
                    "_effective_embedding_weight",
                    wraps=wrapper._effective_embedding_weight,
                ) as normalize:
                    with self.assertRaisesRegex(RuntimeError, "active collection step"):
                        prepared(torch.tensor([0]))
                self.assertEqual(normalize.call_count, 0)
                self._assert_state_equal(before, weight.state_dict())
                self._assert_state_equal(activation_before, activation.state_dict())
                torch.testing.assert_close(
                    wrapper.module.weight, parameter_before, rtol=0, atol=0
                )

    def test_settled_weight_skips_values_while_two_step_activation_collects(self):
        prepared, wrapper, weight, activation, native, initial = self._prepared(
            activation=affine(
                DType.uint(8),
                observer=DatasetMSEObserver,
                num_grid=3,
                search_chunk_size=4,
            )
        )
        deliveries: list[tuple[str, int]] = []

        def forward(model, ids):
            before = normalize.call_count
            weight_before = (
                copy.deepcopy(weight.state_dict())
                if weight.collection_complete
                else None
            )
            self._forward(model, wrapper, native, initial)
            deliveries.append(
                (activation.active_collection_step.name, normalize.call_count - before)
            )
            if weight_before is not None:
                self._assert_state_equal(weight_before, weight.state_dict())

        with patch.object(
            wrapper,
            "_effective_embedding_weight",
            wraps=wrapper._effective_embedding_weight,
        ) as normalize:
            report = calibrate(
                prepared,
                data_factory=lambda: [torch.tensor([0]), torch.tensor([0])],
                forward_fn=forward,
            )
        self.assertEqual(report.runtime_passes, 2)
        self.assertEqual(
            deliveries,
            [
                ("range", 1),
                ("range", 1),
                ("candidate_error", 0),
                ("candidate_error", 0),
            ],
        )
        self.assertEqual(activation.step_observations, 2)

    def test_unavailable_settlement_keeps_shape_delivery_and_unready_conversion(self):
        prepared, wrapper, weight, activation, native, initial = self._prepared()
        weight.settle_collection("unavailable")
        before = copy.deepcopy(weight.state_dict())
        with patch.object(
            wrapper,
            "_effective_embedding_weight",
            wraps=wrapper._effective_embedding_weight,
        ) as normalize:
            self._forward(prepared, wrapper, native, initial)
        self.assertEqual(normalize.call_count, 0)
        self.assertEqual(activation.step_observations, 1)
        self._assert_state_equal(before, weight.state_dict())
        with self.assertRaisesRegex(ObserverNotReadyError, "unavailable"):
            convert(prepared)

    def test_noncollecting_paths_still_reject_changed_vocabulary_shape(self):
        for state in ("disabled", "locked", "completed"):
            with self.subTest(state=state):
                prepared, wrapper, weight, activation, native, initial = (
                    self._prepared()
                )
                if state == "disabled":
                    weight.enabled = False
                elif state == "locked":
                    weight.load_qparams(
                        torch.full((3,), 0.125), torch.zeros(3, dtype=torch.int32)
                    )
                else:
                    weight.begin_step("statistics")
                    self._forward(prepared, wrapper, native, initial)
                    weight.end_step("statistics")
                before = copy.deepcopy(weight.state_dict())
                activation_before = copy.deepcopy(activation.state_dict())
                wrapper.module.weight = nn.Parameter(torch.ones(4, 2))
                parameter_before = wrapper.module.weight.detach().clone()
                with patch.object(
                    wrapper,
                    "_effective_embedding_weight",
                    wraps=wrapper._effective_embedding_weight,
                ) as normalize:
                    with self.assertRaisesRegex(RuntimeError, "channel|extent|shape"):
                        prepared(torch.tensor([0]))
                self.assertEqual(normalize.call_count, 0)
                self._assert_state_equal(before, weight.state_dict())
                self._assert_state_equal(activation_before, activation.state_dict())
                torch.testing.assert_close(
                    wrapper.module.weight, parameter_before, rtol=0, atol=0
                )


@unittest.skipUnless(_has_gemma4(), "requires local Transformers Gemma4 embedding")
class Gemma4EmbeddingCollectionWorkTest(QuantEmbeddingCollectionWorkTest):
    family = "gemma4"


if __name__ == "__main__":
    unittest.main()
