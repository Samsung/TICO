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

"""Configuration-owner diagnostics remain independent of policy and runtime names."""

import copy
import io
import re
import unittest
import warnings
from unittest.mock import patch

import torch

from tico.quantization import calibrate, prepare
from tico.quantization.config import affine, PTQConfig
from tico.quantization.wrapq.calibration import run_calibration
from tico.quantization.wrapq.dtypes import INT4, UINT4
from tico.quantization.wrapq.lifecycle import enable_calibration
from tico.quantization.wrapq.observers.base import ObserverBase
from tico.quantization.wrapq.observers.matmul_context import LinearInputContext
from tico.quantization.wrapq.observers.mse_matmul import MSEMatMulObserver
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrap_helper import PTQWrapHelper
from tico.quantization.wrapq.wrappers.nn.quant_linear import QuantLinear
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase
from torch import nn

from test.quantization.wrapq.observers.test_mse_matmul import (
    _capture_budget_warnings,
    _collect,
)


def _spec(budget=2):
    return affine(
        INT4, observer=MSEMatMulObserver, num_grid=4, search_chunk_size=budget
    )


def _config():
    return PTQConfig(overrides={"0.act_in": _spec(), "1.act_in": _spec()})


def _siblings():
    return nn.Sequential(
        nn.Linear(3, 3, bias=False), nn.Linear(3, 2, bias=False)
    ).eval()


def _run(model, sample):
    model(sample)


class _ObserverFactory(QuantModuleBase):
    def _all_observers(self):
        return ()


class ObserverConfigPathTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        self.values = torch.tensor([[-2.0, 0.25, 1.0], [0.5, 3.0, -0.75]])

    def test_reported_sibling_address_round_trips_despite_different_fp_name(self):
        config = _config()
        model = PTQWrapHelper().wrap_supported(
            _siblings(), config, fp_name="python.registration.alias"
        )
        assert isinstance(model, nn.Sequential)
        enable_calibration(model)
        with _capture_budget_warnings() as caught:
            run_calibration(
                model, data_factory=lambda: iter([self.values]), forward_fn=_run
            )
        addresses = []
        for item in caught:
            match = re.match(r"Observer '([^']+)':", str(item.message))
            assert match is not None
            addresses.append(match.group(1))
        self.assertEqual(addresses, ["0.act_in", "1.act_in"])
        for index in range(2):
            child = model[index]
            assert isinstance(child, PTQWrapper)
            assert isinstance(child.wrapped, QuantLinear)
            observer = child.wrapped.obs_act_in
            self.assertEqual(observer.name, "act_in")
            self.assertEqual(observer.config_path, f"{index}.act_in")
            self.assertEqual(
                child.wrapped.fp_name, f"python.registration.alias.{index}"
            )

        fresh_config = _config()
        # Keep the complete QuantSpec: a kwargs-only replacement would change
        # observer selection and would not prove this budget override works.
        fresh_config.set_override(addresses[1], _spec(budget=17))
        fresh = prepare(_siblings(), fresh_config)
        first, second = (fresh[index].wrapped.obs_act_in for index in range(2))
        self.assertEqual((first.search_chunk_size, second.search_chunk_size), (2, 17))
        for observer in (first, second):
            self.assertIsInstance(observer, MSEMatMulObserver)
            self.assertEqual(observer.dtype, INT4)
            self.assertEqual(observer.qscheme, QScheme.PER_TENSOR_SYMM)
            self.assertEqual(observer.num_grid, 4)
        with _capture_budget_warnings() as caught:
            calibrate(fresh, data_factory=lambda: iter([self.values]), forward_fn=_run)
        self.assertEqual(len(caught), 1)
        self.assertTrue(str(caught[0].message).startswith("Observer '0.act_in':"))

        repeated = prepare(_siblings(), config)
        self.assertEqual(
            [repeated[index].wrapped.obs_act_in.config_path for index in range(2)],
            ["0.act_in", "1.act_in"],
        )

    def test_root_single_module_address_is_just_the_role(self):
        model = prepare(
            nn.Linear(3, 2, bias=False).eval(), PTQConfig(overrides={"act_in": _spec()})
        )
        self.assertEqual(model.wrapped.obs_act_in.config_path, "act_in")
        with _capture_budget_warnings() as caught:
            calibrate(model, data_factory=lambda: iter([self.values]), forward_fn=_run)
        self.assertEqual(len(caught), 1)
        self.assertTrue(str(caught[0].message).startswith("Observer 'act_in':"))

    def test_scoped_unscoped_and_legacy_diagnostics_have_identical_numerics(self):
        config = PTQConfig(overrides={"act_in": _spec()})
        scope = (
            PTQConfig(overrides={"layers.1.projection.act_in": _spec()})
            ._with_root_scope()
            .child("layers")
            .child("1")
            .child("projection")
        )
        scoped = QuantLinear(nn.Linear(3, 2, bias=False), qcfg=scope).obs_act_in
        unscoped = QuantLinear(
            nn.Linear(3, 2, bias=False), qcfg=config, fp_name="unrelated.fp.path"
        ).obs_act_in
        legacy = copy.deepcopy(unscoped)
        del legacy.config_path
        observers = (scoped, unscoped, legacy)
        self.assertIsNone(unscoped.config_path)
        payload = LinearInputContext(torch.tensor([[1.0, -1.0, 2.0], [0.5, 1.0, -2.0]]))
        samples = [(self.values, payload), (self.values[:1], payload)]
        for cycle in range(2):
            for observer, expected in zip(
                observers, ("layers.1.projection.act_in", "act_in", "act_in")
            ):
                if cycle:
                    observer.reset()
                self.assertEqual(observer.diagnostic_name, expected)
                with _capture_budget_warnings() as caught:
                    _collect(observer, samples)
                self.assertEqual(len(caught), 1)
                self.assertTrue(
                    str(caught[0].message).startswith(f"Observer {expected!r}:")
                )
            for field in (
                "candidate_min",
                "candidate_max",
                "candidate_scale",
                "candidate_zp",
                "candidate_sse",
            ):
                for other in observers[1:]:
                    torch.testing.assert_close(
                        getattr(scoped, field), getattr(other, field), rtol=0, atol=0
                    )
        qparams = []
        for observer in observers:
            pair = observer.compute_qparams()
            assert pair is not None
            qparams.append(pair)
        outputs = [observer.fake_quant(self.values) for observer in observers]
        for index in (1, 2):
            for actual, expected_qparam in zip(qparams[index], qparams[0]):
                torch.testing.assert_close(actual, expected_qparam, rtol=0, atol=0)
            torch.testing.assert_close(outputs[index], outputs[0], rtol=0, atol=0)

    def test_configuration_errors_use_the_same_owner_address(self):
        config = PTQConfig()._with_root_scope().child("layers").child("1")
        factory = _ObserverFactory(config, fp_name="different.fp.name")
        with patch.object(config, "get_role_kwargs", return_value={}):
            with self.assertRaisesRegex(
                ValueError,
                r"No observer class configured for observer 'layers\.1\.act_in'",
            ):
                factory._make_obs("act_in")
        with self.assertRaisesRegex(
            ValueError, r"observer 'layers\.1\.act_in': unsigned"
        ):
            factory._make_obs("act_in", dtype=UINT4, qscheme=QScheme.PER_TENSOR_SYMM)
        config.set_override("attention_mask", _spec())
        with self.assertRaisesRegex(ValueError, r"layers\.1\.attention_mask"):
            factory._make_obs("attention_mask")
        raw_factory = _ObserverFactory(PTQConfig(), fp_name="invented.prefix")
        with self.assertRaisesRegex(ValueError, r"observer 'act_in': unsigned"):
            raw_factory._make_obs(
                "act_in", dtype=UINT4, qscheme=QScheme.PER_TENSOR_SYMM
            )

    def test_state_loading_preserves_destination_path_and_policy_schema(self):
        model = prepare(_siblings(), _config())
        source, destination = (model[index].wrapped.obs_act_in for index in range(2))
        payload = LinearInputContext(torch.tensor([[1.0, -1.0, 2.0]]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            _collect(source, [(self.values, payload)])
        source.compute_qparams()
        state = source.state_dict()
        extra = source.get_extra_state()
        self.assertEqual(source.policy_signature(), destination.policy_signature())
        self.assertNotIn("config_path", state)
        self.assertNotIn("config_path", extra)
        self.assertNotIn("0.act_in", repr(extra))
        self.assertNotIn("0.act_in", repr(source.policy_signature()))
        self.assertEqual(extra["version"], 1)

        stream = io.BytesIO()
        torch.save(state, stream)
        stream.seek(0)
        destination.load_state_dict(torch.load(stream, weights_only=True))
        self.assertEqual(destination.config_path, "1.act_in")
        self.assertEqual(source.config_path, "0.act_in")
        torch.testing.assert_close(
            destination.fake_quant(self.values),
            source.fake_quant(self.values),
            rtol=0,
            atol=0,
        )
        for copier in (copy.copy, copy.deepcopy):
            copied = copier(source)
            self.assertEqual(copied.config_path, "0.act_in")
            copied.config_path = "another.act_in"
            self.assertEqual(source.config_path, "0.act_in")
        legacy = copy.deepcopy(destination)
        del legacy.config_path
        legacy.load_state_dict(state)
        self.assertEqual(legacy.diagnostic_name, "act_in")
        torch.testing.assert_close(
            legacy.fake_quant(self.values),
            source.fake_quant(self.values),
            rtol=0,
            atol=0,
        )

    def test_prepared_model_pickle_preserves_paths_and_configuration_scopes(self):
        for container in (False, True):
            with self.subTest(container=container):
                original = _siblings() if container else nn.Linear(3, 2, bias=False)
                prepared = prepare(original, PTQConfig(), inplace=False)
                stream = io.BytesIO()
                torch.save(prepared, stream)
                stream.seek(0)
                # These bytes were created locally from this trusted fixture.
                restored = torch.load(stream, weights_only=False)

                scopes = ("0", "1") if container else (None,)
                for scope in scopes:
                    expected_scope = (scope,) if scope is not None else ()
                    before = prepared[int(scope)] if scope is not None else prepared
                    after = restored[int(scope)] if scope is not None else restored
                    for wrapper in (after, after.wrapped):
                        self.assertEqual(wrapper.qcfg._diagnostic_scope, expected_scope)
                    for role in ("weight", "act_in", "act_out"):
                        prefix = f"{scope}." if scope is not None else ""
                        expected_path = f"{prefix}{role}"
                        observer = getattr(after.wrapped, f"obs_{role}")
                        self.assertEqual(observer.config_path, expected_path)
                        self.assertEqual(observer.diagnostic_name, expected_path)
                        self.assertEqual(observer.name, role)
                        self.assertIsNot(
                            observer, getattr(before.wrapped, f"obs_{role}")
                        )
                    self.assertEqual(
                        after.qcfg.child("nested")._diagnostic_scope,
                        (*expected_scope, "nested"),
                    )
                self.assertIsNone(restored.tico_quantizer.qcfg._diagnostic_scope)

    def test_legacy_prepared_model_pickle_uses_unknown_scope_and_local_names(self):
        prepared = prepare(_siblings(), PTQConfig())
        # Simulate an older object that predates both kinds of metadata.
        del prepared.tico_quantizer.qcfg._diagnostic_scope
        for module in prepared.modules():
            if isinstance(module, QuantModuleBase):
                if hasattr(module.qcfg, "_diagnostic_scope"):
                    del module.qcfg._diagnostic_scope
            if isinstance(module, ObserverBase):
                del module.config_path

        stream = io.BytesIO()
        torch.save(prepared, stream)
        stream.seek(0)
        restored = torch.load(stream, weights_only=False)
        for index in range(2):
            child = restored[index]
            for wrapper in (child, child.wrapped):
                self.assertIsNone(getattr(wrapper.qcfg, "_diagnostic_scope", None))
                unknown_child = wrapper.qcfg.child("nested")
                self.assertIsNone(unknown_child._diagnostic_scope)
                self.assertIsNone(unknown_child._observer_config_path("act_in"))
            for role in ("weight", "act_in", "act_out"):
                observer = getattr(child.wrapped, f"obs_{role}")
                self.assertIsNone(getattr(observer, "config_path", None))
                self.assertEqual(observer.diagnostic_name, role)
