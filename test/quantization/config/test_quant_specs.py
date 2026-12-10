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

import yaml

from tico.quantization.config import no_quant
from tico.quantization.config.builders import build_llm_ptq_config
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import affine, mx
from tico.quantization.recipes.utils import quant_spec_from_config
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.observers.base import ObserverBase
from tico.quantization.wrapq.observers.dataset_mse import DatasetMSEObserver
from tico.quantization.wrapq.observers.ema import EMAObserver
from tico.quantization.wrapq.observers.identity import IdentityObserver
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.observers.mse import MSEObserver
from tico.quantization.wrapq.observers.mse_grad_octav import MSEGradOCTAVObserver
from tico.quantization.wrapq.observers.mse_matmul import (
    MSEBatchedMatMulObserver,
    MSEMatMulObserver,
)
from tico.quantization.wrapq.observers.mse_octav import MSEOCTAVObserver
from tico.quantization.wrapq.observers.mx import MXObserver
from tico.quantization.wrapq.observers.percentile import PercentileObserver
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase


class DummyWrapper(QuantModuleBase):
    """Minimal wrapper used to exercise observer construction."""

    def __init__(self, qcfg, **kwargs):
        super().__init__(qcfg)
        self.obs_act_in = self._make_obs("act_in", **kwargs)
        self.obs_act_out = self._make_obs("act_out", **kwargs)
        self.obs_weight = self._make_obs("weight", **kwargs)

    def _all_observers(self):
        return (self.obs_act_in, self.obs_act_out, self.obs_weight)


class TestQuantSpecConfig(unittest.TestCase):
    def test_mx_activation_does_not_change_weight_observer(self):
        cfg = PTQConfig(activation=mx("fp8_e4m3", axis=-1))
        wrapper = DummyWrapper(cfg)

        self.assertIsInstance(wrapper.obs_act_in, MXObserver)
        self.assertIsInstance(wrapper.obs_act_out, MXObserver)
        self.assertIsInstance(wrapper.obs_weight, MinMaxObserver)
        self.assertEqual(wrapper.obs_act_in.elem_format, "fp8_e4m3")
        self.assertEqual(wrapper.obs_act_in.axis, -1)

    def test_affine_weight_spec_applies_to_weight_role(self):
        cfg = PTQConfig(weight=affine(DType.uint(4)))
        wrapper = DummyWrapper(cfg)

        self.assertIsInstance(wrapper.obs_weight, MinMaxObserver)
        self.assertEqual(wrapper.obs_weight.dtype, DType.uint(4))

    def test_dot_path_override_is_expanded(self):
        cfg = PTQConfig(
            overrides={
                "block.proj.act_out": mx("int8", axis=1),
            }
        )

        block_cfg = cfg.child("block")
        proj_cfg = block_cfg.child("proj")
        kwargs = proj_cfg.get_kwargs("act_out")

        self.assertEqual(kwargs["observer"], MXObserver)
        self.assertEqual(kwargs["elem_format"], "int8")
        self.assertEqual(kwargs["axis"], 1)

    def test_set_override_accepts_string_path(self):
        cfg = PTQConfig()
        cfg.set_override("block.proj.act_in", mx("fp8_e5m2", axis=0))

        kwargs = cfg.child("block").child("proj").get_kwargs("act_in")

        self.assertEqual(kwargs["observer"], MXObserver)
        self.assertEqual(kwargs["elem_format"], "fp8_e5m2")
        self.assertEqual(kwargs["axis"], 0)


class TestQuantSpecBuilders(unittest.TestCase):
    def test_llm_builder_accepts_quant_specs(self):
        cfg = build_llm_ptq_config(
            model_type="llama",
            num_hidden_layers=1,
            activation=mx("fp8_e4m3", axis=-1),
            linear_weight=affine(DType.uint(4)),
        )

        self.assertEqual(cfg.activation.observer, MXObserver)
        q_proj_weight = (
            cfg.child("model")
            .child("layers")
            .child("0")
            .child("self_attn")
            .child("q_proj")
            .get_kwargs("weight")
        )
        self.assertEqual(q_proj_weight["dtype"], DType.uint(4))

    def test_quant_module_base_role_precedence(self):
        class CustomObserver(MinMaxObserver):
            pass

        cfg = PTQConfig(
            activation=affine(DType.int(8), observer=CustomObserver),  # type: ignore[type-abstract]
            overrides={"act_out": mx("int8", axis=-1)},
        )
        wrapper = DummyWrapper(cfg)

        self.assertIsInstance(wrapper.obs_act_in, CustomObserver)
        self.assertIsInstance(wrapper.obs_act_out, MXObserver)


class TestNoQuantSpec(unittest.TestCase):
    """Tests for the no_quant() spec used by weight-only quantization."""

    def test_no_quant_returns_identity_observer(self):
        """no_quant() must produce a QuantSpec with IdentityObserver."""
        spec = no_quant()
        self.assertEqual(spec.observer, IdentityObserver)
        self.assertIsNone(spec.dtype)
        self.assertIsNone(spec.qscheme)

    def test_no_quant_to_kwargs_has_no_dtype_or_qscheme(self):
        """No-quant spec must not emit dtype or qscheme."""
        spec = no_quant()
        kwargs = spec.to_kwargs(obs_name="act_in", context="test")
        self.assertEqual(kwargs["observer"], IdentityObserver)
        self.assertNotIn("dtype", kwargs)
        self.assertNotIn("qscheme", kwargs)

    def test_no_quant_to_kwargs_mark_replace(self):
        """mark_replace should add the internal replace marker."""
        spec = no_quant()
        kwargs = spec.to_kwargs(obs_name="act_in", mark_replace=True)
        self.assertTrue(kwargs.get("__quant_spec_replace_role__"))

    def test_no_quant_activation_keeps_weight_quantized(self):
        """No-quant activations must not disable affine weight quantization."""
        cfg = PTQConfig(
            activation=no_quant(),
            weight=affine(DType.uint(4)),
        )
        wrapper = DummyWrapper(cfg)

        self.assertIsInstance(wrapper.obs_act_in, IdentityObserver)
        self.assertIsInstance(wrapper.obs_act_out, IdentityObserver)

        self.assertIsInstance(wrapper.obs_weight, MinMaxObserver)
        self.assertEqual(wrapper.obs_weight.dtype, DType.uint(4))

    def test_no_quant_observer_fake_quant_is_passthrough(self):
        """IdentityObserver.fake_quant() must return input unchanged."""
        import torch

        cfg = PTQConfig(activation=no_quant())
        wrapper = DummyWrapper(cfg)

        x = torch.randn(2, 3)
        out = wrapper.obs_act_in.fake_quant(x)
        self.assertIs(x, out)

    def test_recipe_no_quant_mapping(self):
        """Recipe configs must resolve kind=no_quant to the public spec."""
        spec = quant_spec_from_config({"kind": "no_quant"})
        self.assertEqual(spec, no_quant())

    def test_recipe_no_quant_rejects_quantization_fields(self):
        """A disabled role must not silently accept affine-only fields."""
        with self.assertRaisesRegex(ValueError, "No-quant spec does not accept"):
            quant_spec_from_config(
                {
                    "kind": "no_quant",
                    "dtype": "uint8",
                }
            )

    def test_recipe_does_not_accept_ambiguous_aliases(self):
        """identity/none aliases are intentionally not part of the public schema."""
        for kind in ("identity", "none"):
            with (
                self.subTest(kind=kind),
                self.assertRaisesRegex(ValueError, "Unsupported quant spec kind"),
            ):
                quant_spec_from_config({"kind": kind})

    def test_none_still_means_use_default(self):
        """Python/YAML null must retain the existing default-resolution meaning."""
        default = affine(DType.int(16))
        self.assertIs(quant_spec_from_config(None, default=default), default)


class TestObserverSelection(unittest.TestCase):
    """Tests for observer type selection via the ``observer`` YAML field."""

    def test_default_observer_is_minmax(self):
        """Affine spec without observer defaults to MinMaxObserver."""
        spec = quant_spec_from_config({"kind": "affine", "dtype": "int16"})
        assert spec is not None
        self.assertEqual(spec.observer, MinMaxObserver)

    def test_explicit_minmax_observer(self):
        spec = quant_spec_from_config(
            {"kind": "affine", "dtype": "int16", "observer": "minmax"}
        )
        assert spec is not None
        self.assertEqual(spec.observer, MinMaxObserver)

    def test_ema_observer(self):
        spec = quant_spec_from_config(
            {"kind": "affine", "dtype": "int16", "observer": "ema"}
        )
        assert spec is not None
        self.assertEqual(spec.observer, EMAObserver)

    def test_percentile_observer(self):
        spec = quant_spec_from_config(
            {"kind": "affine", "dtype": "uint8", "observer": "percentile"}
        )
        assert spec is not None
        self.assertEqual(spec.observer, PercentileObserver)

    def test_observer_name_case_insensitive(self):
        spec = quant_spec_from_config(
            {"kind": "affine", "dtype": "int16", "observer": "EMA"}
        )
        assert spec is not None
        self.assertEqual(spec.observer, EMAObserver)

    def test_ema_kwargs_pass_through(self):
        """Observer-specific kwargs like momentum flow into QuantSpec.kwargs."""
        spec = quant_spec_from_config(
            {
                "kind": "affine",
                "dtype": "int16",
                "observer": "ema",
                "momentum": 0.95,
            }
        )
        assert spec is not None
        self.assertEqual(spec.observer, EMAObserver)
        self.assertEqual(spec.kwargs["momentum"], 0.95)

    def test_percentile_kwargs_pass_through(self):
        spec = quant_spec_from_config(
            {
                "kind": "affine",
                "dtype": "uint8",
                "observer": "percentile",
                "percentile": 99.9,
                "max_samples": 65536,
            }
        )
        assert spec is not None
        self.assertEqual(spec.observer, PercentileObserver)
        self.assertEqual(spec.kwargs["percentile"], 99.9)
        self.assertEqual(spec.kwargs["max_samples"], 65536)

    def test_mse_observer_name_and_kwargs_pass_through(self):
        spec = quant_spec_from_config(
            {
                "kind": "affine",
                "dtype": "uint8",
                "observer": "mse",
                "num_grid": 40,
                "alternating_search": False,
            }
        )
        assert spec is not None
        self.assertEqual(spec.observer, MSEObserver)
        self.assertEqual(spec.kwargs["num_grid"], 40)
        self.assertIs(spec.kwargs["alternating_search"], False)

    def test_dataset_mse_python_spec_constructs_observer(self):
        wrapper = DummyWrapper(
            PTQConfig(
                activation=affine(
                    DType.int(16),
                    observer=DatasetMSEObserver,
                    num_grid=8,
                    search_chunk_size=64,
                )
            )
        )
        self.assertIsInstance(wrapper.obs_act_in, DatasetMSEObserver)
        self.assertEqual(wrapper.obs_act_in.num_grid, 8)
        self.assertEqual(wrapper.obs_act_in.search_chunk_size, 64)
        self.assertEqual(wrapper.obs_act_in.qscheme, QScheme.PER_TENSOR_SYMM)
        self.assertIsInstance(wrapper.obs_weight, MinMaxObserver)

    def test_dataset_mse_yaml_constructs_observer(self):
        # Keep the documented recipe fragment executable through the real parser.
        config = yaml.safe_load("""
pipeline:
  - name: ptq
    activation:
      kind: affine
      dtype: int16
      observer: dataset_mse
      num_grid: 80
      search_chunk_size: 1048576
""")
        spec = quant_spec_from_config(config["pipeline"][0]["activation"])
        assert spec is not None
        wrapper = DummyWrapper(PTQConfig(activation=spec))
        self.assertIsInstance(wrapper.obs_act_in, DatasetMSEObserver)
        self.assertEqual(wrapper.obs_act_in.dtype, DType.int(16))
        self.assertEqual(wrapper.obs_act_in.qscheme, QScheme.PER_TENSOR_SYMM)
        self.assertEqual(wrapper.obs_act_in.num_grid, 80)
        self.assertEqual(wrapper.obs_act_in.search_chunk_size, 1048576)

    def test_dataset_mse_path_override_constructs_observer(self):
        cfg = PTQConfig(
            overrides={
                "block.proj.act_out": {
                    "observer": "DATASET_MSE",
                    "num_grid": 4,
                    "search_chunk_size": 3,
                }
            }
        )
        wrapper = DummyWrapper(cfg.child("block").child("proj"))
        self.assertIsInstance(wrapper.obs_act_out, DatasetMSEObserver)
        self.assertEqual(wrapper.obs_act_out.num_grid, 4)
        self.assertEqual(wrapper.obs_act_out.search_chunk_size, 3)
        self.assertEqual(wrapper.obs_act_out.qscheme, QScheme.PER_TENSOR_ASYMM)
        self.assertIsInstance(wrapper.obs_act_in, MinMaxObserver)

    def test_dataset_mse_quant_spec_override_replaces_mse_options(self):
        cfg = PTQConfig(
            activation=affine(
                DType.uint(8), observer=MSEObserver, alternating_search=False
            ),
            overrides={
                "block.act_out": affine(
                    DType.int(16), observer=DatasetMSEObserver, num_grid=3
                )
            },
        )
        wrapper = DummyWrapper(cfg.child("block"))
        self.assertIsInstance(wrapper.obs_act_in, MSEObserver)
        self.assertIs(wrapper.obs_act_in.alternating_search, False)
        self.assertIsInstance(wrapper.obs_act_out, DatasetMSEObserver)
        self.assertEqual(wrapper.obs_act_out.num_grid, 3)
        self.assertEqual(wrapper.obs_act_out.dtype, DType.int(16))

    def test_dataset_mse_rejects_legacy_mse_search_options(self):
        spec = quant_spec_from_config(
            {
                "kind": "affine",
                "dtype": "uint8",
                "observer": "dataset_mse",
                "alternating_search": True,
            }
        )
        assert spec is not None
        with self.assertRaisesRegex(TypeError, "alternating_search"):
            DummyWrapper(PTQConfig(activation=spec))

    def test_override_string_observer_resolves_to_class(self):
        cfg = PTQConfig(overrides={"act_in": {"observer": "mse", "num_grid": 80}})

        kwargs = cfg.get_kwargs("act_in")

        self.assertIs(kwargs["observer"], MSEObserver)
        self.assertEqual(kwargs["num_grid"], 80)

    def test_override_unknown_string_observer_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown affine observer"):
            PTQConfig(overrides={"block.proj.act_in": {"observer": "bogus"}})

    def test_unknown_observer_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown affine observer"):
            quant_spec_from_config(
                {"kind": "affine", "dtype": "int16", "observer": "bogus"}
            )

    def test_mx_rejects_observer(self):
        with self.assertRaisesRegex(ValueError, "MX quant spec does not accept"):
            quant_spec_from_config(
                {"kind": "mx", "elem_format": "fp8_e4m3", "observer": "ema"}
            )

    def test_no_quant_rejects_observer(self):
        """no_quant already rejects all extra fields including observer."""
        with self.assertRaisesRegex(ValueError, "No-quant spec does not accept"):
            quant_spec_from_config({"kind": "no_quant", "observer": "ema"})

    def test_scalar_form_defaults_to_minmax(self):
        """Scalar dtype shorthand (no mapping) still uses MinMaxObserver."""
        spec = quant_spec_from_config("int16")
        assert spec is not None
        self.assertEqual(spec.observer, MinMaxObserver)

    def test_ema_observer_end_to_end(self):
        """EMA observer with momentum is constructed correctly in a wrapper."""
        activation_spec = quant_spec_from_config(
            {
                "kind": "affine",
                "dtype": "int16",
                "observer": "ema",
                "momentum": 0.95,
            }
        )
        assert activation_spec is not None
        cfg = PTQConfig(activation=activation_spec)
        wrapper = DummyWrapper(cfg)
        self.assertIsInstance(wrapper.obs_act_in, EMAObserver)
        self.assertEqual(wrapper.obs_act_in.momentum, 0.95)
        # Weight role still defaults to MinMaxObserver.
        self.assertIsInstance(wrapper.obs_weight, MinMaxObserver)


if __name__ == "__main__":
    unittest.main()


class TestOCTAVSelection(unittest.TestCase):
    def test_recipe_and_nested_selection(self):
        spec = quant_spec_from_config(yaml.safe_load("""
kind: affine
dtype: int8
observer: mse_octav
num_bins: 64
max_iters: 200
tolerance: 0.00001
histogram_chunk_size: 31
"""))
        assert spec is not None
        config = PTQConfig(overrides={"block.act_in": spec})
        wrapper = DummyWrapper(config.child("block"))
        self.assertIsInstance(wrapper.obs_act_in, MSEOCTAVObserver)
        self.assertEqual(wrapper.obs_act_in.num_bins, 64)
        self.assertEqual(wrapper.obs_act_in.histogram_chunk_size, 31)
        self.assertEqual(wrapper.obs_act_in.qscheme, QScheme.PER_TENSOR_SYMM)
        self.assertIsInstance(wrapper.obs_act_out, MinMaxObserver)

    def test_selector_and_algorithm_options_validation(self):
        config = PTQConfig(
            overrides={"act_in": {"observer": "MSE_OCTAV", "num_bins": 64}}
        )
        self.assertIsInstance(DummyWrapper(config).obs_act_in, MSEOCTAVObserver)
        with self.assertRaisesRegex(TypeError, "alternating_search"):
            DummyWrapper(
                PTQConfig(
                    activation=affine(
                        DType.int(8), observer=MSEOCTAVObserver, alternating_search=True
                    )
                )
            )


class TestAttentionMaskSelection(unittest.TestCase):
    MASK_SITES = ("attn_mask", "attention_mask", "causal_mask", "mask_add")
    ACTIVATION_SPECS = (
        affine(DType.int(16), observer=DatasetMSEObserver, num_grid=4),
        affine(DType.int(16), observer=MSEOCTAVObserver, num_bins=32),
        affine(
            DType.int(16), observer=MSEGradOCTAVObserver, experimental=True, num_bins=32
        ),
        affine(DType.int(16), observer=MSEMatMulObserver, search_chunk_size=32),
        affine(DType.int(16), observer=MSEBatchedMatMulObserver, search_chunk_size=32),
    )

    def test_automatic_mask_policy_preserves_grid_policy(self):
        for spec in self.ACTIVATION_SPECS:
            config = build_llm_ptq_config(
                model_type="llama",
                num_hidden_layers=1,
                activation=spec,
            )
            wrapper = DummyWrapper(config)
            self.assertIs(type(wrapper.obs_act_in), spec.observer)
            for option, value in spec.kwargs.items():
                self.assertEqual(getattr(wrapper.obs_act_in, option), value)
            for name in self.MASK_SITES:
                with self.subTest(observer=spec.observer.__name__, site=name):
                    # MinMax does not accept the role's algorithm options.
                    observer = wrapper._make_obs(name)
                    self.assertIs(type(observer), MinMaxObserver)
                    self.assertEqual(observer.dtype, DType.int(16))
                    self.assertEqual(observer.qscheme, QScheme.PER_TENSOR_SYMM)

    def test_mask_grid_override_preserves_precedence(self):
        dtype = DType.uint(4)
        qscheme = QScheme.PER_CHANNEL_ASYMM
        for spec in self.ACTIVATION_SPECS:
            config = PTQConfig(
                activation=spec,
                overrides={
                    name: {"dtype": dtype, "qscheme": qscheme}
                    for name in self.MASK_SITES
                },
            )
            wrapper = DummyWrapper(config)
            for name in self.MASK_SITES:
                with self.subTest(observer=spec.observer.__name__, site=name):
                    observer = wrapper._make_obs(
                        name,
                        dtype=DType.int(8),
                        qscheme=QScheme.PER_TENSOR_SYMM,
                        channel_axis=-1,
                    )
                    self.assertIs(type(observer), MinMaxObserver)
                    self.assertEqual(observer.dtype, dtype)
                    self.assertEqual(observer.qscheme, qscheme)
                    self.assertEqual(observer.channel_axis, -1)

    def test_explicit_incompatible_mask_observer_is_rejected(self):
        for spec in self.ACTIVATION_SPECS:
            wrapper = DummyWrapper(
                PTQConfig(overrides={name: spec for name in self.MASK_SITES})
            )
            for name in self.MASK_SITES:
                with (
                    self.subTest(observer=spec.observer.__name__, site=name),
                    self.assertRaisesRegex(ValueError, f"attention mask site {name!r}"),
                ):
                    wrapper._make_obs(name)

    def test_default_minmax_and_legacy_mse_keep_mask_sites(self):
        default = DummyWrapper(PTQConfig())
        legacy = DummyWrapper(
            PTQConfig(
                activation=affine(DType.int(16), observer=MSEObserver, num_grid=4)
            )
        )
        for name in self.MASK_SITES:
            with self.subTest(site=name):
                self.assertIs(type(default._make_obs(name)), MinMaxObserver)
                observer = legacy._make_obs(name)
                self.assertIs(type(observer), MSEObserver)
                self.assertEqual(observer.num_grid, 4)


class TestGradientOCTAVSelection(unittest.TestCase):
    def test_python_yaml_and_path_selection_require_experimental_opt_in(self):
        spec = quant_spec_from_config(yaml.safe_load("""
kind: affine
dtype: int16
observer: mse_grad_octav
experimental: true
num_bins: 32
histogram_chunk_size: 7
"""))
        assert spec is not None
        wrapper = DummyWrapper(PTQConfig(activation=spec))
        self.assertIsInstance(wrapper.obs_act_in, MSEGradOCTAVObserver)
        self.assertEqual(wrapper.obs_act_in.num_bins, 32)
        self.assertEqual(wrapper.obs_act_in.histogram_chunk_size, 7)
        self.assertIsInstance(wrapper.obs_weight, MinMaxObserver)
        config = PTQConfig(
            overrides={
                "block.act_out": {"observer": "MSE_GRAD_OCTAV", "experimental": True}
            }
        )
        self.assertIsInstance(
            DummyWrapper(config.child("block")).obs_act_out, MSEGradOCTAVObserver
        )
        for experimental in (False, None, 1, "true"):
            with self.subTest(experimental=experimental):
                with self.assertRaisesRegex(ValueError, "experimental"):
                    DummyWrapper(
                        PTQConfig(
                            activation=affine(
                                DType.int(16),
                                observer=MSEGradOCTAVObserver,
                                experimental=experimental,
                            )
                        )
                    )
        with self.assertRaisesRegex(ValueError, "experimental"):
            DummyWrapper(
                PTQConfig(
                    activation=affine(DType.int(16), observer=MSEGradOCTAVObserver)
                )
            )

    def test_supported_per_tensor_affine_grids_and_per_channel_rejection(self):
        for dtype, scheme in (
            (DType.uint(8), QScheme.PER_TENSOR_ASYMM),
            (DType.int(16), QScheme.PER_TENSOR_ASYMM),
            (DType.int(16), QScheme.PER_TENSOR_SYMM),
        ):
            with self.subTest(dtype=dtype, scheme=scheme):
                wrapper = DummyWrapper(
                    PTQConfig(
                        overrides={
                            "act_in": affine(
                                dtype,
                                qscheme=scheme,
                                observer=MSEGradOCTAVObserver,
                                experimental=True,
                            )
                        }
                    )
                )
                self.assertEqual(wrapper.obs_act_in.dtype, dtype)
                self.assertEqual(wrapper.obs_act_in.qscheme, scheme)
        with self.assertRaisesRegex(ValueError, "per.tensor"):
            DummyWrapper(
                PTQConfig(
                    activation=affine(
                        DType.int(16),
                        qscheme=QScheme.PER_CHANNEL_ASYMM,
                        observer=MSEGradOCTAVObserver,
                        experimental=True,
                        channel_axis=0,
                    )
                )
            )
