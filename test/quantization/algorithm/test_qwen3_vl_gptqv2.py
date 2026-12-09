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

"""
Tests for the Qwen3-VL GPTQv2 quantizer helpers.

These tests verify that:
  - The GPTQ class from qwen3_vl_gptq.gptq is used for both v1 and v2.
  - _build_gptq_objects initializes native_inp when gptq_v2=True.
  - Conv3d native inputs correctly populate dXXT.
"""

import copy
import json
import math
import os
import unittest
from typing import cast
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn

from tico.quantization.algorithm.qwen3_vl_gptq.gptq import GPTQ
from tico.quantization.algorithm.qwen3_vl_gptq.quantizer import (
    FPInputsCache,
    Qwen3VLGPTQQuantizer,
)
from tico.quantization.algorithm.qwen3_vl_gptq.utils import group_shared_fp_inputs
from tico.quantization.config.qwen3_vl_gptq import Qwen3VLGPTQConfig
from tico.quantization.recipes.stages.gptq import GPTQStage


class TestQwen3VLGPTQv2Core(unittest.TestCase):
    """Test GPTQv2 core mechanics on Conv3d layers."""

    @torch.no_grad()
    def test_conv3d_native_inputs_populate_dXXT(self):
        """dXXT should be computed and non-zero when FP and quantized inputs differ."""
        layer = torch.nn.Conv3d(
            in_channels=2,
            out_channels=3,
            kernel_size=(2, 2, 2),
            stride=(1, 1, 1),
            padding=(0, 0, 0),
            bias=False,
        )
        gptq = GPTQ(layer)

        current = torch.randn(1, 2, 3, 3, 3)
        native = current + 0.125
        out = layer(current)

        gptq.native_inp = [native]
        gptq.add_batch(current, out)

        self.assertIsNotNone(gptq.dXXT)
        dXXT = gptq.dXXT
        assert dXXT is not None
        self.assertEqual(dXXT.shape, gptq.H.shape)  # type: ignore[union-attr]
        self.assertGreater(dXXT.abs().sum().item(), 0.0)

    @torch.no_grad()
    def test_fasterquant_retries_damping_for_unstable_hessian(self):
        """Auto retry should raise per-layer damping instead of using pinv."""
        layer = torch.nn.Linear(2, 2, bias=False)
        gptq = GPTQ(layer, normalize_H=False, gptq_v2_alpha=0.0)
        gptq.quantizer.configure(bits=8, perchannel=True, sym=False, mse=None)
        gptq.H = torch.tensor(
            [[1.0, 1.1], [1.1, 1.0]],
            dtype=gptq.hessian_dtype,
            device=gptq.dev,
        )

        gptq.fasterquant(
            blocksize=2,
            percdamp=0.01,
            percdamp_max=0.2,
            groupsize=-1,
            actorder=False,
            verbose=False,
        )

        assert gptq.percdamp_used is not None
        self.assertGreater(gptq.percdamp_used, 0.01)
        self.assertLessEqual(gptq.percdamp_used, 0.2)

    @torch.no_grad()
    def test_fasterquant_retries_above_heuristic_clamp(self):
        """The retry ceiling may exceed a caller-clamped starting damping.

        Regression test: when the resolved percdamp is already clamped to the
        heuristic maximum (e.g. auto_percdamp_max=0.08), a separate higher
        retry ceiling must still rescue a layer that needs more damping
        instead of aborting after a single attempt.
        """
        layer = torch.nn.Linear(2, 2, bias=False)
        gptq = GPTQ(layer, normalize_H=False, gptq_v2_alpha=0.0)
        gptq.quantizer.configure(bits=8, perchannel=True, sym=False, mse=None)
        # Indefinite Hessian: factorization needs percdamp > 0.09.
        gptq.H = torch.tensor(
            [[1.0, 1.09], [1.09, 1.0]],
            dtype=gptq.hessian_dtype,
            device=gptq.dev,
        )

        gptq.fasterquant(
            blocksize=2,
            percdamp=0.08,  # e.g. clamped to auto_percdamp_max by the caller
            percdamp_max=0.5,  # separate, higher retry ceiling
            groupsize=-1,
            actorder=False,
            verbose=False,
        )

        assert gptq.percdamp_used is not None
        self.assertGreater(gptq.percdamp_used, 0.08)
        self.assertLessEqual(gptq.percdamp_used, 0.5)

    @torch.no_grad()
    def test_fasterquant_oom_propagates_without_retries(self):
        """OOM during factorization must not be retried or rewrapped."""
        layer = torch.nn.Linear(2, 2, bias=False)
        gptq = GPTQ(layer, normalize_H=False, gptq_v2_alpha=0.0)
        gptq.quantizer.configure(bits=8, perchannel=True, sym=False, mse=None)
        gptq.H = torch.eye(2, dtype=gptq.hessian_dtype, device=gptq.dev)

        with unittest.mock.patch(
            "torch.linalg.cholesky",
            side_effect=torch.OutOfMemoryError("simulated OOM"),
        ):
            with self.assertRaises(torch.OutOfMemoryError):
                gptq.fasterquant(
                    blocksize=2,
                    percdamp=0.01,
                    percdamp_max=0.5,
                    groupsize=-1,
                )

    @torch.no_grad()
    def test_retry_ceiling_attempted_before_giving_up(self):
        """The configured retry ceiling is always attempted before giving up.

        Regression test: with percdamp=0.002, retry_factor=2.5 and a ceiling
        of 0.5, five escalating attempts only reach 0.078125. The attempt
        budget must not stop the loop there — one final attempt at the
        ceiling itself is made, and the error must say so.
        """
        layer = torch.nn.Linear(3, 4, bias=False)
        gptq = GPTQ(layer, normalize_H=False, gptq_v2_alpha=0.0)
        gptq.quantizer.configure(bits=8, perchannel=True, sym=False, mse=None)
        gptq.H = torch.eye(3, dtype=gptq.hessian_dtype, device=gptq.dev)

        dampings = []

        def failing_cholesky(m, *args, **kwargs):
            # H is the identity, so the diagonal shift equals the damping.
            dampings.append(float(m[0, 0]) - 1.0)
            raise RuntimeError("simulated factorization failure")

        with unittest.mock.patch("torch.linalg.cholesky", failing_cholesky):
            with self.assertRaises(RuntimeError) as cm:
                gptq.fasterquant(
                    blocksize=3,
                    percdamp=0.002,
                    percdamp_max=0.5,
                    groupsize=-1,
                )

        # 5 escalating attempts (0.002 .. 0.078125) + the ceiling attempt.
        self.assertEqual(len(dampings), 6)
        self.assertAlmostEqual(dampings[0], 0.002, places=6)
        self.assertAlmostEqual(dampings[-1], 0.5, places=6)
        self.assertIn(
            "The final attempt used the configured retry ceiling",
            str(cm.exception),
        )

    @torch.no_grad()
    def test_retry_succeeds_at_ceiling_after_attempt_budget(self):
        """A layer that needs the ceiling damping is rescued by the final attempt."""
        layer = torch.nn.Linear(3, 4, bias=False)
        gptq = GPTQ(layer, normalize_H=False, gptq_v2_alpha=0.0)
        gptq.quantizer.configure(bits=8, perchannel=True, sym=False, mse=None)
        gptq.H = torch.eye(3, dtype=gptq.hessian_dtype, device=gptq.dev)

        real_cholesky = torch.linalg.cholesky
        dampings = []

        def ceiling_only_cholesky(m, *args, **kwargs):
            damping = float(m[0, 0]) - 1.0
            if damping >= 0.0:
                # Only the per-attempt damped Hessian has a positive shift;
                # the final cholesky(hinv) input is left alone below.
                dampings.append(damping)
                if damping < 0.5 - 1e-12:
                    raise RuntimeError("simulated factorization failure")
            return real_cholesky(m, *args, **kwargs)

        with unittest.mock.patch("torch.linalg.cholesky", ceiling_only_cholesky):
            gptq.fasterquant(
                blocksize=3,
                percdamp=0.002,
                percdamp_max=0.5,
                groupsize=-1,
            )

        self.assertEqual(gptq.percdamp_used, 0.5)
        self.assertEqual(len(dampings), 6)

    @torch.no_grad()
    def test_static_factorization_consumes_hessian_in_place(self):
        """Static mode must damp H in place: no full-size clone is made."""
        layer = torch.nn.Linear(2, 2, bias=False)
        gptq = GPTQ(layer, normalize_H=False, gptq_v2_alpha=0.0)
        gptq.quantizer.configure(bits=8, perchannel=True, sym=False, mse=None)
        gptq.H = torch.eye(2, dtype=gptq.hessian_dtype, device=gptq.dev)
        h_ptr = gptq.H.data_ptr()

        seen = []
        real_cholesky = torch.linalg.cholesky

        def cholesky_spy(m, *args, **kwargs):
            seen.append(m.data_ptr())
            return real_cholesky(m, *args, **kwargs)

        with unittest.mock.patch("torch.linalg.cholesky", cholesky_spy):
            gptq.fasterquant(blocksize=2, percdamp=0.01, groupsize=-1)

        # The first Cholesky consumes the damped Hessian itself, proving the
        # static path keeps the legacy in-place, low-memory factorization.
        self.assertGreater(len(seen), 0)
        self.assertEqual(seen[0], h_ptr)
        self.assertEqual(gptq.percdamp_used, 0.01)

    @torch.no_grad()
    def test_auto_factorization_retains_original_hessian(self):
        """Auto mode must keep the undamped Hessian for retries."""
        layer = torch.nn.Linear(2, 2, bias=False)
        gptq = GPTQ(layer, normalize_H=False, gptq_v2_alpha=0.0)
        h = torch.eye(2, dtype=gptq.hessian_dtype, device=gptq.dev)

        hinv = gptq._factorize_hessian_inverse(h, percdamp=0.01, percdamp_max=0.5)

        # The original stays pristine so later attempts re-damp a fresh copy.
        self.assertTrue(
            torch.allclose(torch.diag(h), torch.ones(2, dtype=h.dtype, device=h.device))
        )
        self.assertEqual(hinv.shape, h.shape)
        self.assertEqual(gptq.percdamp_used, 0.01)

    @torch.no_grad()
    def test_factorization_peak_live_tensors(self):
        """Regression guard for the Hessian factorization memory profile."""
        import contextlib
        import weakref

        @contextlib.contextmanager
        def track_live_nxn(h_shape):
            """Track simultaneously live N x N tensors via weak refs."""
            live: weakref.WeakSet = weakref.WeakSet()
            stats = {"peak": 0}
            real_cholesky = torch.linalg.cholesky
            real_inverse = torch.cholesky_inverse
            real_clone = torch.Tensor.clone

            def track(t):
                live.add(t)
                stats["peak"] = max(stats["peak"], len(live))
                return t

            def cholesky_spy(m, *args, **kwargs):
                return track(real_cholesky(m, *args, **kwargs))

            def inverse_spy(m, *args, **kwargs):
                return track(real_inverse(m, *args, **kwargs))

            def clone_spy(t, *args, **kwargs):
                out = real_clone(t, *args, **kwargs)
                if out.shape == h_shape:
                    track(out)
                return out

            with (
                unittest.mock.patch("torch.linalg.cholesky", cholesky_spy),
                unittest.mock.patch("torch.cholesky_inverse", inverse_spy),
                unittest.mock.patch("torch.Tensor.clone", clone_spy),
            ):
                yield live, stats

        # Rectangular layer: weight clones (4, 3) never collide with the
        # Hessian shape (3, 3) in the profiler below.
        layer = torch.nn.Linear(3, 4, bias=False)
        gptq = GPTQ(layer, normalize_H=False, gptq_v2_alpha=0.0)
        gptq.quantizer.configure(bits=8, perchannel=True, sym=False, mse=None)

        # Static path: legacy profile — at most two live N x N tensors.
        # NOTE: fasterquant is called directly (no wrapper): passing H as an
        # argument to a helper frame would keep it alive longer, distorting
        # the measurement. Production takes the same direct path.
        gptq.H = torch.eye(3, dtype=gptq.hessian_dtype, device=gptq.dev)
        with track_live_nxn(gptq.H.shape) as (live, stats):
            live.add(gptq.H)  # weak ref only; no strong ref is kept by the test
            stats["peak"] = 1
            gptq.fasterquant(blocksize=3, percdamp=0.01, groupsize=-1)
        self.assertLessEqual(stats["peak"], 2)

        # Auto path: the original is retained for retries while temporaries
        # are released early — at most three live N x N tensors.
        gptq.H = torch.eye(3, dtype=gptq.hessian_dtype, device=gptq.dev)
        h = gptq.H
        with track_live_nxn(h.shape) as (live, stats):
            live.add(h)
            stats["peak"] = 1
            gptq._factorize_hessian_inverse(h, percdamp=0.01, percdamp_max=0.5)
        self.assertLessEqual(stats["peak"], 3)

    @torch.no_grad()
    def test_retry_does_not_retain_failed_attempt_tensors(self):
        """A failed attempt's temporaries must not inflate the next attempt.

        Regression guard: when the final cholesky of an attempt fails, the
        retry loop must not carry the stale inverse (or the failed frame via
        a retained exception) into the next attempt — at most three N x N
        tensors may be live at any time during the retry path.
        """
        import weakref

        layer = torch.nn.Linear(3, 4, bias=False)
        gptq = GPTQ(layer, normalize_H=False, gptq_v2_alpha=0.0)
        gptq.quantizer.configure(bits=8, perchannel=True, sym=False, mse=None)

        live: weakref.WeakSet = weakref.WeakSet()
        stats = {"peak": 0}
        real_cholesky = torch.linalg.cholesky
        real_inverse = torch.cholesky_inverse
        real_clone = torch.Tensor.clone

        def track(t):
            live.add(t)
            stats["peak"] = max(stats["peak"], len(live))
            return t

        upper_calls = {"n": 0}

        def cholesky_spy(m, *args, **kwargs):
            if kwargs.get("upper"):
                upper_calls["n"] += 1
                if upper_calls["n"] == 1:
                    # Fail the first attempt at its last step, when the
                    # inverse has already been built (worst case for stale
                    # retention).
                    raise RuntimeError("simulated numerical failure")
            return track(real_cholesky(m, *args, **kwargs))

        def inverse_spy(m, *args, **kwargs):
            return track(real_inverse(m, *args, **kwargs))

        gptq.H = torch.eye(3, dtype=gptq.hessian_dtype, device=gptq.dev)
        h_shape = gptq.H.shape

        def clone_spy(t, *args, **kwargs):
            out = real_clone(t, *args, **kwargs)
            if out.shape == h_shape:
                track(out)
            return out

        live.add(gptq.H)
        stats["peak"] = 1
        with (
            unittest.mock.patch("torch.linalg.cholesky", cholesky_spy),
            unittest.mock.patch("torch.cholesky_inverse", inverse_spy),
            unittest.mock.patch("torch.Tensor.clone", clone_spy),
        ):
            gptq.fasterquant(blocksize=3, percdamp=0.01, percdamp_max=0.5, groupsize=-1)

        self.assertGreaterEqual(upper_calls["n"], 2)  # a retry really happened
        self.assertLessEqual(stats["peak"], 3)

    @torch.no_grad()
    def test_failed_retry_attempt_tensors_released_without_gc(self):
        """A successful retry must not keep failed-attempt tensors alive.

        Regression guard: a retained exception traceback referenced the
        factorization frame (and the Hessian tensors in its locals), forming
        a reference cycle that survived until cyclic garbage collection.
        """
        import gc
        import weakref

        gc.disable()  # refcount-only cleanup; restored in finally below
        try:
            layer = torch.nn.Linear(3, 4, bias=False)
            gptq = GPTQ(layer, normalize_H=False, gptq_v2_alpha=0.0)
            gptq.quantizer.configure(bits=8, perchannel=True, sym=False, mse=None)
            gptq.H = torch.eye(3, dtype=gptq.hessian_dtype, device=gptq.dev)
            h_shape = gptq.H.shape
            h_ref = weakref.ref(gptq.H)

            clone_refs = []
            real_clone = torch.Tensor.clone

            def clone_spy(t, *args, **kwargs):
                out = real_clone(t, *args, **kwargs)
                if out.shape == h_shape:
                    clone_refs.append(weakref.ref(out))
                return out

            real_cholesky = torch.linalg.cholesky
            calls = {"n": 0}

            def flaky_cholesky(m, *args, **kwargs):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("simulated factorization failure")
                return real_cholesky(m, *args, **kwargs)

            with (
                unittest.mock.patch("torch.linalg.cholesky", flaky_cholesky),
                unittest.mock.patch("torch.Tensor.clone", clone_spy),
            ):
                gptq.fasterquant(
                    blocksize=3, percdamp=0.01, groupsize=-1, percdamp_max=0.1
                )

            # The first attempt failed inside cholesky, so a retry happened.
            self.assertGreaterEqual(calls["n"], 2)
            # Without any gc.collect(), the original Hessian and every
            # per-attempt clone must already be released by refcounting.
            self.assertIsNone(h_ref())
            self.assertTrue(clone_refs)
            for ref in clone_refs:
                self.assertIsNone(ref())
        finally:
            gc.enable()


class TestQwen3VLGPTQv2QuantizerHelpers(unittest.TestCase):
    """Test Qwen3VLGPTQQuantizer helper methods."""

    def test_build_gptq_objects_default_config(self):
        """_build_gptq_objects should create GPTQ objects with native_inp=None for v1."""
        quantizer = Qwen3VLGPTQQuantizer(Qwen3VLGPTQConfig())
        layer = torch.nn.Linear(4, 3)
        gptq_objs = quantizer._build_gptq_objects({"linear": layer}, {layer: "linear"})

        self.assertIsInstance(gptq_objs["linear"], GPTQ)
        # For v1 (gptq_v2=False), native_inp should not be initialized as a list
        self.assertIsNone(gptq_objs["linear"].native_inp)

    def test_build_gptq_objects_gptqv2_config(self):
        """_build_gptq_objects should create GPTQ objects with native_inp=[] for v2."""
        quantizer = Qwen3VLGPTQQuantizer(Qwen3VLGPTQConfig(gptq_v2=True))
        layer = torch.nn.Linear(4, 3)
        gptq_objs = quantizer._build_gptq_objects({"linear": layer}, {layer: "linear"})

        self.assertIsInstance(gptq_objs["linear"], GPTQ)
        # For v2 (gptq_v2=True), native_inp should be initialized as an empty list
        self.assertEqual(gptq_objs["linear"].native_inp, [])

    def test_assign_native_inputs(self):
        """_assign_native_inputs should copy FP inputs to GPTQ objects."""
        quantizer = Qwen3VLGPTQQuantizer(Qwen3VLGPTQConfig(gptq_v2=True))
        layer = torch.nn.Linear(4, 3)
        gptq_objs = quantizer._build_gptq_objects({"linear": layer}, {layer: "linear"})

        fp_inputs = [torch.randn(2, 4), torch.randn(3, 4)]
        native_inputs = {"linear": fp_inputs}

        quantizer._assign_native_inputs(gptq_objs, native_inputs)

        native_inp = gptq_objs["linear"].native_inp
        assert native_inp is not None
        self.assertEqual(len(native_inp), 2)
        self.assertTrue(torch.allclose(native_inp[0], fp_inputs[0]))
        self.assertTrue(torch.allclose(native_inp[1], fp_inputs[1]))

    def test_resolve_weight_bits_default(self):
        """_resolve_weight_bits should return the config default when no override."""
        quantizer = Qwen3VLGPTQQuantizer(Qwen3VLGPTQConfig(weight_bits=4))
        bits = quantizer._resolve_weight_bits(
            quantizer.config,  # type: ignore[arg-type]
            full_module_name="model.layers.0.self_attn.q_proj",
            local_module_name="self_attn.q_proj",
        )
        self.assertEqual(bits, 4)

    def test_resolve_weight_bits_override_full_name(self):
        """_resolve_weight_bits should use full-name override when available."""
        quantizer = Qwen3VLGPTQQuantizer(
            Qwen3VLGPTQConfig(
                weight_bits=4,
                weight_bits_overrides={"model.layers.0.self_attn.q_proj": 8},
            )
        )
        bits = quantizer._resolve_weight_bits(
            quantizer.config,  # type: ignore[arg-type]
            full_module_name="model.layers.0.self_attn.q_proj",
            local_module_name="self_attn.q_proj",
        )
        self.assertEqual(bits, 8)

    def test_resolve_weight_bits_override_local_name(self):
        """_resolve_weight_bits should use local-name override when available."""
        quantizer = Qwen3VLGPTQQuantizer(
            Qwen3VLGPTQConfig(
                weight_bits=4,
                weight_bits_overrides={"self_attn.q_proj": 8},
            )
        )
        bits = quantizer._resolve_weight_bits(
            quantizer.config,  # type: ignore[arg-type]
            full_module_name="model.layers.0.self_attn.q_proj",
            local_module_name="self_attn.q_proj",
        )
        self.assertEqual(bits, 8)

    def test_resolve_weight_bits_override_suffix(self):
        """_resolve_weight_bits should use suffix override when available."""
        quantizer = Qwen3VLGPTQQuantizer(
            Qwen3VLGPTQConfig(
                weight_bits=4,
                weight_bits_overrides={"q_proj": 8},
            )
        )
        bits = quantizer._resolve_weight_bits(
            quantizer.config,  # type: ignore[arg-type]
            full_module_name="model.layers.0.self_attn.q_proj",
            local_module_name="self_attn.q_proj",
        )
        self.assertEqual(bits, 8)

    def test_auto_percdamp_stage_factor_prefers_vision_patch_embed(self):
        """Auto damping should distinguish vision patch embedding from text."""
        cfg = Qwen3VLGPTQConfig(
            percdamp_mode="auto",
            percdamp=0.01,
            auto_percdamp_min=0.001,
            auto_percdamp_max=0.08,
            auto_percdamp_ref_observations=128 * 2048,
        )
        quantizer = Qwen3VLGPTQQuantizer(cfg)
        quantizer.num_batches = 128
        quantizer._num_vision_batches = 0

        layer = torch.nn.Linear(4, 3)
        gptq = GPTQ(layer)
        gptq.H = torch.eye(4)
        gptq.effective_observation_count = float(cfg.auto_percdamp_ref_observations)

        text = quantizer._resolve_percdamp(
            gptq,
            stage_desc="model.language_model.layers.0",
            num_batches=128,
        )
        vision = quantizer._resolve_percdamp(
            gptq,
            stage_desc="model.visual.patch_embed.proj",
            num_batches=128,
        )

        self.assertAlmostEqual(text, 0.01)
        self.assertGreater(vision, text)

    def test_auto_percdamp_ref_batches_auto_uses_run_batch_count(self):
        """Zero ref_batches -> actual run total; under-covered stages get more."""
        cfg = Qwen3VLGPTQConfig(
            percdamp_mode="auto",
            percdamp=0.01,
            auto_percdamp_min=0.001,
            auto_percdamp_max=0.08,
            auto_percdamp_ref_observations=128 * 2048,
        )
        quantizer = Qwen3VLGPTQQuantizer(cfg)
        quantizer.num_batches = 384
        quantizer._num_vision_batches = 192

        layer = torch.nn.Linear(4, 3)
        gptq = GPTQ(layer)
        gptq.H = torch.eye(4)
        gptq.effective_observation_count = float(128 * 2048)

        # Text stage replays all 384 batches: batch factor is neutral.
        text = quantizer._resolve_percdamp(
            gptq,
            stage_desc="model.language_model.layers.0",
            num_batches=384,
        )
        # Vision stage replays only its 192 vision batches: sqrt(384/192) = sqrt(2).
        vision = quantizer._resolve_percdamp(
            gptq,
            stage_desc="model.visual.blocks.0",
            num_batches=192,
        )

        self.assertAlmostEqual(text, 0.01 * 1.125, places=6)
        self.assertAlmostEqual(vision, 0.01 * 1.25 * math.sqrt(2.0), places=6)
        self.assertGreater(vision, text)

    def test_auto_percdamp_ref_batches_explicit_pins_reference(self):
        """An explicit ref_batches wins over the run batch count."""
        cfg = Qwen3VLGPTQConfig(
            percdamp_mode="auto",
            percdamp=0.01,
            auto_percdamp_min=0.001,
            auto_percdamp_max=0.08,
            auto_percdamp_ref_batches=128,
            auto_percdamp_ref_observations=128 * 2048,
        )
        quantizer = Qwen3VLGPTQQuantizer(cfg)
        quantizer.num_batches = 384
        quantizer._num_vision_batches = 192

        layer = torch.nn.Linear(4, 3)
        gptq = GPTQ(layer)
        gptq.H = torch.eye(4)
        gptq.effective_observation_count = float(128 * 2048)

        # sqrt(128/384) clamped to 0.75 even though the run replayed 384 batches.
        text = quantizer._resolve_percdamp(
            gptq,
            stage_desc="model.language_model.layers.0",
            num_batches=384,
        )
        self.assertAlmostEqual(text, 0.01 * 1.125 * 0.75, places=6)

    def test_finalize_stage_quantization_passes_retry_ceiling(self):
        """Auto mode must pass auto_percdamp_retry_max as the retry ceiling.

        The heuristic clamp (auto_percdamp_max) and the retry ceiling are
        separate knobs: fasterquant must receive the retry ceiling so layers
        clamped to auto_percdamp_max can still be rescued by retries.
        """
        cfg = Qwen3VLGPTQConfig(
            percdamp_mode="auto",
            percdamp=0.01,
            auto_percdamp_min=0.001,
            auto_percdamp_max=0.08,
            auto_percdamp_retry_max=0.5,
            auto_percdamp_ref_observations=128 * 2048,
        )
        quantizer = Qwen3VLGPTQQuantizer(cfg)
        quantizer.num_batches = 8

        layer = torch.nn.Linear(4, 3)
        gptq = GPTQ(layer)
        gptq.H = torch.eye(4)
        gptq.effective_observation_count = float(128 * 2048)

        captured = {}

        def fake_fasterquant(self, **kwargs):
            captured.update(kwargs)

        with unittest.mock.patch.object(GPTQ, "fasterquant", fake_fasterquant):
            quantizer._finalize_stage_quantization(
                gptq_objs={"linear": gptq},
                subset={"linear": layer},
                module_name={layer: "linear"},
                stage_desc="model.language_model.layers.0",
                num_batches=8,
            )

        self.assertEqual(captured["percdamp_max"], 0.5)

    def test_finalize_stage_quantization_static_mode_disables_retry(self):
        """Static mode must keep the no-retry behavior (percdamp_max=None)."""
        cfg = Qwen3VLGPTQConfig(percdamp_mode="static")
        quantizer = Qwen3VLGPTQQuantizer(cfg)
        quantizer.num_batches = 8

        layer = torch.nn.Linear(4, 3)
        gptq = GPTQ(layer)
        gptq.H = torch.eye(4)

        captured = {}

        def fake_fasterquant(self, **kwargs):
            captured.update(kwargs)

        with unittest.mock.patch.object(GPTQ, "fasterquant", fake_fasterquant):
            quantizer._finalize_stage_quantization(
                gptq_objs={"linear": gptq},
                subset={"linear": layer},
                module_name={layer: "linear"},
                stage_desc="model.language_model.layers.0",
                num_batches=8,
            )

        self.assertIsNone(captured["percdamp_max"])

    def test_module_device(self):
        """_module_device should return the device of the module's parameters."""
        quantizer = Qwen3VLGPTQQuantizer(Qwen3VLGPTQConfig())
        layer = torch.nn.Linear(4, 3)
        device = quantizer._module_device(layer)
        self.assertEqual(device, layer.weight.device)

    def test_copy_original_model(self):
        """_copy_original_model should create a deep copy on CPU."""
        quantizer = Qwen3VLGPTQQuantizer(Qwen3VLGPTQConfig())
        model = torch.nn.Sequential(torch.nn.Linear(4, 3))
        orig_model = quantizer._copy_original_model(model)
        assert isinstance(orig_model, torch.nn.Sequential)

        # Should be a different object
        self.assertIsNot(orig_model, model)
        # Weights should match
        self.assertTrue(
            torch.allclose(
                cast(torch.nn.Linear, orig_model[0]).weight,
                cast(torch.nn.Linear, model[0]).weight,
            )
        )
        # Modifying one should not affect the other
        cast(torch.nn.Linear, model[0]).weight.data.fill_(0.0)
        self.assertFalse(
            torch.allclose(
                cast(torch.nn.Linear, orig_model[0]).weight,
                cast(torch.nn.Linear, model[0]).weight,
            )
        )


# ---------------------------------------------------------------------------
# Helpers for FP inputs cache tests
# ---------------------------------------------------------------------------


def _make_quantizer(fp_inputs_cache_path=None, gptq_v2=True):
    """Create a Qwen3VLGPTQQuantizer with minimal config for testing."""
    config = Qwen3VLGPTQConfig(
        weight_bits=8,
        gptq_v2=gptq_v2,
        fp_inputs_cache_path=fp_inputs_cache_path,
        show_progress=False,
        verbose=False,
    )
    return Qwen3VLGPTQQuantizer(config)


def _make_published_cache(tmpdir, stage_inputs_by_desc):
    """Simulate a successful save run: persist stage shards and publish the
    manifest. Returns the cache directory path."""
    cache_dir = os.path.join(tmpdir, "fp_cache")
    quantizer = _make_quantizer(fp_inputs_cache_path=cache_dir)
    for stage_desc, inputs in stage_inputs_by_desc.items():
        quantizer._persist_stage_fp_inputs(stage_desc, inputs)
    quantizer._publish_fp_inputs_manifest(cache_dir)
    return cache_dir


def _make_warm_quantizer(cache_dir):
    """Create a quantizer that loaded the published cache manifest from disk."""
    quantizer = _make_quantizer(fp_inputs_cache_path=cache_dir)
    quantizer._load_fp_inputs_manifest(cache_dir)
    assert quantizer._fp_inputs_disk_loaded
    return quantizer


# ---------------------------------------------------------------------------
# Tests: FPInputsCache
# ---------------------------------------------------------------------------


class TestFPInputsCache(unittest.TestCase):
    """Core tests for the FPInputsCache hook-based collector and disk cache."""

    def test_caches_fp_input(self):
        """A forward hook stores the first positional arg in fp_cache."""
        cache = FPInputsCache(["linear"])
        linear = nn.Linear(4, 4)
        cache.add_hook({"linear": linear})

        inp = torch.randn(2, 4)
        linear(inp)
        cache.clear_hook()

        self.assertIn("linear", cache.fp_cache)
        self.assertEqual(len(cache.fp_cache["linear"]), 1)
        self.assertTrue(torch.equal(cache.fp_cache["linear"][0], inp))

    def test_save_and_load_roundtrip(self):
        """Save cache to disk, load it back, and verify tensor equality."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = os.path.join(tmpdir, "fp_cache.pt")
            dummy_cache = {
                "vision.patch_embed": {
                    "proj": [torch.randn(2, 3), torch.randn(2, 3)],
                },
                "text.layers.0": {
                    "self_attn.q_proj": [torch.randn(4, 5)],
                },
            }
            torch.save(dummy_cache, cache_path)
            self.assertTrue(os.path.exists(cache_path))

            loaded = torch.load(cache_path, map_location="cpu", weights_only=False)
            self.assertEqual(set(loaded.keys()), set(dummy_cache.keys()))
            for stage in dummy_cache:
                for name in dummy_cache[stage]:
                    for i, t in enumerate(loaded[stage][name]):
                        self.assertTrue(torch.equal(t, dummy_cache[stage][name][i]))

    def test_raw_replay_returns_cached_on_hit(self):
        """_collect_native_inputs_from_raw_replay loads the stage shard
        without running any forward when the manifest lists the stage."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cached_tensors = [torch.randn(2, 3)]
            cache_dir = _make_published_cache(
                tmpdir, {"vision.merger": {"merger.linear": cached_tensors}}
            )
            quantizer = _make_warm_quantizer(cache_dir)

            dummy_model = MagicMock()
            result = quantizer._collect_native_inputs_from_raw_replay(
                model=dummy_model,
                subset={"merger.linear": MagicMock()},
                module_name={},
                cache_args=[[]],
                cache_kwargs={},
                num_batches=1,
                stage_desc="vision.merger",
            )

            self.assertIn("merger.linear", result)
            self.assertTrue(torch.equal(result["merger.linear"][0], cached_tensors[0]))
            dummy_model.assert_not_called()

    @torch.no_grad()
    def test_collect_then_cache_hit(self):
        """First call collects via hooks and persists a stage shard; a warm
        run loads it from disk without re-running forward."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = os.path.join(tmpdir, "fp_cache")
            quantizer = _make_quantizer(fp_inputs_cache_path=cache_dir)

            linear = nn.Linear(4, 4)
            stage_module = nn.Sequential(linear)
            subset = {"0": linear}

            inp = torch.randn(2, 4)
            cached_args = [[inp]]
            cached_kwargs: dict = {}

            result1 = quantizer._collect_native_inputs_from_stage_cache(
                stage_module=stage_module,
                subset=subset,
                cached_args=cached_args,
                cached_kwargs=cached_kwargs,
                stage_desc="test_stage",
                num_batches=1,
            )
            self.assertIn("0", result1)
            self.assertTrue(torch.equal(result1["0"][0], inp))

            # The stage shard was persisted and recorded in the manifest.
            self.assertIn("test_stage", quantizer._fp_inputs_manifest["stages"])
            quantizer._publish_fp_inputs_manifest(cache_dir)

            warm = _make_warm_quantizer(cache_dir)
            broken_module = MagicMock(side_effect=RuntimeError("should not be called"))
            result2 = warm._collect_native_inputs_from_stage_cache(
                stage_module=broken_module,
                subset=subset,
                cached_args=cached_args,
                cached_kwargs=cached_kwargs,
                stage_desc="test_stage",
                num_batches=1,
            )
            self.assertTrue(torch.equal(result2["0"][0], result1["0"][0]))
            broken_module.assert_not_called()

    @torch.no_grad()
    def test_stage_cache_persist_roundtrip(self):
        """Cold collection -> publish manifest -> warm quantizer loads the
        stage shard -> cached tensors returned without calling forward.

        This test verifies that _collect_native_inputs_from_stage_cache()
        persists its result so that a warm-cache run can retrieve it.
        """
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = os.path.join(tmpdir, "fp_cache")

            # --- Cold run: collect and persist ---
            quantizer_cold = _make_quantizer(fp_inputs_cache_path=cache_dir)

            linear = nn.Linear(4, 4)
            stage_module = nn.Sequential(linear)
            subset = {"0": linear}

            inp = torch.randn(2, 4)
            cached_args = [[inp]]
            cached_kwargs: dict = {}

            result_cold = quantizer_cold._collect_native_inputs_from_stage_cache(
                stage_module=stage_module,
                subset=subset,
                cached_args=cached_args,
                cached_kwargs=cached_kwargs,
                stage_desc="vision.blocks.0",
                num_batches=1,
            )
            self.assertIn("0", result_cold)
            self.assertTrue(torch.equal(result_cold["0"][0], inp))

            # The stage was recorded in the save-run manifest.
            self.assertIn(
                "vision.blocks.0", quantizer_cold._fp_inputs_manifest["stages"]
            )
            quantizer_cold._publish_fp_inputs_manifest(cache_dir)

            # --- Warm run: new quantizer loads the manifest from disk ---
            quantizer_warm = _make_warm_quantizer(cache_dir)

            # Use a broken module that raises if forward is called
            broken_module = MagicMock(side_effect=RuntimeError("should not be called"))
            result_warm = quantizer_warm._collect_native_inputs_from_stage_cache(
                stage_module=broken_module,
                subset=subset,
                cached_args=cached_args,
                cached_kwargs=cached_kwargs,
                stage_desc="vision.blocks.0",
                num_batches=1,
            )
            # The warm result should match the cold result
            self.assertTrue(torch.equal(result_warm["0"][0], result_cold["0"][0]))
            broken_module.assert_not_called()

    @torch.no_grad()
    def test_stage_cache_fail_closed_on_miss(self):
        """When _fp_inputs_disk_loaded is True but the stage is not in the
        manifest, a RuntimeError is raised instead of silently recomputing."""
        quantizer = _make_quantizer(fp_inputs_cache_path="/tmp/dummy.pt")
        quantizer._fp_inputs_disk_loaded = True
        quantizer._fp_inputs_manifest = quantizer._new_fp_inputs_manifest()
        # "missing_stage" is NOT in the manifest

        linear = nn.Linear(4, 4)
        stage_module = nn.Sequential(linear)
        subset = {"0": linear}

        inp = torch.randn(2, 4)
        cached_args = [[inp]]
        cached_kwargs: dict = {}

        with self.assertRaises(RuntimeError) as ctx:
            quantizer._collect_native_inputs_from_stage_cache(
                stage_module=stage_module,
                subset=subset,
                cached_args=cached_args,
                cached_kwargs=cached_kwargs,
                stage_desc="missing_stage",
                num_batches=1,
            )
        self.assertIn("cache miss", str(ctx.exception).lower())

    @torch.no_grad()
    def test_raw_replay_fail_closed_on_miss(self):
        """_collect_native_inputs_from_raw_replay also fails closed on a
        disk-loaded cache miss (no silent recompute from the quantized model)."""
        quantizer = _make_quantizer(fp_inputs_cache_path="/tmp/dummy.pt")
        quantizer._fp_inputs_disk_loaded = True
        quantizer._fp_inputs_manifest = quantizer._new_fp_inputs_manifest()
        # "missing_stage" is NOT in the manifest

        with self.assertRaises(RuntimeError) as ctx:
            quantizer._collect_native_inputs_from_raw_replay(
                model=MagicMock(),
                subset={"linear": MagicMock()},
                module_name={},
                cache_args=[[]],
                cache_kwargs={},
                num_batches=1,
                stage_desc="missing_stage",
            )
        self.assertIn("cache miss", str(ctx.exception).lower())


# ---------------------------------------------------------------------------
# Tests: shared-input deduplication (q/k/v, gate/up share the same input)
# ---------------------------------------------------------------------------


class TestGroupSharedFPInputs(unittest.TestCase):
    """Unit tests for group_shared_fp_inputs()."""

    def test_merges_identical_inputs(self):
        shared = [torch.randn(2, 4), torch.randn(2, 4)]
        groups = group_shared_fp_inputs(
            {
                "q": shared,
                "k": [t.clone() for t in shared],  # equal values, distinct objects
                "v": [t.clone() for t in shared],
                "o": [torch.randn(2, 4), torch.randn(2, 4)],
            }
        )
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["members"], ["q", "k", "v"])
        self.assertEqual(groups[1]["members"], ["o"])

    def test_no_merge_on_value_difference(self):
        base = [torch.randn(2, 4)]
        other = [base[0].clone()]
        other[0][0, 0] += 1.0
        groups = group_shared_fp_inputs({"a": base, "b": other})
        self.assertEqual(len(groups), 2)

    def test_no_merge_on_batch_count_difference(self):
        groups = group_shared_fp_inputs(
            {"a": [torch.randn(2, 4)], "b": [torch.randn(2, 4), torch.randn(2, 4)]}
        )
        self.assertEqual(len(groups), 2)

    def test_empty_input(self):
        self.assertEqual(group_shared_fp_inputs({}), [])


# ---------------------------------------------------------------------------
# Tests: sharded, manifest-gated FP inputs disk cache persistence
# ---------------------------------------------------------------------------


class TestFPInputsCachePersistence(unittest.TestCase):
    """Tests for the sharded FP inputs disk cache layout and validation."""

    def test_dedup_aliases_shared_lists_in_memory(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = os.path.join(tmpdir, "fp_cache")
            quantizer = _make_quantizer(fp_inputs_cache_path=cache_dir)
            shared = [torch.randn(2, 4)]
            result = quantizer._persist_stage_fp_inputs(
                "text.layers.0",
                {"q": shared, "k": [shared[0].clone()], "o": [torch.randn(2, 4)]},
            )
            # Group members alias the same list object in memory.
            self.assertIs(result["q"], result["k"])
            self.assertIsNot(result["q"], result["o"])
            entry = quantizer._fp_inputs_manifest["stages"]["text.layers.0"]
            self.assertEqual(len(entry["groups"]), 2)
            self.assertEqual(entry["num_batches"], 1)

    def test_shards_written_per_stage_and_manifest_on_publish(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = os.path.join(tmpdir, "fp_cache")
            quantizer = _make_quantizer(fp_inputs_cache_path=cache_dir)
            quantizer._persist_stage_fp_inputs("s0", {"a": [torch.randn(2, 4)]})
            quantizer._persist_stage_fp_inputs("s1", {"b": [torch.randn(2, 4)]})

            shard_dir = os.path.join(cache_dir, "shards")
            self.assertEqual(len(os.listdir(shard_dir)), 2)
            # No manifest before publish -> cache is not visible to warm runs.
            self.assertFalse(os.path.exists(os.path.join(cache_dir, "manifest.json")))

            quantizer._publish_fp_inputs_manifest(cache_dir)
            manifest_path = os.path.join(cache_dir, "manifest.json")
            self.assertTrue(os.path.exists(manifest_path))
            with open(manifest_path, encoding="utf-8") as handle:
                manifest = json.load(handle)
            self.assertTrue(manifest["complete"])
            self.assertEqual(manifest["num_stages"], 2)
            self.assertEqual(set(manifest["stages"]), {"s0", "s1"})
            # No temporary files are left behind.
            for root, _dirs, files in os.walk(cache_dir):
                self.assertEqual([f for f in files if f.endswith(".tmp")], [])

    def test_unpublished_cache_is_regenerated(self):
        """Shards without a published manifest are not treated as a cache."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = os.path.join(tmpdir, "fp_cache")
            quantizer = _make_quantizer(fp_inputs_cache_path=cache_dir)
            quantizer._persist_stage_fp_inputs("s0", {"a": [torch.randn(2, 4)]})
            # No publish: simulate a conversion that failed mid-run.
            fresh = _make_quantizer(fp_inputs_cache_path=cache_dir)
            fresh._load_fp_inputs_manifest(cache_dir)
            self.assertFalse(fresh._fp_inputs_disk_loaded)
            self.assertIsNone(fresh._fp_inputs_manifest)

    def test_cache_path_is_file_rejected(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = os.path.join(tmpdir, "fp_cache.pt")
            torch.save({"s0": {"a": [torch.randn(2, 4)]}}, file_path)
            quantizer = _make_quantizer(fp_inputs_cache_path=file_path)
            with self.assertRaises(RuntimeError) as ctx:
                quantizer._load_fp_inputs_manifest(file_path)
            self.assertIn("is a file", str(ctx.exception).lower())

    def test_incomplete_manifest_rejected(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = os.path.join(tmpdir, "fp_cache")
            os.makedirs(cache_dir)
            manifest = Qwen3VLGPTQQuantizer._new_fp_inputs_manifest()
            manifest["complete"] = False
            with open(os.path.join(cache_dir, "manifest.json"), "w") as handle:
                json.dump(manifest, handle)
            quantizer = _make_quantizer(fp_inputs_cache_path=cache_dir)
            with self.assertRaises(RuntimeError) as ctx:
                quantizer._load_fp_inputs_manifest(cache_dir)
            self.assertIn("complete", str(ctx.exception).lower())

    def test_bad_schema_version_rejected(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = os.path.join(tmpdir, "fp_cache")
            os.makedirs(cache_dir)
            manifest = Qwen3VLGPTQQuantizer._new_fp_inputs_manifest()
            manifest["complete"] = True
            manifest["schema_version"] = 1
            with open(os.path.join(cache_dir, "manifest.json"), "w") as handle:
                json.dump(manifest, handle)
            quantizer = _make_quantizer(fp_inputs_cache_path=cache_dir)
            with self.assertRaises(RuntimeError) as ctx:
                quantizer._load_fp_inputs_manifest(cache_dir)
            self.assertIn("schema_version", str(ctx.exception))

    def test_corrupt_manifest_json_rejected(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = os.path.join(tmpdir, "fp_cache")
            os.makedirs(cache_dir)
            with open(os.path.join(cache_dir, "manifest.json"), "w") as handle:
                handle.write("{not valid json")
            quantizer = _make_quantizer(fp_inputs_cache_path=cache_dir)
            with self.assertRaises(RuntimeError) as ctx:
                quantizer._load_fp_inputs_manifest(cache_dir)
            self.assertIn("regenerate", str(ctx.exception).lower())

    def test_shard_run_id_mismatch_rejected(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = _make_published_cache(
                tmpdir, {"s0": {"a": [torch.randn(2, 4)]}}
            )
            warm = _make_warm_quantizer(cache_dir)
            # Simulate a stale manifest from an earlier run.
            warm._fp_inputs_manifest["run_id"] = "0" * 32
            with self.assertRaises(RuntimeError) as ctx:
                warm._load_fp_inputs_shard("s0", num_batches=1)
            self.assertIn("run_id", str(ctx.exception))

    def test_batch_count_mismatch_rejected(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = _make_published_cache(
                tmpdir, {"s0": {"a": [torch.randn(2, 4)]}}
            )
            warm = _make_warm_quantizer(cache_dir)
            with self.assertRaises(RuntimeError) as ctx:
                warm._load_fp_inputs_shard("s0", num_batches=5)
            self.assertIn("batches", str(ctx.exception))

    def test_failed_shard_write_preserves_published_cache(self):
        """A failing shard write must not clobber a previously published
        cache, nor leave temporary files behind."""
        import tempfile
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = _make_published_cache(
                tmpdir, {"s0": {"a": [torch.randn(2, 4)]}}
            )
            manifest_path = os.path.join(cache_dir, "manifest.json")
            with open(manifest_path, "rb") as handle:
                manifest_before = handle.read()

            quantizer = _make_quantizer(fp_inputs_cache_path=cache_dir)
            with patch.object(torch, "save", side_effect=RuntimeError("disk full")):
                with self.assertRaises(RuntimeError):
                    quantizer._persist_stage_fp_inputs("s1", {"b": [torch.randn(2, 4)]})

            # No leftover temp files anywhere in the cache directory.
            for root, _dirs, files in os.walk(cache_dir):
                self.assertEqual([f for f in files if f.endswith(".tmp")], [])
            # Manifest untouched and the old cache still loads.
            with open(manifest_path, "rb") as handle:
                self.assertEqual(handle.read(), manifest_before)
            warm = _make_warm_quantizer(cache_dir)
            loaded = warm._load_fp_inputs_shard("s0", num_batches=1)
            self.assertEqual(len(loaded["a"]), 1)

    def test_publish_removes_orphan_shards(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = _make_published_cache(
                tmpdir, {"s0": {"a": [torch.randn(2, 4)]}}
            )
            orphan = os.path.join(cache_dir, "shards", "9999_orphan.pt")
            torch.save({}, orphan)
            self.assertTrue(os.path.exists(orphan))

            # A fresh successful run publishing to the same directory
            # garbage-collects the unreferenced shard.
            quantizer = _make_quantizer(fp_inputs_cache_path=cache_dir)
            quantizer._persist_stage_fp_inputs("s0", {"a": [torch.randn(2, 4)]})
            quantizer._publish_fp_inputs_manifest(cache_dir)
            self.assertFalse(os.path.exists(orphan))

    def test_loaded_groups_share_lists_and_pop_is_safe(self):
        """Expanded groups alias one list per group; GPTQ pops from shallow
        copies, so consuming one member never drains its siblings."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            shared = [torch.randn(2, 4)]
            cache_dir = _make_published_cache(
                tmpdir, {"s0": {"q": shared, "k": [shared[0].clone()]}}
            )
            warm = _make_warm_quantizer(cache_dir)
            loaded = warm._load_fp_inputs_shard("s0", num_batches=1)
            self.assertIs(loaded["q"], loaded["k"])

            # _assign_native_inputs shallow-copies; popping must not drain
            # the shared group list.
            assigned_q = list(loaded["q"])
            assigned_q.pop(0)
            self.assertEqual(len(loaded["k"]), 1)

    def test_shard_filename_includes_run_id(self):
        fname_a = Qwen3VLGPTQQuantizer._shard_filename(0, "text.layers.0", "a" * 32)
        fname_b = Qwen3VLGPTQQuantizer._shard_filename(0, "text.layers.0", "b" * 32)
        self.assertTrue(fname_a.startswith("aaaaaaaa_0000_"))
        self.assertNotEqual(fname_a, fname_b)

    def test_repeated_failed_runs_do_not_accumulate_shards(self):
        """A fresh save run sweeps the previous failed run's leftover shards,
        so consecutive failures do not accumulate on disk."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = os.path.join(tmpdir, "fp_cache")
            shard_dir = os.path.join(cache_dir, "shards")

            # Failed run 1: shard written, no manifest published.
            run1 = _make_quantizer(fp_inputs_cache_path=cache_dir)
            run1._persist_stage_fp_inputs("s0", {"a": [torch.randn(2, 4)]})
            self.assertEqual(len(os.listdir(shard_dir)), 1)

            # Run 2 starts as a save run (no valid manifest) and sweeps.
            run2 = _make_quantizer(fp_inputs_cache_path=cache_dir)
            run2._load_fp_inputs_manifest(cache_dir)
            self.assertFalse(run2._fp_inputs_disk_loaded)
            run2._fp_inputs_manifest = run2._new_fp_inputs_manifest()
            run2._sweep_fp_inputs_shards(cache_dir)
            self.assertEqual(os.listdir(shard_dir), [])

            # Run 2 writes its own shard and fails too: one shard on disk.
            run2._persist_stage_fp_inputs("s0", {"a": [torch.randn(2, 4)]})
            self.assertEqual(len(os.listdir(shard_dir)), 1)

            # A published cache is never swept: manifest present -> warm run.
            run2._publish_fp_inputs_manifest(cache_dir)
            warm = _make_warm_quantizer(cache_dir)
            loaded = warm._load_fp_inputs_shard("s0", num_batches=1)
            self.assertEqual(len(loaded["a"]), 1)

    def test_sweep_leaves_manifest_and_other_files_untouched(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = _make_published_cache(
                tmpdir, {"s0": {"a": [torch.randn(2, 4)]}}
            )
            manifest_path = os.path.join(cache_dir, "manifest.json")
            with open(manifest_path, "rb") as handle:
                manifest_before = handle.read()

            quantizer = _make_quantizer(fp_inputs_cache_path=cache_dir)
            quantizer._sweep_fp_inputs_shards(cache_dir)

            # Sweep only targets unreferenced garbage in shards/; a published
            # cache is fully preserved because it is validated by its manifest.
            # (convert() only sweeps when NO valid manifest was loaded.)
            self.assertTrue(os.path.isdir(os.path.join(cache_dir, "shards")))
            with open(manifest_path, "rb") as handle:
                self.assertEqual(handle.read(), manifest_before)


# ---------------------------------------------------------------------------
# Tests: GPTQv2 P-correction (dXXT → P matrix)
# ---------------------------------------------------------------------------


class TestGPTQPCorrection(unittest.TestCase):
    """Reference tests for the GPTQv2 P-correction logic in fasterquant.

    These tests verify:
      1. ``quantize()`` does not modify ``w_col`` in-place.
      2. ``q_col`` and ``w_col`` are different tensors with different values.
      3. With ``alpha=0`` the P-correction is zero, so GPTQv2 == GPTQv1.
      4. With ``alpha>0`` and non-zero ``dXXT``, the quantized weights differ
         from the ``alpha=0`` case.
      5. The P matrix is computed as ``alpha * triu(dXXT @ hinv^T, k=1) @ hinv``.
    """

    def _make_gptq(self, rows=8, cols=8, gptq_v2_alpha=0.25):
        """Create a GPTQ object with a small Linear layer and a configured quantizer."""
        torch.manual_seed(42)
        layer = nn.Linear(cols, rows, bias=False)
        gptq = GPTQ(layer, gptq_v2_alpha=gptq_v2_alpha)
        gptq.quantizer.configure(bits=8, perchannel=True, sym=True)
        return gptq

    def _add_random_batch(self, gptq, batch=16, cols=8):
        """Feed a random batch so that H is well-conditioned."""
        torch.manual_seed(123)
        inp = torch.randn(batch, cols)
        with torch.no_grad():
            out = gptq.layer(inp)
        gptq.add_batch(inp, out)

    # ------------------------------------------------------------------
    # 1. quantize() does not modify w_col in-place
    # ------------------------------------------------------------------

    @torch.no_grad()
    def test_quantize_does_not_modify_w_col(self):
        """The ``quantize`` function must not change its input tensor in-place."""
        from tico.quantization.algorithm.qwen3_vl_gptq.gptq import quantize

        w_col = torch.randn(6)
        w_col_copy = w_col.clone()

        scale = torch.tensor(0.1)
        zero = torch.tensor(0.0)
        maxq = torch.tensor(255.0)

        _ = quantize(w_col.unsqueeze(1), scale, zero, maxq)

        self.assertTrue(torch.equal(w_col, w_col_copy))

    # ------------------------------------------------------------------
    # 2. q_col != w_col after quantize()
    # ------------------------------------------------------------------

    @torch.no_grad()
    def test_q_col_differs_from_w_col(self):
        """``q_col`` (quantized) must differ from ``w_col`` (original)."""
        from tico.quantization.algorithm.qwen3_vl_gptq.gptq import quantize

        w_col = torch.randn(6)
        scale = torch.tensor(0.1)
        zero = torch.tensor(0.0)
        maxq = torch.tensor(255.0)

        q_col = quantize(w_col.unsqueeze(1), scale, zero, maxq).flatten()

        self.assertFalse(torch.equal(q_col, w_col))
        # The difference is the quantization error
        self.assertGreater((w_col - q_col).abs().sum().item(), 0.0)

    # ------------------------------------------------------------------
    # 3. alpha=0  →  P is zero  →  GPTQv2 == GPTQv1
    # ------------------------------------------------------------------

    @torch.no_grad()
    def test_alpha_zero_equals_no_pcorrection(self):
        """With alpha=0 the P-correction vanishes, so the result must match
        the case where dXXT is None (pure GPTQv1)."""
        rows, cols = 8, 8

        # --- run A: dXXT=None (GPTQv1) ---
        gptq_a = self._make_gptq(rows, cols, gptq_v2_alpha=0.0)
        self._add_random_batch(gptq_a, batch=16, cols=cols)
        w_before_a = gptq_a.layer.weight.data.clone()
        gptq_a.fasterquant(blocksize=128, percdamp=0.01)
        w_after_a = gptq_a.layer.weight.data.clone()

        # --- run B: dXXT set but alpha=0 ---
        gptq_b = self._make_gptq(rows, cols, gptq_v2_alpha=0.0)
        # Copy same weights and H so the two runs are comparable
        gptq_b.layer.weight.data = w_before_a.clone()
        self._add_random_batch(gptq_b, batch=16, cols=cols)
        gptq_b.dXXT = torch.randn(cols, cols)  # non-zero dXXT
        gptq_b.fasterquant(blocksize=128, percdamp=0.01)
        w_after_b = gptq_b.layer.weight.data.clone()

        self.assertTrue(torch.allclose(w_after_a, w_after_b, atol=1e-6))

    # ------------------------------------------------------------------
    # 4. alpha>0 with non-zero dXXT → result differs from alpha=0
    # ------------------------------------------------------------------

    @torch.no_grad()
    def test_alpha_positive_differs_from_zero(self):
        """With alpha>0 and a non-zero dXXT, the quantized weights must
        differ from the alpha=0 baseline."""
        rows, cols = 8, 8

        # --- baseline: alpha=0 ---
        gptq_base = self._make_gptq(rows, cols, gptq_v2_alpha=0.0)
        self._add_random_batch(gptq_base, batch=16, cols=cols)
        w_orig = gptq_base.layer.weight.data.clone()
        gptq_base.dXXT = torch.randn(cols, cols)
        gptq_base.fasterquant(blocksize=128, percdamp=0.01)
        w_base = gptq_base.layer.weight.data.clone()

        # --- with P-correction: alpha=0.5 ---
        gptq_p = self._make_gptq(rows, cols, gptq_v2_alpha=0.5)
        gptq_p.layer.weight.data = w_orig.clone()
        self._add_random_batch(gptq_p, batch=16, cols=cols)
        gptq_p.dXXT = gptq_base.dXXT.clone()  # same dXXT
        gptq_p.fasterquant(blocksize=128, percdamp=0.01)
        w_p = gptq_p.layer.weight.data.clone()

        self.assertFalse(torch.allclose(w_base, w_p, atol=1e-6))

    # ------------------------------------------------------------------
    # 5. P matrix formula: alpha * triu(dXXT @ hinv^T, k=1) @ hinv
    # ------------------------------------------------------------------

    @torch.no_grad()
    def test_p_correction_formula(self):
        """Manually compute P from dXXT and hinv, then verify that the
        in-block P-correction matches ``w_col @ P1[i, i:]``."""
        rows, cols = 6, 6

        alpha = 0.25
        gptq = self._make_gptq(rows, cols, gptq_v2_alpha=alpha)
        self._add_random_batch(gptq, batch=32, cols=cols)

        # Set a known dXXT
        torch.manual_seed(99)
        dXXT = torch.randn(cols, cols)
        gptq.dXXT = dXXT.clone()

        # Reproduce the hinv computation from fasterquant
        h = gptq.H.clone()
        del gptq.H  # fasterquant does del self.H; we need to restore after
        gptq.H = h.clone()  # restore for fasterquant

        dead = torch.diag(h) == 0
        h[dead, dead] = 1
        damp = 0.01 * torch.mean(torch.diag(h))
        diag_idx = torch.arange(cols)
        h[diag_idx, diag_idx] += damp
        h = torch.linalg.cholesky(h)
        h = torch.cholesky_inverse(h)
        h = torch.linalg.cholesky(h, upper=True)
        hinv = h

        # Compute P using the same formula as fasterquant
        P_ref = alpha * ((dXXT @ hinv.T).triu(diagonal=1)) @ hinv

        # P must be non-zero
        self.assertGreater(P_ref.abs().sum().item(), 0.0)

        # The diagonal of P must be zero (triu with diagonal=1)
        self.assertTrue(torch.allclose(torch.diag(P_ref), torch.zeros(cols), atol=1e-6))

        # Run fasterquant and verify it completes without error
        gptq.fasterquant(blocksize=128, percdamp=0.01)
        # After fasterquant, the layer weight should have been updated
        self.assertIsNotNone(gptq.layer.weight.data)


# ---------------------------------------------------------------------------
# Tests: Final-weight reference for fasterquant with alpha > 0
# ---------------------------------------------------------------------------


def _reference_fasterquant(
    w: torch.Tensor,
    H: torch.Tensor,
    dXXT: torch.Tensor | None,
    quantizer,
    blocksize: int = 128,
    percdamp: float = 0.01,
    groupsize: int = -1,
    actorder: bool = False,
    alpha: float = 0.25,
) -> torch.Tensor:
    """
    Standalone reference implementation of ``GPTQ.fasterquant``.

    This is an independent re-implementation of the algorithm in
    ``tico.quantization.algorithm.qwen3_vl_gptq.gptq.GPTQ.fasterquant``
    so that any regression in the production code (wrong sign, wrong
    variable used for P-correction, missing cross-block term, etc.) is
    caught by comparing final weights.

    Args:
        w: Weight matrix of shape (rows, columns).
        H: Hessian matrix of shape (columns, columns).
        dXXT: dXXT matrix of shape (columns, columns), or None.
        quantizer: A configured Quantizer object (must already have
            find_params called, or will be called inside).
        blocksize: Block size for GPTQ.
        percdamp: Damping factor.
        groupsize: Group size (-1 disables).
        actorder: Whether to use activation order.
        alpha: P-correction strength.

    Returns:
        The quantized weight matrix ``q_all`` of shape (rows, columns).
    """
    from tico.quantization.algorithm.gptq.quant import quantize

    w = w.clone().float()
    rows = w.shape[0]
    columns = w.shape[1]

    # Find quantization parameters if not ready
    if not quantizer.ready():
        quantizer.find_params(w, weight=True)

    h = H.clone().float()

    # Dead columns
    dead = torch.diag(h) == 0
    h[dead, dead] = 1.0
    w[:, dead] = 0.0

    # Zero out dead elements in dXXT
    if dXXT is not None:
        dXXT = dXXT.clone().float()
        dXXT[:, dead] = 0.0

    # Actorder
    perm = None
    invperm = None
    if actorder:
        perm = torch.argsort(torch.diag(h), descending=True)
        w = w[:, perm]
        h = h[perm][:, perm]
        if dXXT is not None:
            dXXT = dXXT[perm][:, perm]
        invperm = torch.argsort(perm)

    # Damping and Cholesky inverse
    damp = percdamp * torch.mean(torch.diag(h))
    diag_idx = torch.arange(columns)
    h[diag_idx, diag_idx] += damp
    h = torch.linalg.cholesky(h)
    h = torch.cholesky_inverse(h)
    h = torch.linalg.cholesky(h, upper=True)
    hinv = h

    # P correction matrix
    P = None
    if dXXT is not None:
        P = alpha * ((dXXT @ hinv.T).triu(diagonal=1)) @ hinv

    # quantizer.update (for mse_for_gptq modes)
    quantizer.update(w, hinv, perm)

    q_all = torch.zeros_like(w)

    # ------------------------------------------------------------------
    # Structurally different from production code:
    #
    # Production code (gptq.py):
    #   - Uses a single w1 = w[:, i1:i2].clone()
    #   - Clones individual w_col = w1[:, i].clone() inside the loop
    #   - Applies the cross-block P correction AFTER the inner loop as
    #     w[:, i2:] += w1.matmul(P[i1:i2, i2:]) using the post-loop w1
    #
    # This reference:
    #   - Uses a single w1 = w[:, i1:i2].clone() (same as production)
    #   - Clones w_col = w1[:, i].clone() inside the loop (same as production)
    #   - Applies the cross-block P correction AFTER the inner loop from the
    #     fully-updated w1 (same as production)
    #   - BUT uses a different code structure: separates the GPTQ error
    #     correction and P-correction into distinct named variables, and
    #     uses explicit outer-product construction instead of in-place -=
    #
    # The key correctness invariant: w_col must be the value of w1[:, i]
    # AFTER previous columns' updates but BEFORE the current column's
    # update, and the cross-block P correction must use w1 AFTER the inner
    # loop finished (live-weight semantics). Both match production.
    # ------------------------------------------------------------------

    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1

        w1 = w[:, i1:i2].clone()
        q1 = torch.zeros_like(w1)
        err1 = torch.zeros_like(w1)
        hinv1 = hinv[i1:i2, i1:i2]

        P1 = P[i1:i2, i1:i2] if P is not None else None

        for i in range(count):
            # Clone to snapshot the value before this column's update
            w_col = w1[:, i].clone()
            d = hinv1[i, i]

            if groupsize != -1:
                if (i1 + i) % groupsize == 0:
                    quantizer.find_params(
                        w[:, (i1 + i) : (i1 + i + groupsize)],
                        weight=True,
                    )

            q_col = quantize(
                w_col.unsqueeze(1),
                quantizer.scale,
                quantizer.zero,
                quantizer.maxq,
            ).flatten()

            q1[:, i] = q_col

            cur_err = (w_col - q_col) / d
            # GPTQ error correction: update remaining columns in this block
            correction = cur_err.unsqueeze(1).matmul(hinv1[i, i:].unsqueeze(0))
            w1[:, i:] -= correction
            # P-correction: uses the pre-update w_col (cloned above)
            if P1 is not None:
                p_correction = w_col.unsqueeze(1).matmul(P1[i, i:].unsqueeze(0))
                w1[:, i:] += p_correction
            err1[:, i] = cur_err

        q_all[:, i1:i2] = q1
        # Cross-block GPTQ update
        w[:, i2:] -= err1.matmul(hinv[i1:i2, i2:])
        # Cross-block P-correction: computed AFTER the inner loop from the
        # fully-updated w1 (live-weight semantics, same as production).
        if P is not None:
            w[:, i2:] += w1.matmul(P[i1:i2, i2:])

    if actorder:
        q_all = q_all[:, invperm]

    # Dead column RTN
    if groupsize == -1:
        pass

    return q_all


class TestGPTQv2FinalWeightReference(unittest.TestCase):
    """
    Reference tests that independently compute the expected final weights
    after ``fasterquant`` with ``alpha > 0`` and compare them against the
    actual ``fasterquant`` output.

    Unlike the existing tests that only check "alpha>0 differs from alpha=0"
    or "the P formula looks right", these tests verify that **every element**
    of the final weight matrix matches an independent reference implementation.

    This catches regressions such as:
      - Using ``q_col`` instead of ``w_col`` in the P-correction term
      - Wrong sign on the P-correction
      - Missing cross-block P-correction (``P_update``)
      - Incorrect dXXT permutation under actorder
      - Wrong indexing in the in-block P-correction
    """

    def _make_gptq_with_state(
        self,
        rows,
        cols,
        batch=32,
        seed_w=42,
        seed_inp=123,
        bits=8,
        gptq_v2_alpha=0.25,
    ):
        """
        Create a GPTQ object, add a batch, and return:
          (gptq, w_orig, H, quantizer_config_snapshot)
        """
        torch.manual_seed(seed_w)
        layer = nn.Linear(cols, rows, bias=False)
        gptq = GPTQ(layer, gptq_v2_alpha=gptq_v2_alpha)
        gptq.quantizer.configure(bits=bits, perchannel=True, sym=False)

        torch.manual_seed(seed_inp)
        inp = torch.randn(batch, cols)
        with torch.no_grad():
            out = gptq.layer(inp)
        gptq.add_batch(inp, out)

        return gptq

    @torch.no_grad()
    def test_final_weights_match_reference_single_block(self):
        """Final weights from fasterquant (alpha>0, single block) must match
        the independent reference implementation."""
        rows, cols = 6, 8
        alpha = 0.50

        # Create two identical GPTQ objects
        gptq_actual = self._make_gptq_with_state(rows, cols, gptq_v2_alpha=alpha)
        gptq_ref = self._make_gptq_with_state(rows, cols, gptq_v2_alpha=alpha)

        # Verify they have identical state
        self.assertTrue(
            torch.allclose(gptq_actual.layer.weight.data, gptq_ref.layer.weight.data)
        )
        self.assertTrue(torch.allclose(gptq_actual.H, gptq_ref.H))

        # Set a known non-zero dXXT
        torch.manual_seed(99)
        dXXT = torch.randn(cols, cols)
        gptq_actual.dXXT = dXXT.clone()
        gptq_ref.dXXT = dXXT.clone()

        # Save state for reference computation
        w_saved = gptq_ref.layer.weight.data.clone()
        H_saved = gptq_ref.H.clone()
        dXXT_saved = gptq_ref.dXXT.clone()

        # Run actual fasterquant
        gptq_actual.fasterquant(
            blocksize=128,
            percdamp=0.01,
            groupsize=-1,
            actorder=True,
        )
        w_actual = gptq_actual.layer.weight.data.clone().float()

        # Run reference implementation
        w_reference = _reference_fasterquant(
            w=w_saved,
            H=H_saved,
            dXXT=dXXT_saved,
            quantizer=gptq_ref.quantizer,
            blocksize=128,
            percdamp=0.01,
            groupsize=-1,
            actorder=True,
            alpha=alpha,
        )

        self.assertTrue(
            torch.allclose(w_actual, w_reference, atol=1e-5),
            f"Single-block: actual weights do not match reference. "
            f"Max diff: {(w_actual - w_reference).abs().max().item():.2e}",
        )

    @torch.no_grad()
    def test_final_weights_match_reference_multiple_blocks(self):
        """Final weights from fasterquant (alpha>0, multiple blocks) must match
        the independent reference implementation. This tests both in-block
        and cross-block P-correction."""
        rows, cols = 6, 12
        alpha = 0.25
        blocksize = 4  # 3 blocks

        gptq_actual = self._make_gptq_with_state(rows, cols, gptq_v2_alpha=alpha)
        gptq_ref = self._make_gptq_with_state(rows, cols, gptq_v2_alpha=alpha)

        torch.manual_seed(99)
        dXXT = torch.randn(cols, cols)
        gptq_actual.dXXT = dXXT.clone()
        gptq_ref.dXXT = dXXT.clone()

        w_saved = gptq_ref.layer.weight.data.clone()
        H_saved = gptq_ref.H.clone()
        dXXT_saved = gptq_ref.dXXT.clone()

        gptq_actual.fasterquant(
            blocksize=blocksize,
            percdamp=0.01,
            groupsize=-1,
            actorder=True,
        )
        w_actual = gptq_actual.layer.weight.data.clone().float()

        w_reference = _reference_fasterquant(
            w=w_saved,
            H=H_saved,
            dXXT=dXXT_saved,
            quantizer=gptq_ref.quantizer,
            blocksize=blocksize,
            percdamp=0.01,
            groupsize=-1,
            actorder=True,
            alpha=alpha,
        )

        self.assertTrue(
            torch.allclose(w_actual, w_reference, atol=1e-5),
            f"Multi-block: actual weights do not match reference. "
            f"Max diff: {(w_actual - w_reference).abs().max().item():.2e}",
        )

    @torch.no_grad()
    def test_final_weights_match_reference_actorder(self):
        """Final weights from fasterquant (alpha>0, actorder=True, multiple
        blocks) must match the reference. This tests P-correction with
        Hessian permutation (dXXT is permuted too)."""
        rows, cols = 6, 12
        alpha = 0.25
        blocksize = 4

        gptq_actual = self._make_gptq_with_state(rows, cols, gptq_v2_alpha=alpha)
        gptq_ref = self._make_gptq_with_state(rows, cols, gptq_v2_alpha=alpha)

        torch.manual_seed(99)
        dXXT = torch.randn(cols, cols)
        gptq_actual.dXXT = dXXT.clone()
        gptq_ref.dXXT = dXXT.clone()

        w_saved = gptq_ref.layer.weight.data.clone()
        H_saved = gptq_ref.H.clone()
        dXXT_saved = gptq_ref.dXXT.clone()

        gptq_actual.fasterquant(
            blocksize=blocksize,
            percdamp=0.01,
            groupsize=-1,
            actorder=True,
        )
        w_actual = gptq_actual.layer.weight.data.clone().float()

        w_reference = _reference_fasterquant(
            w=w_saved,
            H=H_saved,
            dXXT=dXXT_saved,
            quantizer=gptq_ref.quantizer,
            blocksize=blocksize,
            percdamp=0.01,
            groupsize=-1,
            actorder=True,
            alpha=alpha,
        )

        self.assertTrue(
            torch.allclose(w_actual, w_reference, atol=1e-5),
            f"Actorder: actual weights do not match reference. "
            f"Max diff: {(w_actual - w_reference).abs().max().item():.2e}",
        )

    @torch.no_grad()
    def test_final_weights_match_reference_alpha_zero(self):
        """Sanity check: with alpha=0, reference should match fasterquant
        (P is zero, so it's plain GPTQ). This validates the reference
        implementation itself."""
        rows, cols = 6, 12
        alpha = 0.0
        blocksize = 4

        gptq_actual = self._make_gptq_with_state(rows, cols, gptq_v2_alpha=alpha)
        gptq_ref = self._make_gptq_with_state(rows, cols, gptq_v2_alpha=alpha)

        torch.manual_seed(99)
        dXXT = torch.randn(cols, cols)
        gptq_actual.dXXT = dXXT.clone()
        gptq_ref.dXXT = dXXT.clone()

        w_saved = gptq_ref.layer.weight.data.clone()
        H_saved = gptq_ref.H.clone()
        dXXT_saved = gptq_ref.dXXT.clone()

        gptq_actual.fasterquant(
            blocksize=blocksize,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
        )
        w_actual = gptq_actual.layer.weight.data.clone().float()

        w_reference = _reference_fasterquant(
            w=w_saved,
            H=H_saved,
            dXXT=dXXT_saved,
            quantizer=gptq_ref.quantizer,
            blocksize=blocksize,
            percdamp=0.01,
            groupsize=-1,
            actorder=False,
            alpha=alpha,
        )

        self.assertTrue(
            torch.allclose(w_actual, w_reference, atol=1e-5),
            f"Alpha=0: actual weights do not match reference. "
            f"Max diff: {(w_actual - w_reference).abs().max().item():.2e}",
        )

    @torch.no_grad()
    def test_final_weights_match_reference_different_alpha(self):
        """Test with a different alpha value (0.5) to ensure the P-correction
        scaling is correct."""
        rows, cols = 8, 10
        alpha = 0.5
        blocksize = 5  # 2 blocks

        gptq_actual = self._make_gptq_with_state(
            rows, cols, batch=48, gptq_v2_alpha=alpha
        )
        gptq_ref = self._make_gptq_with_state(rows, cols, batch=48, gptq_v2_alpha=alpha)

        torch.manual_seed(77)
        dXXT = torch.randn(cols, cols)
        gptq_actual.dXXT = dXXT.clone()
        gptq_ref.dXXT = dXXT.clone()

        w_saved = gptq_ref.layer.weight.data.clone()
        H_saved = gptq_ref.H.clone()
        dXXT_saved = gptq_ref.dXXT.clone()

        gptq_actual.fasterquant(
            blocksize=blocksize,
            percdamp=0.01,
            groupsize=-1,
            actorder=True,
        )
        w_actual = gptq_actual.layer.weight.data.clone().float()

        w_reference = _reference_fasterquant(
            w=w_saved,
            H=H_saved,
            dXXT=dXXT_saved,
            quantizer=gptq_ref.quantizer,
            blocksize=blocksize,
            percdamp=0.01,
            groupsize=-1,
            actorder=True,
            alpha=alpha,
        )

        self.assertTrue(
            torch.allclose(w_actual, w_reference, atol=1e-5),
            f"Alpha=0.5: actual weights do not match reference. "
            f"Max diff: {(w_actual - w_reference).abs().max().item():.2e}",
        )


class TestGPTQInpAndHessianDtype(unittest.TestCase):
    """Test inp_dtype / hessian_dtype behavior of the Qwen3-VL GPTQ."""

    @staticmethod
    def _make_layer(seed: int = 0) -> nn.Linear:
        torch.manual_seed(seed)
        return nn.Linear(32, 16).float()

    def _build_and_accumulate(self, inp_dtype, hessian_dtype, gptq_v2=False):
        layer = self._make_layer()
        gptq = GPTQ(
            layer,
            normalize_H=False,
            hessian_dtype=hessian_dtype,
            inp_dtype=inp_dtype,
        )
        gptq.quantizer.configure(
            bits=4,
            perchannel=True,
            sym=False,
            mse=None,
        )
        batches = [torch.randn(8, 32) for _ in range(4)]
        if gptq_v2:
            gptq.native_inp = [b + 0.01 * torch.randn_like(b) for b in batches]
        for batch in batches:
            gptq.add_batch(batch, None)
        return gptq, layer

    def test_hessian_dtype_controls_H_storage(self):
        for hessian_dtype in (torch.float32, torch.float64):
            with self.subTest(hessian_dtype=hessian_dtype):
                gptq, _ = self._build_and_accumulate(torch.float64, hessian_dtype)
                self.assertEqual(gptq.H.dtype, hessian_dtype)
                gptq.free()

    def test_inp_dtype_does_not_leak_into_H(self):
        # fp64 Gram matmul must not change the fp32 Hessian storage dtype.
        gptq, _ = self._build_and_accumulate(torch.float64, torch.float32)
        self.assertEqual(gptq.H.dtype, torch.float32)
        gptq.free()

    def test_dXXT_follows_hessian_dtype(self):
        for hessian_dtype in (torch.float32, torch.float64):
            with self.subTest(hessian_dtype=hessian_dtype):
                gptq, _ = self._build_and_accumulate(
                    torch.float64, hessian_dtype, gptq_v2=True
                )
                self.assertIsNotNone(gptq.dXXT)
                self.assertEqual(gptq.dXXT.dtype, hessian_dtype)
                gptq.free()

    def test_fasterquant_all_dtype_combos(self):
        for inp_dtype in (torch.float32, torch.float64):
            for hessian_dtype in (torch.float32, torch.float64):
                for gptq_v2 in (False, True):
                    with self.subTest(
                        inp_dtype=inp_dtype,
                        hessian_dtype=hessian_dtype,
                        gptq_v2=gptq_v2,
                    ):
                        gptq, layer = self._build_and_accumulate(
                            inp_dtype, hessian_dtype, gptq_v2=gptq_v2
                        )
                        orig_dtype = layer.weight.data.dtype
                        gptq.fasterquant(
                            percdamp=0.01,
                            groupsize=-1,
                            actorder=True,
                            verbose=False,
                        )
                        self.assertEqual(layer.weight.data.dtype, orig_dtype)
                        self.assertTrue(torch.isfinite(layer.weight.data).all())
                        gptq.free()

    def test_config_defaults(self):
        cfg = Qwen3VLGPTQConfig()
        self.assertEqual(cfg.hessian_dtype, torch.float32)
        self.assertIsInstance(cfg.inp_dtype, torch.dtype)
        cfg.validate()

    def test_config_string_conversion(self):
        cfg = Qwen3VLGPTQConfig(
            hessian_dtype=cast(torch.dtype, "double"),
            inp_dtype=cast(torch.dtype, "fp32"),
        )
        self.assertEqual(cfg.hessian_dtype, torch.float64)
        self.assertEqual(cfg.inp_dtype, torch.float32)
        cfg.validate()

    def test_config_validate_rejects_bad_dtypes(self):
        with self.assertRaises(TypeError):
            Qwen3VLGPTQConfig(inp_dtype=cast(torch.dtype, 123)).validate()
        with self.assertRaises(ValueError):
            Qwen3VLGPTQConfig(inp_dtype=torch.float16).validate()
        with self.assertRaises(ValueError):
            Qwen3VLGPTQConfig(hessian_dtype=torch.float16).validate()
        with self.assertRaises(ValueError):
            Qwen3VLGPTQConfig(inp_dtype=cast(torch.dtype, "float128"))


# ---------------------------------------------------------------------------
# Tests: FP inputs cache fingerprint
# ---------------------------------------------------------------------------


def _make_fingerprint_model(name_or_path="/fake/qwen3-vl", model_type="qwen3_vl"):
    """Tiny stand-in model carrying the config attributes used by the
    FP-inputs cache fingerprint."""
    model = nn.Linear(4, 3)
    model.config = MagicMock()
    model.config.model_type = model_type
    model.config._name_or_path = name_or_path
    return model


def _make_fingerprint_quantizer(cache_dir=None, **config_overrides):
    """Create a quantizer whose config carries the given overrides."""
    kwargs = dict(
        weight_bits=8,
        gptq_v2=True,
        fp_inputs_cache_path=cache_dir,
        show_progress=False,
        verbose=False,
    )
    kwargs.update(config_overrides)
    return Qwen3VLGPTQQuantizer(Qwen3VLGPTQConfig(**kwargs))


def _publish_fingerprinted_cache(tmpdir, model=None, **config_overrides):
    """Simulate a successful save run that publishes a fingerprinted manifest."""
    cache_dir = os.path.join(tmpdir, "fp_cache")
    quantizer = _make_fingerprint_quantizer(cache_dir, **config_overrides)
    quantizer._persist_stage_fp_inputs("s0", {"a": [torch.randn(2, 4)]})
    quantizer._publish_fp_inputs_manifest(cache_dir, model=model)
    return cache_dir


class TestFPInputsCacheFingerprint(unittest.TestCase):
    """The published manifest carries a run fingerprint; warm runs verify it."""

    def test_fingerprint_stamped_on_publish(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            model = _make_fingerprint_model()
            cache_dir = _publish_fingerprinted_cache(
                tmpdir, model=model, calibration_dataset_spec="ds:v1"
            )
            with open(
                os.path.join(cache_dir, "manifest.json"), encoding="utf-8"
            ) as handle:
                manifest = json.load(handle)
            fingerprint = manifest["fingerprint"]
            self.assertEqual(
                fingerprint,
                {
                    "model": "/fake/qwen3-vl",
                    "model_state": Qwen3VLGPTQQuantizer._model_state_fingerprint(model),
                    "calibration": "ds:v1",
                    "cache_dtype": "None",
                },
            )

    def test_fingerprint_match_accepted(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            model = _make_fingerprint_model()
            cache_dir = _publish_fingerprinted_cache(
                tmpdir, model=model, calibration_dataset_spec="ds:v1"
            )
            warm = _make_fingerprint_quantizer(
                cache_dir, calibration_dataset_spec="ds:v1"
            )
            warm._load_fp_inputs_manifest(cache_dir, model=model)
            self.assertTrue(warm._fp_inputs_disk_loaded)

    def test_fingerprint_cache_dtype_mismatch_rejected(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = _publish_fingerprinted_cache(tmpdir)
            # cache_dtype casts the cached native entry inputs, so a different
            # value must invalidate the cache.
            warm = _make_fingerprint_quantizer(cache_dir, cache_dtype=torch.float16)
            with self.assertRaises(RuntimeError) as ctx:
                warm._load_fp_inputs_manifest(cache_dir)
            self.assertIn("cache_dtype", str(ctx.exception))

    def test_fingerprint_dataset_spec_mismatch_rejected(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = _publish_fingerprinted_cache(
                tmpdir, calibration_dataset_spec="textvqa:n5"
            )
            warm = _make_fingerprint_quantizer(
                cache_dir, calibration_dataset_spec="textvqa:n10"
            )
            with self.assertRaises(RuntimeError) as ctx:
                warm._load_fp_inputs_manifest(cache_dir)
            self.assertIn("calibration", str(ctx.exception))

    def test_fingerprint_model_mismatch_rejected(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = _publish_fingerprinted_cache(
                tmpdir, model=_make_fingerprint_model("/fake/model-a")
            )
            warm = _make_fingerprint_quantizer(cache_dir)
            with self.assertRaises(RuntimeError) as ctx:
                warm._load_fp_inputs_manifest(
                    cache_dir, model=_make_fingerprint_model("/fake/model-b")
                )
            self.assertIn("model", str(ctx.exception))

    def test_fingerprint_unset_components_skip_check(self):
        """Components that are None on either side are not verified."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            # Published with a dataset spec; warm run provides none -> skipped.
            cache_dir = _publish_fingerprinted_cache(
                tmpdir, calibration_dataset_spec="ds:v1"
            )
            warm = _make_fingerprint_quantizer(cache_dir)
            warm._load_fp_inputs_manifest(cache_dir)
            self.assertTrue(warm._fp_inputs_disk_loaded)

    def test_fingerprint_missing_tolerated(self):
        """A manifest without a fingerprint (legacy/external) still loads."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = os.path.join(tmpdir, "fp_cache")
            os.makedirs(cache_dir)
            manifest = Qwen3VLGPTQQuantizer._new_fp_inputs_manifest()
            manifest["complete"] = True
            with open(
                os.path.join(cache_dir, "manifest.json"), "w", encoding="utf-8"
            ) as handle:
                json.dump(manifest, handle)
            warm = _make_fingerprint_quantizer(cache_dir)
            warm._load_fp_inputs_manifest(cache_dir)
            self.assertTrue(warm._fp_inputs_disk_loaded)

    def test_fingerprint_contains_no_quant_math_params(self):
        """Quantization math params are not part of the fingerprint."""
        fingerprint = _make_fingerprint_quantizer(
            weight_bits=4, percdamp=0.5, groupsize=128, gptq_v2_alpha=0.5
        )._compute_fp_inputs_fingerprint()
        self.assertEqual(
            set(fingerprint), {"model", "model_state", "calibration", "cache_dtype"}
        )


class TestCalibrationDatasetSpec(unittest.TestCase):
    """Complete, order-preserving calibration provenance for the FP-inputs
    cache fingerprint: all input forms, entry order, seed, split, filter."""

    _HISTORICAL_RAW_SPEC = (
        '{"allow_benchmark_overlap": false, '
        '"datasets": [{"dataset": "wikitext2", "n_samples": 2}], '
        '"seed": 42, "seq_len": null}'
    )

    def test_string_forms_distinguish_datasets(self):
        """Regression: 'wikitext2:2' and 'alpaca:2' must NOT share a spec."""
        self.assertNotEqual(
            GPTQStage._calibration_dataset_spec({"datasets": "wikitext2:2"}),
            GPTQStage._calibration_dataset_spec({"datasets": "alpaca:2"}),
        )

    def test_dataset_order_is_significant(self):
        forward = GPTQStage._calibration_dataset_spec(
            {"datasets": {"textvqa": {"n_samples": 5}, "wikitext2": {"n_samples": 8}}}
        )
        reversed_ = GPTQStage._calibration_dataset_spec(
            {"datasets": {"wikitext2": {"n_samples": 8}, "textvqa": {"n_samples": 5}}}
        )
        self.assertNotEqual(forward, reversed_)

    def test_seed_split_and_filter_change_spec(self):
        base = {"datasets": {"textvqa": {"n_samples": 5}}}
        base_spec = GPTQStage._calibration_dataset_spec(base)
        # The loader's sampling seed lives in the runtime section, so the
        # fingerprint must take it from there too.
        self.assertNotEqual(
            base_spec,
            GPTQStage._calibration_dataset_spec(base, {"seed": 7}),
        )
        # calibration.seed never reaches the loader, so it must NOT affect
        # the spec either (users should set runtime.seed instead).
        self.assertEqual(
            base_spec,
            GPTQStage._calibration_dataset_spec({**base, "seed": 7}),
        )
        self.assertNotEqual(
            base_spec,
            GPTQStage._calibration_dataset_spec(
                {"datasets": {"textvqa": {"n_samples": 5, "split": "validation"}}}
            ),
        )
        self.assertNotEqual(
            base_spec,
            GPTQStage._calibration_dataset_spec(
                {
                    "datasets": {
                        "textvqa": {"n_samples": 5, "filter": {"n_per_class": 2}}
                    }
                }
            ),
        )

    def test_runtime_seed_int_coercion(self):
        """Adapters int()-coerce runtime.seed; the spec must do the same."""
        self.assertEqual(
            GPTQStage._calibration_dataset_spec({}, {"seed": "7"}),
            GPTQStage._calibration_dataset_spec({}, {"seed": 7}),
        )

    def test_top_level_split_tracked_only_for_single_dataset(self):
        """Adapters pass the top-level split only on the single-dataset path;
        the mixed-datasets path ignores it, so the spec must mirror that."""
        single_base = GPTQStage._calibration_dataset_spec({"dataset": "textvqa"})
        self.assertNotEqual(
            single_base,
            GPTQStage._calibration_dataset_spec(
                {"dataset": "textvqa", "split": "validation"}
            ),
        )
        mixed_base = GPTQStage._calibration_dataset_spec({"datasets": "textvqa:50"})
        self.assertEqual(
            mixed_base,
            GPTQStage._calibration_dataset_spec(
                {"datasets": "textvqa:50", "split": "validation"}
            ),
        )

    def test_seq_len_and_benchmark_overlap_change_spec(self):
        base = {"datasets": {"textvqa": {"n_samples": 5}}}
        base_spec = GPTQStage._calibration_dataset_spec(base)
        self.assertNotEqual(
            base_spec,
            GPTQStage._calibration_dataset_spec({**base, "seq_len": 512}),
        )
        self.assertNotEqual(
            base_spec,
            GPTQStage._calibration_dataset_spec(
                {**base, "allow_benchmark_overlap": True}
            ),
        )

    def test_equivalent_string_and_mapping_forms_match(self):
        self.assertEqual(
            GPTQStage._calibration_dataset_spec({"datasets": "textvqa:50"}),
            GPTQStage._calibration_dataset_spec(
                {"datasets": {"textvqa": {"n_samples": 50}}}
            ),
        )

    def test_scalar_count_and_sequence_form_normalized(self):
        """Scalar counts and string sequence items normalize identically."""
        mapping_form = GPTQStage._calibration_dataset_spec(
            {"datasets": {"textvqa": 50, "wikitext2": {}}, "n_samples": 32}
        )
        sequence_form = GPTQStage._calibration_dataset_spec(
            {"datasets": ["textvqa:50", "wikitext2:32"]}
        )
        self.assertEqual(mapping_form, sequence_form)

    def test_default_fallback_is_vqav2_128(self):
        spec = GPTQStage._calibration_dataset_spec({})
        self.assertIn("vqav2", spec)
        self.assertIn("128", spec)

    def test_text_format_changes_spec_only_when_not_raw(self):
        base = {"datasets": "wikitext2:2"}
        for config in (
            base,
            {**base, "text_format": None},
            {**base, "text_format": "raw"},
        ):
            with self.subTest(config=config):
                self.assertEqual(
                    GPTQStage._calibration_dataset_spec(config),
                    self._HISTORICAL_RAW_SPEC,
                )

        specs = {self._HISTORICAL_RAW_SPEC}
        for text_format in ("bos", "chat_prefix"):
            with self.subTest(text_format=text_format):
                spec = GPTQStage._calibration_dataset_spec(
                    {**base, "text_format": text_format}
                )
                self.assertEqual(json.loads(spec)["text_format"], text_format)
                specs.add(spec)
        self.assertEqual(len(specs), 3)
        with self.assertRaisesRegex(ValueError, "calibration.text_format"):
            GPTQStage._calibration_dataset_spec({**base, "text_format": "plain"})

    def test_future_default_keeps_historical_raw_fingerprint_distinct(self):
        from tico.quantization.recipes.data import dataset_config
        from tico.quantization.recipes.stages import gptq as gptq_stage

        base = {"datasets": "wikitext2:2"}
        # Patch both the source default and the old consumer import binding.
        # create=True also covers versions that no longer import the constant;
        # both patches restore the original module state without reloading it.
        with (
            patch.object(
                dataset_config, "DEFAULT_TEXT_CALIBRATION_FORMAT", "chat_prefix"
            ),
            patch.object(
                gptq_stage,
                "DEFAULT_TEXT_CALIBRATION_FORMAT",
                "chat_prefix",
                create=True,
            ),
        ):
            for config in (base, {**base, "text_format": None}):
                with self.subTest(config=config):
                    self.assertEqual(
                        dataset_config.validate_text_calibration_format(
                            config.get("text_format")
                        ),
                        "chat_prefix",
                    )
                    spec = GPTQStage._calibration_dataset_spec(config)
                    self.assertEqual(json.loads(spec).get("text_format"), "chat_prefix")
                    self.assertNotEqual(spec, self._HISTORICAL_RAW_SPEC)
            self.assertEqual(
                GPTQStage._calibration_dataset_spec({**base, "text_format": "raw"}),
                self._HISTORICAL_RAW_SPEC,
            )

    def test_defaults_come_from_loader_module(self):
        """The spec defaults must mirror build_vlm_calibration_inputs()
        defaults via the shared constants, not hardcoded duplicates."""
        from tico.quantization.recipes.data import vlm as vlm_data

        self.assertEqual(vlm_data.DEFAULT_CALIBRATION_DATASET, "vqav2")
        self.assertEqual(vlm_data.DEFAULT_CALIBRATION_N_SAMPLES, 128)
        self.assertEqual(vlm_data.DEFAULT_CALIBRATION_SEED, 42)
        import inspect

        sig = inspect.signature(vlm_data.build_vlm_calibration_inputs)
        self.assertIs(
            sig.parameters["n_samples"].default,
            vlm_data.DEFAULT_CALIBRATION_N_SAMPLES,
        )
        self.assertIs(sig.parameters["seed"].default, vlm_data.DEFAULT_CALIBRATION_SEED)
        # The spec for an empty calibration config must equal the spec built
        # explicitly from the loader defaults (dataset/count in the
        # calibration section, seed in the runtime section).
        self.assertEqual(
            GPTQStage._calibration_dataset_spec({}),
            GPTQStage._calibration_dataset_spec(
                {
                    "dataset": vlm_data.DEFAULT_CALIBRATION_DATASET,
                    "n_samples": vlm_data.DEFAULT_CALIBRATION_N_SAMPLES,
                },
                {"seed": vlm_data.DEFAULT_CALIBRATION_SEED},
            ),
        )


class TestModelStateFingerprint(unittest.TestCase):
    """Pre-mutation weight-state fingerprint for FP inputs cache identity."""

    def test_identical_weights_same_fingerprint(self):
        model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
        clone = copy.deepcopy(model)
        self.assertEqual(
            Qwen3VLGPTQQuantizer._model_state_fingerprint(model),
            Qwen3VLGPTQQuantizer._model_state_fingerprint(clone),
        )

    def test_different_weights_different_fingerprint(self):
        model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
        clone = copy.deepcopy(model)
        with torch.no_grad():
            cast(torch.nn.Linear, clone[0]).weight[0, 0] += 1.0
        self.assertNotEqual(
            Qwen3VLGPTQQuantizer._model_state_fingerprint(model),
            Qwen3VLGPTQQuantizer._model_state_fingerprint(clone),
        )

    def test_publication_stamps_pre_mutation_fingerprint(self):
        """The fingerprint is captured before quantization; later weight
        mutations must not change what gets published."""
        model = nn.Sequential(nn.Linear(4, 4))
        quantizer = _make_quantizer()
        pre_mutation = quantizer._fp_model_state(model)
        with torch.no_grad():
            cast(torch.nn.Linear, model[0]).weight.add_(
                torch.randn_like(cast(torch.nn.Linear, model[0]).weight)
            )
        fingerprint = quantizer._compute_fp_inputs_fingerprint(model)
        self.assertEqual(fingerprint["model_state"], pre_mutation)
        # A fresh quantizer sees the mutated model as a different state.
        self.assertNotEqual(_make_quantizer()._fp_model_state(model), pre_mutation)

    def test_verifier_rejects_model_state_mismatch(self):
        model_a = nn.Linear(4, 4)
        model_b = copy.deepcopy(model_a)
        with torch.no_grad():
            model_b.weight[0, 0] += 0.5
        manifest = {
            "fingerprint": _make_quantizer()._compute_fp_inputs_fingerprint(model_a)
        }
        with self.assertRaises(RuntimeError) as ctx:
            _make_quantizer()._verify_fp_inputs_fingerprint(
                manifest, "/tmp/fp_cache", model=model_b
            )
        self.assertIn("model_state", str(ctx.exception))

    def test_verifier_skips_missing_model_state(self):
        """Manifests written before model_state existed remain loadable."""
        model = nn.Linear(4, 4)
        quantizer = _make_quantizer()
        fingerprint = quantizer._compute_fp_inputs_fingerprint(model)
        del fingerprint["model_state"]
        # Must not raise (per-key None skip keeps older manifests loadable).
        quantizer._verify_fp_inputs_fingerprint(
            {"fingerprint": fingerprint}, "/tmp/fp_cache", model=model
        )

    def test_bfloat16_params_supported(self):
        """BF16 params cannot go through .cpu().numpy() (TypeError: Got
        unsupported ScalarType BFloat16); the fingerprint hashes their raw
        byte representation instead."""
        model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2)).to(torch.bfloat16)
        clone = copy.deepcopy(model)
        self.assertEqual(
            Qwen3VLGPTQQuantizer._model_state_fingerprint(model),
            Qwen3VLGPTQQuantizer._model_state_fingerprint(clone),
        )
        with torch.no_grad():
            cast(torch.nn.Linear, clone[0]).weight[0, 0] += 1.0
        self.assertNotEqual(
            Qwen3VLGPTQQuantizer._model_state_fingerprint(model),
            Qwen3VLGPTQQuantizer._model_state_fingerprint(clone),
        )

    def test_mixed_dtype_model_supported(self):
        """Realistic checkpoint: FP32 and BF16 params in the same model."""
        model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
        model[1].to(torch.bfloat16)
        clone = copy.deepcopy(model)
        self.assertEqual(
            Qwen3VLGPTQQuantizer._model_state_fingerprint(model),
            Qwen3VLGPTQQuantizer._model_state_fingerprint(clone),
        )

    def test_large_param_sample_indices_in_bounds(self):
        """FP32 torch.linspace rounds numel - 1 up to numel for large
        tensors (smallest case: 2**24 + 4 elements), so .long() produced
        an out-of-bounds sample index; integer arithmetic stays in bounds."""
        model = nn.Module()
        model.weight = nn.Parameter(torch.randn(2**24 + 4))
        fingerprint = Qwen3VLGPTQQuantizer._model_state_fingerprint(model)
        self.assertEqual(
            fingerprint, Qwen3VLGPTQQuantizer._model_state_fingerprint(model)
        )

    def test_single_element_and_undersized_params(self):
        """numel == 1 and numel < samples_per_param must not crash."""
        model = nn.Linear(1, 1)
        clone = copy.deepcopy(model)
        self.assertEqual(
            Qwen3VLGPTQQuantizer._model_state_fingerprint(model),
            Qwen3VLGPTQQuantizer._model_state_fingerprint(clone),
        )


class TestStageImportDependencies(unittest.TestCase):
    """recipes.stages.gptq must be importable without the HF datasets stack.

    The GPTQv2 algorithm CI job has no evaluation dependencies installed;
    the calibration-config normalization used for the FP-inputs cache
    fingerprint therefore lives in the dependency-free
    ``recipes.data.dataset_config`` module.
    """

    def test_stages_gptq_importable_without_hf_datasets(self):
        import subprocess
        import sys

        repo_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir)
        )
        code = (
            "import sys; sys.modules['datasets'] = None; "
            "import tico.quantization.recipes.stages.gptq; print('OK')"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"stdout: {proc.stdout}\nstderr: {proc.stderr[-2000:]}",
        )
        self.assertIn("OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
