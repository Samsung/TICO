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

"""Qwen-VL text attention delivers matmul-aware key/value calibration context."""

import unittest
from unittest.mock import Mock, patch

import torch

from tico.quantization import calibrate, convert, prepare
from tico.quantization.config import affine, PTQConfig
from tico.quantization.recipes.debug.cpu_fixtures import fixture_context
from tico.quantization.wrapq.dtypes import INT16
from tico.quantization.wrapq.observers.matmul_context import (
    AttentionKeyContext,
    AttentionValueContext,
)
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.observers.mse_matmul import MSEBatchedMatMulObserver
from tico.quantization.wrapq.utils.version import has_transformers_for

from test.quantization.wrapq.matmul_attention_helpers import (
    capture_attention_matmul,
    group_by_observer,
    nonempty_groups,
    reference_sse,
    saw_decode_step,
)

SKIP_MESSAGE = "required transformers Qwen3-VL modules are not installed"

HIDDEN_SIZE = 8
HEAD_DIM = 4
NUM_HEADS = 4
NUM_KV_HEADS = 2
KV_REP = NUM_HEADS // NUM_KV_HEADS
COMPUTE_SITES = ("present_key", "present_value")
LAYOUTS = (("npu_export", "unrolled"), ("reference_eval", "batched"))


def _fp_attention():
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextAttention

    config = Qwen3VLTextConfig(
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        attention_bias=False,
        attention_dropout=0.0,
        max_position_embeddings=16,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(71)
    return Qwen3VLTextAttention(config, layer_idx=0).eval()


def _matmul_spec(num_grid: int = 5):
    return affine(
        INT16,
        observer=MSEBatchedMatMulObserver,
        num_grid=num_grid,
        search_chunk_size=64,
    )


def _prepared(*, profile="npu_export", sites=COMPUTE_SITES, activation=None):
    config = PTQConfig(
        activation=affine(INT16) if activation is None else activation,
        weight=affine(INT16),
        model_args={"profile": profile},
    )
    for site in sites:
        config.set_override(site, _matmul_spec())
    return prepare(_fp_attention(), config)


def _inputs(batch: int, length: int):
    torch.manual_seed(4000 + 100 * batch + length)
    hidden = torch.randn(batch, length, HIDDEN_SIZE)
    table = torch.randn(batch, length, HEAD_DIM)
    return hidden, (table.cos(), table.sin())


def _prefill_and_decode(model, sample) -> None:
    """Run one prefill and one connected single-token decode step."""
    hidden, (cos, sin) = sample
    batch, length = hidden.shape[:2]
    # Additive column biases make the PV operand sensitive to mask handling,
    # including the consumed prefix during connected decode.
    prefill_mask = (-0.5 * torch.arange(length, dtype=hidden.dtype)).expand(
        batch, 1, length, length
    )
    _, _, present = model(
        hidden,
        (cos, sin),
        attention_mask=prefill_mask,
        use_cache=True,
        cache_output_mode="present",
    )
    model(
        hidden[:, :1],
        (cos[:, :1], sin[:, :1]),
        attention_mask=(-0.5 * torch.arange(length + 1, dtype=hidden.dtype)).expand(
            batch, 1, 1, length + 1
        ),
        past_key_values=present,
        use_cache=True,
        cache_output_mode="present",
    )


def _samples():
    return [_inputs(2, 4), _inputs(1, 3)]


@unittest.skipUnless(has_transformers_for("qwen3-vl"), SKIP_MESSAGE)
class TestQuantQwenTextAttentionMatmulCalibration(unittest.TestCase):
    """`attention_matmul` delivery for Qwen-VL text attention compute operands."""

    def test_both_layouts_deliver_context_matching_direct_reconstruction(self):
        for profile, layout in LAYOUTS:
            with self.subTest(profile=profile, layout=layout):
                torch.set_num_threads(1)
                prepared = _prepared(profile=profile)
                wrapper = prepared.wrapped
                self.assertEqual(wrapper.attn_options.layout, layout)
                samples = _samples()

                report, calls, groups = capture_attention_matmul(
                    prepared,
                    wrapper,
                    samples,
                    _prefill_and_decode,
                    layout=layout,
                    num_kv_heads=NUM_KV_HEADS,
                    kv_rep=KV_REP,
                    query_heads_per_matmul=1,
                )
                self.assertEqual(report.runtime_passes, 2)
                grouped = group_by_observer(calls)
                self.assertEqual(
                    set(grouped),
                    {wrapper.obs_present_key, wrapper.obs_present_value},
                )
                # Two samples, each running one prefill and one connected decode
                # step, in the pass that collects the candidate error.
                collected = nonempty_groups(groups)
                self.assertEqual(len(collected), 4)
                # The unrolled layout runs QK/PV per query head but delivers
                # context once per KV group; batched delivery covers all heads.
                per_forward = NUM_KV_HEADS if layout == "unrolled" else 1
                counts = {
                    wrapper.obs_present_key: per_forward,
                    wrapper.obs_present_value: per_forward,
                }
                for group in collected:
                    self.assertEqual(set(group), set(counts))
                    for observer, records in group.items():
                        self.assertEqual(len(records), counts[observer])
                        shapes = {tuple(values.shape) for values, _ in records}
                        reps = {payload.kv_rep for _, payload in records}
                        self.assertEqual(len(shapes), 1, shapes)
                        self.assertEqual(reps, {KV_REP})

                report_sites = {site.observer: site for site in report.sites}
                names = {obs: name for name, obs in prepared.named_modules()}
                for observer, observer_calls in grouped.items():
                    self.assertEqual(len(observer_calls), 4 * counts[observer])
                    self.assertEqual(
                        [
                            (step.name, step.observations)
                            for step in report_sites[names[observer]].steps
                        ],
                        [("range", 4), ("candidate_error", 4 * counts[observer])],
                    )
                    self.assertTrue(saw_decode_step(observer_calls))
                    torch.testing.assert_close(
                        observer.candidate_sse[0],
                        reference_sse(observer, observer_calls, INT16),
                        rtol=1e-11,
                        atol=1e-12,
                    )
                    self.assertIsNone(observer.frozen_state)

                convert(prepared)
                for observer in grouped:
                    state = observer.require_frozen()
                    assert state.scale is not None and state.zero_point is not None
                    self.assertEqual(state.kind, "affine")
                    self.assertEqual(state.scale.numel(), 1)
                    self.assertEqual(state.zero_point.numel(), 1)
                    # The dataset-wide winner is the minimum-total-SSE candidate;
                    # an exact tie keeps the first (MinMax) candidate.
                    winner = int(observer.candidate_sse[0].argmin())
                    chosen = slice(winner, winner + 1)
                    torch.testing.assert_close(
                        state.scale, observer.candidate_scale[0][chosen]
                    )
                    torch.testing.assert_close(
                        state.zero_point, observer.candidate_zp[0][chosen]
                    )

                with torch.no_grad():
                    _prefill_and_decode(prepared, samples[0])

    def _assert_zero_context_rejected(self, context_type, label):
        for profile, layout in LAYOUTS:
            with self.subTest(profile=profile, layout=layout):
                prepared = _prepared(profile=profile)
                wrapper = prepared.wrapped
                target = f"{type(wrapper).__module__}.{context_type.__name__}"
                with patch(
                    target,
                    side_effect=lambda counterpart, rep: context_type(
                        torch.zeros_like(counterpart), rep
                    ),
                ):
                    with self.assertRaisesRegex(
                        RuntimeError, f"attention operand mismatch: {label}"
                    ) as raised:
                        capture_attention_matmul(
                            prepared,
                            wrapper,
                            _samples(),
                            _prefill_and_decode,
                            layout=layout,
                            num_kv_heads=NUM_KV_HEADS,
                            kv_rep=KV_REP,
                            query_heads_per_matmul=1,
                        )
                    self.assertIsInstance(raised.exception.__cause__, AssertionError)

    def test_same_shaped_zero_key_context_is_rejected(self):
        self._assert_zero_context_rejected(AttentionKeyContext, "Q")

    def test_same_shaped_zero_value_context_is_rejected(self):
        self._assert_zero_context_rejected(AttentionValueContext, "P")

    def test_query_context_from_another_kv_group_is_rejected(self):
        for profile, layout in LAYOUTS:
            with self.subTest(profile=profile, layout=layout):
                prepared = _prepared(profile=profile)
                wrapper = prepared.wrapped
                method_name = "_forward_" + layout
                original_forward = getattr(wrapper, method_name)

                def wrong_group_forward(**kwargs):
                    queries = kwargs["q_rot"]
                    group_index = 0

                    def wrong_group_context(query, rep):
                        nonlocal group_index
                        if layout == "batched":
                            replacement = queries.roll(KV_REP, dims=1)
                        else:
                            other = (group_index + 1) % NUM_KV_HEADS
                            replacement = queries[
                                :, other * KV_REP : (other + 1) * KV_REP
                            ].clone()
                            group_index += 1
                        self.assertEqual(replacement.shape, query.shape)
                        return AttentionKeyContext(replacement, rep)

                    with patch(
                        f"{type(wrapper).__module__}.AttentionKeyContext",
                        side_effect=wrong_group_context,
                    ):
                        return original_forward(**kwargs)

                with patch.object(wrapper, method_name, wrong_group_forward):
                    with self.assertRaisesRegex(
                        RuntimeError, "attention operand mismatch: Q"
                    ) as raised:
                        capture_attention_matmul(
                            prepared,
                            wrapper,
                            _samples(),
                            _prefill_and_decode,
                            layout=layout,
                            num_kv_heads=NUM_KV_HEADS,
                            kv_rep=KV_REP,
                            query_heads_per_matmul=1,
                        )
                    self.assertIsInstance(raised.exception.__cause__, AssertionError)

    def test_storage_sites_are_not_context_sources(self):
        for profile, layout in LAYOUTS:
            with self.subTest(profile=profile, layout=layout):
                prepared = _prepared(profile=profile, sites=("new_k", "new_v"))
                factory, forward = Mock(), Mock()
                with self.assertRaisesRegex(RuntimeError, "context|site|support"):
                    calibrate(prepared, data_factory=factory, forward_fn=forward)
                factory.assert_not_called()
                forward.assert_not_called()

    def test_undeclared_context_rejects_preflight_before_any_data(self):
        # Listing the compute observers without advertising their context must
        # fail the runner preflight instead of collecting nothing.
        prepared = _prepared()
        factory, forward = Mock(), Mock()
        with patch.object(
            type(prepared.wrapped),
            "observation_sources",
            lambda module: module._runtime_observation_sources(),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "missing required context: attention_matmul"
            ):
                calibrate(prepared, data_factory=factory, forward_fn=forward)
        factory.assert_not_called()
        forward.assert_not_called()

    def test_observation_sources_advertise_context_only_for_compute_operands(self):
        wrapper = _prepared().wrapped
        declared = {
            source.site: source.available_context
            for source in wrapper.observation_sources()
        }
        for site in COMPUTE_SITES:
            self.assertEqual(declared[site], frozenset({"attention_matmul"}))
        for site in ("new_k", "new_v", "mask_add", "causal_mask", "logits"):
            self.assertEqual(declared[site], frozenset())

    def test_mask_sites_keep_minmax_under_a_global_matmul_spec(self):
        prepared = _prepared(activation=_matmul_spec(num_grid=3))
        wrapper = prepared.wrapped
        for name in ("obs_causal_mask", "obs_mask_add"):
            observer = getattr(wrapper, name)
            self.assertIs(type(observer), MinMaxObserver)
            self.assertEqual(observer.dtype, INT16)
        self.assertIs(type(wrapper.obs_present_key), MSEBatchedMatMulObserver)

    def test_quantized_execution_never_constructs_context(self):
        prepared = _prepared()
        wrapper = prepared.wrapped
        samples = _samples()
        calibrate(
            prepared,
            data_factory=lambda: iter(samples),
            forward_fn=_prefill_and_decode,
        )
        convert(prepared)
        self.assertFalse(
            wrapper._requires_observation_context(
                wrapper.obs_present_key, "attention_matmul"
            )
        )
        observe = Mock(side_effect=MSEBatchedMatMulObserver._observe)
        with patch.object(MSEBatchedMatMulObserver, "_observe", observe):
            with torch.no_grad():
                _prefill_and_decode(prepared, samples[0])
        observe.assert_not_called()
        for name in COMPUTE_SITES:
            getattr(wrapper, "obs_" + name).require_frozen()


@unittest.skipUnless(has_transformers_for("qwen3-vl"), SKIP_MESSAGE)
class TestQwenRecipeMatmulCalibration(unittest.TestCase):
    """The recipe path selects Qwen-VL compute sites and freezes both grids."""

    def test_recipe_calibrates_present_key_and_value_on_cpu_fixture(self):
        torch.set_num_threads(1)
        ctx = fixture_context("qwen3_vl")
        stage = dict(
            ctx.cfg.get("pipeline", [{}])[0],
            profile="npu_export",
            decode_calibration_steps=2,
        )
        config = ctx.adapter.build_ptq_config(ctx, stage)
        prefix = next(
            name
            for name, module in ctx.model.named_modules()
            if type(module).__name__ == "Qwen3VLTextAttention"
        )
        for site in COMPUTE_SITES:
            config.set_override(prefix + "." + site, _matmul_spec(num_grid=4))

        prepared = prepare(ctx.model, config)
        attention = next(
            module
            for module in prepared.modules()
            if type(module).__name__ == "QuantQwen3VLTextAttention"
        )
        self.assertEqual(attention.attn_options.layout, "unrolled")
        for name, observer in prepared.named_modules():
            if isinstance(observer, MSEBatchedMatMulObserver):
                self.assertTrue(
                    name.endswith(("obs_present_key", "obs_present_value")), name
                )
            elif name.endswith(
                ("obs_causal_mask", "obs_mask_add", "obs_new_k", "obs_new_v")
            ):
                self.assertIsInstance(observer, MinMaxObserver)

        report = ctx.adapter.calibrate_prepared_model(ctx, prepared, stage)
        self.assertEqual(report.runtime_passes, 2)
        convert(prepared)
        for name in COMPUTE_SITES:
            state = getattr(attention, "obs_" + name).require_frozen()
            assert state.scale is not None
            self.assertEqual(state.scale.numel(), 1)
        with torch.no_grad():
            outputs = prepared(**ctx.calibration_inputs[0], use_cache=True)
            self.assertTrue(torch.isfinite(outputs.logits).all())


if __name__ == "__main__":
    unittest.main()
