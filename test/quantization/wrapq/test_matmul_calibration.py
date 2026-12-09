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

"""Public runner and real wrapper contracts for borrowed matmul context."""

import copy
import gc
import io
import unittest
import weakref
from unittest.mock import Mock, patch

import torch

from tico.quantization import calibrate, convert, prepare
from tico.quantization.config import affine, PTQConfig
from tico.quantization.recipes.debug.cpu_fixtures import fixture_context
from tico.quantization.wrapq.dtypes import INT4
from tico.quantization.wrapq.observers.base import FrozenObserverState, Observation
from tico.quantization.wrapq.observers.matmul_context import (
    AttentionKeyContext,
    AttentionValueContext,
    LinearInputContext,
)
from tico.quantization.wrapq.observers.mse_matmul import (
    MSEBatchedMatMulObserver,
    MSEMatMulObserver,
)
from tico.quantization.wrapq.wrappers.llama.quant_attention import QuantLlamaAttention
from torch import nn

from test.quantization.wrapq.observers.test_mse_matmul import (
    _BUDGET_WARNING,
    _capture_budget_warnings,
)

MatmulPayload = LinearInputContext | AttentionKeyContext | AttentionValueContext
MatmulObserver = MSEMatMulObserver | MSEBatchedMatMulObserver


def _run(model, sample):
    model(sample)


def _spec(observer=MSEMatMulObserver):
    return affine(INT4, observer=observer, num_grid=4, search_chunk_size=17)


def _linear():
    torch.manual_seed(107)
    config = PTQConfig()
    config.set_override("act_in", _spec())
    return prepare(nn.Linear(3, 2, bias=False).eval(), config)


def _reference_loss(values, payload, scale, zp, dtype):
    """Direct unchunked output reconstruction, independent of observer helpers."""
    reconstructed = torch.fake_quantize_per_tensor_affine(
        values, scale, zp, dtype.qmin, dtype.qmax
    )
    residual = values.double() - reconstructed.double()
    if isinstance(payload, LinearInputContext):
        return (residual @ payload.weight.double().T).square().sum()
    total = residual.new_zeros(())
    for batch in range(values.shape[0]):
        for head in range(values.shape[1]):
            for rep in range(payload.kv_rep):
                query_head = head * payload.kv_rep + rep
                if isinstance(payload, AttentionKeyContext):
                    error = (
                        payload.query[batch, query_head].double()
                        @ residual[batch, head].T
                    )
                else:
                    error = (
                        payload.probabilities[batch, query_head].double()
                        @ residual[batch, head]
                    )
                total += error.square().sum()
    return total


class TestMatmulCalibration(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(63)
        self.samples = [torch.randn(2, 3), torch.randn(1, 3), torch.randn(5, 3)]

    def test_linear_supplies_live_weight_only_when_context_is_required(self):
        prepared = _linear()
        wrapper = prepared.wrapped
        source = next(s for s in wrapper.observation_sources() if s.site == "act_in")
        self.assertEqual(source.available_context, frozenset({"linear_matmul"}))
        original = MSEMatMulObserver._observe
        payload_weights = []

        def record(observer, observation):
            if observer.active_collection_step.name == "candidate_error":
                payload = observation.context["linear_matmul"]
                self.assertIs(payload.weight, wrapper.module.weight)
                payload_weights.append(payload.weight.detach().clone())
            return original(observer, observation)

        with patch.object(MSEMatMulObserver, "_observe", record):
            report = calibrate(
                prepared, data_factory=lambda: iter(self.samples), forward_fn=_run
            )
        self.assertEqual(report.runtime_passes, 2)
        self.assertEqual(len(payload_weights), len(self.samples))
        self.assertTrue(
            all(torch.equal(w, wrapper.module.weight) for w in payload_weights)
        )
        self.assertEqual(wrapper.obs_act_out.step_observations, len(self.samples))
        first_scores = wrapper.obs_act_in.candidate_sse.clone()
        with torch.no_grad():
            wrapper.module.weight.copy_(
                torch.tensor([[3.0, -1.0, 2.0], [-2.0, 4.0, 1.0]])
            )
        with patch.object(MSEMatMulObserver, "_observe", record):
            calibrate(
                prepared, data_factory=lambda: iter(self.samples), forward_fn=_run
            )
        self.assertFalse(torch.equal(first_scores, wrapper.obs_act_in.candidate_sse))
        for k in range(wrapper.obs_act_in.candidate_scale.shape[1]):
            expected = sum(
                _reference_loss(
                    x,
                    LinearInputContext(wrapper.module.weight),
                    wrapper.obs_act_in.candidate_scale[0, k],
                    wrapper.obs_act_in.candidate_zp[0, k],
                    INT4,
                )
                for x in self.samples
            )
            torch.testing.assert_close(
                wrapper.obs_act_in.candidate_sse[0, k], expected, rtol=1e-12, atol=1e-12
            )
        convert(prepared)

    def test_real_llama_prefill_decode_context_matches_direct_reconstruction(self):
        for profile in ("reference_eval", "npu_export"):
            with self.subTest(profile=profile):
                ctx = fixture_context("llama")
                sample = ctx.calibration_inputs[0]
                # Unequal batch sizes must retain the per-call batch mapping.
                ctx.calibration_inputs = [
                    sample,
                    torch.cat((sample, sample.flip(-1)), 0),
                ]
                stage = dict(
                    ctx.cfg["pipeline"][0], profile=profile, decode_calibration_steps=2
                )
                config = ctx.adapter.build_ptq_config(ctx, stage)
                for site, observer_type in (
                    ("q_proj.act_in", MSEMatMulObserver),
                    ("present_key", MSEBatchedMatMulObserver),
                    ("present_value", MSEBatchedMatMulObserver),
                ):
                    config.set_override(
                        "model.layers.0.self_attn." + site, _spec(observer_type)
                    )
                prepared = prepare(ctx.model, config)
                captures: dict[
                    MatmulObserver, list[tuple[torch.Tensor, MatmulPayload]]
                ] = {}
                attention = next(
                    module
                    for module in prepared.modules()
                    if isinstance(module, QuantLlamaAttention)
                )
                pending_queries, pending_probabilities = [], []
                original_rope, original_fq = attention._apply_rope, attention._fq

                def record_rope(x, cos, sin, *observers):
                    result = original_rope(x, cos, sin, *observers)
                    step = attention.obs_present_key.active_collection_step
                    if (
                        observers[0] is attention.obs_q_x1
                        and step is not None
                        and step.name == "candidate_error"
                    ):
                        pending_queries.append(result.detach().clone())
                    return result

                def record_fq(x, observer, **kwargs):
                    result = original_fq(x, observer, **kwargs)
                    step = attention.obs_present_value.active_collection_step
                    if (
                        observer is attention.obs_softmax
                        and step is not None
                        and step.name == "candidate_error"
                    ):
                        pending_probabilities.append(result.detach().clone())
                    return result

                originals = {
                    kind: kind._observe
                    for kind in (MSEMatMulObserver, MSEBatchedMatMulObserver)
                }

                def record(observer, observation):
                    if observer.active_collection_step.name == "candidate_error":
                        key = (
                            "linear_matmul"
                            if type(observer) is MSEMatMulObserver
                            else "attention_matmul"
                        )
                        payload = observation.context[key]
                        snapshot: MatmulPayload
                        if isinstance(payload, LinearInputContext):
                            snapshot = LinearInputContext(
                                payload.weight.detach().clone()
                            )
                        elif isinstance(payload, AttentionKeyContext):
                            expected_query = (
                                pending_queries[0]
                                if profile == "reference_eval"
                                else torch.stack(pending_queries, dim=1)
                            )
                            torch.testing.assert_close(
                                payload.query, expected_query, rtol=0, atol=0
                            )
                            pending_queries.clear()
                            snapshot = AttentionKeyContext(
                                payload.query.detach().clone(), payload.kv_rep
                            )
                            self.assertEqual(
                                payload.query.shape[0], observation.tensor.shape[0]
                            )
                            self.assertEqual(
                                payload.query.shape[1],
                                observation.tensor.shape[1] * payload.kv_rep,
                            )
                        else:
                            expected_probabilities = (
                                pending_probabilities[0]
                                if profile == "reference_eval"
                                else torch.stack(pending_probabilities, dim=1)
                            )
                            torch.testing.assert_close(
                                payload.probabilities,
                                expected_probabilities,
                                rtol=0,
                                atol=0,
                            )
                            pending_probabilities.clear()
                            snapshot = AttentionValueContext(
                                payload.probabilities.detach().clone(), payload.kv_rep
                            )
                            self.assertEqual(
                                payload.probabilities.shape[-1],
                                observation.tensor.shape[-2],
                            )
                        captures.setdefault(observer, []).append(
                            (observation.tensor.detach().clone(), snapshot)
                        )
                    return originals[type(observer)](observer, observation)

                with (
                    self.assertWarnsRegex(UserWarning, _BUDGET_WARNING),
                    patch.object(attention, "_apply_rope", record_rope),
                    patch.object(attention, "_fq", record_fq),
                    patch.object(MSEMatMulObserver, "_observe", record),
                    patch.object(MSEBatchedMatMulObserver, "_observe", record),
                ):
                    report = ctx.adapter.calibrate_prepared_model(ctx, prepared, stage)
                self.assertEqual(report.runtime_passes, 2)
                self.assertEqual(
                    [(p.items, p.calls) for p in report.passes], [(2, 2), (2, 2)]
                )
                self.assertEqual(len(captures), 3)
                report_sites = {site.observer: site for site in report.sites}
                observer_names = {
                    observer: name for name, observer in prepared.named_modules()
                }
                saw_decode = False
                for observer, calls in captures.items():
                    # Fixture has one KV head, so batched/unrolled each observe once per forward.
                    self.assertEqual(len(calls), 6)
                    self.assertEqual(
                        [
                            s.observations
                            for s in report_sites[observer_names[observer]].steps
                        ],
                        [6, 6],
                    )
                    for values, payload in calls:
                        if isinstance(payload, AttentionKeyContext):
                            saw_decode |= (
                                payload.query.shape[-2] == 1 and values.shape[-2] > 1
                            )
                    for k in range(observer.candidate_scale.shape[1]):
                        expected = sum(
                            _reference_loss(
                                values,
                                payload,
                                observer.candidate_scale[0, k],
                                observer.candidate_zp[0, k],
                                INT4,
                            )
                            for values, payload in calls
                        )
                        torch.testing.assert_close(
                            observer.candidate_sse[0, k],
                            expected,
                            rtol=1e-11,
                            atol=1e-12,
                        )
                    self.assertIsNone(observer.frozen_state)
                self.assertTrue(saw_decode)
                convert(prepared)
                for observer in captures:
                    scale = observer.require_frozen().scale
                    assert scale is not None
                    self.assertEqual(scale.numel(), 1)
                with torch.no_grad():
                    result = prepared(
                        input_ids=sample[:, :4], use_cache=True, return_dict=True
                    )
                    decoded = prepared(
                        input_ids=sample[:, 4:5],
                        past_key_values=result.past_key_values,
                        use_cache=True,
                        return_dict=True,
                    )
                self.assertTrue(torch.isfinite(decoded.logits).all())

    def test_budget_warnings_name_the_qualified_wrapper_site(self):
        ctx = fixture_context("llama")
        stage = dict(ctx.cfg["pipeline"][0], profile="reference_eval")
        config = ctx.adapter.build_ptq_config(ctx, stage)
        # Two layers share the "act_in" role name and one layer owns two sibling
        # KV sites, so only the qualified path distinguishes the warning sites.
        sites = {
            "model.layers.0.self_attn.q_proj.act_in": MSEMatMulObserver,
            "model.layers.1.self_attn.q_proj.act_in": MSEMatMulObserver,
            "model.layers.0.self_attn.present_key": MSEBatchedMatMulObserver,
            "model.layers.0.self_attn.present_value": MSEBatchedMatMulObserver,
        }
        for site, observer_type in sites.items():
            config.set_override(
                site,
                affine(INT4, observer=observer_type, num_grid=4, search_chunk_size=2),
            )
        prepared = prepare(ctx.model, config)
        with _capture_budget_warnings() as caught:
            report = ctx.adapter.calibrate_prepared_model(ctx, prepared, stage)
        self.assertEqual(report.runtime_passes, 2)
        budget_messages = [
            str(record.message)
            for record in caught
            if "exceeds search_chunk_size" in str(record.message)
        ]
        self.assertEqual(len(budget_messages), len(sites))
        for site in sites:
            matches = [
                message
                for message in budget_messages
                if f"Observer {site!r}: contraction extent" in message
            ]
            self.assertEqual(len(matches), 1, site)
        joined = "\n".join(budget_messages)
        for role in ("act_in", "present_key", "present_value"):
            self.assertNotIn(f"Observer {role!r}", joined)

    def test_unsupported_sites_and_wrong_observer_kind_fail_before_reset_or_replay(
        self,
    ):
        for site, observer in (
            ("act_out", MSEMatMulObserver),
            ("weight", MSEMatMulObserver),
            ("act_in", MSEBatchedMatMulObserver),
        ):
            with self.subTest(site=site, observer=observer):
                config = PTQConfig()
                config.set_override(site, _spec(observer))
                # Explicit unsupported site may reject either at preparation or preflight.
                try:
                    prepared = prepare(nn.Linear(3, 2, bias=False).eval(), config)
                except (ValueError, RuntimeError) as exc:
                    self.assertRegex(str(exc), "site|context|per.tensor|support")
                    continue
                factory, forward = Mock(), Mock()
                target = getattr(
                    prepared.wrapped, "obs_" + ("weight" if site == "weight" else site)
                )
                before = target.min_val.clone()
                with self.assertRaisesRegex(RuntimeError, "context|site|support"):
                    calibrate(prepared, data_factory=factory, forward_fn=forward)
                factory.assert_not_called()
                forward.assert_not_called()
                torch.testing.assert_close(target.min_val, before, rtol=0, atol=0)
        for site, observer in (
            ("present_key", MSEMatMulObserver),
            ("new_k", MSEBatchedMatMulObserver),
            ("new_v", MSEBatchedMatMulObserver),
        ):
            ctx = fixture_context("llama")
            stage = ctx.cfg["pipeline"][0]
            config = ctx.adapter.build_ptq_config(ctx, stage)
            config.set_override("model.layers.0.self_attn." + site, _spec(observer))
            prepared = prepare(ctx.model, config)
            factory, forward = Mock(), Mock()
            with self.assertRaisesRegex(RuntimeError, "context|site|support"):
                calibrate(prepared, data_factory=factory, forward_fn=forward)
            factory.assert_not_called()
            forward.assert_not_called()

    def test_retry_starts_fresh_and_incomplete_collection_blocks_convert(self):
        prepared = _linear()
        observer = prepared.wrapped.obs_act_in

        def fail(model, sample):
            model(sample)
            if observer.active_collection_step.name == "candidate_error":
                raise ValueError("injected matmul failure")

        with self.assertRaisesRegex(RuntimeError, "injected matmul failure"):
            calibrate(
                prepared, data_factory=lambda: iter(self.samples), forward_fn=fail
            )
        with self.assertRaises(RuntimeError):
            convert(prepared)
        calibrate(prepared, data_factory=lambda: iter(self.samples), forward_fn=_run)
        expected = observer.candidate_sse.clone()
        calibrate(prepared, data_factory=lambda: iter(self.samples), forward_fn=_run)
        torch.testing.assert_close(observer.candidate_sse, expected, rtol=0, atol=0)
        convert(prepared)

    def test_context_and_graph_are_borrowed_and_not_checkpointed(self):
        prepared = _linear()
        observer = prepared.wrapped.obs_act_in
        tensor = torch.randn(3, 3, requires_grad=True)
        counterpart = torch.randn(2, 3, requires_grad=True)
        payload = LinearInputContext(counterpart)
        references = [weakref.ref(value) for value in (tensor, counterpart, payload)]
        for step in observer.collection_steps():
            observer.begin_step(step)
            observer.observe(Observation(tensor, {"linear_matmul": payload}))
            observer.end_step(step)
        self.assertFalse(
            any(
                isinstance(value, LinearInputContext)
                for value in vars(observer).values()
            )
        )
        for _name, value in observer.named_buffers():
            self.assertIsNone(value.grad_fn)
            self.assertFalse(value.requires_grad)
        del tensor, counterpart, payload
        gc.collect()
        self.assertTrue(all(reference() is None for reference in references))
        state = copy.deepcopy(observer.state_dict())
        for value in state.values():
            self.assertNotIsInstance(value, LinearInputContext)
        restored = MSEMatMulObserver(
            name=observer.name,
            dtype=INT4,
            qscheme=observer.qscheme,
            num_grid=4,
            search_chunk_size=17,
        )
        restored.load_state_dict(state)
        with self.assertRaisesRegex(RuntimeError, "reset|recalibrat|fresh"):
            restored.derive_candidate()
        observer.compute_qparams()
        restored.load_state_dict(copy.deepcopy(observer.state_dict()))
        x = torch.randn(2, 3)
        torch.testing.assert_close(
            restored.fake_quant(x), observer.fake_quant(x), rtol=0, atol=0
        )
        stream = io.BytesIO()
        torch.save(observer, stream)
        stream.seek(0)
        whole = torch.load(stream, weights_only=False)
        torch.testing.assert_close(
            whole.fake_quant(x), observer.fake_quant(x), rtol=0, atol=0
        )

    def test_locked_input_and_gptq_weight_preserve_grid_without_context_computation(
        self,
    ):
        prepared = _linear()
        wrapper = prepared.wrapped
        scales = torch.tensor([0.125, 0.25])
        zps = torch.zeros(2, dtype=torch.int32)
        wrapper.obs_weight.load_qparams(scales, zps, lock=True)
        wrapper.obs_act_in.load_qparams(
            torch.tensor([0.2]), torch.tensor([0], dtype=torch.int32), lock=True
        )
        # Constructing a context is itself unnecessary when numerical collection is skipped.
        with patch(
            "tico.quantization.wrapq.wrappers.nn.quant_linear.LinearInputContext",
            side_effect=AssertionError("unneeded context"),
        ):
            report = calibrate(
                prepared, data_factory=lambda: iter(self.samples), forward_fn=_run
            )
        self.assertEqual(report.runtime_passes, 1)
        self.assertEqual(wrapper.obs_act_in.candidate_sse.numel(), 0)
        for observer in (wrapper.obs_weight, wrapper.obs_act_in):
            state = observer.derive_candidate()
            self.assertTrue(state.locked)
            self.assertEqual(state.provenance, "imported")
        torch.testing.assert_close(
            wrapper.obs_weight.derive_candidate().scale, scales, rtol=0, atol=0
        )
        convert(prepared)
        with patch(
            "tico.quantization.wrapq.wrappers.nn.quant_linear.LinearInputContext",
            side_effect=AssertionError("unneeded context"),
        ):
            self.assertTrue(torch.isfinite(prepared(self.samples[0])).all())

    def test_default_observers_do_not_construct_attention_context(self):
        for profile in ("reference_eval", "npu_export"):
            ctx = fixture_context("llama")
            stage = dict(ctx.cfg["pipeline"][0], profile=profile)
            prepared = prepare(ctx.model, ctx.adapter.build_ptq_config(ctx, stage))
            with (
                patch(
                    "tico.quantization.wrapq.wrappers.llama.quant_attention.AttentionKeyContext",
                    side_effect=AssertionError("unneeded Q context"),
                ),
                patch(
                    "tico.quantization.wrapq.wrappers.llama.quant_attention.AttentionValueContext",
                    side_effect=AssertionError("unneeded P context"),
                ),
            ):
                report = ctx.adapter.calibrate_prepared_model(ctx, prepared, stage)
                self.assertEqual(report.runtime_passes, 1)
                convert(prepared)
                with torch.no_grad():
                    self.assertTrue(
                        torch.isfinite(
                            prepared(input_ids=ctx.calibration_inputs[0]).logits
                        ).all()
                    )

    def test_batched_and_unrolled_multiple_kv_heads_have_same_dataset_objective(self):
        from transformers import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaAttention

        config = LlamaConfig.from_dict(
            dict(
                hidden_size=16,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=4,
                attention_dropout=0.0,
                max_position_embeddings=32,
            )
        )
        config._attn_implementation = "eager"
        fp = LlamaAttention(config, layer_idx=0).eval()
        hidden = torch.randn(2, 3, 16)
        rope = (torch.randn(2, 3, 4), torch.randn(2, 3, 4))
        decoded_hidden = torch.randn(2, 1, 16)
        decoded_rope = (torch.randn(2, 1, 4), torch.randn(2, 1, 4))
        scores, outputs = [], []
        for layout in ("batched", "unrolled"):
            qcfg = PTQConfig(
                model_args={
                    "profile": "reference_eval",
                    "attention": {"layout": layout},
                }
            )
            qcfg.set_override("present_key", _spec(MSEBatchedMatMulObserver))
            qcfg.set_override("present_value", _spec(MSEBatchedMatMulObserver))
            prepared = prepare(copy.deepcopy(fp), qcfg)
            observed_outputs = []

            def forward(model, _sample):
                prefill = model(hidden, rope, use_cache=True)
                decoded = model(
                    decoded_hidden,
                    decoded_rope,
                    past_key_value=prefill[2],
                    use_cache=True,
                )
                observed_outputs.append(decoded[0].detach().clone())

            report = calibrate(
                prepared, data_factory=lambda: iter((None,)), forward_fn=forward
            )
            self.assertEqual(report.runtime_passes, 2)
            attention = prepared.wrapped
            score = []
            for observer in (attention.obs_present_key, attention.obs_present_value):
                site = next(
                    site
                    for site in report.sites
                    if site.observer.endswith("obs_" + observer.name)
                )
                expected_calls = 2 if layout == "batched" else 4
                self.assertEqual(
                    [step.observations for step in site.steps],
                    [expected_calls, expected_calls],
                )
                selected_scale = observer.derive_candidate().scale
                assert selected_scale is not None
                score.append(
                    (
                        observer.candidate_scale.clone(),
                        observer.candidate_sse.clone(),
                        selected_scale,
                    )
                )
            scores.append(score)
            outputs.append(observed_outputs)
        for batched, unrolled in zip(scores[0], scores[1]):
            for first, second in zip(batched, unrolled):
                # Identical FP32 operands, full FP64 reductions in different order.
                torch.testing.assert_close(first, second, rtol=1e-11, atol=1e-12)
        for first, second in zip(outputs[0], outputs[1]):
            torch.testing.assert_close(first, second, rtol=1e-6, atol=1e-7)

    def test_llama_bypassed_or_imported_compute_grids_need_no_context(self):
        for mode in ("bypass", "imported"):
            for profile in ("reference_eval", "npu_export"):
                with self.subTest(mode=mode, profile=profile):
                    ctx = fixture_context("llama")
                    stage = dict(ctx.cfg["pipeline"][0], profile=profile)
                    qcfg = ctx.adapter.build_ptq_config(ctx, stage)
                    for site in ("present_key", "present_value"):
                        qcfg.set_override(
                            "model.layers.0.self_attn." + site,
                            _spec(MSEBatchedMatMulObserver),
                        )
                    prepared = prepare(ctx.model, qcfg)
                    targets = [
                        observer
                        for observer in prepared.modules()
                        if isinstance(observer, MSEBatchedMatMulObserver)
                    ]
                    for observer in targets:
                        if mode == "imported":
                            observer.load_qparams(
                                torch.tensor([0.125]),
                                torch.tensor([0], dtype=torch.int32),
                                lock=True,
                            )
                        else:
                            # A valid frozen bypass, preserving explicit-plan readiness rules.
                            observer.install_candidate(
                                FrozenObserverState(
                                    "bypass",
                                    observer._policy(),
                                    "bypassed",
                                    fake_quant_enabled=False,
                                )
                            )
                    with (
                        patch(
                            "tico.quantization.wrapq.wrappers.llama.quant_attention.AttentionKeyContext",
                            side_effect=AssertionError("unneeded Q context"),
                        ),
                        patch(
                            "tico.quantization.wrapq.wrappers.llama.quant_attention.AttentionValueContext",
                            side_effect=AssertionError("unneeded P context"),
                        ),
                    ):
                        report = ctx.adapter.calibrate_prepared_model(
                            ctx, prepared, stage
                        )
                        self.assertEqual(report.runtime_passes, 1)
                        self.assertTrue(
                            all(
                                observer.candidate_sse.numel() == 0
                                for observer in targets
                            )
                        )
                        convert(prepared)
                        for observer in targets:
                            state = observer.require_frozen()
                            self.assertEqual(
                                state.provenance,
                                "imported" if mode == "imported" else "bypassed",
                            )
                        with torch.no_grad():
                            self.assertTrue(
                                torch.isfinite(
                                    prepared(input_ids=ctx.calibration_inputs[0]).logits
                                ).all()
                            )
