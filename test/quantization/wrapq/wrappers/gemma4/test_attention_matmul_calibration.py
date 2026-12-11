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

"""Gemma4 text attention delivers matmul-aware key/value calibration context."""

import unittest
from typing import Any
from unittest.mock import Mock, patch

import torch

from tico.quantization import calibrate, convert, prepare
from tico.quantization.config import affine, PTQConfig
from tico.quantization.wrapq.dtypes import INT16
from tico.quantization.wrapq.observers.matmul_context import (
    AttentionKeyContext,
    AttentionValueContext,
)
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.observers.mse_matmul import MSEBatchedMatMulObserver
from tico.quantization.wrapq.wrappers.gemma4.rope import prepare_gemma4_rope_sin

from test.quantization.wrapq.matmul_attention_helpers import (
    capture_attention_matmul,
    group_by_observer,
    nonempty_groups,
    reference_sse,
    saw_decode_step,
)

SKIP_MESSAGE = "required transformers Gemma4 modules are not installed"

HIDDEN_SIZE = 16
HEAD_DIM = 4
NUM_HEADS = 4
NUM_KV_HEADS = 2
KV_REP = NUM_HEADS // NUM_KV_HEADS
COMPUTE_SITES = ("present_key", "present_value")
STORAGE_SITES = ("new_k", "new_v")
MASK_SITES = ("obs_attn_mask", "obs_mask_add")
LAYOUTS = (("npu_export", "unrolled"), ("reference_eval", "batched"))


def _has_gemma4() -> bool:
    """Return whether the installed transformers package provides Gemma4."""
    try:
        from transformers.models.gemma4.configuration_gemma4 import (  # noqa: F401
            Gemma4TextConfig,
        )
        from transformers.models.gemma4.modeling_gemma4 import (  # noqa: F401
            Gemma4TextAttention,
        )
    except Exception:
        return False
    return True


def _fp_attention(*, layer_type="full_attention"):
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention

    config = Gemma4TextConfig.from_dict(
        dict(
            vocab_size=128,
            hidden_size=HIDDEN_SIZE,
            intermediate_size=32,
            num_hidden_layers=2 if layer_type == "sliding_attention" else 1,
            num_attention_heads=NUM_HEADS,
            num_key_value_heads=NUM_KV_HEADS,
            num_global_key_value_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            global_head_dim=HEAD_DIM,
            attention_bias=False,
            attention_dropout=0.0,
            max_position_embeddings=128,
            rms_norm_eps=1e-6,
            sliding_window=3 if layer_type == "sliding_attention" else 8,
            layer_types=(
                [layer_type, "full_attention"]
                if layer_type == "sliding_attention"
                else [layer_type]
            ),
            hidden_size_per_layer_input=0,
            attention_k_eq_v=False,
            num_kv_shared_layers=0,
            enable_moe_block=False,
            allow_global_per_layer_attribute_access=True,
        )
    )
    config._attn_implementation = "eager"
    torch.manual_seed(83)
    return Gemma4TextAttention(config, layer_idx=0).eval()


def _matmul_spec(num_grid: int = 5):
    return affine(
        INT16,
        observer=MSEBatchedMatMulObserver,
        num_grid=num_grid,
        search_chunk_size=64,
    )


def _prepared(
    *,
    profile="npu_export",
    sites=COMPUTE_SITES,
    activation=None,
    attention=None,
    layer_type="full_attention",
    dtype=torch.float32,
):
    config = PTQConfig(
        activation=affine(INT16) if activation is None else activation,
        weight=affine(INT16),
        model_args={"profile": profile, "attention": attention or {}},
    )
    for site in sites:
        config.set_override(site, _matmul_spec())
    return prepare(_fp_attention(layer_type=layer_type).to(dtype), config)


def _sample(wrapper, batch: int, length: int):
    """Build one attention input following the wrapper's RoPE convention."""
    torch.manual_seed(4000 + 100 * batch + length)
    hidden = torch.randn(batch, length, HIDDEN_SIZE)
    emb = torch.randn(batch, length, HEAD_DIM)
    sin = prepare_gemma4_rope_sin(emb.sin(), wrapper.attn_options.rope)
    return hidden, (emb.cos(), sin)


def _samples(wrapper):
    return [_sample(wrapper, 2, 4), _sample(wrapper, 1, 3)]


def _prefill_and_decode(model, sample) -> None:
    """Run one prefill and one connected single-token decode step."""
    hidden, (cos, sin) = sample
    batch, length = hidden.shape[:2]
    prefill_mask = torch.triu(
        torch.full((batch, 1, length, length), -120.0), diagonal=1
    )
    prefill_mask[..., 0] -= 1.5
    _, _, present = model(
        hidden,
        (cos, sin),
        attention_mask=prefill_mask,
        use_cache=True,
        cache_output_mode="present",
    )
    decode_mask = torch.zeros(batch, 1, 1, length + 1)
    decode_mask[..., 0] = -1.5
    model(
        hidden[:, -1:],
        (cos[:, -1:], sin[:, -1:]),
        attention_mask=decode_mask,
        past_key_value=present,
        use_cache=True,
        cache_output_mode="present",
    )


@unittest.skipUnless(_has_gemma4(), SKIP_MESSAGE)
class TestQuantGemma4TextAttentionMatmulCalibration(unittest.TestCase):
    """`attention_matmul` delivery for Gemma4 text attention compute operands."""

    def test_both_layouts_deliver_context_matching_direct_reconstruction(self):
        for profile, layout in LAYOUTS:
            with self.subTest(profile=profile, layout=layout):
                torch.set_num_threads(1)
                prepared = _prepared(profile=profile)
                wrapper = prepared.wrapped
                self.assertEqual(wrapper.attn_options.layout, layout)
                samples = _samples(wrapper)

                report, calls, groups = capture_attention_matmul(
                    prepared,
                    wrapper,
                    samples,
                    _prefill_and_decode,
                    layout=layout,
                    num_kv_heads=NUM_KV_HEADS,
                    kv_rep=KV_REP,
                    # Gemma4 unrolled matmuls flatten the GQA heads into rows.
                    query_heads_per_matmul=KV_REP,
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
                # The unrolled layout runs one matmul per KV head, so a forward
                # delivers the operand head by head; the batched layout delivers
                # the whole grouped-query operand at once.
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

    def test_sdpa_contexts_match_independent_reconstruction(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        # Each configuration exercises public prepare -> two-pass calibration ->
        # convert, including GQA and every past/current column in decode.
        for sites in (("present_key",), ("present_value",), COMPUTE_SITES):
            for layer_type in ("full_attention", "sliding_attention"):
                for mask_kind in ("keep", "additive"):
                    with self.subTest(sites=sites, layer=layer_type, mask=mask_kind):
                        dtype = (
                            torch.bfloat16
                            if sites == COMPUTE_SITES
                            and layer_type == "sliding_attention"
                            and mask_kind == "keep"
                            else torch.float32
                        )
                        prepared = _prepared(
                            sites=sites,
                            dtype=dtype,
                            attention={"layout": "sdpa"},
                            layer_type=layer_type,
                        )
                        wrapper = prepared.wrapped
                        hidden, rope = _sample(wrapper, 2, 4)
                        sample = (
                            hidden.to(dtype),
                            tuple(part.to(dtype) for part in rope),
                        )
                        records = []
                        active: dict[str, Any] = {}
                        original_attention = wrapper._forward_sdpa
                        original_observe = MSEBatchedMatMulObserver._observe

                        def attention(**kwargs):
                            active.clear()
                            active.update(kwargs)
                            return original_attention(**kwargs)

                        def observe(observer, observation):
                            step = observer.active_collection_step
                            if step.name == "candidate_error":
                                payload = observation.context["attention_matmul"]
                                query = active["query_token_major"].transpose(1, 2)
                                key, value = (
                                    active["key_states"],
                                    active["value_states"],
                                )
                                expected = (
                                    key
                                    if observer is wrapper.obs_present_key
                                    else value
                                )
                                torch.testing.assert_close(
                                    observation.tensor, expected, rtol=0, atol=0
                                )
                                self.assertEqual(payload.kv_rep, KV_REP)
                                if isinstance(payload, AttentionKeyContext):
                                    torch.testing.assert_close(
                                        payload.query, query.float(), rtol=0, atol=0
                                    )
                                else:
                                    # Reconstruct each head and query row separately;
                                    # do not use the SDPA implementation/helper.
                                    batch, heads, q_len, _ = query.shape
                                    k_len = key.shape[-2]
                                    expected_p = torch.zeros(batch, heads, q_len, k_len)
                                    mask = active["attention_mask"]
                                    for b in range(batch):
                                        for h in range(heads):
                                            for q in range(q_len):
                                                logits = (
                                                    query[b, h, q].float()
                                                    * key[b, h // KV_REP].float()
                                                ).sum(-1) * wrapper.scaling
                                                if mask_kind == "additive":
                                                    expected_p[b, h, q] = (
                                                        logits + mask[b, 0, q]
                                                    ).softmax(-1)
                                                else:
                                                    own = k_len - q_len + q
                                                    allowed = (
                                                        torch.arange(k_len) <= own
                                                    ) & mask[b].bool()
                                                    if wrapper.is_sliding:
                                                        allowed &= (
                                                            torch.arange(k_len)
                                                            > own
                                                            - wrapper.sliding_window
                                                        )
                                                    if allowed.any():
                                                        expected_p[b, h, q, allowed] = (
                                                            logits[allowed].softmax(-1)
                                                        )
                                    self.assertEqual(
                                        payload.probabilities.dtype, torch.float32
                                    )
                                    torch.testing.assert_close(
                                        payload.probabilities,
                                        expected_p,
                                        rtol=1e-6,
                                        atol=1e-7,
                                    )
                                    if mask_kind == "keep" and q_len > 1:
                                        self.assertEqual(
                                            torch.count_nonzero(
                                                payload.probabilities[:, :, 0]
                                            ),
                                            0,
                                        )
                                records.append(
                                    (
                                        observer,
                                        observation.tensor.shape[-2],
                                        query.shape[-2],
                                    )
                                )
                            return original_observe(observer, observation)

                        def forward(model, inputs):
                            hidden, (cos, sin) = inputs
                            batch, length = hidden.shape[:2]
                            keep = torch.ones(batch, length, dtype=torch.uint8)
                            keep[:, 0] = 0  # Fully masked first causal row.
                            if mask_kind == "keep":
                                mask = keep
                            else:
                                mask = torch.triu(
                                    torch.full((batch, 1, length, length), -120.0),
                                    diagonal=1,
                                )
                                mask[..., 0] -= 1.5
                            _, _, present = model(
                                hidden,
                                (cos, sin),
                                attention_mask=mask,
                                use_cache=True,
                                cache_output_mode="present",
                            )
                            decode_mask = torch.cat(
                                (keep, torch.ones(batch, 1, dtype=torch.uint8)), dim=1
                            )
                            if mask_kind == "additive":
                                decode_mask = torch.zeros(batch, 1, 1, length + 1)
                                decode_mask[..., 0] = -1.5
                            model(
                                hidden[:, -1:],
                                (cos[:, -1:], sin[:, -1:]),
                                attention_mask=decode_mask,
                                past_key_value=present,
                                use_cache=True,
                            )

                        with (
                            patch.object(wrapper, "_forward_sdpa", attention),
                            patch.object(MSEBatchedMatMulObserver, "_observe", observe),
                        ):
                            report = calibrate(
                                prepared,
                                data_factory=lambda: iter([sample]),
                                forward_fn=forward,
                            )
                        self.assertEqual(report.runtime_passes, 2)
                        self.assertEqual(len(records), 2 * len(sites))
                        self.assertTrue(
                            any(k_len > q_len == 1 for _, k_len, q_len in records)
                        )
                        convert(prepared)
                        for site in sites:
                            getattr(wrapper, "obs_" + site).require_frozen()

    def test_sdpa_quant_and_export_do_not_reconstruct_counterparts(self):
        import tico
        from circle_schema import circle

        prepared = _prepared(attention={"layout": "sdpa"})
        wrapper = prepared.wrapped
        hidden, rope = _sample(wrapper, 1, 4)
        report = calibrate(
            prepared,
            data_factory=lambda: iter([(hidden, rope)]),
            forward_fn=lambda model, sample: model(*sample),
        )
        self.assertEqual(report.runtime_passes, 2)
        convert(prepared)
        with (
            patch(
                "tico.quantization.wrapq.wrappers.gemma4.quant_text_attention.AttentionKeyContext",
                side_effect=AssertionError("QUANT must not construct contexts"),
            ),
            patch(
                "tico.quantization.wrapq.wrappers.gemma4.quant_text_attention.AttentionValueContext",
                side_effect=AssertionError("QUANT must not construct contexts"),
            ),
        ):
            prepared(hidden, rope)
            adapter = wrapper.as_export_module("prefill", return_kv=False).eval()
            converted = tico.convert(adapter, (hidden, None, rope))
        model = circle.Model.ModelT.InitFromPackedBuf(converted.circle_binary, 0)
        codes = [
            model.operatorCodes[op.opcodeIndex] for op in model.subgraphs[0].operators
        ]
        self.assertEqual(sum(code.customCode == b"SDPA" for code in codes), 1)
        self.assertNotIn(
            circle.BuiltinOperator.BuiltinOperator.BATCH_MATMUL,
            [code.builtinCode for code in codes],
        )
        self.assertNotIn(
            circle.BuiltinOperator.BuiltinOperator.SOFTMAX,
            [code.builtinCode for code in codes],
        )

    def test_sdpa_ordinary_observers_do_not_request_counterparts(self):
        prepared = _prepared(sites=(), attention={"layout": "sdpa"})
        wrapper = prepared.wrapped
        module = "tico.quantization.wrapq.wrappers.gemma4.quant_text_attention"
        with (
            patch(
                module + ".AttentionKeyContext",
                side_effect=AssertionError("unused key context"),
            ),
            patch(
                module + ".AttentionValueContext",
                side_effect=AssertionError("unused value context"),
            ),
        ):
            report = calibrate(
                prepared,
                data_factory=lambda: iter(_samples(wrapper)),
                forward_fn=lambda model, sample: model(*sample),
            )
        self.assertEqual(report.runtime_passes, 1)
        convert(prepared)

    def test_prefill_only_sdpa_keeps_unrolled_calibration(self):
        prepared = _prepared(attention={"prefill_layout": "sdpa"})
        wrapper = prepared.wrapped
        self.assertEqual(wrapper.attn_options.layout, "unrolled")
        self.assertEqual(wrapper.attn_options.export_layout("prefill"), "sdpa")
        report = calibrate(
            prepared,
            data_factory=lambda: iter(_samples(wrapper)),
            forward_fn=_prefill_and_decode,
        )
        self.assertEqual(report.runtime_passes, 2)
        convert(prepared)

    def test_same_shaped_incorrect_context_is_rejected(self):
        module = "tico.quantization.wrapq.wrappers.gemma4.quant_text_attention"
        for profile, layout in LAYOUTS:
            for constructor, operand in (
                (AttentionKeyContext, "Q"),
                (AttentionValueContext, "P"),
            ):
                with self.subTest(profile=profile, layout=layout, operand=operand):
                    prepared = _prepared(profile=profile)
                    wrapper = prepared.wrapped

                    def incorrect_context(counterpart, kv_rep):
                        # Replace only the borrowed payload; actual Q/P remain
                        # unchanged and execute the original attention arithmetic.
                        return constructor(torch.zeros_like(counterpart), kv_rep)

                    with patch(
                        module + "." + constructor.__name__,
                        side_effect=incorrect_context,
                    ):
                        with self.assertRaisesRegex(
                            RuntimeError, "attention operand mismatch: " + operand
                        ) as raised:
                            capture_attention_matmul(
                                prepared,
                                wrapper,
                                _samples(wrapper),
                                _prefill_and_decode,
                                layout=layout,
                                num_kv_heads=NUM_KV_HEADS,
                                kv_rep=KV_REP,
                                query_heads_per_matmul=KV_REP,
                            )
                    self.assertIsInstance(raised.exception.__cause__, AssertionError)

    def test_probability_context_from_another_kv_group_is_rejected(self):
        # Batched P contains every group, so a whole-group permutation preserves
        # shape and valid probabilities while changing only the head association.
        prepared = _prepared(profile="reference_eval")
        wrapper = prepared.wrapped
        with patch(
            "tico.quantization.wrapq.wrappers.gemma4.quant_text_attention.AttentionValueContext",
            side_effect=lambda probabilities, rep: AttentionValueContext(
                probabilities.roll(KV_REP, dims=1), rep
            ),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "attention operand mismatch: P"
            ) as raised:
                capture_attention_matmul(
                    prepared,
                    wrapper,
                    _samples(wrapper),
                    _prefill_and_decode,
                    layout="batched",
                    num_kv_heads=NUM_KV_HEADS,
                    kv_rep=KV_REP,
                    query_heads_per_matmul=KV_REP,
                )
            self.assertIsInstance(raised.exception.__cause__, AssertionError)

    def test_wrong_kv_query_group_is_rejected(self):
        module = "tico.quantization.wrapq.wrappers.gemma4.quant_text_attention"
        for profile, layout in LAYOUTS:
            with self.subTest(profile=profile, layout=layout):
                prepared = _prepared(profile=profile)
                wrapper = prepared.wrapped
                attention = getattr(wrapper, "_forward_" + layout)

                def attention_with_wrong_group(**kwargs):
                    all_queries = kwargs["query_states"]
                    delivery = 0

                    def incorrect_context(query, kv_rep):
                        nonlocal delivery
                        if layout == "batched":
                            replacement = all_queries.roll(KV_REP, dims=1)
                        else:
                            other_group = (delivery + 1) % NUM_KV_HEADS
                            start = other_group * KV_REP
                            replacement = all_queries[:, start : start + KV_REP].clone()
                            delivery += 1
                        self.assertEqual(replacement.shape, query.shape)
                        return AttentionKeyContext(replacement, kv_rep)

                    with patch(
                        module + ".AttentionKeyContext", side_effect=incorrect_context
                    ):
                        return attention(**kwargs)

                with patch.object(
                    wrapper, "_forward_" + layout, attention_with_wrong_group
                ):
                    with self.assertRaisesRegex(
                        RuntimeError, "attention operand mismatch: Q"
                    ) as raised:
                        capture_attention_matmul(
                            prepared,
                            wrapper,
                            _samples(wrapper),
                            _prefill_and_decode,
                            layout=layout,
                            num_kv_heads=NUM_KV_HEADS,
                            kv_rep=KV_REP,
                            query_heads_per_matmul=KV_REP,
                        )
                self.assertIsInstance(raised.exception.__cause__, AssertionError)

    def test_storage_sites_are_not_context_sources(self):
        for profile, layout in LAYOUTS:
            with self.subTest(profile=profile, layout=layout):
                prepared = _prepared(profile=profile, sites=STORAGE_SITES)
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
        for site in STORAGE_SITES + ("attn_mask", "mask_add", "logits", "softmax"):
            self.assertEqual(declared[site], frozenset())

    def test_mask_sites_keep_minmax_under_a_global_matmul_spec(self):
        prepared = _prepared(activation=_matmul_spec(num_grid=3))
        wrapper = prepared.wrapped
        for name in MASK_SITES:
            observer = getattr(wrapper, name)
            self.assertIs(type(observer), MinMaxObserver)
            self.assertEqual(observer.dtype, INT16)
        self.assertIs(type(wrapper.obs_present_key), MSEBatchedMatMulObserver)

    def test_quantized_execution_never_constructs_context(self):
        prepared = _prepared()
        wrapper = prepared.wrapped
        samples = _samples(wrapper)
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


if __name__ == "__main__":
    unittest.main()
