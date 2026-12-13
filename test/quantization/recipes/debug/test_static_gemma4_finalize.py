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

"""Small real Gemma4 regressions; no checkpoint, processor, accelerator or network."""

import unittest
import warnings
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import torch

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import affine
from tico.quantization.recipes.debug.export_regression import _state_contract
from tico.quantization.recipes.debug.static_gemma4_runtime import (
    StaticGemma4Runtime,
    StaticGemma4RuntimeConfig,
)
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.wrappers.gemma4.export_adapters import (
    Gemma4MMFusionExportAdapter,
    Gemma4PLEEmbeddingExportAdapter,
    Gemma4PLEProjectionExportAdapter,
    Gemma4TokenEmbeddingExportAdapter,
)
from tico.quantization.wrapq.wrappers.gemma4.quant_text_attention import (
    QuantGemma4TextAttention,
)
from tico.quantization.wrapq.wrappers.gemma4.quant_text_decoder_layer import (
    QuantGemma4TextDecoderLayer,
)
from tico.quantization.wrapq.wrappers.gemma4.quant_text_model import (
    QuantGemma4TextModel,
)
from tico.quantization.wrapq.wrappers.gemma4.utils import (
    resolve_gemma4_shared_kv_suffix,
)

from test.quantization.wrapq.wrappers.gemma4.test_quant_text_model import (
    _has_gemma4,
    _make_text_config,
    _make_text_model,
)


def make_runtime(
    *,
    quantized=False,
    ple=True,
    shared=True,
    visual_tokens=0,
    prefill_layout=None,
    suffix_prefill_layout=None,
):
    """Use production wrappers and stage boundaries around a tiny random model."""
    torch.manual_seed(136)
    config = _make_text_config(
        layer_types=["sliding_attention", "full_attention"] * 2,
        num_kv_shared_layers=2 if shared else 0,
        hidden_size_per_layer_input=8 if ple else 0,
        vocab_size_per_layer_input=128,
        sliding_window=3,
        global_head_dim=8,
        max_position_embeddings=16,
    )
    original = _make_text_model(config)
    model_args: dict[str, Any] = {"text": {"max_seq": 10}}
    if prefill_layout is not None:
        model_args["attention"] = {"prefill_layout": prefill_layout}
    qcfg = (
        PTQConfig(activation=affine(DType.int(16)), model_args=model_args)
        if quantized and prefill_layout == "sdpa"
        else PTQConfig(model_args=model_args)
    )
    text = QuantGemma4TextModel(original, qcfg=qcfg).eval()
    if quantized:
        # Collect full prefill statistics, including cache storage. The comparison
        # uses these same frozen grids in both adapters; no decode recalibration.
        text.enable_calibration()
        with torch.no_grad():
            text(input_ids=torch.arange(1, 10).reshape(1, 9), use_cache=True)
        text.freeze_qparams()
    if suffix_prefill_layout is not None:
        suffix_start, _ = resolve_gemma4_shared_kv_suffix(text.layers)
        for layer in text.layers[suffix_start:]:
            decoder = cast(QuantGemma4TextDecoderLayer, layer.wrapped)
            attention = cast(QuantGemma4TextAttention, decoder.self_attn.wrapped)
            attention.select_prefill_export_layout(suffix_prefill_layout)
    runtime: Any = object.__new__(StaticGemma4Runtime)
    runtime.model = original
    original.model = SimpleNamespace(language_model=original)
    runtime.text_model = text
    runtime.text_config = config
    runtime.device = torch.device("cpu")
    runtime.layout = SimpleNamespace(max_seq=10, padding_side="right")
    runtime.rope_convention = "pre_negated_sin"
    runtime.attention_mask_fill_value = -120.0
    runtime.last_token_only_prefill = False
    runtime.shared_kv_suffix_start, runtime.shared_kv_producers = (
        resolve_gemma4_shared_kv_suffix(text.layers)
    )
    runtime.token_embedding = Gemma4TokenEmbeddingExportAdapter(text)
    runtime.ple_embedding = Gemma4PLEEmbeddingExportAdapter(text) if ple else None
    runtime.ple_projection = Gemma4PLEProjectionExportAdapter(text) if ple else None
    runtime.mm_fusion = Gemma4MMFusionExportAdapter(
        visual_start_idx=1, num_visual_tokens=visual_tokens
    )
    # Only the expensive vision frontend is replaced. Its output still traverses
    # the real fixed-slot fusion and full-sequence PLE projection.
    runtime._get_or_create_vision_prefill = lambda _: torch.nn.Identity()
    runtime.vision_profile = SimpleNamespace(
        compact_inputs=lambda pixels, positions: (pixels, positions)
    )
    runtime.lm_head = torch.nn.Sequential(text.norm, torch.nn.Linear(16, 128))
    observer = text.obs_per_layer_inputs if ple else None
    runtime.prefill_layers = torch.nn.ModuleList(
        cast(QuantGemma4TextDecoderLayer, layer.wrapped).as_export_module(
            "prefill", return_kv=True, per_layer_input_observer=observer
        )
        for layer in text.layers
    )
    runtime.decode_layers = torch.nn.ModuleList(
        cast(QuantGemma4TextDecoderLayer, layer.wrapped).as_export_module(
            "decode", return_kv=True, per_layer_input_observer=observer
        )
        for layer in text.layers
    )
    runtime.layer_caches = []
    runtime.past_len = 0
    return runtime


def make_batch(length, *, visual_tokens=0):
    """Right padding is physical padding after fusion, not a shorter graph."""
    ids = torch.zeros(1, 10, dtype=torch.long)
    ids[:, :length] = torch.arange(1, length + 1)
    valid = torch.arange(10).unsqueeze(0) < length
    return {
        "llm_input_ids": ids,
        "attention_mask": valid.long(),
        "valid_length": torch.tensor(length),
        "pixel_values": torch.arange(visual_tokens * 16).reshape(visual_tokens, 16)
        / 20.0,
        "image_position_ids": torch.zeros(1, 1, 2, dtype=torch.long),
    }


def cache_snapshot(runtime):
    """Capture physical persistent slots, including the unused zero padding."""
    return [
        (cache.past_k.clone(), cache.past_v.clone()) for cache in runtime.layer_caches
    ]


@unittest.skipUnless(_has_gemma4(), "transformers Gemma4 modules are required")
class TestStaticGemma4Finalize(unittest.TestCase):
    def assert_caches_equal(self, runtime, expected):
        for cache, (key, value) in zip(runtime.layer_caches, expected):
            torch.testing.assert_close(cache.past_k, key, atol=0, rtol=0)
            torch.testing.assert_close(cache.past_v, value, atol=0, rtol=0)

    def _parity(self, *, quantized=False, length=4, ple=True, visual_tokens=0):
        runtime = make_runtime(
            quantized=quantized, ple=ple, visual_tokens=visual_tokens
        )
        batch = make_batch(length, visual_tokens=visual_tokens)
        calls = []
        last_hidden = []
        ple_lengths = []
        handles = []
        if ple:
            handles.append(
                runtime.ple_projection.register_forward_pre_hook(
                    lambda module, args: ple_lengths.append(args[0].shape[1])
                )
            )
        for index, layer in enumerate(runtime.prefill_layers):
            handles.append(
                layer.register_forward_pre_hook(
                    lambda module, args, kwargs, i=index: calls.append(
                        ("prefill", i, kwargs["hidden_states"].shape[1])
                    ),
                    with_kwargs=True,
                )
            )
        for index, layer in enumerate(runtime.decode_layers):
            handles.append(
                layer.register_forward_pre_hook(
                    lambda module, args, kwargs, i=index: calls.append(
                        ("decode", i, kwargs["hidden_states"].shape[1])
                    ),
                    with_kwargs=True,
                )
            )
        handles.append(
            runtime.lm_head.register_forward_pre_hook(
                lambda module, args: last_hidden.append(args[0].clone())
            )
        )
        frozen_before = _state_contract(runtime.text_model) if quantized else None
        with torch.no_grad():
            baseline = runtime.prefill(batch, last_token_only=False)
            baseline_hidden = last_hidden[-1]
            prefill_caches = cache_snapshot(runtime)
            self.assertEqual(runtime.past_len, length)
            reference = []
            for token in (17, 8, 29)[: min(3, 9 - length)]:
                logits = runtime.decode_one(torch.tensor([[token]]))
                reference.append(
                    (logits.clone(), cache_snapshot(runtime), runtime.past_len)
                )
            calls.clear()
            optimized = runtime.prefill(batch, last_token_only=True)
            optimized_hidden = last_hidden[-1]
            self.assertEqual(runtime.past_len, length)
            self.assert_caches_equal(runtime, prefill_caches)
            self.assertEqual(
                calls,
                [
                    ("prefill", 0, 10),
                    ("prefill", 1, 10),
                    ("decode", 2, 1),
                    ("decode", 3, 1),
                ],
            )
            # Float32 GEMM can change reduction scheduling for S=10 vs S=1.
            # 1e-5 covers roundoff, far below a uint8 activation grid step.
            torch.testing.assert_close(
                optimized_hidden, baseline_hidden, atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(optimized, baseline, atol=1e-5, rtol=1e-5)
            for token, (expected_logits, expected_cache, expected_len) in zip(
                (17, 8, 29), reference
            ):
                logits = runtime.decode_one(torch.tensor([[token]]))
                torch.testing.assert_close(
                    logits, expected_logits, atol=1e-5, rtol=1e-5
                )
                self.assert_caches_equal(runtime, expected_cache)
                self.assertEqual(runtime.past_len, expected_len)
        if ple:
            self.assertEqual(
                ple_lengths, [10] + [1] * len(reference) + [10] + [1] * len(reference)
            )
        if quantized:
            self.assertEqual(_state_contract(runtime.text_model), frozen_before)
        for handle in handles:
            handle.remove()

    def test_fp_right_padding_window_and_capacity_boundaries(self):
        # Includes L=1, both sides of W=3, and the S-1 persistent output limit.
        for length in (1, 2, 3, 4, 8, 9):
            with self.subTest(length=length):
                self._parity(length=length)

    def test_frozen_quantized_prefill_and_three_decode_steps(self):
        for length in (1, 4, 6):
            with self.subTest(length=length):
                self._parity(quantized=True, length=length)

    def test_fused_visual_inputs_keep_decoder_positions_and_ple(self):
        self._parity(length=5, visual_tokens=2)

    def test_without_ple(self):
        self._parity(length=4, ple=False)

    def test_disabled_and_non_shared_models_keep_full_prefill(self):
        runtime = make_runtime(shared=False)
        batch = make_batch(3)
        self.assertEqual(runtime.shared_kv_suffix_start, 4)
        with torch.no_grad():
            full = runtime.prefill(batch, last_token_only=False)
            expected_cache = cache_snapshot(runtime)
            runtime.last_token_only_prefill = True
            fallback = runtime.prefill(batch)
        torch.testing.assert_close(fallback, full, atol=0, rtol=0)
        self.assert_caches_equal(runtime, expected_cache)

    def test_text_prefill_matches_prefill_without_visual_tokens(self):
        # With no visual token the fusion stage is the identity, so the text
        # entry point must produce the same logits and persistent caches.
        for quantized, last_token_only in ((False, False), (False, True), (True, True)):
            with self.subTest(quantized=quantized, last_token_only=last_token_only):
                runtime = make_runtime(quantized=quantized)
                runtime.last_token_only_prefill = last_token_only
                batch = make_batch(5)
                with torch.no_grad():
                    expected = runtime.prefill(batch)
                    expected_cache = cache_snapshot(runtime)
                    expected_len = runtime.past_len
                    for cache in runtime.layer_caches:
                        cache.past_k.zero_()
                        cache.past_v.zero_()
                    runtime.vision_prefill = None
                    runtime._get_or_create_vision_prefill = mock.Mock(
                        side_effect=AssertionError("vision must not run")
                    )
                    logits = runtime.prefill_text(
                        batch["llm_input_ids"], batch["attention_mask"]
                    )
                torch.testing.assert_close(logits, expected, atol=0, rtol=0)
                self.assertEqual(runtime.past_len, expected_len)
                self.assert_caches_equal(runtime, expected_cache)

    def test_text_prefill_rejects_left_padding(self):
        runtime = make_runtime()
        ids = torch.arange(1, 11).reshape(1, 10)
        mask = torch.tensor([[0, 1, 1, 1, 0, 0, 0, 0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "Right padding"):
            runtime.prefill_text(ids, mask)

    def test_sdpa_prefill_right_padding_cache_and_decode(self):
        runtime = make_runtime(
            prefill_layout="sdpa", suffix_prefill_layout="unrolled", ple=False
        )
        batch = make_batch(4)
        inputs = []
        handles = [
            layer.register_forward_pre_hook(
                lambda module, args, kwargs: inputs.append(kwargs["attention_mask"]),
                with_kwargs=True,
            )
            for layer in runtime.prefill_layers
        ]
        with torch.no_grad():
            expected = runtime.prefill_text(
                batch["llm_input_ids"], batch["attention_mask"]
            )
            self.assertEqual(inputs[:2], [None, None])
            self.assertTrue(all(isinstance(mask, torch.Tensor) for mask in inputs[2:]))
            caches = cache_snapshot(runtime)
            self.assertEqual(runtime.past_len, 4)
            for cache in runtime.layer_caches:
                self.assertLessEqual(cache.retained_len, cache.past_k.shape[2])
            decode = runtime.decode_one(torch.tensor([[17]]))
            expected_decode_caches = cache_snapshot(runtime)
            runtime.last_token_only_prefill = True
            actual = runtime.prefill_text(
                batch["llm_input_ids"], batch["attention_mask"]
            )
            # The consumer suffix still uses the existing single-query decode
            # adapters, while producer layers use fused mask-free prefill.
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            self.assert_caches_equal(runtime, caches)
            torch.testing.assert_close(
                runtime.decode_one(torch.tensor([[17]])), decode, atol=1e-5, rtol=1e-5
            )
            self.assert_caches_equal(runtime, expected_decode_caches)
        for handle in handles:
            handle.remove()

    def test_all_sdpa_prefill_rejects_shared_finalize_before_cache_mutation(self):
        for quantized in (False, True):
            with self.subTest(quantized=quantized):
                runtime = make_runtime(prefill_layout="sdpa", quantized=quantized)
                batch = make_batch(4)
                with torch.no_grad():
                    full = runtime.prefill(batch, last_token_only=False)
                    runtime.decode_one(torch.tensor([[17]]))
                caches = runtime.layer_caches
                cache_values = cache_snapshot(runtime)
                past_len = runtime.past_len
                retained = [cache.retained_len for cache in caches]
                state = _state_contract(runtime.text_model) if quantized else None
                with self.assertRaisesRegex(ValueError, "finalize.*(layout|SDPA|sdpa)"):
                    runtime.prefill(batch, last_token_only=True)
                runtime.last_token_only_prefill = True
                with self.assertRaisesRegex(ValueError, "finalize.*(layout|SDPA|sdpa)"):
                    runtime.prefill_text(
                        batch["llm_input_ids"], batch["attention_mask"]
                    )
                self.assertIs(runtime.layer_caches, caches)
                self.assert_caches_equal(runtime, cache_values)
                self.assertEqual(runtime.past_len, past_len)
                self.assertEqual([cache.retained_len for cache in caches], retained)
                if quantized:
                    self.assertEqual(_state_contract(runtime.text_model), state)
                # The full path remains available under the same selection.
                with torch.no_grad():
                    repeated = runtime.prefill(batch, last_token_only=False)
                torch.testing.assert_close(repeated, full, atol=0, rtol=0)

    def test_approximate_sdpa_finalize_and_split_match_selected_attention_reference(
        self,
    ):
        # This reference selects the same prefix and Q=1 suffix implementations.
        # Full SDPA prefill has different arithmetic and is not a parity oracle.
        for quantized in (False, True):
            with self.subTest(quantized=quantized):
                reference = make_runtime(
                    quantized=quantized,
                    prefill_layout="sdpa",
                    suffix_prefill_layout="unrolled",
                )
                runtime = make_runtime(quantized=quantized, prefill_layout="sdpa")
                runtime.finalize_compatibility = "approximate"
                before = _state_contract(runtime.text_model) if quantized else None
                batch = make_batch(4)
                outputs = []
                calls = []
                handles = [
                    layer.register_forward_hook(
                        lambda module, args, output: outputs.append(output)
                    )
                    for layer in runtime.decode_layers[2:]
                ]
                handles.extend(
                    layer.register_forward_pre_hook(
                        lambda module, args, kwargs, i=i: calls.append(
                            (i, kwargs["hidden_states"].shape[1])
                        ),
                        with_kwargs=True,
                    )
                    for i, layer in enumerate(runtime.prefill_layers)
                )
                try:
                    with torch.no_grad():
                        full = runtime.prefill(batch, last_token_only=False)
                        self.assertTrue(torch.isfinite(full).all())
                        full_cache = cache_snapshot(runtime)
                        expected = reference.prefill(batch, last_token_only=True)
                        expected_cache = cache_snapshot(reference)
                        expected_decode = reference.decode_one(torch.tensor([[17]]))
                        expected_decode_cache = cache_snapshot(reference)
                        calls.clear()
                        with warnings.catch_warnings(record=True) as reported:
                            warnings.simplefilter("always")
                            for split in (False, True):
                                actual = runtime.prefill(
                                    batch,
                                    last_token_only=True,
                                    ple_prefill_split=split,
                                )
                                self.assertTrue(torch.isfinite(actual).all())
                                torch.testing.assert_close(
                                    actual, expected, atol=1e-5, rtol=1e-5
                                )
                                self.assertEqual(runtime.past_len, 4)
                                self.assert_caches_equal(runtime, expected_cache)
                                self.assert_caches_equal(runtime, full_cache)
                                torch.testing.assert_close(
                                    runtime.decode_one(torch.tensor([[17]])),
                                    expected_decode,
                                    atol=1e-5,
                                    rtol=1e-5,
                                )
                                self.assert_caches_equal(runtime, expected_decode_cache)
                                self.assertEqual(runtime.past_len, 5)
                            runtime.last_token_only_prefill = True
                            runtime.ple_prefill_split = True
                            text = runtime.prefill_text(
                                batch["llm_input_ids"], batch["attention_mask"]
                            )
                            torch.testing.assert_close(
                                text, expected, atol=1e-5, rtol=1e-5
                            )
                        approximation_warnings = [
                            warning
                            for warning in reported
                            if "Numerical equivalence" in str(warning.message)
                        ]
                        self.assertEqual(len(approximation_warnings), 1)
                        self.assertIn(
                            "deployment accuracy must be independently evaluated",
                            str(approximation_warnings[0].message),
                        )
                        # Finalize reuses consumer decode adapters without KV outputs.
                        self.assertTrue(
                            all(isinstance(out, torch.Tensor) for out in outputs)
                        )
                        self.assertTrue(
                            all(index < 2 and length == 10 for index, length in calls)
                        )
                        for cache in runtime.layer_caches[2:]:
                            self.assertEqual(cache.retained_len, 0)
                finally:
                    for handle in handles:
                        handle.remove()
                if quantized:
                    self.assertEqual(_state_contract(runtime.text_model), before)

    def test_approximate_policy_does_not_enable_modes_or_warn_without_substitution(
        self,
    ):
        for shared, layout in ((True, "unrolled"), (False, "sdpa")):
            with self.subTest(shared=shared, layout=layout):
                runtime = make_runtime(shared=shared, prefill_layout=layout)
                runtime.finalize_compatibility = "approximate"
                self.assertFalse(runtime.last_token_only_prefill)
                with warnings.catch_warnings(record=True) as reported:
                    warnings.simplefilter("always")
                    full = runtime.prefill(make_batch(4))
                    final = runtime.prefill(make_batch(4), last_token_only=True)
                torch.testing.assert_close(full, final, atol=1e-5, rtol=1e-5)
                self.assertFalse(
                    any("approximate finalize" in str(w.message) for w in reported)
                )

    def test_all_sdpa_without_shared_suffix_keeps_full_prefill(self):
        runtime = make_runtime(prefill_layout="sdpa", shared=False)
        batch = make_batch(4)
        with torch.no_grad():
            expected = runtime.prefill(batch, last_token_only=False)
            caches = cache_snapshot(runtime)
            actual = runtime.prefill(batch, last_token_only=True)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assert_caches_equal(runtime, caches)

    def test_sdpa_prefill_rejects_additive_restrictions_before_cache_reset(self):
        runtime = make_runtime(prefill_layout="sdpa", ple=False)
        batch = make_batch(4)
        ids = batch["llm_input_ids"]
        masks, rope = runtime.build_prefill_masks_and_rope(ids, batch["attention_mask"])
        hidden = runtime.token_embedding(ids)
        for bias in (-120.0, 0.25):
            with self.subTest(bias=bias):
                masks["full_attention"][:, :, 3, 1] = bias
                with self.assertRaisesRegex(ValueError, "mask-free SDPA.*right-padded"):
                    runtime._prefill_decoder(hidden, None, masks, rope, 4)
                self.assertEqual(runtime.layer_caches, [])
                self.assertEqual(runtime.past_len, 0)

    def test_sdpa_mask_free_runtime_rejects_keep_vectors_and_missing_masks(self):
        runtime = make_runtime(prefill_layout="sdpa", ple=False)
        batch = make_batch(4)
        ids = batch["llm_input_ids"]
        masks, rope = runtime.build_prefill_masks_and_rope(ids, batch["attention_mask"])
        hidden = runtime.token_embedding(ids)
        for invalid in (
            None,
            torch.ones(1, 10, dtype=torch.uint8),
            torch.ones(1, 1, 10, 10, dtype=torch.bool),
        ):
            with self.subTest(mask=invalid):
                masks["full_attention"] = invalid
                with self.assertRaisesRegex(ValueError, "floating additive host mask"):
                    runtime._prefill_decoder(hidden, None, masks, rope, 4)
                self.assertEqual(runtime.layer_caches, [])

    def test_invalid_decoder_padding_and_length_fail_before_execution(self):
        runtime = make_runtime()
        for mask, valid_length, error in (
            ([1, 0, 1, 0, 0, 0, 0, 0, 0, 0], 2, "Right padding"),
            ([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], 2, "valid_length disagrees"),
            ([0] * 10, 0, "at least one valid token"),
            ([1] * 10, 10, "reserve one decode slot"),
        ):
            with self.subTest(mask=mask, valid_length=valid_length):
                batch = make_batch(3)
                batch["attention_mask"] = torch.tensor([mask])
                batch["valid_length"] = torch.tensor(valid_length)
                with self.assertRaisesRegex(ValueError, error):
                    runtime.prefill(batch, last_token_only=True)
                self.assertEqual(runtime.past_len, 0)
                self.assertEqual(runtime.layer_caches, [])

    def test_suffix_preserves_query_mask_rope_with_compact_sliding_kv(self):
        runtime = make_runtime()
        batch = make_batch(4)
        ids = batch["llm_input_ids"]
        masks, rope = runtime.build_prefill_masks_and_rope(ids, batch["attention_mask"])
        # An external visibility restriction must survive query selection exactly.
        masks["full_attention"][:, :, 3, 1] = -120.0
        hidden = runtime.token_embedding(ids)
        ple = runtime._build_per_layer_inputs(ids, hidden)
        suffix_inputs = []
        handles = [
            layer.register_forward_pre_hook(
                lambda module, args, kwargs: suffix_inputs.append(kwargs.copy()),
                with_kwargs=True,
            )
            for layer in runtime.decode_layers[2:]
        ]
        with torch.no_grad():
            runtime.layer_caches = runtime._allocate_empty_cache(1, hidden.dtype)
            full = runtime._prefill_decoder(
                hidden, ple, masks, rope, 4, last_token_only=False
            )
            runtime.layer_caches = runtime._allocate_empty_cache(1, hidden.dtype)
            single = runtime._prefill_decoder(
                hidden, ple, masks, rope, 4, last_token_only=True
            )
        torch.testing.assert_close(single, full[:, 3:4], atol=1e-5, rtol=1e-5)
        for i, actual in enumerate(suffix_inputs, start=2):
            kind = runtime.text_config.layer_types[i]
            expected_mask = (
                masks[kind][:, :, 3:4, [1, 2, 3]]
                if kind == "sliding_attention"
                else masks[kind][:, :, 3:4]
            )
            torch.testing.assert_close(
                actual["attention_mask"].unsqueeze(1),
                expected_mask,
                atol=0,
                rtol=0,
            )
            for actual_table, original_table in zip(
                actual["position_embeddings"], rope[kind]
            ):
                torch.testing.assert_close(
                    actual_table, original_table[:, 3:4], atol=0, rtol=0
                )
            torch.testing.assert_close(
                actual["per_layer_input"], ple[:, 3:4, i], atol=0, rtol=0
            )
            capacity = 3 if kind == "sliding_attention" else 10
            self.assertEqual(actual["shared_key_value"][0].shape[2], capacity)
            current_slot = 2 if kind == "sliding_attention" else 3
            self.assertGreater(
                torch.count_nonzero(
                    actual["shared_key_value"][0][:, :, current_slot : current_slot + 1]
                ).item(),
                0,
            )
            self.assertIsNone(actual.get("past_key_value"))
        self.assertEqual(len(suffix_inputs), 2)
        # Full and sliding consumers read distinct actual producers.
        self.assertNotEqual(
            suffix_inputs[0]["shared_key_value"][0].data_ptr(),
            suffix_inputs[1]["shared_key_value"][0].data_ptr(),
        )
        for handle in handles:
            handle.remove()


class TestStaticGemma4FinalizePolicyConfig(unittest.TestCase):
    def test_omitted_policy_inherits_saved_contract_and_options_remain_independent(
        self,
    ):
        self.assertIsNone(StaticGemma4RuntimeConfig().finalize_compatibility)
        config = StaticGemma4RuntimeConfig(finalize_compatibility="approximate")
        self.assertEqual(config.finalize_compatibility, "approximate")
        self.assertFalse(config.last_token_only_prefill)
        self.assertFalse(config.ple_prefill_split)
        self.assertEqual(
            StaticGemma4RuntimeConfig(
                finalize_compatibility="strict"
            ).finalize_compatibility,
            "strict",
        )

    def test_invalid_policy_values_and_types(self):
        invalid_values: tuple[Any, ...] = ("fast", "APPROXIMATE", "", True, 1, [], {})
        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    (TypeError, ValueError), "finalize_compatibility"
                ):
                    StaticGemma4RuntimeConfig(finalize_compatibility=value)


if __name__ == "__main__":
    unittest.main()
