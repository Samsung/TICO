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

"""Real tiny HF fixture and teacher-forced calibration-budget regressions."""

import copy
import tempfile
import unittest
from pathlib import Path

import torch
from tico.quantization import convert, prepare
from tico.quantization.config import affine
from tico.quantization.recipes.config import load_recipe_config
from tico.quantization.recipes.debug.cpu_fixtures import (
    fixture_context,
    qwen_batch,
    qwen_model,
)
from tico.quantization.recipes.debug.cpu_validation import _command
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.observers.affine_base import AffineObserverBase
from tico.quantization.wrapq.observers.dataset_mse import DatasetMSEObserver
from tico.quantization.wrapq.observers.ema import EMAObserver
from tico.quantization.wrapq.observers.minmax import MinMaxObserver

from test.quantization.wrapq.test_calibration import CountingObserver, TwoStepObserver


class TestCPUFixtures(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_qwen_image_and_realistic_head_dimension_are_bounded(self):
        """A real image reaches a bounded vision model with valid mRoPE."""
        for head_dim in (32, 128):
            with self.subTest(head_dim=head_dim):
                model = qwen_model(head_dim=head_dim)
                self.assertLess(
                    sum(parameter.numel() for parameter in model.parameters()),
                    2_000_000,
                )
                with torch.no_grad():
                    result = model(**qwen_batch(), use_cache=True, return_dict=True)
                self.assertEqual(tuple(result.logits.shape), (1, 8, 128))
                self.assertEqual(result.past_key_values.get_seq_length(), 8)
                self.assertTrue(torch.isfinite(result.logits).all())

    def test_llama_decode_calibration_reserves_teacher_forcing_token_budget(self):
        """Calibration consumes each dataset ID once, including short samples."""
        for length, requested in ((8, 0), (8, 2), (8, 20), (1, 20)):
            with self.subTest(length=length, requested=requested):
                ctx = fixture_context("llama")
                sample = ctx.calibration_inputs[0][:, :length]
                ctx.calibration_inputs = [sample]
                original_config = copy.deepcopy(ctx.cfg)
                stage = dict(ctx.cfg["pipeline"][0], decode_calibration_steps=requested)
                prepared = prepare(ctx.model, ctx.adapter.build_ptq_config(ctx, stage))
                calls = []

                def record(_module, args, kwargs):
                    ids = kwargs["input_ids"] if "input_ids" in kwargs else args[0]
                    calls.append(ids.detach().clone())

                handle = prepared.register_forward_pre_hook(record, with_kwargs=True)
                try:
                    ctx.adapter.calibrate_prepared_model(ctx, prepared, stage)
                finally:
                    handle.remove()
                self.assertTrue(torch.equal(torch.cat(calls, dim=-1), sample))
                steps = min(requested, length - 1)
                self.assertEqual(
                    [value.shape[-1] for value in calls], [length - steps] + [1] * steps
                )
                self.assertEqual(ctx.cfg, original_config)

    def test_llama_runner_matches_legacy_statistics_and_converted_outputs(self):
        for observer_type in (MinMaxObserver, EMAObserver):
            for steps in (0, 2):
                with self.subTest(observer=observer_type.__name__, steps=steps):
                    ctx = fixture_context("llama")
                    ctx.calibration_inputs = [
                        ctx.calibration_inputs[0],
                        ctx.calibration_inputs[0].flip(-1),
                    ]
                    stage = dict(
                        ctx.cfg["pipeline"][0],
                        decode_calibration_steps=steps,
                        activation=affine(DType.int(16), observer=observer_type),
                    )
                    config = ctx.adapter.build_ptq_config(ctx, stage)
                    manual = prepare(ctx.model, config, inplace=False)
                    prepared = prepare(ctx.model, config, inplace=False)
                    # The old dataset loop, kept independent of the new callback.
                    with torch.no_grad():
                        for sample in ctx.calibration_inputs:
                            if steps == 0:
                                manual(sample, use_cache=True)
                                continue
                            prompt_len = sample.shape[-1] - steps
                            output = manual(
                                input_ids=sample[:, :prompt_len],
                                use_cache=True,
                                return_dict=True,
                            )
                            for index in range(prompt_len, sample.shape[-1]):
                                output = manual(
                                    input_ids=sample[:, index : index + 1],
                                    past_key_values=output.past_key_values,
                                    use_cache=True,
                                    return_dict=True,
                                )
                    report = ctx.adapter.calibrate_prepared_model(ctx, prepared, stage)
                    self.assertEqual(report.runtime_passes, 1)
                    self.assertEqual(
                        (report.passes[0].items, report.passes[0].calls), (2, 2)
                    )
                    reference_observers = dict(manual.named_modules())
                    for name, observer in prepared.named_modules():
                        if isinstance(observer, AffineObserverBase):
                            reference = reference_observers[name]
                            for field in ("min_val", "max_val"):
                                torch.testing.assert_close(
                                    getattr(observer, field),
                                    getattr(reference, field),
                                    rtol=0,
                                    atol=0,
                                )
                    manual, prepared = convert(manual), convert(prepared)
                    for name, observer in prepared.named_modules():
                        if (
                            isinstance(observer, AffineObserverBase)
                            and observer.has_qparams
                        ):
                            state = observer.require_frozen()
                            reference_state = reference_observers[name].require_frozen()
                            torch.testing.assert_close(
                                state.scale,
                                reference_state.scale,
                                rtol=0,
                                atol=0,
                            )
                            torch.testing.assert_close(
                                state.zero_point,
                                reference_state.zero_point,
                                rtol=0,
                                atol=0,
                            )
                    with torch.no_grad():
                        sample = ctx.calibration_inputs[0]
                        torch.testing.assert_close(
                            prepared(sample).logits,
                            manual(sample).logits,
                            rtol=0,
                            atol=0,
                        )

    def test_llama_runner_replays_connected_samples_and_settles_shorter_observer(self):
        for steps in (0, 2):
            with self.subTest(steps=steps):
                ctx = fixture_context("llama")
                ctx.calibration_inputs = [
                    ctx.calibration_inputs[0],
                    ctx.calibration_inputs[0].flip(-1),
                ]
                original_inputs = [sample.clone() for sample in ctx.calibration_inputs]
                original_config = copy.deepcopy(ctx.cfg)
                stage = dict(ctx.cfg["pipeline"][0], decode_calibration_steps=steps)
                config = ctx.adapter.build_ptq_config(ctx, stage)
                config.set_override(
                    "model.layers.0.self_attn.new_k",
                    affine(DType.int(16), observer=TwoStepObserver),
                )
                config.set_override(
                    "model.layers.0.self_attn.new_v",
                    affine(DType.int(16), observer=CountingObserver),
                )
                prepared = prepare(ctx.model, config)
                calls = []
                outputs = []

                def record(_module, args, kwargs):
                    ids = kwargs.get("input_ids", args[0] if args else None)
                    calls.append(
                        (
                            ids.clone(),
                            kwargs.get("past_key_values"),
                            kwargs["use_cache"],
                        )
                    )

                def record_output(_module, _args, output):
                    outputs.append(
                        (output.past_key_values, output.logits.detach().clone())
                    )

                before = prepared.register_forward_pre_hook(record, with_kwargs=True)
                after = prepared.register_forward_hook(record_output)
                try:
                    report = ctx.adapter.calibrate_prepared_model(ctx, prepared, stage)
                finally:
                    before.remove()
                    after.remove()
                self.assertEqual(report.runtime_passes, 2)
                self.assertEqual(
                    [(p.items, p.calls) for p in report.passes], [(2, 2), (2, 2)]
                )
                forwards_per_sample = 1 + steps
                forwards_per_pass = 2 * forwards_per_sample
                self.assertEqual(len(calls), 2 * forwards_per_pass)
                for pass_index in range(2):
                    for sample_index, sample in enumerate(original_inputs):
                        offset = (
                            pass_index * forwards_per_pass
                            + sample_index * forwards_per_sample
                        )
                        chunk = calls[offset : offset + forwards_per_sample]
                        torch.testing.assert_close(
                            torch.cat([call[0] for call in chunk], -1),
                            sample,
                            rtol=0,
                            atol=0,
                        )
                        self.assertIsNone(chunk[0][1])
                        self.assertTrue(all(call[2] for call in chunk))
                        for index in range(1, forwards_per_sample):
                            self.assertIs(
                                chunk[index][1], outputs[offset + index - 1][0]
                            )
                for index in range(forwards_per_pass):
                    torch.testing.assert_close(
                        outputs[index][1],
                        outputs[index + forwards_per_pass][1],
                        rtol=0,
                        atol=0,
                    )
                observers = list(prepared.modules())
                one = next(obs for obs in observers if type(obs) is CountingObserver)
                two = next(obs for obs in observers if type(obs) is TwoStepObserver)
                self.assertEqual(one.updates, forwards_per_pass)
                self.assertEqual(two.updates, 2 * forwards_per_pass)
                self.assertEqual(ctx.cfg, original_config)
                for sample, original in zip(ctx.calibration_inputs, original_inputs):
                    torch.testing.assert_close(sample, original, rtol=0, atol=0)
                convert(prepared)

    def test_llama_dataset_mse_yaml_replays_connected_prefill_decode_and_freezes(self):
        ctx = fixture_context("llama")
        original_inputs = [sample.clone() for sample in ctx.calibration_inputs]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset_mse.yaml"
            path.write_text(
                "pipeline:\n"
                "  - name: ptq\n"
                "    activation:\n"
                "      kind: affine\n"
                "      dtype: int16\n"
                "      observer: dataset_mse\n"
                "      num_grid: 4\n"
                "      search_chunk_size: 127\n"
                "    decode_calibration_steps: 2\n",
                encoding="utf-8",
            )
            parsed = load_recipe_config(path)
        stage = dict(ctx.cfg["pipeline"][0], **parsed["pipeline"][0])
        ctx.cfg["pipeline"] = [stage]
        original_config = copy.deepcopy(ctx.cfg)
        prepared = prepare(ctx.model, ctx.adapter.build_ptq_config(ctx, stage))
        observers = [
            obs for obs in prepared.modules() if isinstance(obs, DatasetMSEObserver)
        ]
        self.assertTrue(observers)
        self.assertTrue(
            all(obs.num_grid == 4 and obs.search_chunk_size == 127 for obs in observers)
        )
        calls, outputs, candidates = [], [], []

        def record(_module, args, kwargs):
            ids = kwargs.get("input_ids", args[0] if args else None)
            calls.append((ids.clone(), kwargs.get("past_key_values")))
            step = observers[0].active_collection_step
            assert step is not None
            if step.name == "candidate_error":
                candidates.append(
                    [
                        tuple(
                            getattr(obs, key).clone()
                            for key in (
                                "candidate_min",
                                "candidate_max",
                                "candidate_scale",
                                "candidate_zp",
                            )
                        )
                        for obs in observers
                    ]
                )

        def record_output(_module, _args, output):
            outputs.append((output.past_key_values, output.logits.detach().clone()))

        before = prepared.register_forward_pre_hook(record, with_kwargs=True)
        after = prepared.register_forward_hook(record_output)
        try:
            report = ctx.adapter.calibrate_prepared_model(ctx, prepared, stage)
        finally:
            before.remove()
            after.remove()
        self.assertEqual(report.runtime_passes, 2)
        self.assertEqual([(p.items, p.calls) for p in report.passes], [(2, 2), (2, 2)])
        self.assertEqual(len(calls), 12)
        for offset in (0, 3, 6, 9):
            torch.testing.assert_close(
                torch.cat([ids for ids, _cache in calls[offset : offset + 3]], -1),
                original_inputs[(offset // 3) % 2],
                rtol=0,
                atol=0,
            )
            self.assertIsNone(calls[offset][1])
            for index in (1, 2):
                self.assertIs(calls[offset + index][1], outputs[offset + index - 1][0])
        for index in range(6):
            torch.testing.assert_close(
                outputs[index][1], outputs[index + 6][1], rtol=0, atol=0
            )
        self.assertEqual(len(candidates), 6)
        for snapshot in candidates:
            for obs, values in zip(observers, snapshot):
                for key, value in zip(
                    (
                        "candidate_min",
                        "candidate_max",
                        "candidate_scale",
                        "candidate_zp",
                    ),
                    values,
                ):
                    torch.testing.assert_close(getattr(obs, key), value, rtol=0, atol=0)
        completed = [obs for obs in observers if obs.collection_complete]
        self.assertTrue(completed)
        for obs in completed:
            self.assertIsNone(obs.frozen_state)
            self.assertTrue(torch.isfinite(obs.candidate_sse).all())
            self.assertTrue((obs.element_count > 0).all())
        convert(prepared)
        for obs in completed:
            scale = obs.require_frozen().scale
            assert scale is not None
            self.assertTrue(torch.isfinite(scale).all())
            self.assertFalse(obs.enabled)
        self.assertEqual(ctx.cfg, original_config)
        for sample, original in zip(ctx.calibration_inputs, original_inputs):
            torch.testing.assert_close(sample, original, rtol=0, atol=0)

    def test_llama_rejects_negative_decode_calibration_before_execution(self):
        ctx = fixture_context("llama")
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            ctx.adapter.calibrate_prepared_model(
                ctx, ctx.model, {"decode_calibration_steps": -1}
            )

    def test_fixed_cache_capacity_and_padded_slot_masks(self):
        """Only the valid prefix and current-token slot are visible."""
        from tico.quantization.recipes.debug.cpu_static_cache import decode_mask

        for capacity in (16, 32):
            for past_len in (0, 1, capacity // 2, capacity - 1):
                mask = decode_mask(capacity=capacity, past_len=past_len, fill=-120.0)
                self.assertEqual(tuple(mask.shape), (1, 1, 1, capacity))
                self.assertTrue((mask[..., :past_len] == 0).all())
                self.assertTrue((mask[..., past_len:-1] == -120.0).all())
                self.assertEqual(mask[..., -1].item(), 0.0)
            for past_len in (-1, capacity, capacity + 1):
                with self.assertRaisesRegex(ValueError, "no room"):
                    decode_mask(capacity=capacity, past_len=past_len, fill=-120.0)

    def test_runner_rejects_empty_or_skipped_unit_stage(self):
        """UNIT_MOCK: selected unittest suites cannot pass without execution."""
        import json
        from unittest.mock import patch

        from tico.quantization.recipes.debug.cpu_validation import main

        class Skipped(unittest.TestCase):
            @unittest.skip("Deliberate fixture skip")
            def runTest(self):
                pass

        for suite in (unittest.TestSuite(), unittest.TestSuite([Skipped()])):
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "stage"
                with patch.object(
                    unittest.TestLoader, "loadTestsFromNames", return_value=suite
                ):
                    code = main(["--stage", "_tests", "--output", str(output)])
                self.assertEqual(code, 1)
                self.assertEqual(
                    json.loads((output / "summary.json").read_text())["status"],
                    "INCOMPLETE",
                )

    def test_runner_preserves_child_failure_exit_code(self):
        """A failing child has a nonzero recorded result and retained stdout."""
        import sys

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = _command(
                root,
                "failure",
                [
                    sys.executable,
                    "-c",
                    "print('failure evidence'); raise SystemExit(7)",
                ],
                cwd=root,
            )
            self.assertEqual(result["returncode"], 7)
            self.assertEqual(result["status"], "FAIL")
            self.assertIn("failure evidence", (root / "failure.log").read_text())
