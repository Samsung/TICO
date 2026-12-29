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

"""Tests for the model-agnostic activation-feature collector."""

import unittest
from unittest.mock import patch

import torch
from tico.quantization.algorithm.compression.collector import (
    ActivationFeatureCollector,
    collect_activation_features,
    concatenate_layer_features,
)
from tico.quantization.algorithm.compression.selection import select_representatives
from torch import nn


def _two_layer_model(seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(8, 6),
        nn.ReLU(),
        nn.Linear(6, 4),
    ).eval()


class _SharedModule(nn.Module):
    """Executes the same submodule twice per forward (reviewer example)."""

    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(4, 4)

    def forward(self, x):
        return self.shared(self.shared(x))


class _SplitBatchModelDictInput(nn.Module):
    """Same as _SplitBatchModel but invoked with a mapping sample.

    The batch size of a mapping sample cannot be inferred, so the cross-layer
    per-step batch comparison is the check that fires.
    """

    def __init__(self):
        super().__init__()
        self.layer_a = nn.Linear(4, 4)
        self.layer_b = nn.Linear(4, 4)

    def forward(self, x):
        y = self.layer_a(x)
        return self.layer_b(y[0:1])


class _FlattenBatchModel(nn.Module):
    """Flattens the batch and token dimensions before the captured layer.

    Reviewer follow-up example: ``Flatten(0, 1)`` turns a ``(B, T, D)`` input
    into ``(B * T, D)``, so every token would be pooled as an independent
    calibration sample.
    """

    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten(0, 1)
        self.lin = nn.Linear(2, 2)

    def forward(self, x):
        return self.lin(self.flatten(x))


class _SequenceFlattenModel(nn.Module):
    """Flattens the first (sequence-of-tensors) sample's token dimension."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 2)

    def forward(self, ids, mask):
        return self.lin(ids.reshape(-1, ids.shape[-1]))


class _SequenceModel(nn.Module):
    """Passes the first sequence element through unchanged (well-formed)."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 2)

    def forward(self, ids, mask):
        return self.lin(ids)


class _ConditionalModel(nn.Module):
    """Executes exactly one of two layers per forward, alternating by input."""

    def __init__(self):
        super().__init__()
        self.layer_a = nn.Linear(4, 4)
        self.layer_b = nn.Linear(4, 4)

    def forward(self, x):
        if x.sum() > 0:
            return self.layer_a(x)
        return self.layer_b(x)


class _SplitBatchModel(nn.Module):
    """Feeds different batch sizes to two captured layers in one forward."""

    def __init__(self):
        super().__init__()
        self.layer_a = nn.Linear(4, 4)
        self.layer_b = nn.Linear(4, 4)

    def forward(self, x):
        y = self.layer_a(x)
        return self.layer_b(y[0:1])


class TestActivationFeatureCollector(unittest.TestCase):
    def _samples(self, n: int = 3):
        generator = torch.Generator().manual_seed(11)
        return [torch.randn(1, 5, 8, generator=generator) for _ in range(n)]

    def test_pooled_features_per_layer(self):
        model = _two_layer_model()
        samples = self._samples()
        features = collect_activation_features(model, samples)

        # Correct FQNs of the two Linear layers of the Sequential model.
        # Input capture (default): layer 0 sees the 8-dim model input and
        # layer 2 sees the 6-dim ReLU output.
        self.assertEqual(set(features), {"0", "2"})
        self.assertEqual(features["0"].shape, (3, 8))
        self.assertEqual(features["2"].shape, (3, 6))
        self.assertTrue(all(v.is_floating_point() for v in features.values()))
        self.assertTrue(all(bool(torch.isfinite(v).all()) for v in features.values()))

    def test_output_capture_space(self):
        model = _two_layer_model()
        features = collect_activation_features(model, self._samples(), capture="output")
        # Output capture: layer 0 emits 6 dims, layer 2 emits 4 dims.
        self.assertEqual(features["0"].shape, (3, 6))
        self.assertEqual(features["2"].shape, (3, 4))

    def test_matches_naive_full_activation_path(self):
        """The incremental pooling equals the naive full-activation mean."""
        model = _two_layer_model()
        samples = self._samples()

        features = collect_activation_features(model, samples)

        # Naive path: store every raw input activation, then mean over tokens.
        naive = {}
        captured = []
        handle = model[0].register_forward_hook(
            lambda m, i, o: captured.append(i[0].detach())
        )
        try:
            with torch.no_grad():
                for sample in samples:
                    model(sample)
        finally:
            handle.remove()
        naive["0"] = torch.cat(captured, dim=0).mean(dim=1).to(torch.float64)
        self.assertTrue(torch.allclose(features["0"], naive["0"], rtol=0.0, atol=1e-12))

    def test_batched_sample_yields_one_row_per_batch_element(self):
        model = _two_layer_model()
        batch = torch.randn(4, 5, 8)
        features = collect_activation_features(model, [batch])
        self.assertEqual(features["0"].shape, (4, 8))
        self.assertEqual(features["2"].shape, (4, 6))

    def test_explicit_layer_names_subset(self):
        model = _two_layer_model()
        features = collect_activation_features(
            model, self._samples(), layer_names=["2"]
        )
        self.assertEqual(set(features), {"2"})

    def test_mapping_samples(self):
        class Wrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.inner = _two_layer_model()

            def forward(self, x):
                return self.inner(x)

        samples = [{"x": torch.randn(1, 5, 8)} for _ in range(2)]
        features = collect_activation_features(Wrapper(), samples)
        self.assertEqual(set(features), {"inner.0", "inner.2"})

    def test_positional_sequence_samples(self):
        model = _two_layer_model()
        samples = [(torch.randn(1, 5, 8),) for _ in range(2)]
        features = collect_activation_features(model, samples)
        self.assertEqual(features["0"].shape, (2, 8))

    def test_missing_layer_name_raises(self):
        model = _two_layer_model()
        with self.assertRaisesRegex(KeyError, "not found"):
            collect_activation_features(model, self._samples(), layer_names=["nope"])

    def test_no_matching_layer_raises(self):
        model = _two_layer_model()
        with self.assertRaisesRegex(ValueError, "No layers matched"):
            collect_activation_features(
                model,
                self._samples(),
                layer_types=(nn.Conv3d,),
            )

    def test_rejects_unknown_capture_space(self):
        with self.assertRaisesRegex(ValueError, "capture space"):
            ActivationFeatureCollector(
                _two_layer_model(),
                capture="both",  # type: ignore[arg-type]
            )

    def test_rejects_unknown_pooling_mode(self):
        with self.assertRaisesRegex(ValueError, "pooling mode"):
            ActivationFeatureCollector(
                _two_layer_model(),
                pooling="max",  # type: ignore[arg-type]
            )
        with self.assertRaisesRegex(ValueError, "pooling mode"):
            collect_activation_features(
                _two_layer_model(),
                self._samples(),
                pooling="max",  # type: ignore[arg-type]
            )

    def test_no_parameter_model_requires_explicit_device(self):
        model = nn.Sequential(nn.ReLU())
        with self.assertRaisesRegex(ValueError, "no parameters"):
            ActivationFeatureCollector(model, layer_names=["0"])
        # An explicit device works for a parameter-less model.
        collector = ActivationFeatureCollector(
            model, layer_names=["0"], device=torch.device("cpu")
        )
        self.assertEqual(collector._device, torch.device("cpu"))

    def test_step_rejects_shared_module_with_consistent_layer(self):
        class Reuse(nn.Module):
            def __init__(self):
                super().__init__()
                self.shared = nn.Linear(8, 8)
                self.other = nn.Linear(8, 5)

            def forward(self, x):
                # `shared` runs twice per forward: its hook would see twice as
                # many rows as `other`'s, silently misaligning samples.
                return self.other(self.shared(self.shared(x)))

        model = Reuse().eval()
        collector = ActivationFeatureCollector(model)
        with collector:
            # Fail fast at the first offending sample, not at features().
            with self.assertRaisesRegex(ValueError, "more than once"):
                collector.step(self._samples(1)[0])

    def test_features_backstop_rejects_inconsistent_row_counts(self):
        """The totals check is a backstop for state that bypasses step().

        step() validation makes this unreachable through normal use; the
        chunks are injected directly to pin the backstop behavior.
        """
        model = _two_layer_model()
        collector = ActivationFeatureCollector(model)
        collector._chunks = {
            "0": [torch.zeros(2, 8, dtype=torch.float64)],
            "2": [torch.zeros(3, 6, dtype=torch.float64)],
        }
        with self.assertRaisesRegex(ValueError, "inconsistent row counts"):
            collector.features()

    def test_features_warn_about_never_executed_layers(self):
        class Partial(nn.Module):
            def __init__(self):
                super().__init__()
                self.used = nn.Linear(8, 4)
                self.unused = nn.Linear(8, 3)

            def forward(self, x):
                return self.used(x)

        model = Partial().eval()
        with self.assertLogs(
            "tico.quantization.algorithm.compression.collector", level="WARNING"
        ) as logs:
            features = collect_activation_features(model, self._samples(2))
        self.assertEqual(set(features), {"used"})
        self.assertTrue(any("unused" in line for line in logs.output))

    def test_rms_pooling_is_second_moment_aware(self):
        """The reviewer's counterexample: same mean, very different Hessian.

        Samples ``[1, -1]`` and ``[100, -100]`` pool to the same mean-``0``
        feature but contribute Hessian masses of ``2`` and ``20000``; RMS
        pooling separates them.
        """
        model = nn.Sequential(nn.Identity()).eval()
        samples = [
            torch.tensor([[[1.0], [-1.0]]]),  # (B=1, T=2, D=1): mean 0, rms 1
            torch.tensor([[[100.0], [-100.0]]]),  # mean 0, rms 100
        ]
        mean_feats = collect_activation_features(
            model,
            samples,
            layer_types=(nn.Identity,),
            pooling="mean",
            device=torch.device("cpu"),
        )
        rms_feats = collect_activation_features(
            model,
            samples,
            layer_types=(nn.Identity,),
            pooling="rms",
            device=torch.device("cpu"),
        )
        self.assertTrue(
            torch.equal(mean_feats["0"], torch.zeros(2, 1, dtype=torch.float64))
        )
        self.assertFalse(torch.equal(mean_feats["0"], rms_feats["0"]))
        self.assertTrue(
            torch.allclose(
                rms_feats["0"], torch.tensor([[1.0], [100.0]], dtype=torch.float64)
            )
        )

    def test_rms_pooling_matches_fp64_reference(self):
        model = _two_layer_model()
        samples = self._samples()
        features = collect_activation_features(model, samples, pooling="rms")
        # Naive fp64 reference: sqrt of the mean square over token positions.
        naive = {}
        captured = []
        handle = model[0].register_forward_hook(
            lambda m, i, o: captured.append(i[0].detach())
        )
        try:
            with torch.no_grad():
                for sample in samples:
                    model(sample)
        finally:
            handle.remove()
        raw = torch.cat(captured, dim=0)
        # Same fp32 pooling arithmetic as the kernel, then fp64 (exact).
        naive["0"] = raw.pow(2).mean(dim=1).sqrt().to(torch.float64)
        self.assertTrue(torch.allclose(features["0"], naive["0"], rtol=0.0, atol=1e-12))

    def test_rms_pooling_with_output_capture(self):
        model = _two_layer_model()
        features = collect_activation_features(
            model, self._samples(), capture="output", pooling="rms"
        )
        self.assertEqual(features["0"].shape, (3, 6))
        self.assertTrue(bool((features["0"] >= 0.0).all()))
        # Default remains mean pooling: untouched behavior.
        default_feats = collect_activation_features(model, self._samples())
        self.assertFalse(torch.equal(default_feats["0"], features["0"]))

    def test_rejects_shared_module_executed_twice_per_forward(self):
        """Reviewer example: ``self.shared(self.shared(x))`` doubles the rows.

        The old totals-only validation passed silently here (one captured
        layer, self-consistent row count), producing rows outside the
        calibration set and ``weights.sum()`` beyond the sample count.
        """
        model = _SharedModule().eval()
        samples = [torch.randn(1, 4) for _ in range(2)]
        with self.assertRaisesRegex(ValueError, "more than once"):
            collect_activation_features(
                model,
                samples,
                layer_names=["shared"],
                device=torch.device("cpu"),
            )

    def test_rejects_conditionally_executing_layers_with_equal_totals(self):
        """Layers alternating per sample: totals match, rows still misalign.

        Each layer produces one row in total, so the old totals-only
        validation passed; per-step validation rejects the conditional
        execution pattern instead.
        """
        model = _ConditionalModel().eval()
        samples = [torch.ones(1, 4), -torch.ones(1, 4)]
        with self.assertRaisesRegex(ValueError, "conditionally"):
            collect_activation_features(model, samples, device=torch.device("cpu"))

    def test_rejects_inconsistent_per_step_batch_dimensions(self):
        model = _SplitBatchModel().eval()
        samples = [torch.randn(2, 4)]
        # The sample-batch check fires first: layer_b's 1 row disagrees with
        # the sample's batch size 2 (a strictly more precise diagnosis than
        # the cross-layer batch comparison, which it precedes).
        with self.assertRaisesRegex(ValueError, "batch size 2"):
            collect_activation_features(model, samples, device=torch.device("cpu"))

    def test_rejects_batch_flattening_layer(self):
        """Reviewer follow-up regression: batch-flattening layers are caught.

        ``Flatten(0, 1)`` turns a ``(1, 5, 2)`` sample into a ``(5, 2)``
        Linear input, so each token would be pooled as an independent sample:
        2 samples produced 10 feature rows and ``selected_indices`` pointed
        outside the calibration set. The captured row count must match the
        sample's batch size.
        """
        model = _FlattenBatchModel().eval()
        samples = [torch.full((1, 5, 2), 1.0), torch.full((1, 5, 2), 2.0)]
        with self.assertRaisesRegex(ValueError, "batch size 1"):
            collect_activation_features(model, samples, layer_types=(nn.Linear,))

    def test_batched_sample_rows_match_sample_batch(self):
        """Positive control: genuine batched samples still pass the check."""
        model = nn.Sequential(nn.Linear(4, 3)).eval()
        samples = [torch.randn(2, 5, 4), torch.randn(1, 5, 4)]
        features = collect_activation_features(model, samples)
        self.assertEqual(features["0"].shape[0], 3)

    def test_sequence_sample_batch_size_checked(self):
        """Sequence samples: the first tensor's leading dim is the batch.

        A flattening layer inside a ``(ids, mask)`` invocation is rejected,
        while a well-formed layer that preserves the batch passes.
        """
        samples = [
            (torch.randn(2, 3, 4), torch.ones(2, 3)),
            (torch.randn(3, 3, 4), torch.ones(3, 3)),
        ]
        with self.assertRaisesRegex(ValueError, "batch size 2"):
            collect_activation_features(
                _SequenceFlattenModel().eval(), samples, layer_types=(nn.Linear,)
            )
        features = collect_activation_features(
            _SequenceModel().eval(), samples, layer_types=(nn.Linear,)
        )
        self.assertEqual(features["lin"].shape[0], 5)

    def test_cross_layer_batch_check_fires_for_mapping_samples(self):
        """Mapping samples: batch size is not inferable, cross-layer check fires.

        The sample-batch check is skipped for mapping samples (the
        batch-carrying tensor is ambiguous); the per-step cross-layer batch
        comparison remains the guard against batch-mismatching layers.
        """
        model = _SplitBatchModelDictInput().eval()
        samples = [{"x": torch.randn(2, 4)}]
        with self.assertRaisesRegex(ValueError, "same batch"):
            collect_activation_features(model, samples, device=torch.device("cpu"))

    def test_step_batch_may_vary_across_steps(self):
        """Batched samples are legitimate: B may differ across steps.

        What must stay constant is the executing-layer set and the batch
        agreement *within* a step, not the batch size across steps.
        """
        model = _two_layer_model()
        features = collect_activation_features(
            model,
            [torch.randn(2, 5, 8), torch.randn(1, 5, 8)],
            device=torch.device("cpu"),
        )
        self.assertEqual(features["0"].shape, (3, 8))
        self.assertEqual(features["2"].shape, (3, 6))

    def test_one_dim_activations_are_single_samples(self):
        """A 1-D activation is one sample, not one pooled scalar.

        The RMS-pooling refactor routed the 1-D case through the shared
        ``mean(dim=1)`` reduction, which collapsed the feature dimension
        itself and produced an ``(N,)`` table (a reviewer-found regression);
        downstream ``select_representatives`` then fails on the 1-D matrix.
        """
        model = nn.Sequential(nn.Linear(3, 2))
        samples = [
            torch.tensor([1.0, -3.0, 5.0]),
            torch.tensor([2.0, -4.0, 6.0]),
        ]
        expected = {
            "mean": torch.tensor([[1.0, -3.0, 5.0], [2.0, -4.0, 6.0]]),
            # Singleton pooling dim: per-channel absolute values.
            "rms": torch.tensor([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]),
        }
        feats: dict[str, torch.Tensor] = {}
        for pooling in ("mean", "rms"):
            feats = collect_activation_features(
                model, samples, pooling=pooling, device=torch.device("cpu")
            )
            self.assertEqual(feats["0"].shape, (2, 3))
            self.assertTrue(
                torch.allclose(feats["0"], expected[pooling].to(torch.float64))
            )
        # The (N, D) table is consumable by the selection kernel.
        result = select_representatives(feats["0"], k=1, seed=0)
        self.assertEqual(result.selected_indices.numel(), 1)

    def test_failed_hook_registration_leaves_no_hooks(self):
        """Partial hook registration failure leaves the model untouched.

        If the second ``register_forward_hook`` raises, ``__enter__`` fails
        and ``__exit__`` never runs; the exception handler itself must remove
        the hooks registered so far (a reviewer-found leak) and restore the
        training flags, otherwise ordinary forwards run the leaked hook and
        later trips the duplicate-execution error in ``features()``.
        """
        model = _two_layer_model()
        # The fixture is constructed in eval mode; compare against that.
        flags_before = [m.training for m in model.modules()]

        def flaky(self, hook, *args, **kwargs):
            state["calls"] += 1
            if state["calls"] == 2:
                raise RuntimeError("boom")
            return nn.Module.register_forward_hook(self, hook, *args, **kwargs)

        state = {"calls": 0}
        # Patch at the class level: both captured layers are nn.Linear.
        # mock.patch.object (with create: the attribute is inherited, not
        # nn.Linear-local) restores the exact pre-test state on exit — a
        # manual setattr of the inherited method would leave a permanent
        # nn.Linear-local shadow that bypasses later nn.Module-level patches
        # (it made the debug-trace hook-lifetime tests fail on CI).
        with patch.object(nn.Linear, "register_forward_hook", flaky, create=True):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                with ActivationFeatureCollector(model, layer_names=["0", "2"]):
                    pass
        # The class-level patch left no nn.Linear-local shadow behind.
        self.assertNotIn("register_forward_hook", vars(nn.Linear))
        # No hooks remain attached ...
        self.assertEqual(len(model[0]._forward_hooks), 0)
        self.assertEqual(len(model[2]._forward_hooks), 0)
        # ... and the training flags were restored.
        self.assertEqual([m.training for m in model.modules()], flags_before)
        # The model remains fully usable: a second collector round-trips.
        with ActivationFeatureCollector(model, layer_names=["0", "2"]) as retry:
            retry.step(self._samples()[0])
        self.assertEqual(retry.features()["0"].shape, (1, 8))

    def test_failed_step_contributes_no_rows(self):
        """A failed step must contribute no rows to the collected features.

        Hooks used to append chunks before the whole step finished, so a step
        failing after a hook ran (here: the model forward raises between the
        two captured layers) left a stray row -- ``features()`` returned more
        rows than there were successful steps (reviewer-found defect).
        """

        class _Flaky(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Linear(4, 4)
                self.b = nn.Linear(4, 4)
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                y = self.a(x)
                if self.calls == 2:
                    raise RuntimeError("transient failure")
                return self.b(y)

        model = _Flaky()
        samples = [torch.randn(1, 4) for _ in range(3)]
        with ActivationFeatureCollector(
            model, layer_names=["a"], device=torch.device("cpu")
        ) as collector:
            collector.step(samples[0])
            with self.assertRaisesRegex(RuntimeError, "transient"):
                collector.step(samples[1])
            # The failed step contributed nothing: the rows and the step
            # count still reflect only the first (successful) step.
            self.assertEqual(len(collector), 1)
            self.assertEqual(collector.features()["a"].shape, (1, 4))
            for sample in samples[2:]:
                collector.step(sample)
        self.assertEqual(len(collector), 2)
        self.assertEqual(collector.features()["a"].shape, (2, 4))

    def test_custom_forward_skips_sample_batch_check(self):
        """Custom forwards own the sample structure (reviewer regression).

        The custom forward here adds a batch dimension to an unbatched
        ``(5, 2)`` sample, so the captured layer sees ``(1, 5, 2)`` and
        correctly produces one pooled feature row. Inferring the batch size
        from the original sample (5) wrongly rejected this with a
        ``ValueError``; as documented, the sample-batch check is skipped
        when a custom forward callable is provided, while the cross-layer
        batch and execution-count checks still apply.
        """
        model = nn.Sequential(nn.Linear(2, 2)).eval()
        features = collect_activation_features(
            model,
            [torch.ones(5, 2)],
            forward=lambda m, x: m(x.unsqueeze(0)),
            device=torch.device("cpu"),
        )
        self.assertEqual(features["0"].shape, (1, 2))

    def test_hooks_removed_after_success(self):
        model = _two_layer_model()
        collect_activation_features(model, self._samples())
        for module in model.modules():
            self.assertEqual(len(module._forward_hooks), 0)

    def test_hooks_removed_on_exception(self):
        class Exploding(nn.Module):
            def __init__(self):
                super().__init__()
                self.inner = nn.Linear(8, 4)

            def forward(self, x):
                raise RuntimeError("boom")

        wrapper = nn.Sequential(nn.Linear(8, 8), Exploding())
        with self.assertRaisesRegex(RuntimeError, "boom"):
            collect_activation_features(wrapper, self._samples())
        for module in wrapper.modules():
            self.assertEqual(len(module._forward_hooks), 0)

    def test_no_grad_respected(self):
        model = _two_layer_model()
        samples = [torch.randn(1, 5, 8, requires_grad=True)]
        features = collect_activation_features(model, samples)
        self.assertFalse(features["0"].requires_grad)
        # The input flag is untouched.
        self.assertTrue(samples[0].requires_grad)

    def test_model_and_inputs_not_mutated(self):
        model = _two_layer_model()
        params = {n: p.clone() for n, p in model.named_parameters()}
        buffers = {n: b.clone() for n, b in model.named_buffers()}
        samples = self._samples()
        originals = [s.clone() for s in samples]
        collect_activation_features(model, samples)
        for n, p in model.named_parameters():
            self.assertTrue(torch.equal(params[n], p))
        for n, b in model.named_buffers():
            self.assertTrue(torch.equal(buffers[n], b), f"buffer {n} mutated")
        for before, after in zip(originals, samples):
            self.assertTrue(torch.equal(before, after))

    def test_training_mode_model_buffers_are_not_updated(self):
        """Reviewer example: training-mode BatchNorm must not update stats.

        ``torch.no_grad()`` alone does not stop BatchNorm from updating its
        running buffers; the collector temporarily switches the model to
        evaluation mode and restores the original training flags.
        """
        model = nn.Sequential(nn.BatchNorm1d(8), nn.Linear(8, 4))  # train mode
        before = {n: (b.clone()) for n, b in model.named_buffers()}
        features = collect_activation_features(
            model, [torch.ones(4, 8)], device=torch.device("cpu")
        )
        # Only the Linear is captured by default; its input is the frozen
        # BatchNorm output (eval mode: running statistics, not batch stats).
        self.assertEqual(set(features), {"1"})
        self.assertEqual(features["1"].shape, (4, 8))
        for n, b in model.named_buffers():
            self.assertTrue(torch.equal(before[n], b), f"buffer {n} mutated")
        # Original training flags restored.
        self.assertTrue(model.training)
        self.assertTrue(all(m.training for m in model.modules()))

    def test_training_flags_restored_on_exception(self):
        model = _two_layer_model().train()
        collector = ActivationFeatureCollector(model)
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with collector:
                raise RuntimeError("boom")
        self.assertTrue(model.training)
        self.assertTrue(all(m.training for m in model.modules()))
        # Hooks removed on the exception path too.
        self.assertEqual(collector._handles, [])
        self.assertFalse(any(m._forward_hooks for m in model.modules()))

    def test_step_requires_context_manager(self):
        collector = ActivationFeatureCollector(_two_layer_model())
        with self.assertRaisesRegex(RuntimeError, "context manager"):
            collector.step(torch.randn(1, 5, 8))

    def test_context_manager_and_features(self):
        model = _two_layer_model()
        samples = self._samples(2)
        with ActivationFeatureCollector(model) as collector:
            for sample in samples:
                collector.step(sample)
            self.assertEqual(len(collector), 2)
            self.assertEqual(collector.layer_names, ("0", "2"))
        features = collector.features()
        self.assertEqual(features["0"].shape, (2, 8))


class TestConcatenateLayerFeatures(unittest.TestCase):
    def test_concat_sorted_and_scaled(self):
        a = torch.ones(3, 2)
        b = torch.full((3, 3), 2.0)
        out = concatenate_layer_features({"b": b, "a": a})
        self.assertEqual(out.shape, (3, 5))
        # Blocks are concatenated in sorted key order.
        self.assertTrue(torch.equal(out[:, :2], a.to(torch.float64)))
        self.assertTrue(torch.equal(out[:, 2:], b.to(torch.float64)))

        scaled = concatenate_layer_features({"a": a, "b": b}, scale={"b": 0.5})
        self.assertTrue(torch.equal(scaled[:, 2:], b.to(torch.float64) * 0.5))

    def test_normalize_equalizes_layer_contribution(self):
        small = torch.ones(3, 2) * 0.001
        big = torch.ones(3, 2) * 1000.0
        out = concatenate_layer_features({"small": small, "big": big}, normalize=True)
        # After normalization both blocks have comparable row norms.
        self.assertAlmostEqual(
            out[:, :2].norm(dim=1).mean().item(),
            out[:, 2:].norm(dim=1).mean().item(),
            places=9,
        )

    def test_rejects_inconsistent_rows(self):
        with self.assertRaisesRegex(ValueError, "same number of rows"):
            concatenate_layer_features({"a": torch.ones(3, 2), "b": torch.ones(4, 2)})
        with self.assertRaisesRegex(ValueError, "at least one layer"):
            concatenate_layer_features({})


if __name__ == "__main__":
    unittest.main()
