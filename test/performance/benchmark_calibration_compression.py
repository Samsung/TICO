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

"""Synthetic evaluation of GPTQ-stage calibration-set compression.

Opt-in benchmark (not part of the unit-test suite; no model download, no GPU,
deterministic). It completes the evaluation methodology agreed in PR #1200 and
requested in the T11b review of PR #1209:

- fixed-calibration-budget comparison of K-Means representative selection
  against simple subsampling (full set / evenly spaced / true random), so the
  benefit of the *selection algorithm* is isolated from the benefit of
  reducing the sample count;
- a true random-sampling baseline (``torch.randperm``) repeated over several
  seeds, reported as mean ± standard deviation (``std`` is ``null`` for a
  single trial, which is enough for a smoke run);
- mean-pooled vs RMS-pooled clustering features under the identical
  cluster-size weighting policy;
- two data regimes selected by ``--center-mode``:
  * ``shared`` — calibration and test samples share the same cluster centers
    (independently generated within-cluster noise), so a per-cluster test
    error can be attributed to a specific calibration cluster;
  * ``independent`` — calibration and test cluster centers are drawn with
    different seeds, a distribution-shift setting;
- Hessian preservation measured by the layer-wise relative Frobenius error
  ``||H - H_hat||_F / ||H||_F`` at a common scale: unweighted subsets are
  rescaled by ``N / k`` (equivalently, every estimate is normalized by its
  total sample weight), while cluster-size-weighted estimates already carry
  the full-set scale (``weights.sum() == N``).

Reproducibility: model initialization, calibration data and independent test
data each use their own deterministic generator seeded from ``--seed``
(model: ``--seed``, calibration: ``--seed + 1``, independent test centers and
noise: ``--seed + 2``), so the streams never share random values. One
floating-point model is initialized from its generator before the center-mode
loop and reused by every mode (the per-run GPTQ deep-copies it), so repeated
runs with the same ``--seed`` produce identical Hessian metrics, and
switching ``--center-mode`` leaves the calibration Hessians unchanged (only
the test distribution shifts).

Weight quantization runs through the production GPTQ core
(``GPTQConfig`` + ``prepare``/``convert``) so the reported output errors
reflect the shipped algorithm, not a simplified proxy.

Example:

    python3 -m test.performance.benchmark_calibration_compression \
        --cluster-sizes 40 20 10 6 3 1 --k 16 --seeds 5 --center-mode both
"""

import argparse
import copy
import json
import time
from typing import Any

import torch

from tico.quantization import convert, prepare
from tico.quantization.config.gptq import GPTQConfig
from tico.quantization.recipes.stages.gptq_compression import (
    parse_compression_config,
    resolve_compressed_replay,
)


class _Mlp(torch.nn.Module):
    """Six-layer MLP with ReLU nonlinearity between the linear layers."""

    def __init__(self, dim: int, layers: int):
        super().__init__()
        self.m = torch.nn.ModuleList(torch.nn.Linear(dim, dim) for _ in range(layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for linear in self.m:
            x = torch.nn.functional.relu(linear(x))
        return x


def _make_samples(
    sizes: list[int],
    centers: torch.Tensor,
    *,
    noise: list[float] | float,
    dim: int,
    generator: torch.Generator,
) -> tuple[list[torch.Tensor], list[int]]:
    """One (1, dim) sample per cluster member: batch-1 replay entries.

    ``noise`` may be a per-cluster scale list: heteroscedastic clusters (and
    in particular clusters sharing a center but differing in scale) are the
    regime where mean-pooled and RMS-pooled clustering features diverge.
    """
    scales = noise if isinstance(noise, list) else [noise] * len(sizes)
    samples: list[torch.Tensor] = []
    labels: list[int] = []
    for cluster, size in enumerate(sizes):
        for _ in range(size):
            x = (
                centers[cluster]
                + torch.randn(dim, generator=generator) * scales[cluster]
            )
            samples.append(x.reshape(1, -1).clone())
            labels.append(cluster)
    return samples, labels


def collect_hessians(
    model: torch.nn.Module,
    samples: list[torch.Tensor],
    weights: list[float] | None,
) -> dict[str, torch.Tensor]:
    """Per-linear-input Hessians ``H = sum_b w_b x_b x_b^T`` (float64, CPU).

    One forward per sample (batch-1 replay, matching the compression stage's
    replay contract), so ``weights[b]`` scales exactly sample ``b``.
    """
    hessians: dict[str, torch.Tensor] = {}
    captured: dict[str, torch.Tensor] = {}
    handles: list[Any] = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue

        def hook(_module, inputs, *, key=name):
            captured[key] = inputs[0].detach()

        handles.append(module.register_forward_pre_hook(hook))

    model.eval()
    with torch.no_grad():
        for index, sample in enumerate(samples):
            captured.clear()
            model(sample)
            w = 1.0 if weights is None else float(weights[index])
            for key, x in captured.items():
                flat = x.reshape(-1, x.shape[-1]).to(torch.float64)
                contribution = w * (flat.t() @ flat)
                hessians[key] = hessians.get(key, 0) + contribution
    for handle in handles:
        handle.remove()
    return hessians


def hessian_errors(
    reference: dict[str, torch.Tensor],
    estimate: dict[str, torch.Tensor],
    *,
    rescale: float,
) -> dict[str, float]:
    """Layer-wise relative Frobenius error at the common scale."""
    errors = {}
    for name, h_ref in reference.items():
        h_hat = estimate[name] * rescale
        errors[name] = float(
            (
                torch.linalg.matrix_norm(h_ref - h_hat, ord="fro")
                / torch.linalg.matrix_norm(h_ref, ord="fro")
            ).item()
        )
    return errors


def _summarize_errors(errors: dict[str, float]) -> dict[str, float]:
    values = list(errors.values())
    return {"mean": sum(values) / len(values), "max": max(values)}


def _run_gptq(
    fp_model: torch.nn.Module,
    replay: list[torch.Tensor],
    weights: list[float] | None,
    *,
    args: argparse.Namespace,
) -> torch.nn.Module:
    config = GPTQConfig(
        weight_bits=args.weight_bits,
        perchannel=True,
        symmetric=False,
        mse="mse",
        percdamp=0.01,
        groupsize=-1,
        actorder=True,
        static_groups=False,
        quantize_lm_head=False,
        use_orig_model_inference=False,
        verbose=False,
        show_progress=False,
        sample_weights=weights,
    )
    prepared = prepare(copy.deepcopy(fp_model), config, inplace=True)
    with torch.no_grad():
        for sample in replay:
            prepared(sample)
    return convert(prepared, inplace=True)


def _relative_error(reference: torch.Tensor, actual: torch.Tensor) -> float:
    return float(
        (
            torch.linalg.vector_norm(actual - reference)
            / torch.linalg.vector_norm(reference)
        ).item()
    )


def _output_errors(
    fp_model: torch.nn.Module,
    quantized_model: torch.nn.Module,
    test_samples: list[torch.Tensor],
) -> dict[str, Any]:
    fp_model.eval()
    quantized_model.eval()
    per_sample: list[float] = []
    with torch.no_grad():
        for sample in test_samples:
            per_sample.append(
                _relative_error(fp_model(sample), quantized_model(sample))
            )
    return {"mean": sum(per_sample) / len(per_sample), "per_sample": per_sample}


def _per_cluster_output_errors(
    fp_model: torch.nn.Module,
    quantized_model: torch.nn.Module,
    test_samples: list[torch.Tensor],
    labels: list[int],
    n_clusters: int,
) -> list[float]:
    """Relative output error per test cluster (shared-centers mode only)."""
    sums = [0.0] * n_clusters
    counts = [0] * n_clusters
    fp_model.eval()
    quantized_model.eval()
    with torch.no_grad():
        for sample, label in zip(test_samples, labels):
            sums[label] += _relative_error(fp_model(sample), quantized_model(sample))
            counts[label] += 1
    return [s / max(c, 1) for s, c in zip(sums, counts)]


def _method_sets(
    args: argparse.Namespace,
    fp_model: torch.nn.Module,
    calib: list[torch.Tensor],
) -> dict[str, dict[str, Any]]:
    """Replay sets, weights and comparison rescale for each fixed method."""
    n = len(calib)
    sets: dict[str, dict[str, Any]] = {
        "full": {"replay": list(calib), "weights": None, "rescale": 1.0},
    }
    even_indices = torch.linspace(0, n - 1, args.k).round().long().unique().tolist()
    sets["even"] = {
        "replay": [calib[i] for i in even_indices],
        "weights": None,
        "rescale": n / len(even_indices),
    }
    for name, pooling in (
        ("km_mean_u", "mean"),
        ("km_mean_w", "mean"),
        ("km_rms_w", "rms"),
    ):
        spec = parse_compression_config(
            {"n_clusters": args.k, "seed": args.seed, "pooling": pooling}
        )
        compressed = resolve_compressed_replay(fp_model, calib, spec)
        assert compressed is not None
        weighted = name.endswith("_w")
        sets[name] = {
            "replay": list(compressed.inputs),
            "weights": list(compressed.sample_weights) if weighted else None,
            "rescale": 1.0 if weighted else n / len(compressed.inputs),
        }
    return sets


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--noise", type=float, default=1.0)
    parser.add_argument(
        "--noise-scales",
        type=float,
        nargs="+",
        default=None,
        help="Per-cluster within-cluster noise scales (heteroscedastic "
        "clusters). With --tied-pair, the first two clusters share one "
        "center but keep their own scales — the regime where mean-pooled "
        "and RMS-pooled features diverge.",
    )
    parser.add_argument(
        "--tied-pair",
        action="store_true",
        help="Give clusters 0 and 1 the same center (scale probe for the "
        "mean-vs-RMS pooling ablation).",
    )
    parser.add_argument(
        "--cluster-sizes",
        type=int,
        nargs="+",
        default=[40, 20, 10, 6, 3, 1],
        help="Imbalanced cluster sizes of the calibration set (N = sum).",
    )
    parser.add_argument(
        "--test-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Test-set cluster sizes; default: 20 per cluster (balanced) in "
        "shared mode, equal to the calibration sizes in independent mode.",
    )
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--seeds", type=int, default=5, help="Random-sampling baseline seeds."
    )
    parser.add_argument(
        "--center-mode", choices=["shared", "independent", "both"], default="both"
    )
    parser.add_argument("--weight-bits", type=int, default=4)
    parser.add_argument(
        "--output", type=str, default=None, help="Optional path for the JSON report."
    )
    args = parser.parse_args()
    # Fail fast: the random-sampling baseline is a fixed part of the
    # comparison matrix and is aggregated as mean ± std, which needs at
    # least one trial (zero trials would crash later on the aggregation).
    if args.seeds < 1:
        parser.error(
            "--seeds must be positive: the random-sampling baseline is part "
            "of the fixed comparison matrix and needs at least one trial."
        )

    n = sum(args.cluster_sizes)
    results: dict[str, Any] = {
        "config": {
            "dim": args.dim,
            "layers": args.layers,
            "cluster_sizes": args.cluster_sizes,
            "n": n,
            "k": args.k,
            "seed": args.seed,
            "random_seeds": args.seeds,
            "weight_bits": args.weight_bits,
        }
    }

    # One floating-point model shared by every center mode, initialized from
    # a dedicated seeded generator (the module-constructor default init is
    # fully overwritten below): `_run_gptq()` deep-copies the model per run,
    # so all modes and all runs quantize the identical FP model and the
    # calibration Hessians depend only on --seed, not on the mode order or
    # on the process-global RNG state (which is never seeded here).
    # Dedicated RNG streams per data role (model init: --seed, calibration:
    # --seed + 1, independent test data: --seed + 2): identically seeded
    # streams made the calibration centers replay the first layer's weight
    # rows and the calibration noise share values with the remaining model
    # weights, an artificial model-dataset correlation that would bias the
    # clustering and quantization interpretation.
    model_gen = torch.Generator().manual_seed(args.seed)
    fp_model = _Mlp(args.dim, args.layers)
    with torch.no_grad():
        for linear in fp_model.m:
            assert isinstance(linear, torch.nn.Linear)
            torch.nn.init.normal_(linear.weight, std=0.1, generator=model_gen)
            torch.nn.init.zeros_(linear.bias)

    for mode in (
        ["shared", "independent"] if args.center_mode == "both" else [args.center_mode]
    ):
        calib_gen = torch.Generator().manual_seed(args.seed + 1)
        test_gen = torch.Generator().manual_seed(args.seed + 2)
        centers = (
            torch.randn(len(args.cluster_sizes), args.dim, generator=calib_gen) * 10.0
        )
        if args.tied_pair:
            centers[1] = centers[0]
        scales = (
            args.noise_scales
            if args.noise_scales is not None
            else [args.noise] * len(args.cluster_sizes)
        )
        if len(scales) != len(args.cluster_sizes):
            raise ValueError("--noise-scales must match --cluster-sizes length.")
        if mode == "shared":
            test_centers = centers
            test_sizes = args.test_sizes or [20] * len(args.cluster_sizes)
        else:
            # Independent test centers come from the test stream, not a fixed
            # seed: a fixed seed collides when the user passes it as --seed
            # (e.g. --seed 999 made calibration and test centers identical).
            test_centers = (
                torch.randn(len(args.cluster_sizes), args.dim, generator=test_gen)
                * 10.0
            )
            if args.tied_pair:
                test_centers[1] = test_centers[0]
            test_sizes = args.test_sizes or list(args.cluster_sizes)
        calib, _ = _make_samples(
            args.cluster_sizes, centers, noise=scales, dim=args.dim, generator=calib_gen
        )
        test, test_labels = _make_samples(
            test_sizes, test_centers, noise=scales, dim=args.dim, generator=test_gen
        )

        t0 = time.perf_counter()
        h_full = collect_hessians(fp_model, calib, None)
        mode_results: dict[str, Any] = {
            "hessian_reference_time": time.perf_counter() - t0
        }

        for name, spec in _method_sets(args, fp_model, calib).items():
            t0 = time.perf_counter()
            quantized = _run_gptq(fp_model, spec["replay"], spec["weights"], args=args)
            gptq_time = time.perf_counter() - t0
            h_hat = collect_hessians(fp_model, spec["replay"], spec["weights"])
            errors = hessian_errors(h_full, h_hat, rescale=spec["rescale"])
            entry: dict[str, Any] = {
                "gptq_time": gptq_time,
                "hessian": _summarize_errors(errors),
                "hessian_per_layer": errors,
                "output": _output_errors(fp_model, quantized, test),
            }
            if mode == "shared":
                entry["per_cluster_output"] = _per_cluster_output_errors(
                    fp_model, quantized, test, test_labels, len(args.cluster_sizes)
                )
            mode_results[name] = entry
            print(
                f"[{mode}] {name}: hessian mean {entry['hessian']['mean']:.4f} "
                f"max {entry['hessian']['max']:.4f}, output "
                f"{entry['output']['mean']:.6f}, gptq {gptq_time:.1f}s"
            )

        # True random subsampling over several seeds: mean ± std (null std
        # for a single trial).
        random_runs: list[dict[str, Any]] = []
        for seed in range(args.seeds):
            generator = torch.Generator().manual_seed(seed)
            indices = torch.randperm(n, generator=generator)[: args.k].tolist()
            replay = [calib[i] for i in indices]
            quantized = _run_gptq(fp_model, replay, None, args=args)
            h_hat = collect_hessians(fp_model, replay, None)
            errors = hessian_errors(h_full, h_hat, rescale=n / len(replay))
            run_entry: dict[str, Any] = {
                "seed": seed,
                "hessian": _summarize_errors(errors),
                "hessian_per_layer": errors,
                "output": _output_errors(fp_model, quantized, test),
            }
            random_runs.append(run_entry)
            print(
                f"[{mode}] random(seed={seed}): hessian mean "
                f"{run_entry['hessian']['mean']:.4f} "
                f"max {run_entry['hessian']['max']:.4f}, output "
                f"{run_entry['output']['mean']:.6f}"
            )

        def _mean_std(key: str) -> dict[str, float | None]:
            values = [run[key]["mean"] for run in random_runs]
            mean = sum(values) / len(values)
            # A single trial has no defined sample std: report null instead
            # of crashing so one-trial smoke runs still complete.
            std: float | None = None
            if len(values) > 1:
                std = (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5
            summary: dict[str, float | None] = {"mean": mean, "std": std}
            if all("max" in run[key] for run in random_runs):
                maximums = [run[key]["max"] for run in random_runs]
                summary["mean_max"] = sum(maximums) / len(maximums)
            return summary

        mode_results["random"] = {
            "runs": random_runs,
            "hessian": _mean_std("hessian"),
            "output": _mean_std("output"),
        }
        results[mode] = mode_results

    report = json.dumps(results, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(report + "\n")
        print(f"JSON report written to {args.output}")
    else:
        print(report)


if __name__ == "__main__":
    main()
