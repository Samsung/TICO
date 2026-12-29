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

"""Real-LLM evaluation of GPTQ-stage calibration-set compression (T11b).

Opt-in evaluation harness (requires ``transformers``/``datasets``, a GPU and a
cached causal-LM checkpoint; it is not part of the unit-test suite). It runs
the evaluation matrix requested in the T11b review of PR #1209 at a fixed
calibration sample budget ``k`` out of ``N`` calibration samples:

- ``full`` — the whole calibration set, no weighting (reference);
- ``even`` — deterministic evenly spaced subsampling (``torch.linspace``);
- ``random`` — true random subsampling (``torch.randperm``) over several
  seeds, reported as mean ± standard deviation (``std`` is ``null`` for a
  single trial, which is enough for a smoke run);
- ``km_mean_u`` / ``km_mean_w`` — mean-pooled K-Means representatives without
  and with cluster-size weights;
- ``km_rms_w`` — RMS-pooled K-Means representatives with cluster-size weights
  (identical weighting policy, isolating the pooling strategy).

Per method the harness reports:

- quantization quality: WikiText-2 perplexity of the GPTQ+PTQ fake-quant
  model (plus the floating-point reference);
- Hessian preservation: per-module relative Frobenius error
  ``||H - H_hat||_F / ||H||_F`` of the linear-input Hessians accumulated on
  the *floating-point* model (isolating sample selection from quantization
  drift). Unweighted subsets are rescaled by ``N / k`` so every estimate is
  compared at the common full-set scale (PR #1200 convention);
- end-to-end calibration time (K-Means selection, GPTQ stage, PTQ stage);
- peak GPU memory measured separately for each phase (load, selection, GPTQ,
  PTQ): CUDA is synchronized and the peak-memory statistics are reset at
  every phase boundary, the phase peak is read after a final synchronize,
  and the JSON record carries the per-phase peaks plus their maximum. The
  model load is measured too (every run reloads the fp model, so its
  allocation transient belongs to the run) and every method pays an
  identical one, keeping the per-method GPU requirements comparable. The
  Hessian diagnostics and the perplexity evaluation are excluded from the
  measurement windows (the km_* methods additionally surface their
  feature-collection forwards inside the selection peak).

The GPTQ and PTQ stages run through the production recipe machinery
(``GPTQStage``/``PTQStage`` + ``LlamaAdapter``); compression selection uses
the production ``resolve_compressed_replay``. PTQ activation calibration
always keeps the full calibration set (compression scope is the GPTQ replay
only), matching the production behavior.

Example:

    python3 -m test.performance.evaluate_calibration_compression \
        --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
        --n-samples 128 --k 32 --random-seeds 5 \
        --output /tmp/compression_llm.json
"""

import argparse
import gc
import json
import time
from typing import Any

import torch

from tico.quantization.recipes.adapters.llama import LlamaAdapter
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.evaluation.llm import evaluate_perplexity
from tico.quantization.recipes.stages.gptq import GPTQStage
from tico.quantization.recipes.stages.gptq_compression import (
    parse_compression_config,
    resolve_compressed_replay,
)
from tico.quantization.recipes.stages.ptq import PTQStage


def collect_hessians(
    model: torch.nn.Module,
    samples: list[Any],
    weights: list[float] | None,
    *,
    name_filter: str = "model.layers.",
) -> dict[str, torch.Tensor]:
    """Per-linear-input Hessians ``H = sum_b w_b x_b x_b^T`` (float64 CPU).

    Batch-1 replay (one forward per sample, matching the compression stage's
    replay contract) so ``weights[b]`` scales exactly sample ``b``. Outer
    products accumulate on the model's device in float32 and are moved to
    float64 CPU at the end.
    """
    hessians: dict[str, torch.Tensor] = {}
    captured: dict[str, torch.Tensor] = {}
    handles: list[Any] = []
    for name, module in model.named_modules():
        if name_filter not in name or not isinstance(module, torch.nn.Linear):
            continue

        def hook(_module, inputs, *, key=name):
            captured[key] = inputs[0].detach()

        handles.append(module.register_forward_pre_hook(hook))

    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        for index, sample in enumerate(samples):
            captured.clear()
            if isinstance(sample, torch.Tensor):
                model(sample.to(device))
            else:
                model(sample)
            w = 1.0 if weights is None else float(weights[index])
            for key, x in captured.items():
                flat = x.reshape(-1, x.shape[-1])
                contribution = w * (flat.t() @ flat)
                if key in hessians:
                    hessians[key] += contribution
                else:
                    hessians[key] = contribution
    for handle in handles:
        handle.remove()
    return {name: h.double().cpu() for name, h in hessians.items()}


def hessian_errors(
    reference: dict[str, torch.Tensor],
    estimate: dict[str, torch.Tensor] | None,
    *,
    rescale: float,
) -> dict[str, Any]:
    """Mean and maximum relative Frobenius errors across linear modules.

    ``estimate is None`` means the estimate *is* the reference (full set).
    Module errors are grouped per decoder layer (``model.layers.<i>.…``);
    each layer reports the max error over its modules.
    """
    per_layer: dict[str, list[float]] = {}
    if estimate is None:
        per_module = {name: 0.0 for name in reference}
    else:
        per_module = {}
        for name, h_ref in reference.items():
            h_hat = estimate[name] * rescale
            per_module[name] = float(
                (
                    torch.linalg.matrix_norm(h_ref - h_hat, ord="fro")
                    / torch.linalg.matrix_norm(h_ref, ord="fro")
                ).item()
            )
    for name, error in per_module.items():
        parts = name.split(".")
        layer = next(
            (f"layers.{parts[i + 1]}" for i, p in enumerate(parts) if p == "layers"),
            "outside",
        )
        per_layer.setdefault(layer, []).append(error)
    values = list(per_module.values())
    return {
        "mean": sum(values) / len(values),
        "max": max(values),
        "per_layer_max": {k: max(v) for k, v in sorted(per_layer.items())},
    }


def _gptq_payload() -> dict[str, Any]:
    """GPTQ stage payload mirroring ``examples/configs/llama_quantize.yaml``."""
    return {
        "weight_bits": 4,
        "weight_bits_overrides": {},
        "perchannel": True,
        "symmetric": False,
        "mse": "mse",
        "percdamp": 0.01,
        "groupsize": -1,
        "actorder": True,
        "static_groups": False,
        "quantize_lm_head": False,
        "use_orig_model_inference": False,
        "verbose": False,
        "show_progress": False,
    }


def _ptq_payload() -> dict[str, Any]:
    """PTQ stage payload mirroring ``examples/configs/llama_quantize.yaml``.

    ``decode_calibration_steps`` is 0 (the preset uses 8): the perplexity
    comparison exercises prefill only, and dropping the teacher-forced decode
    replay removes the dominant PTQ calibration cost without changing the
    comparison (it applies identically to every method).
    """
    return {
        "profile": "npu_export",
        "activation": "int16",
        "linear_weight": "uint4",
        "embedding_weight": "uint8",
        "lm_head_weight": "uint8",
        "spin_rotation_weight": "int16",
        "norm_weight": "int16",
        "strict_wrap": True,
        "decode_calibration_steps": 0,
    }


def _recipe_cfg(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "model": {
            "family": "llama",
            "name_or_path": args.model,
            "trust_remote_code": False,
            "hf_token": None,
            "cache_dir": None,
        },
        "runtime": {
            "device": "cuda",
            "dtype": "float32",
            "seed": args.seed,
            "show_progress": args.progress,
            "device_map": {"": 0},
        },
        "model_args": {"profile": "npu_export"},
        "calibration": {
            "dataset": "Salesforce/wikitext",
            "dataset_config": "wikitext-2-raw-v1",
            "split": "train",
            "n_samples": args.n_samples,
            "seq_len": args.seq_len,
            "decode_steps": 8,
        },
    }


def _fresh_context(
    args: argparse.Namespace, calib_inputs: list[Any]
) -> tuple[RecipeContext, LlamaAdapter]:
    """A freshly loaded fp recipe context (model on a single GPU)."""
    ctx = RecipeContext(cfg=_recipe_cfg(args), adapter=None)
    adapter = LlamaAdapter()
    ctx.adapter = adapter
    adapter.load_model(ctx)
    ctx.calibration_inputs = calib_inputs
    return ctx, adapter


def _free_context(ctx: RecipeContext) -> None:
    ctx.model = None
    ctx.tokenizer = None
    gc.collect()
    torch.cuda.empty_cache()


def _method_spec(
    args: argparse.Namespace, name: str, seed: int, calib: list[Any]
) -> dict[str, Any]:
    """Replay inputs, optional weights and comparison rescale for a method."""
    n = len(calib)
    if name == "full":
        return {"replay": list(calib), "weights": None, "rescale": 1.0}
    if name == "even":
        indices = torch.linspace(0, n - 1, args.k).round().long().unique().tolist()
        return {
            "replay": [calib[i] for i in indices],
            "weights": None,
            "rescale": n / len(indices),
        }
    if name == "random":
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(n, generator=generator)[: args.k].tolist()
        return {
            "replay": [calib[i] for i in indices],
            "weights": None,
            "rescale": n / len(indices),
        }
    if name in ("km_mean_u", "km_mean_w", "km_rms_w"):
        pooling = "rms" if name == "km_rms_w" else "mean"
        spec = parse_compression_config(
            {"n_clusters": args.k, "seed": args.seed, "pooling": pooling}
        )
        compressed = resolve_compressed_replay(args.fp_model, calib, spec)
        if compressed is None:
            raise ValueError(
                "Nothing to compress (n_clusters >= N); lower --k to compare."
            )
        weighted = name.endswith("_w")
        return {
            "replay": list(compressed.inputs),
            "weights": list(compressed.sample_weights) if weighted else None,
            "rescale": 1.0 if weighted else n / len(compressed.inputs),
        }
    raise ValueError(f"Unknown method {name!r}")


def _recorded_seed(args: argparse.Namespace, method: str, seed: int) -> int | None:
    """Seed metadata for one run's JSON record.

    ``random`` records its trial subsampling seed; the ``km_*`` methods
    record the actual selection seed (their K-Means generator always uses
    ``--seed``, not the loop placeholder); the deterministic ``full``/``even``
    baselines record ``None``.
    """
    if method == "random":
        return seed
    if method.startswith("km_"):
        return args.seed
    return None


def _begin_gpu_phase() -> None:
    """Start a per-phase GPU peak-memory measurement window.

    Synchronizes CUDA (so asynchronous work of the previous phase cannot
    spill into this window) and resets the peak-memory statistics, so the
    phase peak cannot be inflated by allocation spikes of the phases before
    it (the resident baseline the phase starts from — e.g. the loaded fp
    model, identical across methods — is part of the peak).
    """
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


def _end_gpu_phase() -> int:
    """Close a per-phase measurement window and return its peak in bytes."""
    torch.cuda.synchronize()
    return int(torch.cuda.max_memory_allocated())


def _run_method(
    args: argparse.Namespace,
    method: str,
    seed: int,
    calib_inputs: list[Any],
    h_full: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """One full pipeline run (fp Hessian, GPTQ, PTQ, PPL) for one method."""
    # The model load is a per-method cost (every run reloads the fp model,
    # including every random-seed trial) and its allocation transient used to
    # be captured by the whole-pipeline peak: measure it as its own phase, so
    # peak_gpu_bytes["max"] bounds the whole run instead of silently dropping
    # the load spike (every method pays an identical load, so the phases stay
    # comparable).
    _begin_gpu_phase()
    ctx, _adapter = _fresh_context(args, calib_inputs)
    args.fp_model = ctx.model
    timings: dict[str, float] = {}
    phase_peaks = {"load": _end_gpu_phase()}

    # Selection (trivial for full/even/random; feature collection + K-Means
    # + silhouette scan for the km_* methods — the compression overhead).
    # Measured phase: its forwards and the K-Means kernel allocations.
    _begin_gpu_phase()
    t0 = time.perf_counter()
    spec = _method_spec(args, method, seed, calib_inputs)
    phase_peaks["selection"] = _end_gpu_phase()
    timings["selection"] = time.perf_counter() - t0
    del args.fp_model

    # Hessian of the method's replay set on the fp model (pre-quantization).
    # Diagnostic only: excluded from the per-phase GPU peak measurement (its
    # float32 Hessian accumulators stay on the device until the final
    # float64 CPU transfer and would otherwise inflate every later phase).
    if spec["rescale"] == 1.0 and spec["weights"] is None and method == "full":
        h_hat = None  # the replay set IS the reference set
    else:
        t0 = time.perf_counter()
        h_hat = collect_hessians(ctx.model, spec["replay"], spec["weights"])
        timings["hessian"] = time.perf_counter() - t0

    gptq_payload = _gptq_payload()
    if spec["weights"] is not None:
        gptq_payload["sample_weights"] = spec["weights"]
    # The GPTQ stage replays ctx.calibration_inputs: swap in the method's
    # replay set for the GPTQ stage and restore the full set afterwards —
    # PTQ activation calibration keeps the full calibration set (the
    # production compression scope).
    saved_inputs = ctx.calibration_inputs
    ctx.calibration_inputs = spec["replay"]
    _begin_gpu_phase()
    t0 = time.perf_counter()
    GPTQStage().run(
        ctx, {"name": "gptq", "enabled": True, "show_progress": False, **gptq_payload}
    )
    phase_peaks["gptq"] = _end_gpu_phase()
    timings["gptq"] = time.perf_counter() - t0
    ctx.calibration_inputs = saved_inputs

    _begin_gpu_phase()
    t0 = time.perf_counter()
    PTQStage().run(
        ctx,
        {
            "name": "ptq",
            "enabled": True,
            "show_progress": False,
            **_ptq_payload(),
        },
    )
    phase_peaks["ptq"] = _end_gpu_phase()
    timings["ptq"] = time.perf_counter() - t0

    # Perplexity evaluation is diagnostic too: excluded from the measurement.
    t0 = time.perf_counter()
    ppl = evaluate_perplexity(
        model=ctx.model,
        tokenizer=ctx.tokenizer,
        device=str(ctx.device),
        cache_dir=None,
        max_seq_len=args.seq_len,
    )
    timings["ppl"] = time.perf_counter() - t0

    peak_gpu = {**phase_peaks, "max": max(phase_peaks.values())}
    errors = hessian_errors(h_full, h_hat, rescale=spec["rescale"])
    _free_context(ctx)
    return {
        "method": method,
        "seed": _recorded_seed(args, method, seed),
        "replay_size": len(spec["replay"]),
        "weighted": spec["weights"] is not None,
        "ppl": ppl,
        "hessian": errors,
        "timings": timings,
        "peak_gpu_bytes": peak_gpu,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--n-samples", type=int, default=128)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument(
        "--methods",
        default="full,even,random,km_mean_u,km_mean_w,km_rms_w",
        help="Comma-separated subset of: full, even, random, km_mean_u, "
        "km_mean_w, km_rms_w.",
    )
    parser.add_argument("--random-seeds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--skip-fp-ppl", action="store_true")
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    # Fail fast: an explicitly requested random baseline with zero trials
    # would silently skip the method (range(0) yields no runs) after the
    # model load and the full-set Hessian were already paid for.
    if "random" in methods and args.random_seeds < 1:
        parser.error(
            "--random-seeds must be positive when the random baseline is "
            "requested: zero trials would silently skip the 'random' method."
        )

    # Shared calibration set (built once; identical for every method).
    probe_ctx, _adapter = _fresh_context(args, [])
    calib_inputs = probe_ctx.adapter.build_calibration_inputs(probe_ctx)
    assert len(calib_inputs) == args.n_samples
    fp_ppl = None
    if not args.skip_fp_ppl:
        print("Evaluating the floating-point reference PPL …")
        fp_ppl = evaluate_perplexity(
            model=probe_ctx.model,
            tokenizer=probe_ctx.tokenizer,
            device=str(probe_ctx.device),
            cache_dir=None,
            max_seq_len=args.seq_len,
        )
        print(f"FP perplexity: {fp_ppl:.3f}")
    # Reference full-set Hessian on the fp model (shared by all methods).
    t0 = time.perf_counter()
    h_full = collect_hessians(probe_ctx.model, calib_inputs, None)
    hessian_ref_time = time.perf_counter() - t0
    _free_context(probe_ctx)

    results: dict[str, Any] = {
        "config": {
            "model": args.model,
            "n_samples": args.n_samples,
            "k": args.k,
            "seq_len": args.seq_len,
            "seed": args.seed,
            "random_seeds": args.random_seeds,
            "fp_ppl": fp_ppl,
            "hessian_reference_time": hessian_ref_time,
        },
        "runs": [],
    }

    for method in methods:
        seeds = range(args.random_seeds) if method == "random" else [0]
        for seed in seeds:
            run = _run_method(args, method, seed, calib_inputs, h_full)
            results["runs"].append(run)
            print(
                f"{method}"
                + (f"(seed={seed})" if method == "random" else "")
                + f": ppl {run['ppl']:.3f}, hessian mean "
                f"{run['hessian']['mean']:.4f} max {run['hessian']['max']:.4f}, "
                f"gptq {run['timings']['gptq']:.1f}s, ptq "
                f"{run['timings']['ptq']:.1f}s, peak gpu "
                f"load {run['peak_gpu_bytes']['load'] / 2**30:.2f} / "
                f"sel {run['peak_gpu_bytes']['selection'] / 2**30:.2f} / "
                f"gptq {run['peak_gpu_bytes']['gptq'] / 2**30:.2f} / "
                f"ptq {run['peak_gpu_bytes']['ptq'] / 2**30:.2f} GiB "
                f"(max {run['peak_gpu_bytes']['max'] / 2**30:.1f})"
            )
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
                f.write("\n")

    # Flatten the per-layer Hessian detail before aggregation.
    results["hessian"] = {
        (run["method"] + (f"@{run['seed']}" if run["method"] == "random" else "")): run[
            "hessian"
        ]
        for run in results["runs"]
    }
    for run in results["runs"]:
        run["hessian_mean"] = run["hessian"]["mean"]
        run["hessian_max"] = run["hessian"]["max"]
        del run["hessian"]

    # Aggregate the random baseline across seeds. A single trial has no
    # defined sample std: report null instead of crashing so one-trial smoke
    # runs still complete.
    random_runs = [r for r in results["runs"] if r["method"] == "random"]
    if random_runs:

        def _mean_std(values: list[float]) -> dict[str, float | None]:
            mean = sum(values) / len(values)
            std: float | None = None
            if len(values) > 1:
                std = (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5
            return {"mean": mean, "std": std}

        results["random_summary"] = {
            "ppl": _mean_std([r["ppl"] for r in random_runs]),
            "hessian_mean": _mean_std([r["hessian_mean"] for r in random_runs]),
            "hessian_max": _mean_std([r["hessian_max"] for r in random_runs]),
            "gptq_time": _mean_std([r["timings"]["gptq"] for r in random_runs]),
        }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    print(f"JSON report written to {args.output}")


if __name__ == "__main__":
    main()
