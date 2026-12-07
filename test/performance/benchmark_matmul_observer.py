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

"""Opt-in old/new matmul scoring benchmark; timings are not CI thresholds.

Each implementation/case runs in a fresh worker. Timings cover only delivery of
one candidate_error observation, including its validation, with identical fixed
grids and seeded inputs. Instrumentation runs separately from timing. Tracked
new tensor storage excludes inputs/preallocated observer state and backend
workspace/allocator caches; process high-water RSS is reported separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import resource
import statistics
import subprocess
import sys
import time
import types
import weakref
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

from tico.quantization.wrapq.dtypes import INT4
from tico.quantization.wrapq.observers.base import Observation
from tico.quantization.wrapq.observers.matmul_context import (
    AttentionKeyContext,
    AttentionValueContext,
    LinearInputContext,
)
from tico.quantization.wrapq.qscheme import QScheme
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

_ROOT = Path(__file__).resolve().parents[2]
_SOURCE = "tico/quantization/wrapq/observers/mse_matmul.py"
# Shapes are X/weight or K,V/query,probabilities, in canonical observer layout.
_CASES = {
    "linear_small": ("linear", (1, 32, 64), (64, 64), 1),
    "linear_medium": ("linear", (1, 128, 256), (512, 256), 1),
    "key_small": ("key", (2, 2, 16, 8), (2, 4, 8, 8), 2),
    "key_medium": ("key", (2, 2, 128, 32), (2, 8, 64, 32), 4),
    "value_small": ("value", (2, 2, 16, 8), (2, 4, 8, 16), 2),
    "value_medium": ("value", (2, 2, 128, 32), (2, 8, 64, 128), 4),
    "linear_representative": ("linear", (1, 512, 2048), (2048, 2048), 1),
    "key_representative": ("key", (1, 8, 512, 64), (1, 32, 512, 64), 4),
    "value_representative": ("value", (1, 8, 512, 64), (1, 32, 512, 512), 4),
    "key_decode_representative": ("key", (1, 8, 512, 64), (1, 32, 1, 64), 4),
    "value_decode_representative": ("value", (1, 8, 512, 64), (1, 32, 1, 512), 4),
}


def _old_calls(case, candidates, budget):
    kind, shape, counterpart, replicas = case
    if kind == "linear":
        block = min(counterpart[0], math.isqrt(budget))
        return (
            candidates
            * math.prod(shape[:-1])
            * math.ceil(counterpart[0] / block)
            * math.ceil(shape[-1] / (budget // block))
        )
    batch, heads, tokens, width = shape
    if kind == "key":
        block = min(counterpart[-2], math.isqrt(budget))
        return (
            candidates
            * batch
            * heads
            * replicas
            * tokens
            * math.ceil(counterpart[-2] / block)
            * math.ceil(width / (budget // block))
        )
    block = min(width, math.isqrt(budget))
    return (
        candidates
        * batch
        * heads
        * replicas
        * counterpart[-2]
        * math.ceil(width / block)
        * math.ceil(tokens / (budget // block))
    )


def _old_residual_elements(case, candidates, budget):
    kind, shape, counterpart, replicas = case
    if kind == "linear":
        block = min(counterpart[0], math.isqrt(budget))
        return candidates * math.prod(shape) * math.ceil(counterpart[0] / block)
    if kind == "key":
        block = min(counterpart[-2], math.isqrt(budget))
        return (
            candidates
            * math.prod(shape)
            * replicas
            * math.ceil(counterpart[-2] / block)
        )
    return candidates * math.prod(shape) * replicas * counterpart[-2]


class _TensorWork(TorchDispatchMode):
    """Count actual calls and newly live tensor storage during one observation."""

    def __init__(self, existing):
        super().__init__()
        self.existing = {tensor.untyped_storage()._cdata for tensor in existing}
        self.storages: dict[int, list[int]] = {}
        self.tensors: set[int] = set()
        self.live_bytes = 0
        self.peak_bytes = 0
        self.largest: dict[str, Any] = {"bytes": 0}
        self.maximum_new_tensor_elements = 0
        self.calls: dict[str, int] = {}

    def _release(self, tensor_id, storage_id):
        self.tensors.discard(tensor_id)
        state = self.storages[storage_id]
        state[1] -= 1
        if state[1] == 0:
            self.live_bytes -= state[0]
            del self.storages[storage_id]

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        name = func._schema.name
        if (
            name in {"aten::mm", "aten::mv", "aten::bmm", "aten::addmm"}
            or "fake_quantize" in name
        ):
            self.calls[name] = self.calls.get(name, 0) + 1
        for tensor in tree_leaves(result):
            if not isinstance(tensor, torch.Tensor) or not tensor.numel():
                continue
            storage = tensor.untyped_storage()
            storage_id, tensor_id = storage._cdata, id(tensor)
            if storage_id in self.existing or tensor_id in self.tensors:
                continue
            self.maximum_new_tensor_elements = max(
                self.maximum_new_tensor_elements, tensor.numel()
            )
            if storage_id not in self.storages:
                size = storage.nbytes()
                self.storages[storage_id] = [size, 0]
                self.live_bytes += size
                self.peak_bytes = max(self.peak_bytes, self.live_bytes)
                if size > self.largest["bytes"]:
                    self.largest = {
                        "bytes": size,
                        "numel": tensor.numel(),
                        "shape": list(tensor.shape),
                        "dtype": str(tensor.dtype),
                        "operation": name,
                    }
            self.storages[storage_id][1] += 1
            self.tensors.add(tensor_id)
            weakref.finalize(tensor, self._release, tensor_id, storage_id)
        return result


def _observer_type(implementation, reference, kind):
    if implementation == "old":
        source = subprocess.check_output(
            ["git", "show", f"{reference}:{_SOURCE}"], cwd=_ROOT, text=True
        )
        module_name = "tico_benchmark_old_matmul"
        source_name = f"git:{reference}:{_SOURCE}"
        module = types.ModuleType(module_name)
        module.__file__ = source_name
        sys.modules[module_name] = module
        exec(compile(source, source_name, "exec"), module.__dict__)
    else:
        from tico.quantization.wrapq.observers import mse_matmul as module
    return (
        module.MSEMatMulObserver
        if kind == "linear"
        else module.MSEBatchedMatMulObserver
    )


def _worker(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    kind, shape, counterpart_shape, replicas = _CASES[args.worker_case]
    dtype = getattr(torch, args.dtype)
    generator = torch.Generator().manual_seed(args.seed)
    values = torch.randn(shape, generator=generator).to(device=args.device, dtype=dtype)
    operand = torch.randn(counterpart_shape, generator=generator).to(
        device=args.device, dtype=dtype
    )
    if kind == "value":
        operand = operand.softmax(-1)
    payload = (
        LinearInputContext(operand)
        if kind == "linear"
        else (
            AttentionKeyContext(operand, replicas)
            if kind == "key"
            else AttentionValueContext(operand, replicas)
        )
    )
    key = "linear_matmul" if kind == "linear" else "attention_matmul"
    observer_type = _observer_type(args.worker, args.baseline_ref, kind)

    def ready():
        observer = observer_type(
            name="benchmark",
            dtype=INT4,
            qscheme=QScheme.PER_TENSOR_SYMM,
            num_grid=args.num_grid,
            search_chunk_size=args.chunk_size,
        )
        observer.begin_step("range")
        observer.collect(values)
        observer.end_step("range")
        observer.begin_step("candidate_error")
        return observer

    def synchronize():
        if args.device == "cuda":
            torch.cuda.synchronize()

    timings = []
    before_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    cuda_incremental_peaks = []
    for index in range(args.warmup + args.repeat):
        observer = ready()
        if args.device == "cuda":
            synchronize()
            baseline_allocated = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        synchronize()
        started = time.perf_counter()
        observer.observe(Observation(values, {key: payload}))
        synchronize()
        elapsed = time.perf_counter() - started
        if index >= args.warmup:
            timings.append(elapsed)
            if args.device == "cuda":
                cuda_incremental_peaks.append(
                    torch.cuda.max_memory_allocated() - baseline_allocated
                )
        observer.end_step("candidate_error")
    after_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    observer = ready()
    original_residual = observer._residual
    residual_calls = residual_elements = 0

    def counted_residual(tensor, candidate):
        nonlocal residual_calls, residual_elements
        residual_calls += 1
        residual_elements += tensor.numel()
        return original_residual(tensor, candidate)

    with (
        patch.object(observer, "_residual", counted_residual),
        _TensorWork([values, operand, *observer.buffers()]) as work,
    ):
        observer.observe(Observation(values, {key: payload}))
    synchronize()
    observer.end_step("candidate_error")
    result = {
        "implementation": args.worker,
        "current_source_sha256": hashlib.sha256(
            (_ROOT / _SOURCE).read_bytes()
        ).hexdigest(),
        "seconds": timings,
        "median_seconds": statistics.median(timings),
        "rss_before_timed_runs_bytes": before_rss,
        "rss_after_timed_runs_bytes": after_rss,
        "cuda_incremental_peak_allocated_bytes": cuda_incremental_peaks or None,
        "instrumented_kernel_calls": work.calls,
        "residual_calls": residual_calls,
        "residual_processed_elements": residual_elements,
        "tracked_new_tensor_peak_bytes": work.peak_bytes,
        "maximum_new_tensor_elements": work.maximum_new_tensor_elements,
        "largest_new_tensor": work.largest,
        "candidate_scales": observer.candidate_scale.cpu().tolist(),
        "candidate_zero_points": observer.candidate_zp.cpu().tolist(),
        "candidate_sse": observer.candidate_sse.cpu().tolist(),
        "winner": observer.candidate_sse.argmin(1).cpu().tolist(),
    }
    print(json.dumps(result))


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        default="linear_small,linear_medium,key_small,key_medium,value_small,value_medium",
    )
    parser.add_argument(
        "--implementations",
        default="old,new",
        help="old,new compares both; new measures only the current implementation.",
    )
    parser.add_argument(
        "--baseline-ref", default="2c65940c4a61a180133ed109ca288aeedb6bb86e"
    )
    parser.add_argument("--num-grid", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=65536)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument(
        "--dtype",
        choices=("float32", "float64", "float16", "bfloat16"),
        default="float32",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Analytical old call counts only; no case tensors or timings.",
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--worker", choices=("old", "new"), help=argparse.SUPPRESS)
    parser.add_argument("--worker-case", choices=tuple(_CASES), help=argparse.SUPPRESS)
    return parser


def main():
    args = _parser().parse_args()
    if (
        min(args.num_grid - 1, args.chunk_size, args.threads, args.repeat) < 1
        or args.warmup < 0
    ):
        raise ValueError(
            "Require num-grid>=2, positive chunk-size/threads/repeat, and nonnegative warmup."
        )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was explicitly requested but is unavailable.")
    if args.worker:
        _worker(args)
        return
    implementations = args.implementations.split(",")
    if not implementations or set(implementations) - {"old", "new"}:
        raise ValueError("implementations must contain old and/or new.")
    cases = args.cases.split(",")
    unknown = set(cases) - _CASES.keys()
    if unknown:
        raise ValueError(
            f"Unknown cases {sorted(unknown)}; choose from {list(_CASES)}."
        )
    report = {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "device": args.device,
        "dtype": args.dtype,
        "threads": args.threads,
        "num_grid": args.num_grid,
        "candidates": args.num_grid + 1,
        "chunk_size": args.chunk_size,
        "repeat": args.repeat,
        "warmup": args.warmup,
        "seed": args.seed,
        "baseline_commit": subprocess.check_output(
            ["git", "rev-parse", args.baseline_ref], cwd=_ROOT, text=True
        ).strip(),
        "current_source_sha256": hashlib.sha256(
            (_ROOT / _SOURCE).read_bytes()
        ).hexdigest(),
        "memory_scope": "Tracked new live tensor storage excludes input operands, preallocated observer buffers, backend workspace and allocator caches. RSS includes process/imports/input/setup and is not an incremental tensor-allocation measure. Instrumentation is outside timing.",
        "cases": [],
    }
    for name in cases:
        kind, shape, counterpart, replicas = _CASES[name]
        item: dict[str, Any] = {
            "name": name,
            "kind": kind,
            "observed_shape": shape,
            "counterpart_shape": counterpart,
            "kv_rep": replicas,
            "old_analytical_matmul_calls": _old_calls(
                _CASES[name], args.num_grid + 1, args.chunk_size
            ),
            "old_analytical_residual_processed_elements": _old_residual_elements(
                _CASES[name], args.num_grid + 1, args.chunk_size
            ),
        }
        if not args.estimate_only:
            for implementation in implementations:
                command = [
                    sys.executable,
                    "-m",
                    "test.performance.benchmark_matmul_observer",
                    "--worker",
                    implementation,
                    "--worker-case",
                    name,
                ]
                for option in (
                    "baseline_ref",
                    "num_grid",
                    "chunk_size",
                    "threads",
                    "repeat",
                    "warmup",
                    "seed",
                    "dtype",
                    "device",
                ):
                    command += [
                        "--" + option.replace("_", "-"),
                        str(getattr(args, option)),
                    ]
                item[implementation] = json.loads(
                    subprocess.check_output(command, cwd=_ROOT, text=True)
                )
                if implementation == "new":
                    assert (
                        item[implementation]["current_source_sha256"]
                        == report["current_source_sha256"]
                    ), "Current scorer source changed during benchmark."
            if "old" in item:
                assert (
                    item["old"]["residual_calls"] == item["old_analytical_matmul_calls"]
                )
                assert (
                    item["old"]["residual_processed_elements"]
                    == item["old_analytical_residual_processed_elements"]
                )
            for implementation in implementations:
                assert (
                    item[implementation]["maximum_new_tensor_elements"]
                    <= args.chunk_size
                )
            if "old" in item and "new" in item:
                old, new = item["old"], item["new"]
                assert old["candidate_scales"] == new["candidate_scales"]
                assert old["candidate_zero_points"] == new["candidate_zero_points"]
                torch.testing.assert_close(
                    torch.tensor(old["candidate_sse"], dtype=torch.float64),
                    torch.tensor(new["candidate_sse"], dtype=torch.float64),
                    rtol=1e-12,
                    atol=1e-12,
                )
                assert old["winner"] == new["winner"]
                item["measured_speedup"] = old["median_seconds"] / new["median_seconds"]
        report["cases"].append(item)
    if args.json or args.estimate_only:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"CPU/GPU timings cover candidate-error delivery; {args.num_grid + 1} candidates, {args.threads} threads, {args.dtype}."
        )
        for case in report["cases"]:
            if "old" not in case or "new" not in case:
                print(
                    case["name"],
                    {side: case[side]["median_seconds"] for side in implementations},
                )
                continue
            print(
                f"{case['name']}: old {case['old']['median_seconds']:.6f}s, new {case['new']['median_seconds']:.6f}s, measured {case['measured_speedup']:.2f}x; tracked tensor peak old/new {case['old']['tracked_new_tensor_peak_bytes']}/{case['new']['tracked_new_tensor_peak_bytes']} bytes"
            )


if __name__ == "__main__":
    main()
