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

import argparse
import unittest
from types import SimpleNamespace
from unittest.mock import patch


class CalibrationCompressionTimingTest(unittest.TestCase):
    def test_gpu_phases_include_pending_work_and_isolate_diagnostics(self):
        import torch

        from test.performance import evaluate_calibration_compression as benchmark

        args = argparse.Namespace(k=1, seed=7, seq_len=1)
        calib = [0, 1]
        ctx = benchmark.RecipeContext(cfg={}, adapter=None, calibration_inputs=calib)
        selected = SimpleNamespace(inputs=[0], sample_weights=[2.0])
        hessians = {"model.layers.0.linear": torch.ones(1, 1)}
        now = pending = peak = 0

        def synchronize():
            nonlocal now, pending
            # Even an idle sync costs one tick, exposing a timer started too early.
            now += 1 + pending
            pending = 0

        def reset_peak():
            nonlocal peak
            peak = 0

        def work(ticks, memory, result=None, *, inputs=None):
            def enqueue(*args, **kwargs):
                nonlocal pending, peak
                if inputs is not None:
                    self.assertEqual(ctx.calibration_inputs, inputs)
                pending += ticks
                peak = max(peak, memory)
                return result

            return enqueue

        with (
            patch.object(torch, "cuda") as cuda,
            patch.object(benchmark, "time") as clock,
            patch.object(
                benchmark, "_fresh_context", side_effect=work(9, 90, (ctx, None))
            ),
            patch.object(benchmark, "_free_context"),
            patch.object(
                benchmark,
                "resolve_compressed_replay",
                side_effect=work(2, 20, selected),
            ),
            patch.object(
                benchmark, "collect_hessians", side_effect=work(10, 100, hessians)
            ),
            patch.object(
                benchmark.GPTQStage,
                "run",
                side_effect=work(3, 30, inputs=selected.inputs),
            ),
            patch.object(
                benchmark.PTQStage, "run", side_effect=work(4, 40, inputs=calib)
            ),
            patch.object(
                benchmark, "evaluate_perplexity", side_effect=work(11, 110, 1.0)
            ),
        ):
            cuda.synchronize.side_effect = synchronize
            cuda.reset_peak_memory_stats.side_effect = reset_peak
            cuda.max_memory_allocated.side_effect = lambda: peak
            clock.perf_counter.side_effect = lambda: now
            run = benchmark._run_method(args, "km_mean_w", 0, calib, hessians)

        self.assertEqual(cuda.synchronize.call_count, 8)
        self.assertEqual(cuda.reset_peak_memory_stats.call_count, 4)
        self.assertEqual(
            run["peak_gpu_bytes"],
            {"load": 90, "selection": 20, "gptq": 30, "ptq": 40, "max": 90},
        )
        self.assertEqual(
            run["timings"],
            {"selection": 3, "hessian": 0, "gptq": 4, "ptq": 5, "ppl": 0},
        )


if __name__ == "__main__":
    unittest.main()
