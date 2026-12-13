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

"""Runner-calibrated Conv3d retains its integer Circle lowering contract."""

import copy
import unittest

import numpy as np
import tico
import torch
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.quantization import calibrate, convert, prepare
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.qscheme import QScheme
from torch import nn

from test.quantization.quant_spec_helpers import make_affine_ptq_config


class QuantConv3dRunnerCircleTest(unittest.TestCase):
    @staticmethod
    def _module(special, padding_mode):
        module = nn.Conv3d(
            2,
            4,
            kernel_size=3,
            stride=3 if special else 1,
            padding=0 if special else 1,
            groups=1 if special else 2,
            padding_mode=padding_mode,
        ).eval()
        with torch.no_grad():
            module.weight.fill_(1)
            assert module.bias is not None
            module.bias.copy_(torch.tensor([-1.0, 0.0, 1.0, 2.0]))
        return module

    @staticmethod
    def _runtime(model, sample):
        artifact = tico.convert(model, (sample,))
        document = CircleDocument.from_bytes(artifact.circle_binary)
        if not document.verify().ok:
            raise AssertionError("Conv3d Circle verification failed")
        return CircleReferenceRuntime(document)

    def test_runner_circle_matches_manual_artifact_and_reference_values(self):
        sample = torch.arange(-27, 27, dtype=torch.float32).reshape(2, 3, 3, 3)
        cases = [
            (False, mode) for mode in ("zeros", "reflect", "replicate", "circular")
        ]
        cases.append((True, "zeros"))
        config = make_affine_ptq_config(
            dtype=DType.int(16), qscheme=QScheme.PER_TENSOR_SYMM
        )
        for special, padding_mode in cases:
            for batched in (False, True):
                with self.subTest(
                    special=special, padding_mode=padding_mode, batched=batched
                ):
                    x = sample.unsqueeze(0) if batched else sample
                    module = self._module(special, padding_mode)
                    runner = prepare(copy.deepcopy(module), config).eval()
                    runner.wrapped.initialize_observation_profile(tuple(x.shape))
                    inventory = tuple(runner.named_observers())
                    report = calibrate(
                        runner,
                        data_factory=lambda: (x,),
                        forward_fn=lambda model, value: model(value),
                    )
                    self.assertEqual(report.runtime_passes, 1)
                    self.assertEqual(tuple(runner.named_observers()), inventory)
                    runner = convert(runner)
                    manual = prepare(copy.deepcopy(module), config).eval()
                    manual(x)
                    manual = convert(manual)
                    runtime = self._runtime(runner, x)
                    baseline = self._runtime(manual, x)
                    self.assertEqual(
                        [
                            (t.shape, t.dtype, t.quantization)
                            for t in runtime.program.tensors
                        ],
                        [
                            (t.shape, t.dtype, t.quantization)
                            for t in baseline.program.tensors
                        ],
                    )
                    self.assertEqual(
                        [
                            (op.name, op.inputs, op.outputs)
                            for op in runtime.program.operators
                        ],
                        [
                            (op.name, op.inputs, op.outputs)
                            for op in baseline.program.operators
                        ],
                    )
                    for left, right in zip(
                        runtime.program.tensors, baseline.program.tensors
                    ):
                        if left.is_constant:
                            np.testing.assert_array_equal(left.constant, right.constant)
                    expected = runner(x).detach().numpy()
                    for tensor, shape, observer in (
                        (
                            runtime.input_tensors[0],
                            x.shape,
                            runner.get_observer("act_in"),
                        ),
                        (
                            runtime.output_tensors[0],
                            expected.shape,
                            runner.get_observer("act_out"),
                        ),
                    ):
                        self.assertEqual(tensor.shape, tuple(shape))
                        self.assertEqual(tensor.dtype, np.dtype("int16"))
                        assert tensor.quantization is not None
                        assert (
                            observer is not None and observer.frozen_state is not None
                        )
                        self.assertEqual(
                            tensor.quantization.scale,
                            tuple(observer.frozen_state.scale.reshape(-1).tolist()),
                        )
                        self.assertEqual(
                            tensor.quantization.zero_point,
                            tuple(
                                observer.frozen_state.zero_point.reshape(-1).tolist()
                            ),
                        )
                    operators = [op.name for op in runtime.program.operators]
                    self.assertIn(
                        "CONV_2D" if special else "DEPTHWISE_CONV_2D", operators
                    )
                    self.assertNotIn("DEQUANTIZE", operators)
                    if not special:
                        self.assertIn("ADD", operators)
                    if special or padding_mode != "zeros":
                        active = {
                            index
                            for op in runtime.program.operators
                            for index in (*op.inputs, *op.outputs)
                            if index >= 0
                        }
                        for index in active:
                            tensor = runtime.program.tensors[index]
                            if not tensor.is_constant:
                                self.assertEqual(tensor.dtype, np.dtype("int16"))
                                self.assertIsNotNone(tensor.quantization)
                    actual = runtime.run(
                        [x.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                    ).outputs[0]
                    # Folded Circle arithmetic may round at a neighboring output
                    # grid point; keep the bound to one output LSB, with no
                    # relative tolerance. Exact unit-grid regressions live in the
                    # padding and unbatched suites.
                    output_grid = runtime.output_tensors[0].quantization
                    assert output_grid is not None
                    np.testing.assert_allclose(
                        actual, expected, rtol=0, atol=output_grid.scale[0]
                    )
                    np.testing.assert_array_equal(
                        actual,
                        baseline.run(
                            [x.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                        ).outputs[0],
                    )


if __name__ == "__main__":
    unittest.main()
