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

"""Conv3d decomposition preserves the native optional batch dimension."""

import unittest

import numpy as np
import tico
import tico.quantization
import torch
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.observers.affine_base import AffineObserverBase
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.nn.quant_conv3d_decomposed import (
    QuantConv3dDecomposed,
)
from torch import nn

from test.quantization.quant_spec_helpers import make_affine_ptq_config


class QuantConv3dUnbatchedTest(unittest.TestCase):
    @staticmethod
    def _module(*, special=False, padding_mode="zeros"):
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
    def _config(**kwargs):
        return make_affine_ptq_config(
            dtype=DType.int(16), qscheme=QScheme.PER_TENSOR_SYMM, **kwargs
        )

    @staticmethod
    def _install_unit_grids(layer):
        # Integer-valued fixtures fit every INT16 grid exactly, including sums.
        for _, observer in layer.named_observers():
            assert isinstance(observer, AffineObserverBase)
            channels = 4 if observer.channel_axis is not None else 1
            observer.load_qparams(
                torch.ones(channels), torch.zeros(channels, dtype=torch.int)
            )

    def test_public_lifecycle_preserves_unbatched_and_batched_values(self):
        x = torch.arange(-27, 27, dtype=torch.float32).reshape(2, 3, 3, 3)
        cases = [
            (False, mode) for mode in ("zeros", "reflect", "replicate", "circular")
        ]
        cases.append((True, "zeros"))
        for special, padding_mode in cases:
            with self.subTest(special=special, padding_mode=padding_mode):
                module = self._module(special=special, padding_mode=padding_mode)
                layer = QuantConv3dDecomposed(module)
                torch.testing.assert_close(layer(x), module(x), rtol=0, atol=0)
                prepared = tico.quantization.prepare(
                    module, self._config(), inplace=False
                )
                for sample in (x, x.unsqueeze(0)):
                    torch.testing.assert_close(
                        prepared(sample), module(sample), rtol=0, atol=0
                    )
                self._install_unit_grids(prepared)
                quantized = tico.quantization.convert(prepared)
                for sample in (x, x.unsqueeze(0)):
                    actual = quantized(sample)
                    self.assertEqual(actual.ndim, sample.ndim)
                    self.assertEqual(actual.dtype, sample.dtype)
                    torch.testing.assert_close(actual, module(sample), rtol=0, atol=0)

    def test_boundary_per_channel_axes_follow_public_rank(self):
        unbatched = torch.arange(-27, 27, dtype=torch.float32).reshape(2, 3, 3, 3)
        for special in (False, True):
            outputs = []
            for axis, sample in ((0, unbatched), (1, unbatched.unsqueeze(0))):
                with self.subTest(special=special, axis=axis):
                    config = self._config(
                        overrides={
                            name: {
                                "qscheme": QScheme.PER_CHANNEL_SYMM,
                                "channel_axis": axis,
                            }
                            for name in ("act_in", "act_out")
                        }
                    )
                    module = self._module(special=special)
                    prepared = tico.quantization.prepare(module, config, inplace=False)
                    expected = module(sample)
                    torch.testing.assert_close(
                        prepared(sample), expected, rtol=0, atol=0
                    )
                    quantized = tico.quantization.convert(prepared)
                    for name, value in (("act_in", sample), ("act_out", expected)):
                        observer = quantized.get_observer(name)
                        assert observer is not None
                        state = observer.frozen_state
                        assert state is not None
                        self.assertEqual(observer.channel_axis, axis)
                        self.assertEqual(state.observed_shape, tuple(value.shape))
                        dims = tuple(dim for dim in range(value.ndim) if dim != axis)
                        scale = value.detach().abs().amax(dims) / 32767
                        torch.testing.assert_close(state.scale, scale, rtol=0, atol=0)
                        torch.testing.assert_close(
                            state.zero_point,
                            torch.zeros_like(scale, dtype=torch.int),
                            rtol=0,
                            atol=0,
                        )
                    actual = quantized(sample)
                    self.assertEqual(actual.shape, expected.shape)
                    self.assertTrue(torch.isfinite(actual).all())
                    outputs.append(actual)
                    with self.assertRaisesRegex(
                        RuntimeError, "act_in.*grid channel extent"
                    ):
                        quantized(
                            sample.unsqueeze(0) if axis == 0 else sample.squeeze(0)
                        )
            torch.testing.assert_close(
                outputs[0], outputs[1].squeeze(0), rtol=0, atol=0
            )

    def test_invalid_rank_rejects_before_input_observation(self):
        for shape in ((2, 3, 3), (1, 1, 2, 3, 3, 3)):
            with self.subTest(shape=shape):
                module = self._module()
                prepared = tico.quantization.prepare(
                    module, self._config(), inplace=False
                )
                for candidate in (module, prepared):
                    with self.assertRaisesRegex(RuntimeError, "Expected 4D.*or 5D"):
                        candidate(torch.ones(shape))
                observer = prepared.get_observer("act_in")
                assert isinstance(observer, AffineObserverBase)
                self.assertTrue(torch.isinf(observer.min_val).all())

    def test_circle_export_preserves_unbatched_quantized_boundary(self):
        x = torch.arange(-27, 27, dtype=torch.float32).reshape(2, 3, 3, 3)
        for special, padding_mode in (
            (False, "zeros"),
            (False, "reflect"),
            (True, "zeros"),
        ):
            with self.subTest(special=special, padding_mode=padding_mode):
                module = self._module(special=special, padding_mode=padding_mode)
                prepared = tico.quantization.prepare(
                    module, self._config(), inplace=False
                )
                prepared(x)
                self._install_unit_grids(prepared)
                quantized = tico.quantization.convert(prepared).eval()
                converted = tico.convert(quantized, (x,))
                document = CircleDocument.from_bytes(converted.circle_binary)
                self.assertTrue(document.verify().ok)
                runtime = CircleReferenceRuntime(document)
                expected = module(x).detach().numpy()
                for tensor, shape in (
                    (runtime.input_tensors[0], x.shape),
                    (runtime.output_tensors[0], expected.shape),
                ):
                    self.assertEqual(tensor.shape, tuple(shape))
                    self.assertEqual(tensor.dtype, np.dtype("int16"))
                    assert tensor.quantization is not None
                    self.assertEqual(tensor.quantization.scale, (1.0,))
                    self.assertEqual(tensor.quantization.zero_point, (0,))
                operators = [op.name for op in runtime.program.operators]
                self.assertIn("CONV_2D" if special else "DEPTHWISE_CONV_2D", operators)
                self.assertNotIn("DEQUANTIZE", operators)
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
                np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
