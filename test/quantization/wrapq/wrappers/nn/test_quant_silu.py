# Copyright (c) 2025 Samsung Electronics Co., Ltd. All Rights Reserved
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

import unittest

import numpy as np
import tico
import torch
import torch.nn as nn
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.circle.runtime.quantization import fake_quantize_array
from tico.quantization import convert, prepare
from tico.quantization.config import no_quant, PTQConfig
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.affine_base import AffineObserverBase
from tico.quantization.wrapq.wrappers.nn.quant_silu import QuantSiLU

from test.quantization.quant_spec_helpers import make_affine_ptq_config


class TestQuantSiLU(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(128, 4) * 3  # wider than N(0,1)
        self.fp_silu = nn.SiLU()
        self.qsilu = QuantSiLU(self.fp_silu)  # default uint8

    def test_mode_transitions(self):
        self.assertIs(self.qsilu._mode, Mode.NO_QUANT)
        self.qsilu.enable_calibration()
        self.assertIs(self.qsilu._mode, Mode.CALIB)
        _ = self.qsilu(self.x)  # collect stats
        self.qsilu.freeze_qparams()
        self.assertIs(self.qsilu._mode, Mode.QUANT)

    def test_quantised_output(self):
        original = self.x.clone()
        self.qsilu.enable_calibration()
        _ = self.qsilu(self.x)
        self.qsilu.freeze_qparams()

        with torch.no_grad():
            q_out = self.qsilu(self.x)
            fp_out = torch.nn.SiLU()(self.x)

        torch.testing.assert_close(self.x, original, rtol=0, atol=0)
        diff = (q_out - fp_out).abs().mean().item()
        self.assertGreater(diff, 0.0)  # not identical
        self.assertLess(diff, 0.3)  # acceptably close

    def test_uses_quantized_input_for_mul(self):
        x = torch.tensor([-2.0, -0.5, 0.5, 3.0])

        def fake_fq(tensor, obs, *, context=None, site=None):
            if obs is self.qsilu.obs_act_in:
                return torch.zeros_like(tensor)
            return tensor

        self.qsilu._fq = fake_fq  # type: ignore[method-assign]

        with torch.no_grad():
            out = self.qsilu(x)

        torch.testing.assert_close(out, torch.zeros_like(x))

    def test_dtype_override(self):
        cfg = make_affine_ptq_config(
            dtype=DType.uint(8),
            overrides={
                "sigmoid": {"dtype": DType.uint(4)},
                "mul": {"dtype": DType.uint(4)},
            },
        )
        qsilu = QuantSiLU(self.fp_silu, qcfg=cfg)
        self.assertEqual(qsilu.obs_sig.dtype, DType.uint(4))
        self.assertEqual(qsilu.obs_mul.dtype, DType.uint(4))


class _ReadAfterSiLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        hidden = x.clone()
        self.act(hidden)
        return hidden


class TestInplaceSiLU(unittest.TestCase):
    def test_preserves_views_and_input_observation_before_writeback(self):
        sample = torch.tensor([[-3.0, -1.0, 0.0], [1.0, 2.0, 3.0]])
        wrapped = QuantSiLU(nn.SiLU(inplace=True))
        expected = nn.SiLU()(sample)
        for mode in (Mode.NO_QUANT, Mode.CALIB, Mode.QUANT):
            with self.subTest(mode=mode):
                if mode is Mode.CALIB:
                    wrapped.enable_calibration()
                elif mode is Mode.QUANT:
                    wrapped.freeze_qparams()
                    input_q = wrapped.obs_act_in.fake_quant(sample)
                    sigmoid_q = wrapped.obs_sig.fake_quant(input_q.sigmoid())
                    expected = wrapped.obs_mul.fake_quant(input_q * sigmoid_q)

                storage = sample.clone()
                view = storage.t()
                self.assertIs(wrapped(view), view)
                torch.testing.assert_close(storage, expected, atol=0, rtol=0)
                if mode is Mode.CALIB:
                    assert isinstance(wrapped.obs_act_in, AffineObserverBase)
                    self.assertEqual(wrapped.obs_act_in.min_val.item(), -3.0)
                    self.assertEqual(wrapped.obs_act_in.max_val.item(), 3.0)

    def test_bypassed_input_preserves_backward(self):
        module = prepare(nn.SiLU(inplace=True), PTQConfig(activation=no_quant()))
        quantized = convert(module)
        source = torch.tensor([-1.0, 0.0, 2.0], requires_grad=True)
        expected = torch.autograd.grad((source * source.sigmoid()).sum(), source)[0]
        hidden = source.clone()
        quantized(hidden)
        hidden.sum().backward()
        torch.testing.assert_close(source.grad, expected, atol=0, rtol=0)

    def test_ignored_return_keeps_quantized_activation_in_circle(self):
        sample = torch.tensor([[-3.0, -1.0, 0.0, 1.0, 2.0]])
        prepared = prepare(_ReadAfterSiLU().eval(), PTQConfig(strict_wrap=False))
        prepared(sample)
        quantized = convert(prepared).eval()

        circle = tico.convert(quantized, (sample,))
        doc = CircleDocument.from_bytes(circle.circle_binary)
        doc.verify()
        runtime = CircleReferenceRuntime(doc)
        self.assertEqual(
            [op.name for op in runtime.program.operators], ["LOGISTIC", "MUL"]
        )
        for tensor in (*runtime.input_tensors, *runtime.output_tensors):
            self.assertEqual(tensor.dtype, np.dtype("uint8"))
            self.assertTrue(tensor.is_quantized_integer)
        inputs = fake_quantize_array(sample.numpy(), runtime.input_tensors[0])
        result = runtime.run([inputs], mode=ExecutionMode.FAKE_QUANTIZE)
        np.testing.assert_array_equal(result.outputs[0], quantized(sample).numpy())
