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

"""Source tensor precision must not replace affine calibration storage precision."""

import copy
import unittest
from typing import Any

import torch
from tico.quantization import calibrate, convert, prepare
from tico.quantization.config import affine, PTQConfig
from tico.quantization.wrapq.dtypes import UINT8
from tico.quantization.wrapq.observers.ema import EMAObserver
from tico.quantization.wrapq.observers.minmax import MinMaxObserver


class TestCalibrationPrecision(unittest.TestCase):
    def test_source_dtype_preserves_linear_grids_and_execution(self):
        for observer in (MinMaxObserver, EMAObserver):
            for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                with self.subTest(observer=observer.__name__, dtype=dtype):
                    model = torch.nn.Linear(2, 2, bias=False).to(dtype).eval()
                    with torch.no_grad():
                        model.weight.copy_(torch.tensor([[-1.0, 2.0], [0.0, 0.0]]))
                    observer_kwargs: dict[str, Any] = (
                        {"momentum": 0.5} if observer is EMAObserver else {}
                    )
                    config = PTQConfig(
                        activation=affine(UINT8, observer=observer, **observer_kwargs),
                        weight=affine(UINT8, observer=observer, **observer_kwargs),
                    )
                    prepared = prepare(model, config)
                    sample = torch.tensor([[-1.0, 1.0], [0.5, -0.5]], dtype=dtype)
                    calibrate(
                        prepared,
                        data_factory=lambda: (sample, sample),
                        forward_fn=lambda module, value: module(value),
                    )
                    quantized = convert(prepared)
                    grids = {
                        "weight": (
                            torch.tensor([3.0 / 255, 1e-8]),
                            torch.tensor([85, 0], dtype=torch.int32),
                        ),
                        "act_in": (
                            torch.tensor(2.0 / 255),
                            torch.tensor(127, dtype=torch.int32),
                        ),
                        "act_out": (
                            torch.tensor(4.5 / 255),
                            torch.tensor(85, dtype=torch.int32),
                        ),
                    }
                    for name, (scale, zero_point) in grids.items():
                        site = quantized.get_observer(name)
                        frozen = site.require_frozen()
                        self.assertFalse(site.enabled)
                        self.assertTrue(frozen.fake_quant_enabled)
                        self.assertEqual(frozen.scale.dtype, torch.float32)
                        self.assertEqual(frozen.zero_point.dtype, torch.int32)
                        torch.testing.assert_close(frozen.scale, scale, rtol=0, atol=0)
                        torch.testing.assert_close(
                            frozen.zero_point, zero_point, rtol=0, atol=0
                        )
                    # Independent grids above follow the known source ranges;
                    # compare actual execution without calling observer fake_quant.
                    input_q = torch.fake_quantize_per_tensor_affine(
                        sample, *grids["act_in"], 0, 255
                    )
                    weight_q = torch.fake_quantize_per_channel_affine(
                        model.weight, *grids["weight"], 0, 0, 255
                    )
                    output = torch.nn.functional.linear(input_q, weight_q)
                    expected = torch.fake_quantize_per_tensor_affine(
                        output, *grids["act_out"], 0, 255
                    )
                    actual = quantized(sample)
                    self.assertEqual(actual.dtype, dtype)
                    self.assertEqual(actual.shape, sample.shape)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertTrue(
                        torch.equal(actual[:, 1], torch.zeros(2, dtype=dtype))
                    )
                    self.assertTrue(
                        torch.equal(
                            model.weight,
                            torch.tensor([[-1.0, 2.0], [0.0, 0.0]], dtype=dtype),
                        )
                    )

                    restored = prepare(model, config)
                    restored.load_state_dict(copy.deepcopy(quantized.state_dict()))
                    torch.testing.assert_close(restored(sample), actual, rtol=0, atol=0)
                    for name in grids:
                        before = quantized.get_observer(name).require_frozen()
                        after = restored.get_observer(name).require_frozen()
                        torch.testing.assert_close(
                            after.scale, before.scale, rtol=0, atol=0
                        )
                        torch.testing.assert_close(
                            after.zero_point, before.zero_point, rtol=0, atol=0
                        )


if __name__ == "__main__":
    unittest.main()
