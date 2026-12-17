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

"""Affine ranges retain their allocated precision through every collection update."""

import unittest
from typing import Any

import torch
from tico.quantization.wrapq.observers.dataset_mse import DatasetMSEObserver
from tico.quantization.wrapq.observers.ema import EMAObserver
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.observers.mse import MSEObserver
from tico.quantization.wrapq.qscheme import QScheme


class TestObserverCalibrationPrecision(unittest.TestCase):
    def test_unrepresentable_statistics_do_not_create_a_grid(self):
        for observer_type in (MinMaxObserver, EMAObserver):
            for value in (1e100, -1e100, float("inf"), -float("inf"), float("nan")):
                with self.subTest(observer=observer_type.__name__, value=value):
                    observer = observer_type(
                        name="range",
                        qscheme=QScheme.PER_CHANNEL_ASYMM,
                        channel_axis=0,
                    )
                    observer.collect(
                        torch.tensor([[value], [2.0]], dtype=torch.float64)
                    )
                    # A later finite batch must not erase invalid statistics,
                    # especially when a finite FP64 input overflowed FP32 storage.
                    observer.collect(torch.tensor([[1.0], [3.0]], dtype=torch.float64))
                    with self.assertRaisesRegex(
                        RuntimeError, "invalid calibration statistics"
                    ):
                        observer.compute_qparams()
                    self.assertIsNone(observer.frozen_state)
                    self.assertFalse(observer.has_qparams)

    def test_source_precision_does_not_replace_range_storage(self):
        for observer_type in (
            MinMaxObserver,
            EMAObserver,
            MSEObserver,
            DatasetMSEObserver,
        ):
            for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                for axis in (None, 0, -1):
                    with self.subTest(
                        observer=observer_type.__name__, dtype=dtype, axis=axis
                    ):
                        kwargs: dict[str, Any] = {}
                        if observer_type is EMAObserver:
                            kwargs["momentum"] = 0.5
                        elif observer_type is MSEObserver:
                            kwargs.update(num_grid=2, alternating_search=False)
                        elif observer_type is DatasetMSEObserver:
                            kwargs["num_grid"] = 2
                        observer = observer_type(
                            name="range",
                            qscheme=(
                                QScheme.PER_TENSOR_ASYMM
                                if axis is None
                                else QScheme.PER_CHANNEL_ASYMM
                            ),
                            channel_axis=axis,
                            **kwargs,
                        )
                        if observer_type is DatasetMSEObserver:
                            observer.begin_step("range")
                        first = torch.tensor([[-2.0, 1.0], [3.0, -4.0]], dtype=dtype)
                        observer.collect(first)
                        second = first * 2
                        observer.collect(second)
                        reduced = first.float()
                        minimum, maximum = (
                            (reduced.amin(), reduced.amax())
                            if axis is None
                            else (
                                reduced.amin(dim=1 if axis == 0 else 0),
                                reduced.amax(dim=1 if axis == 0 else 0),
                            )
                        )
                        factor = 1.5 if observer_type is EMAObserver else 2.0
                        for name, expected in (
                            ("min_val", minimum * factor),
                            ("max_val", maximum * factor),
                        ):
                            actual = getattr(observer, name)
                            self.assertEqual(actual.dtype, torch.float32)
                            self.assertEqual(actual.device, first.device)
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                            self.assertIs(dict(observer.named_buffers())[name], actual)
                        # The caller's later mutation cannot affect stored ranges.
                        first.add_(100)
                        torch.testing.assert_close(
                            observer.min_val, minimum * factor, rtol=0, atol=0
                        )

    def test_explicit_range_storage_dtype_is_not_overridden(self):
        for observer_type in (MinMaxObserver, EMAObserver):
            for storage_dtype in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
                torch.float64,
            ):
                for axis in (None, 0, -1):
                    with self.subTest(
                        observer=observer_type.__name__,
                        storage=storage_dtype,
                        axis=axis,
                    ):
                        observer = observer_type(
                            name="range",
                            qscheme=(
                                QScheme.PER_TENSOR_ASYMM
                                if axis is None
                                else QScheme.PER_CHANNEL_ASYMM
                            ),
                            channel_axis=axis,
                        ).to(dtype=storage_dtype)
                        source = torch.tensor([-2.0, 1.0, 3.0], dtype=torch.float64)
                        observer.collect(source)
                        source.add_(10)
                        observer.collect(source)
                        self.assertEqual(observer.min_val.dtype, storage_dtype)
                        self.assertEqual(observer.max_val.dtype, storage_dtype)
                        observer.reset()
                        self.assertEqual(observer.min_val.dtype, storage_dtype)
                        self.assertEqual(observer.max_val.dtype, storage_dtype)


if __name__ == "__main__":
    unittest.main()
