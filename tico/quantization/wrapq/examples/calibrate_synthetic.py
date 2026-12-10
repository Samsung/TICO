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

"""Run CPU PTQ with local synthetic data, without downloads or saved artifacts.

Run from an installed TICO environment:
    python -m tico.quantization.wrapq.examples.calibrate_synthetic
"""

import torch
from torch import nn

from tico.quantization import calibrate, convert, prepare
from tico.quantization.config import PTQConfig


def make_calibration_data():
    """Recreate equivalent inputs in the same order on every runtime pass."""
    generator = torch.Generator().manual_seed(1)
    for _ in range(4):
        yield {"inputs": torch.randn(2, 8, generator=generator)}


def run_calibration_sample(prepared, sample):
    """The callback owns unpacking and invocation; ordinary passes ignore outputs."""
    prepared(sample["inputs"])


def main():
    torch.manual_seed(0)
    prepared = prepare(nn.Linear(8, 4, bias=False).eval(), PTQConfig())
    report = calibrate(
        prepared,
        data_factory=make_calibration_data,
        forward_fn=run_calibration_sample,
    )
    assert hasattr(prepared, "tico_quantizer")
    quantized = convert(prepared)
    with torch.no_grad():
        output = quantized(torch.ones(2, 8))
    assert output.shape == (2, 4)
    assert torch.isfinite(output).all()
    assert not hasattr(quantized, "tico_quantizer")
    print(f"Runtime passes: {report.runtime_passes}")
    print(f"Pass counts: {[(p.items, p.calls) for p in report.passes]}")
    print(f"Quantized output shape: {tuple(output.shape)}")


if __name__ == "__main__":
    main()
