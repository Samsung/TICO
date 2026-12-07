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

"""Experimental gradient-weighted OCTAV on a tiny CPU Linear network.

Run: python -m tico.quantization.wrapq.examples.calibrate_gradient_synthetic
No downloads, optimizer, parameter updates or artifact files are needed.
"""

import torch
from torch import nn

from tico.quantization import calibrate, convert, prepare
from tico.quantization.config import affine, PTQConfig
from tico.quantization.wrapq.dtypes import INT8
from tico.quantization.wrapq.observers.mse_grad_octav import MSEGradOCTAVObserver


def make_calibration_data():
    """Replay the same examples, including deliberately uneven batch sizes."""
    generator = torch.Generator().manual_seed(1)
    for size in (3, 1, 2):
        inputs = torch.randn(size, 4, generator=generator)
        targets = torch.stack((inputs.sum(-1), inputs[:, 0] - inputs[:, 1]), -1)
        yield {"inputs": inputs, "targets": targets}


def run_sample(prepared, sample):
    """Return outputs for the loss callback on the gradient pass."""
    return prepared(sample["inputs"])


def compute_loss(outputs, sample):
    """A sum reduction gives equal element weights despite uneven batches."""
    return (outputs - sample["targets"]).square().sum()


def main():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2)).eval()
    # All parameters may remain frozen: the runner starts local activation graphs.
    model.requires_grad_(False)
    config = PTQConfig(
        activation=affine(
            INT8, observer=MSEGradOCTAVObserver, experimental=True, num_bins=128
        )
    )
    prepared = prepare(model, config)
    report = calibrate(
        prepared,
        data_factory=make_calibration_data,
        forward_fn=run_sample,
        loss_fn=compute_loss,
    )
    assert report.runtime_passes == 2
    quantized = convert(prepared)
    with torch.no_grad():
        outputs = quantized(torch.ones(2, 4))
    assert outputs.shape == (2, 2)
    assert torch.isfinite(outputs).all()
    assert all(parameter.grad is None for parameter in quantized.parameters())
    print(f"Runtime passes: {report.runtime_passes}")
    print(f"Quantized output shape: {tuple(outputs.shape)}")


if __name__ == "__main__":
    main()
