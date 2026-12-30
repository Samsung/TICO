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

import torch

from test.modules.base import TestModuleBase


class SimpleSoftMax(TestModuleBase):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        z = torch._softmax(x, dim=2, half_to_float=False)
        return z

    def get_example_inputs(self):
        torch.manual_seed(1)
        return (torch.randn(4, 4, 3),), {}


class SimpleSoftMaxDimMinus(TestModuleBase):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        z = torch._softmax(x, dim=-1, half_to_float=False)
        return z

    def get_example_inputs(self):
        torch.manual_seed(1)
        return (torch.randn(4, 4, 3),), {}


class SimpleSafeSoftMax(TestModuleBase):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        z = torch.ops.aten._safe_softmax(x, dim=2)
        return z

    def get_example_inputs(self):
        torch.manual_seed(1)
        return (torch.randn(4, 4, 3),), {}


class SoftMaxWithReshapedBias(TestModuleBase):
    def forward(self, logits, bias):
        scores = logits.reshape(1, 2, 2, 3) + bias.reshape(1, 1, 2, 3)
        return torch._softmax(scores, dim=-1, half_to_float=False).reshape(logits.shape)

    def get_example_inputs(self):
        logits = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
        bias = torch.tensor([[[[0.0, -1.0, -2.0], [-2.0, -1.0, 0.0]]]])
        return (logits, bias), {}


class SoftMaxWithScalarBias(TestModuleBase):
    logits: torch.Tensor
    bias: torch.Tensor

    def __init__(self, logits_dtype: torch.dtype = torch.int8):
        super().__init__()
        self.register_buffer(
            "logits", torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=logits_dtype)
        )
        self.register_buffer("bias", torch.full((1, 1, 1), 127, dtype=torch.int32))

    def forward(self, x):
        # The scalar bias keeps the addition in the logits dtype. With int8,
        # 127 + 1 wraps before softmax converts the scores to float32.
        scores = self.logits.reshape(2, 1, 3) + self.bias.reshape(())
        weights = torch.ops.aten._safe_softmax.default(scores, -1, dtype=torch.float32)
        return weights.reshape(1, 2, 3) * x

    def get_example_inputs(self):
        return (torch.ones(1, 2, 3),), {}
