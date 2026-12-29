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


class SimpleLt(TestModuleBase):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        z = torch.lt(x, y)
        return z

    def get_example_inputs(self):
        return (torch.randn(3, 3), torch.randn(3, 3)), {}


class SimpleLtWithAngleBracket(TestModuleBase):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        z = x < y
        return z

    def get_example_inputs(self):
        return (torch.randn(3, 3), torch.randn(3, 3)), {}


class SimpleLtWithScalarInt(SimpleLtWithAngleBracket):
    def get_example_inputs(self):
        return (torch.tensor([0, 1, 2], dtype=torch.int32), 1), {}


class SimpleLtWithScalarFloat(SimpleLt):
    def get_example_inputs(self):
        return (torch.tensor([-1.0, 0.5, 1.0]), 0.5), {}


class SimpleLtWithScalarPromotion(SimpleLtWithAngleBracket):
    def get_example_inputs(self):
        return (torch.tensor([-1.0, 0.0, 1.0]), 0), {}


class SimpleLtWithFractionalThreshold(SimpleLtWithAngleBracket):
    def get_example_inputs(self):
        # Truncating the threshold to int would incorrectly make 0 < 0.5 false.
        return (torch.tensor([[-1, 0], [1, 2]], dtype=torch.int32), 0.5), {}


class SimpleLtWithZeroDimInput(SimpleLtWithAngleBracket):
    def get_example_inputs(self):
        # PyTorch compares in uint8, where 256 wraps to zero.
        return (torch.tensor(0, dtype=torch.uint8), 256), {}
