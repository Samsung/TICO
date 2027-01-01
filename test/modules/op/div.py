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


class SimpleDiv(TestModuleBase):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        z = x / y
        return z

    def get_example_inputs(self):
        # Set seed to control a random divisor to be non-zero.
        torch.manual_seed(1)
        return (torch.randn(3, 3), torch.randn(3, 3)), {}


class DivWithIntegerInputs(TestModuleBase):
    def forward(self, x, y):
        return x / y, x / 2, torch.div(2, x), x + y

    def get_example_inputs(self):
        x = torch.tensor([[-3], [3]], dtype=torch.int64)
        y = torch.tensor([2, -4], dtype=torch.int64)
        return (x, y), {}


class DivWithDifferentDtypeInputs(TestModuleBase):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        z = x / y
        return z

    def get_example_inputs(self):
        # Set seed to control a random divisor to be non-zero.
        torch.manual_seed(1)
        return (torch.randn(3, 3), torch.tensor(1)), {}


class DivWithDifferentDtypeInputs2(TestModuleBase):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        z = x / y
        return z

    def get_example_inputs(self):
        # Set seed to control a random divisor to be non-zero.
        torch.manual_seed(1)
        return (torch.randn(3, 3).to(torch.int32), torch.randn(3, 3)), {}


class DivWithDifferentDtypeInputs3(TestModuleBase):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        z = x / y
        return z

    def get_example_inputs(self):
        # Set seed to control a random divisor to be non-zero.
        torch.manual_seed(1)
        return (torch.randn(3, 3), 1), {}
