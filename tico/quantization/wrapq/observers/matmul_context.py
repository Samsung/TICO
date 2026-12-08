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

"""Borrowed operands with explicit matmul layouts for calibration delivery."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LinearInputContext:
    """X[..., K] is multiplied by the transpose of weight[O, K]."""

    weight: torch.Tensor


@dataclass(frozen=True)
class AttentionKeyContext:
    """K[B,Hkv,Tkv,D] pairs with post-RoPE query[B,Hkv*kv_rep,Tq,D].

    Unrolled callers may deliver one KV head `[B,1,Tkv,D]` with its `kv_rep`
    grouped counterparts; the observer merges the slices of one forward.
    """

    query: torch.Tensor
    kv_rep: int


@dataclass(frozen=True)
class AttentionValueContext:
    """V[B,Hkv,Tkv,Dv] pairs with probabilities[B,Hkv*kv_rep,Tq,Tkv].

    Unrolled callers may deliver one KV head `[B,1,Tkv,Dv]` with the grouped
    probabilities `[B,kv_rep,Tq,Tkv]` its matmuls consumed; the observer merges
    the slices of one forward.
    """

    probabilities: torch.Tensor
    kv_rep: int
