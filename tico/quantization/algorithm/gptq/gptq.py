# Copyright IST-DASLab. 2025. (commit: 2d65066). GitHub repository.
# Retrieved from https://github.com/IST-DASLab/gptq. Licensed under the
# Apache License 2.0.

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

# https://github.com/IST-DASLab/gptq/blob/2d65066/gptq.py

import math
import time
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from tico.quantization.algorithm.gptq.quant import quantize, Quantizer
from tico.quantization.algorithm.gptq.utils import get_numerical_padding

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def convtranspose2d_weights_to_conv2d_weights(layer, w) -> torch.Tensor:
    if layer.groups == 1:
        # the last two dimensions of w is (k_h, k_w) to get equivalent Conv2D we need to flip them to get `w_conv2D_equivalent_to_w[i, j] = w_conv[k_h - i - 1, k_w - j - 1]`
        # the first two dimensions of w is (input_channels, output_channels), so we need to transpose them as Conv2D weights should be in the (output_channels, input_channels) form
        # please see https://github.com/pytorch/pytorch/blob/d38164a545b4a4e4e0cf73ce67173f70574890b6/torch/nn/modules/conv.py#L1059-L1061 for additional info
        w_conv_transposed = w.transpose(1, 0).flip((-2, -1))
    else:
        # basically it's the same as for `layer.groups == 1` but groupwise
        in_channels, out_channels, kernel_h, kernel_w = layer.weight.shape
        out_channels *= layer.groups
        w_conv_transposed = torch.zeros(
            out_channels, in_channels // layer.groups, kernel_h, kernel_w
        )
        for i in range(0, layer.groups):
            w_conv_transposed[
                i
                * out_channels
                // layer.groups : (i + 1)
                * out_channels
                // layer.groups,
                :,
                :,
                :,
            ] = (
                w[
                    i
                    * in_channels
                    // layer.groups : (i + 1)
                    * in_channels
                    // layer.groups,
                    :,
                    :,
                    :,
                ]
                .transpose(1, 0)
                .flip((-2, -1))
            )

    return w_conv_transposed


def conv2d_weights_to_convtranspose2d_weights(orig_layer, w) -> torch.Tensor:
    # this is just an inverse of convtranspose2d_weights_to_conv2d_weights
    if orig_layer.groups > 1:
        in_channels, out_channels, _, _ = orig_layer.weight.shape
        out_channels *= orig_layer.groups
        w_conv_transposed = torch.zeros_like(orig_layer.weight)
        for i in range(0, orig_layer.groups):
            w_conv_transposed[
                i
                * in_channels
                // orig_layer.groups : (i + 1)
                * in_channels
                // orig_layer.groups,
                :,
                :,
                :,
            ] = (
                w[
                    i
                    * out_channels
                    // orig_layer.groups : (i + 1)
                    * out_channels
                    // orig_layer.groups,
                    :,
                    :,
                    :,
                ]
                .transpose(1, 0)
                .flip((-2, -1))
            )
    else:
        w_conv_transposed = w.transpose(1, 0).flip((-2, -1))

    return w_conv_transposed


def get_matmul_input_for_convtranspose2d(layer, inp):
    # Please see https://github.com/pytorch/pytorch/blob/d38164a545b4a4e4e0cf73ce67173f70574890b6/torch/nn/modules/conv.py#L996-L998 for padding
    strided_pad = (
        layer.dilation[0] * (layer.kernel_size[0] - 1) - layer.padding[0],
        layer.dilation[1] * (layer.kernel_size[1] - 1) - layer.padding[1],
    )

    # interleave input with zero rows and columns according to stride
    # Please see https://github.com/pytorch/pytorch/blob/d38164a545b4a4e4e0cf73ce67173f70574890b6/torch/nn/modules/conv.py#L991-L994 for more info
    inp_strided = torch.zeros(
        inp.shape[0],
        inp.shape[1],
        layer.stride[0] * (inp.shape[2] - 1) + 2 * strided_pad[0] + 1,
        layer.stride[1] * (inp.shape[3] - 1) + 2 * strided_pad[1] + 1,
        device=inp.device,
    )

    indices = torch.arange(0, inp.shape[2], device=inp.device)
    # insert original input values according to stride to meet https://github.com/pytorch/pytorch/blob/d38164a545b4a4e4e0cf73ce67173f70574890b6/torch/nn/modules/conv.py#L991-L994
    inp_strided[
        :,
        :,
        layer.stride[0] * indices + strided_pad[0],
        strided_pad[1] : -strided_pad[1] : layer.stride[1],
    ] = inp[:, :, indices, :]
    del inp
    inp = (
        inp_strided  # so the rest is just processing for Conv2D with transposed weights
    )

    # TODO reduce code duplication with Conv2D
    unfold = nn.Unfold(
        layer.kernel_size,
        dilation=layer.dilation,
        padding=(
            0,
            0,
        ),  # equivalent Conv2D has (0, 0) padding for input_strided as input
        stride=(1, 1),  # equivalent Conv2D has (1, 1) stride for input_strided as input
    )

    if layer.groups != 1:
        inp = inp.reshape(
            inp.size(0) * layer.groups,
            inp.size(1) // layer.groups,
            inp.shape[2],
            inp.shape[3],
        )  # inp.shape == (batch*groups, in_channels / groups, H, W) to meet Groupwise-wise Convolution, so that each group is colvolved with its own filter

    inp = unfold(inp).permute([1, 0, 2]).flatten(1)
    return inp


def _bucket_actorder_diag(
    diag_H: torch.Tensor,
    actorder_precision: float,
    scale_ref: torch.Tensor | None = None,
) -> torch.Tensor:
    """Round a Hessian diagonal onto a relative bucketing grid for actorder.

    Values closer than ``max(scale_ref).abs() * actorder_precision`` collapse
    onto a common grid so that a subsequent stable sort resolves near-tied
    columns by natural index instead of by float noise. ``scale_ref`` selects
    the values that define the grid scale (default: ``diag_H`` itself); callers
    pass the pre-patch diagonal so that synthetic dead-column patch values
    cannot dominate the bucket size. This reduces sensitivity to numerical
    perturbations; it does not guarantee identical permutations: values close
    to a bucket boundary can still change buckets under tiny perturbations,
    and the grid scale depends on ``max(scale_ref).abs()``, so a change in that
    maximum can re-order otherwise unchanged columns. If the grid is not
    strictly positive (degenerate all-zero or non-finite reference, or an
    empty reference), bucketing is undefined and the diagonal is returned
    unchanged, which keeps the stable sort deterministic.
    """
    if scale_ref is None:
        scale_ref = diag_H
    if scale_ref.numel() == 0:
        # No live columns to measure against: bucketing is undefined.
        return diag_H
    precision = scale_ref.max().abs() * actorder_precision
    if not precision > 0:
        return diag_H
    return torch.round(diag_H / precision) * precision


class SampleWeightError(ValueError):
    """Invalid per-batch sample weight (see ``_apply_sample_weight``).

    Subclasses :class:`ValueError` so direct ``add_batch`` callers keep the
    documented contract; the quantizer's hook wrappers catch this type to
    attach the ``sample_weights[b]`` entry index and module name context.
    """


def _apply_sample_weight(
    inp: torch.Tensor, weight, acc_dtype: torch.dtype
) -> torch.Tensor:
    """Return ``inp`` scaled so its outer product becomes ``w · x xᵀ``.

    The sqrt-multiply happens on the raw collector input, before the
    reshape/transpose that merges batch and sequence into rows, so a 1-D
    tensor weight broadcasts across all dims except dim 0 (every token of
    row ``r`` gets weight ``w[r]``). ``inp`` is first promoted to
    ``acc_dtype`` (the dtype of the accumulating Hessian) so the
    sqrt-multiply cannot overflow low-precision (fp16/bf16) inputs whose
    weighted contribution is representable in the accumulator. A scalar
    ``1.0`` (and ``None``, handled by the caller) short-circuits to the
    exact unweighted input — before any promotion — so the default path
    stays bit-identical.

    Raises:
        SampleWeightError: If the weight is invalid for ``inp`` (not scalar
            or 1-D, wrong length, negative, or non-finite).
    """
    if isinstance(weight, torch.Tensor):
        if weight.dim() == 0:
            # 0-dim tensor: scalar in tensor form.
            weight = weight.item()
        else:
            if weight.dim() != 1:
                raise SampleWeightError(
                    "per-batch sample weight must be a scalar or a 1-D "
                    f"tensor. got {weight.dim()} dims"
                )
            if weight.numel() != inp.shape[0]:
                raise SampleWeightError(
                    "per-row sample weight length "
                    f"({weight.numel()}) must match the batch input's "
                    f"first dimension ({inp.shape[0]})"
                )
            # Promote inp to the accumulation dtype before the multiply so
            # the sqrt-multiply cannot overflow fp16/bf16 inputs. Compute
            # the sqrt in fp32 and cast to the accumulation dtype: sqrt at
            # fp16/bf16 precision would lose accuracy. Only the non-default
            # weighted path is affected.
            inp = inp.to(acc_dtype)
            sqrt_w = (
                weight.to(torch.float32)
                .sqrt()
                .to(device=inp.device, dtype=acc_dtype)
                .view(-1, *([1] * (inp.dim() - 1)))
            )
            return inp * sqrt_w
    w = float(weight)
    if w == 1.0:
        return inp
    if not math.isfinite(w) or w < 0.0:
        raise SampleWeightError(
            f"sample weight must be non-negative and finite. got {w}"
        )
    # Scale inp (not H) by sqrt(w), promoting inp to the accumulation dtype
    # first so fp16/bf16 inputs cannot overflow: (x·√w)(x·√w)ᵀ = w·x xᵀ,
    # which keeps the accumulated matrix positive semi-definite.
    return inp.to(acc_dtype) * math.sqrt(w)


class GPTQ:
    def __init__(self, layer):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data.clone()
        if isinstance(self.layer, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            W = W.flatten(1)  # reshaped to matrix (OUT_channels x the_rest)
        elif isinstance(self.layer, nn.ConvTranspose2d):
            W = convtranspose2d_weights_to_conv2d_weights(self.layer, W)
            W = W.flatten(1)

        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H: Optional[torch.Tensor] = torch.zeros(
            (self.columns, self.columns), device=self.dev
        )
        self.nsamples = 0
        self.quantizer: Quantizer = Quantizer()

    def add_batch(self, inp: torch.Tensor, out: Any, *, weight=None):
        # Weighted Hessian accumulation (GPTQConfig.sample_weights): scale
        # the raw input by sqrt(weight) before the reshape/transpose that
        # flattens to [rows, columns], so that (x·√w)(x·√w)ᵀ = w·x xᵀ per
        # row. For a scalar weight this scales the whole batch contribution;
        # for a 1-D tensor weight of length inp.shape[0] every token of row
        # r gets weight w[r]. Weights are raw multiplicative coefficients --
        # there is no implicit normalization -- and GPTQ's update is
        # invariant to a uniform scale of H as long as no dead columns
        # exist: damping is derived from mean(diag(H)) and thus scales with
        # H, but fasterquant() patches zero-diagonal dead columns with the
        # absolute value 1 (which does not scale), so with dead columns a
        # rescaled H changes the relative damping strength. Either way
        # callers need not renormalize. nsamples below keeps counting raw
        # (unweighted) rows.
        if weight is not None:
            assert self.H is not None
            inp = _apply_sample_weight(inp, weight, acc_dtype=self.H.dtype)
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if isinstance(self.layer, nn.Linear):
            if len(inp.shape) > 2:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
        if isinstance(self.layer, nn.Conv2d):
            padding = get_numerical_padding(self.layer)
            unfold = nn.Unfold(
                self.layer.kernel_size,
                dilation=self.layer.dilation,
                padding=padding,
                stride=self.layer.stride,
            )

            if self.layer.groups != 1:
                # the idea behind conversion of depthwise convolution to matmul is described here
                # https://discuss.pytorch.org/t/conv1d-implementation-using-torch-nn-functional-unfold/109643/2
                # although depthwise convolution is equal to a set of MatMuls
                # (please note `w.view(1, groups, out_channels // groups, -1)` in the reference above is not just w.flatten(1))
                # we can approximate groupwise Hessians with their mean
                # so that we will have just a single Hessian and the usual GPTQ applies
                inp = inp.reshape(
                    inp.size(0) * self.layer.groups,
                    inp.size(1) // self.layer.groups,
                    inp.shape[2],
                    inp.shape[3],
                )  # inp.shape == (batch*groups, in_channels / groups, H, W) to meet Groupwise-wise Convolution, so that each group is colvolved with its own filter

            inp = unfold(
                inp
            )  # inp.shape == (batch*groups, k_h*k_w*in_channels / groups, flattened_patches)
            inp = inp.permute(
                [1, 0, 2]
            )  # inp.shape == (k_h*k_w*in_channels / groups, batch * groups, flattened_patches)
            inp = inp.flatten(
                1
            )  # inp.shape == (k_h*k_w*in_channels / groups, batch * groups * flattened_patches)
            # so inp.matmul(inp.t()).shape == (k_x*k_y*in_channels / groups, k_x*k_y*in_channels / groups) == W.flatten(1)

        if isinstance(self.layer, nn.Conv1d):
            # nn.Conv1d is basically the same as nn.Conv2d so we can use the same idea as for nn.Conv2d
            # TODO reduce code duplication
            # represent conv1d as conv2d(1, k) on reshaped_input(batch, in_channels, 1, L)
            unfold = nn.Unfold(
                (1, self.layer.kernel_size[0]),
                dilation=(1, self.layer.dilation[0]),
                padding=(
                    0,
                    0 if self.layer.padding == "valid" else int(self.layer.padding[0]),
                ),
                stride=(1, self.layer.stride[0]),
            )
            if self.layer.groups != 1:
                # please see Conv2D for additional info
                inp = inp.reshape(
                    inp.size(0) * self.layer.groups,
                    inp.size(1) // self.layer.groups,
                    inp.shape[2],
                )  # inp.shape == (batch*groups, in_channels / groups, L) to meet Groupwise-wise Convolution, so that each group is colvolved with its own filter

            inp = inp.unsqueeze(
                -2
            )  # (batch*groups, in_channels / groups, L)->(batch*groups, in_channels / groups, 1, L), valid for Conv2D
            inp = unfold(inp)
            inp = inp.permute([1, 0, 2])
            inp = inp.flatten(1)

        if isinstance(self.layer, nn.ConvTranspose2d):
            inp = get_matmul_input_for_convtranspose2d(self.layer, inp)

        if isinstance(self.layer, nn.Conv3d):
            # adapted from https://discuss.pytorch.org/t/manual-implementation-of-unrolled-3d-convolutions/91021
            assert (
                self.layer.groups == 1
            )  # depthwise/groupwise are not supported currently
            assert all(dilation == 1 for dilation in self.layer.dilation)

            # inp is assumed to be (N, C_in, H, W, D)
            padding = get_numerical_padding(self.layer)
            if isinstance(padding, int):
                padding = (padding, padding, padding)
            if not all(item == 0 for item in padding):
                inp = F.pad(
                    inp,
                    pad=(
                        padding[2],
                        padding[2],
                        padding[1],
                        padding[1],
                        padding[0],
                        padding[0],
                    ),
                    mode="constant",
                    value=0,
                )
            krn_size = self.layer.kernel_size
            stride = self.layer.stride
            inp = (
                inp.unfold(2, krn_size[0], stride[0])
                .unfold(3, krn_size[1], stride[1])
                .unfold(4, krn_size[2], stride[2])
            )  # inp.shape = (N, C_in, ..patches... , krn_size[0], krn_size[1], krn_size[2])
            inp = inp.reshape(
                inp.shape[0], inp.shape[1], -1, krn_size[0] * krn_size[1] * krn_size[2]
            )  # inp.shape = (N, C_in, num_patches, krn_size[0] * krn_size[1] * krn_size[2])
            inp = inp.permute(
                [0, 2, 1, 3]
            )  # inp.shape = (N, num_patches, C_in, krn_size[0] * krn_size[1] * krn_size[2])
            inp = inp.reshape(
                inp.shape[0] * inp.shape[1], inp.shape[2] * inp.shape[3]
            ).T  # inp.shape =(C_in * krn_size[0] * krn_size[1] * krn_size[2], N * num_patches)

        assert self.H is not None
        self.nsamples += tmp
        inp = inp.double()
        self.H += inp.matmul(inp.t()).to(device=self.H.device, dtype=self.H.dtype)

    def fasterquant(
        self,
        blocksize=128,
        percdamp=0.01,
        groupsize=-1,
        actorder=False,
        static_groups=False,
        verbose=False,
        actorder_precision=None,
    ):
        W = self.layer.weight.data.clone()
        if isinstance(self.layer, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            W = W.flatten(1)  # reshaped to matrix (OUT_channels x the_rest)
            if self.quantizer.sensitivity is not None:
                self.quantizer.sensitivity = self.quantizer.sensitivity.flatten(1)
        elif isinstance(self.layer, nn.ConvTranspose2d):
            W = convtranspose2d_weights_to_conv2d_weights(self.layer, W)
            conv2d_shape = W.shape
            W = W.flatten(1)  # reshaped to matrix (OUT_channels x the_rest)
            if self.quantizer.sensitivity is not None:
                self.quantizer.sensitivity = convtranspose2d_weights_to_conv2d_weights(
                    self.layer, self.quantizer.sensitivity
                )
                self.quantizer.sensitivity = self.quantizer.sensitivity.flatten(1)

        W = W.float()
        tick = time.time()
        if not self.quantizer.ready():
            self.quantizer.find_params(W, weight=True)

        H = self.H
        del self.H
        assert isinstance(H, torch.Tensor)
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        if groupsize != -1 and self.quantizer.mse in {"mse_for_gptq", "smse_for_gptq"}:
            raise ValueError(
                "GPTQ-adjusted MSE currently does not support groupsize != -1"
            )

        if static_groups:
            import copy

            groups = []
            for i in range(0, self.columns, groupsize):
                quantizer = copy.deepcopy(self.quantizer)
                quantizer.find_params(W[:, i : (i + groupsize)], weight=True)
                groups.append(quantizer)

        perm = None
        invperm = None
        if actorder:
            diag_H = torch.diag(H)
            if actorder_precision is not None:
                # Bucket the Hessian diagonal to a relative precision grid
                # before sorting so that differences smaller than
                # max(diag(H)) * actorder_precision are treated as noise, and
                # sort stably so near-tied columns keep their natural index
                # order. This reduces the sensitivity of the actorder
                # permutation to numerical perturbations across batch
                # sizes/devices without guaranteeing identical permutations
                # (see _bucket_actorder_diag). The bucket size is measured on
                # the original (pre-patch) diagonal: dead columns were set to
                # exactly 1 before sorting, and those synthetic values must
                # not dominate the grid and collapse live columns that differ
                # well beyond the requested relative precision.
                diag_H = _bucket_actorder_diag(
                    diag_H, actorder_precision, scale_ref=diag_H[~dead]
                )
                perm = torch.argsort(diag_H, descending=True, stable=True)
            else:
                perm = torch.argsort(diag_H, descending=True)
            W = W[:, perm]
            H = H[perm][:, perm]
            invperm = torch.argsort(perm)

        Losses = torch.zeros_like(W)
        Q = torch.zeros_like(W)

        H = H.double()
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        H = torch.linalg.cholesky(H)
        assert isinstance(H, torch.Tensor)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True).float()
        Hinv = H

        self.quantizer.update(W, Hinv, perm)

        assert isinstance(Hinv, torch.Tensor)
        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if groupsize != -1:
                    if not static_groups:
                        if (i1 + i) % groupsize == 0:
                            self.quantizer.find_params(
                                W[:, (i1 + i) : (i1 + i + groupsize)], weight=True
                            )
                    else:
                        idx: torch.Tensor | int = i1 + i
                        if actorder:
                            idx = perm[idx]  # type: ignore[index]
                        self.quantizer = groups[idx // groupsize]

                q = quantize(
                    w.unsqueeze(1),
                    self.quantizer.scale,
                    self.quantizer.zero,
                    self.quantizer.maxq,
                ).flatten()
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d**2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if verbose:
            print("time %.2f" % (time.time() - tick))
            print("error", torch.sum(Losses).item())

        if actorder:
            Q = Q[:, invperm]

        if isinstance(self.layer, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            if groupsize == -1:  # TODO support groupsize != -1
                Q[:, dead] = quantize(
                    self.layer.weight.flatten(1)[:, dead],
                    self.quantizer.scale,
                    self.quantizer.zero,
                    self.quantizer.maxq,
                )
        elif isinstance(self.layer, nn.ConvTranspose2d):
            if groupsize == -1:  # TODO support groupsize != -1
                Q[:, dead] = quantize(
                    convtranspose2d_weights_to_conv2d_weights(
                        self.layer, self.layer.weight.data
                    ).flatten(1)[:, dead],
                    self.quantizer.scale,
                    self.quantizer.zero,
                    self.quantizer.maxq,
                )
        else:
            if groupsize == -1:  # TODO support groupsize != -1
                Q[:, dead] = quantize(
                    self.layer.weight[:, dead],
                    self.quantizer.scale,
                    self.quantizer.zero,
                    self.quantizer.maxq,
                )

        assert (
            groupsize == -1 or torch.sum(dead) == 0
        )  # TODO `dead` elements should be RTN quantized for groupwise

        if isinstance(self.layer, nn.ConvTranspose2d):
            Q_conv2d = Q.reshape(conv2d_shape).to(self.layer.weight.data.dtype)
            self.layer.weight.data = conv2d_weights_to_convtranspose2d_weights(
                self.layer, Q_conv2d
            )
        else:
            self.layer.weight.data = Q.reshape(self.layer.weight.shape).to(
                self.layer.weight.data.dtype
            )

    def free(self):
        self.H = None
        self.Losses = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
