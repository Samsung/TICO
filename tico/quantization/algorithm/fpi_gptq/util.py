# Copyright IST-DASLab. 2025. (commit: 2d65066). GitHub repository.
# Retrieved from https://github.com/IST-DASLab/gptq. Licensed under the
# Apache License 2.0.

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

# https://github.com/IST-DASLab/gptq/blob/2d65066/quant.py

import torch


def quantize(x, scale, zero, maxq):
    if maxq < 0:
        return (x > scale / 2).float() * scale + (x < zero / 2).float() * zero
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return scale * (q - zero)


def iterate_GPTQ(scale, zero, maxq, W, Hinv, max_num_of_iters=50):

    cur_weights = W.clone()
    mults = torch.pow(torch.diag(Hinv), -1)
    Hinv_U = torch.triu(Hinv, diagonal=1)

    init_weights = W.clone()
    for _ in range(max_num_of_iters):
        cur_Q = quantize(cur_weights, scale, zero, maxq)

        d_W = torch.mul((cur_weights - cur_Q), mults)
        cur_weights = init_weights - torch.matmul(d_W, Hinv_U)
        del d_W, cur_Q
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del init_weights

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cur_Q = quantize(cur_weights, scale, zero, maxq)

    return cur_Q, cur_weights


def iterate_GPTQ_batched(
    scale_all,
    zero_all,
    maxq,
    W,
    Hinv,
    max_num_of_iters=50,
    chunk_size=64,
):
    """Batched version of :func:`iterate_GPTQ` for grid-search parallelisation.

    Runs ``iterate_GPTQ`` for *many* (scale, zero) grid points simultaneously,
    exploiting the fact that ``W`` and ``Hinv`` are shared across all grid
    points — only ``scale`` and ``zero`` differ.

    The grid dimension is processed in chunks of ``chunk_size`` to bound peak
    memory (roughly ``chunk_size * rows * cols * 2`` float tensors of live
    temporaries per chunk).  Within each chunk the iteration loop uses batched
    matmuls (``[chunk, rows, cols] @ [cols, cols]``) which PyTorch broadcasts
    over the batch dimension, keeping the GPU saturated.  Results are
    numerically equivalent to running :func:`iterate_GPTQ` per grid point but
    not bit-exact (batched and 2-D matmul kernels may differ).

    Args:
        scale_all:   ``[n_grid, channels, 1]`` per-grid-point scales.
        zero_all:    ``[n_grid, channels, 1]`` per-grid-point zeros.
        maxq:        Maximum quantized value (scalar).
        W:           ``[channels, columns]`` shared weight matrix.
        Hinv:        ``[columns, columns]`` shared inverse Hessian.
        max_num_of_iters: Number of GPTQ correction iterations.
        chunk_size:  Number of grid points to process simultaneously.

    Returns:
        ``(cur_Q, pre_Q)`` where both have shape
        ``[n_grid, channels, columns]``: the final quantization of each
        grid point's iterated weights, and those weights themselves.  Note
        that the returned tensors span the whole grid: peak memory is
        O(n_grid * rows * cols) regardless of ``chunk_size``.  Callers that
        only need a per-grid-point reduction should slice the grid and call
        this per chunk so the results can be consumed and freed chunk by
        chunk.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1. got {chunk_size}")

    n_grid = scale_all.shape[0]

    # Precompute shared quantities once (identical for every grid point).
    mults = torch.pow(torch.diag(Hinv), -1)  # [columns]
    Hinv_U = torch.triu(Hinv, diagonal=1)  # [columns, columns]

    results_Q = []
    results_W = []

    for s in range(0, n_grid, chunk_size):
        e = min(s + chunk_size, n_grid)
        sc = scale_all[s:e]  # [chunk, channels, 1]
        zo = zero_all[s:e]  # [chunk, channels, 1]
        k = e - s

        # Expand the shared weights to [chunk, channels, columns].
        cur_weights = W.unsqueeze(0).expand(k, -1, -1).clone()
        init_weights = W.unsqueeze(0).expand(k, -1, -1).clone()

        for _ in range(max_num_of_iters):
            # quantize broadcasts scale/zero over [chunk, channels, columns]
            cur_Q = quantize(cur_weights, sc, zo, maxq)

            # d_W: [chunk, channels, columns]  (mults broadcasts on last dim)
            d_W = torch.mul((cur_weights - cur_Q), mults)

            # Batched matmul: [chunk, ch, cols] @ [cols, cols] -> [chunk, ch, cols]
            cur_weights = init_weights - torch.matmul(d_W, Hinv_U)
            del d_W, cur_Q
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Final quantization of the converged weights.
        cur_Q = quantize(cur_weights, sc, zo, maxq)

        results_Q.append(cur_Q)
        results_W.append(cur_weights)

        del init_weights, sc, zo
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return torch.cat(results_Q, dim=0), torch.cat(results_W, dim=0)
