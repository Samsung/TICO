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

"""Pure FP64 OCTAV calculations; no observer lifecycle or qparam installation.

Each occupied bin is an atom at its actual conditional mean. Exact zeros are
removed before forming these atoms, and restored separately for the asymmetric
noise model. Thresholds inside a bin classify its entire nonzero atom. This is a
histogram approximation, not optimization of empirical round/clamp MSE.
"""

import math

import torch


def _symmetric(values, counts, *, qmin, qmax, max_iters, tolerance):
    # The installed symmetric grid has delta=c/qmax and lower=qmin*delta.
    # Thus its negative clipping extent is k*c, k=-qmin/qmax (not always c).
    factors = torch.where(
        values < 0, torch.full_like(values, -qmin / qmax), torch.ones_like(values)
    )
    magnitudes = values.abs()
    useful = factors > 0
    if not bool(useful.any()):
        # Unsigned symmetric grids cannot represent any negative value. Their
        # error is constant in c; choose the smallest useful zero-anchored range.
        return 0.0, 0.0
    high = float((magnitudes[useful] / factors[useful]).max())
    low = 0.0
    current = high
    noise = 1.0 / (12.0 * qmax * qmax)
    for _ in range(max_iters):
        outside = useful & (magnitudes > factors * current)
        inside = useful & ~outside
        denominator = (counts[outside] * factors[outside].square()).sum()
        denominator += counts[inside].sum() * noise
        numerator = (counts[outside] * factors[outside] * magnitudes[outside]).sum()
        residual = current * float(denominator) - float(numerator)
        if residual > 0:
            high = current
        else:
            low = current
        if high - low <= tolerance:
            c = (high + low) / 2
            # Bounds carry the symmetric radius; AffineObserverBase derives
            # delta from max(abs(lower),abs(upper)), not from the extra slot.
            return -c, c
        proposal = float(numerator / denominator) if denominator > 0 else math.nan
        # Safeguard Newton's fixed-point step by bisection. In particular, atom
        # boundaries can make unsafeguarded OCTAV oscillate c -> 0 -> c.
        margin = 0.1 * (high - low)
        current = (
            proposal
            if math.isfinite(proposal) and low + margin < proposal < high - margin
            else (low + high) / 2
        )
    raise RuntimeError("OCTAV symmetric solver did not converge within max_iters.")


def _asymmetric(values, counts, *, qmin, qmax, max_iters, tolerance):
    minimum = min(0.0, float(values.min()))
    maximum = max(0.0, float(values.max()))
    coefficient = 1.0 / (12.0 * (qmax - qmin) ** 2)
    a, b = minimum, maximum

    def system(lower, upper):
        below, above = values < lower, values > upper
        nlo, nhi = counts[below].sum(), counts[above].sum()
        lam = counts[~(below | above)].sum() * coefficient
        slo = (counts[below] * values[below]).sum()
        shi = (counts[above] * values[above]).sum()
        matrix = torch.stack((nlo + lam, -lam, -lam, nhi + lam)).reshape(2, 2)
        return matrix, torch.stack((slo, shi))

    def coordinate(lower, upper, axis):
        lo, hi = (minimum, 0.0) if axis == 0 else (0.0, maximum)
        if lo == hi:
            return lo
        # Every coordinate residual is monotone, with upward jumps at atoms.
        # Roots inside jumps are resolved by the same bracket limit, rather
        # than selecting a different side depending on iteration parity.
        for _ in range(max_iters):
            mid = (lo + hi) / 2
            point = (mid, upper) if axis == 0 else (lower, mid)
            matrix, rhs = system(*point)
            residual = float(
                matrix[axis, 0] * point[0] + matrix[axis, 1] * point[1] - rhs[axis]
            )
            if residual > 0:
                hi = mid
            else:
                lo = mid
            if hi - lo <= tolerance:
                return (lo + hi) / 2
        raise RuntimeError(
            "OCTAV asymmetric coordinate solver did not converge within max_iters."
        )

    for _ in range(max_iters):
        matrix, rhs = system(a, b)
        # This is the two-variable OCTAV extension: solve the full coupled
        # system. A singular/rank-deficient active set has no unique Newton
        # solution; coordinate brackets still give a deterministic valid root.
        determinant = float(torch.linalg.det(matrix))
        matrix_scale = float(matrix.abs().max())
        if (
            determinant
            > torch.finfo(torch.float64).eps * matrix_scale * matrix_scale * 16
        ):
            proposal = torch.linalg.solve(matrix, rhs)
            pa = min(0.0, max(minimum, float(proposal[0])))
            pb = max(0.0, min(maximum, float(proposal[1])))
            next_matrix, _ = system(pa, pb)
            # A fixed active set admits its exact 2x2 solution immediately.
            if torch.equal(next_matrix, matrix) and bool(
                torch.isfinite(proposal).all()
            ):
                if pa == float(proposal[0]) and pb == float(proposal[1]):
                    return pa, pb
        next_a = coordinate(a, b, 0)
        next_b = coordinate(next_a, b, 1)
        if max(abs(next_a - a), abs(next_b - b)) <= tolerance:
            return next_a, next_b
        a, b = next_a, next_b
    raise RuntimeError("OCTAV asymmetric solver did not converge within max_iters.")


@torch.no_grad()
def solve_octav(
    edges: torch.Tensor,
    count: torch.Tensor,
    sums: torch.Tensor,
    zero_count: torch.Tensor,
    *,
    qmin: int,
    qmax: int,
    symmetric: bool,
    max_iters: int = 100,
    tolerance: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one channel's clipping bounds without modifying any input.

    Count includes exact zeros; ``zero_count`` is their separate mass. Zero is
    exactly representable and does not receive symmetric rounding noise.
    Normalization keeps finite large/small inputs out of squared arithmetic.
    All iteration tolerances are relative to the largest absolute bin mean.
    """
    if (
        edges.ndim != 1
        or count.ndim != 1
        or sums.shape != count.shape
        or edges.numel() != count.numel() + 1
    ):
        raise ValueError(
            "OCTAV histogram shapes must be edges[N+1], count[N], sums[N]."
        )
    if count.dtype != torch.int64 or zero_count.dtype != torch.int64:
        raise TypeError("OCTAV counts and zero mass must use int64.")
    if not (edges.device == count.device == sums.device == zero_count.device):
        raise ValueError("OCTAV histogram tensors must share a device.")
    if bool(((count == 0) & (sums != 0)).any()):
        raise ValueError("OCTAV empty bins must have zero sum.")
    if edges.dtype != torch.float64 or sums.dtype != torch.float64:
        raise TypeError("OCTAV edges and sums must use float64.")
    if not bool(torch.isfinite(edges).all() & torch.isfinite(sums).all()) or not bool(
        (edges[1:] >= edges[:-1]).all()
    ):
        raise ValueError("OCTAV requires finite, ordered histogram data.")
    if (
        qmax <= 0
        or qmin >= qmax
        or max_iters < 1
        or not math.isfinite(tolerance)
        or not 0 < tolerance < 1
    ):
        raise ValueError(
            "OCTAV requires a valid integer grid and positive iteration policy."
        )
    if (
        not bool((count >= 0).all())
        or zero_count.numel() != 1
        or not 0 <= int(zero_count) <= int(count.sum())
    ):
        raise ValueError("OCTAV histogram counts/zero mass are invalid.")
    counts = count.to(torch.float64).clone()
    if not bool((counts > 0).any()):
        raise ValueError("OCTAV histogram has no samples.")
    if int(zero_count):
        # Same left-inclusive edge rule as collection, including the final bin.
        zi = torch.bucketize(edges.new_zeros(()), edges[1:-1], right=True)
        counts[zi] -= zero_count
        if counts[zi] < 0:
            raise ValueError("OCTAV zero mass exceeds its histogram bin count.")
    occupied = counts > 0
    if not bool(occupied.any()):
        return sums.new_zeros(()), sums.new_zeros(())
    values = sums[occupied] / counts[occupied]
    counts = counts[occupied]
    norm = float(values.abs().max())
    if not math.isfinite(norm) or norm == 0:
        raise RuntimeError(
            "OCTAV histogram has nonzero mass with invalid conditional means; increase num_bins."
        )
    values = values / norm
    if bool((values == values[0]).all()) and (symmetric or not int(zero_count)):
        # A single nonzero atom has its derivative root at the clipping
        # boundary. Resolve it exactly, independently of iteration parity.
        value = float(values[0])
        if symmetric:
            factor = 1.0 if value > 0 else -qmin / qmax
            radius = abs(value) / factor if factor > 0 else 0.0
            return sums.new_tensor(-radius * norm), sums.new_tensor(radius * norm)
        return sums.new_tensor(min(0.0, value) * norm), sums.new_tensor(
            max(0.0, value) * norm
        )
    if not symmetric and int(zero_count):
        values = torch.cat((values, values.new_zeros(1)))
        counts = torch.cat((counts, counts.new_tensor([int(zero_count)])))
    if symmetric:
        lower, upper = _symmetric(
            values,
            counts,
            qmin=qmin,
            qmax=qmax,
            max_iters=max_iters,
            tolerance=tolerance,
        )
    else:
        lower, upper = _asymmetric(
            values,
            counts,
            qmin=qmin,
            qmax=qmax,
            max_iters=max_iters,
            tolerance=tolerance,
        )
    result = sums.new_tensor([lower, upper]) * norm
    if (
        not bool(torch.isfinite(result).all())
        or not bool(result[0] <= result[1])
        or not bool(result[0] <= 0 <= result[1])
    ):
        raise RuntimeError("OCTAV solver returned invalid clipping bounds.")
    return result[0], result[1]
