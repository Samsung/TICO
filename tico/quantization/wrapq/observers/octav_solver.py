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
from typing import Optional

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
    return _solve_octav_mass(
        edges,
        count.to(torch.float64),
        sums,
        zero_count.to(torch.float64),
        qmin=qmin,
        qmax=qmax,
        symmetric=symmetric,
        max_iters=max_iters,
        tolerance=tolerance,
    )


@torch.no_grad()
def solve_weighted_octav(
    edges: torch.Tensor,
    mass: torch.Tensor,
    sums: torch.Tensor,
    zero_mass: torch.Tensor,
    *,
    qmin: int,
    qmax: int,
    symmetric: bool,
    max_iters: int = 100,
    tolerance: float = 1e-6,
    nonzero_mass: Optional[torch.Tensor] = None,
    accumulation_count: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve OCTAV with real nonnegative masses and actual weighted first moments.

    Unlike ``solve_octav``, no integer conversion is permitted. Solver masses
    are rescaled together after conditional means are formed, preserving the
    objective while avoiding overflow/underflow in the coupled linear system.
    Zero total mass has no weighted objective and must be handled by the caller.
    When supplied, ``nonzero_mass`` is authoritative: total ``mass`` must be
    constructed from it plus ``zero_mass`` in the zero bin. Optional int64
    ``accumulation_count`` bounds FP64 reduction roundoff for each bin.
    Standalone atom inputs default to one accumulation term per bin.
    """
    if (
        edges.ndim != 1
        or mass.ndim != 1
        or sums.shape != mass.shape
        or edges.numel() != mass.numel() + 1
        or zero_mass.numel() != 1
    ):
        raise ValueError(
            "Weighted OCTAV histogram shapes must be edges[N+1], mass[N], sums[N], zero_mass[1]."
        )
    if any(t.dtype != torch.float64 for t in (edges, mass, sums, zero_mass)):
        raise TypeError("Weighted OCTAV histogram data must use float64.")
    if not (edges.device == mass.device == sums.device == zero_mass.device):
        raise ValueError("Weighted OCTAV histogram tensors must share a device.")
    if not all(bool(torch.isfinite(t).all()) for t in (edges, mass, sums, zero_mass)):
        raise ValueError("Weighted OCTAV requires finite histogram data.")
    if (
        not bool((edges[1:] >= edges[:-1]).all())
        or not bool((mass >= 0).all())
        or float(zero_mass) < 0
    ):
        raise ValueError(
            "Weighted OCTAV requires ordered edges and nonnegative masses."
        )
    if bool(((mass == 0) & (sums != 0)).any()):
        raise ValueError("Weighted OCTAV empty bins must have zero weighted sum.")
    if (
        qmax <= 0
        or qmin >= qmax
        or max_iters < 1
        or not math.isfinite(tolerance)
        or not 0 < tolerance < 1
    ):
        raise ValueError(
            "Weighted OCTAV requires a valid integer grid and positive iteration policy."
        )
    if not bool((mass > 0).any()):
        raise ValueError("Weighted OCTAV histogram has no positive mass.")
    counts = mass.clone() if nonzero_mass is None else nonzero_mass
    if nonzero_mass is not None:
        if (
            nonzero_mass.dtype != torch.float64
            or nonzero_mass.device != mass.device
            or nonzero_mass.shape != mass.shape
        ):
            raise ValueError(
                "Weighted OCTAV nonzero mass must match histogram mass shape, dtype and device."
            )
        if not bool(torch.isfinite(nonzero_mass).all() & (nonzero_mass >= 0).all()):
            raise ValueError("Weighted OCTAV requires finite nonnegative nonzero mass.")
    if float(zero_mass):
        if not bool(edges[0] <= 0 <= edges[-1]):
            raise ValueError(
                "Weighted OCTAV exact-zero mass requires a histogram range containing zero."
            )
        index = torch.bucketize(edges.new_zeros(()), edges[1:-1], right=True)
        # Explicit nonzero mass avoids catastrophic cancellation when exact
        # zeros carry much more weight than nearby nonzero activations.
        if nonzero_mass is None:
            if zero_mass > mass[index]:
                raise ValueError(
                    "Weighted OCTAV zero mass exceeds its histogram bin mass."
                )
            counts[index] = mass[index] - zero_mass
        else:
            expected = nonzero_mass.clone()
            expected[index] += zero_mass
            if not torch.equal(expected, mass):
                raise ValueError(
                    "Weighted OCTAV total, nonzero and exact-zero masses are inconsistent."
                )
    elif nonzero_mass is not None and not bool(torch.equal(nonzero_mass, mass)):
        raise ValueError("Weighted OCTAV total and nonzero masses are inconsistent.")
    if bool(((counts == 0) & (sums != 0)).any()):
        raise ValueError(
            "Weighted OCTAV nonzero weighted sum requires nonzero mass; exact-zero cancellation needs explicit nonzero_mass."
        )
    occupied = counts > 0
    means = sums[occupied] / counts[occupied]
    lower, upper = edges[:-1][occupied], edges[1:][occupied]
    if accumulation_count is not None:
        if (
            accumulation_count.dtype != torch.int64
            or accumulation_count.device != mass.device
            or accumulation_count.shape != mass.shape
            or not bool((accumulation_count >= 0).all())
            or not bool((accumulation_count[occupied] > 0).all())
        ):
            raise ValueError(
                "Weighted OCTAV accumulation counts must be nonnegative int64 bin counts, positive for occupied bins."
            )
        terms = accumulation_count[occupied].double()
    else:
        terms = torch.ones_like(means)
    # Each zero-split bin has same-sign terms. Standard sequential FP64 sum
    # bounds gamma_n=n*eps/(1-n*eps) therefore apply without cancellation.
    # gamma_(3n+4) conservatively covers weighted products, the moment and
    # mass reductions, division, and edge arithmetic when bounding their ratio.
    rounding = (3 * terms + 4) * torch.finfo(torch.float64).eps
    if bool((rounding >= 1).any()):
        raise RuntimeError(
            "Weighted OCTAV accumulation length exceeds float64 validation capacity."
        )
    slack = torch.maximum(lower.abs(), upper.abs()) * (rounding / (1 - rounding))
    if not bool(
        (
            torch.isfinite(means) & (means >= lower - slack) & (means <= upper + slack)
        ).all()
    ):
        raise ValueError(
            "Weighted OCTAV weighted conditional means are outside their histogram bins."
        )
    return _solve_octav_mass(
        edges,
        mass,
        sums,
        zero_mass,
        qmin=qmin,
        qmax=qmax,
        symmetric=symmetric,
        max_iters=max_iters,
        tolerance=tolerance,
        normalize_mass=True,
        nonzero_mass=counts,
    )


def _solve_octav_mass(
    edges,
    mass,
    sums,
    zero_mass,
    *,
    qmin,
    qmax,
    symmetric,
    max_iters,
    tolerance,
    normalize_mass=False,
    nonzero_mass=None,
):
    counts = mass.clone() if nonzero_mass is None else nonzero_mass.clone()
    if not bool((mass > 0).any()):
        raise ValueError("OCTAV histogram has no samples.")
    if float(zero_mass) and nonzero_mass is None:
        # Same left-inclusive edge rule as collection, including the final bin.
        zi = torch.bucketize(edges.new_zeros(()), edges[1:-1], right=True)
        counts[zi] -= zero_mass
        if counts[zi] < 0:
            raise ValueError("OCTAV zero mass exceeds its histogram bin count.")
    occupied = counts > 0
    if not bool(occupied.any()):
        return sums.new_zeros(()), sums.new_zeros(())
    values = sums[occupied] / counts[occupied]
    counts = counts[occupied]
    if normalize_mass:
        # Symmetric OCTAV excludes exact-zero rounding noise entirely; even
        # enormous zero mass must not erase the meaningful nonzero objective.
        scale = float(counts.max())
        if not symmetric:
            scale = max(scale, float(zero_mass))
        normalized = counts / scale
        normalized_zero = (
            zero_mass / scale if not symmetric else zero_mass.new_zeros(())
        )
        if bool(((counts > 0) & (normalized == 0)).any()) or (
            not symmetric and float(zero_mass) > 0 and float(normalized_zero) == 0
        ):
            raise RuntimeError(
                "Weighted OCTAV mass dynamic range exceeds float64 solver capacity."
            )
        counts, zero_mass = normalized, normalized_zero
    norm = float(values.abs().max())
    if not math.isfinite(norm) or norm == 0:
        raise RuntimeError(
            "OCTAV histogram has nonzero mass with invalid conditional means; increase num_bins."
        )
    values = values / norm
    if bool((values == values[0]).all()) and (symmetric or not float(zero_mass)):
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
    if not symmetric and float(zero_mass):
        values = torch.cat((values, values.new_zeros(1)))
        counts = torch.cat((counts, counts.new_tensor([float(zero_mass)])))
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
