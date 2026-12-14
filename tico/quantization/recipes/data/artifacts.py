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

"""
Content-addressed calibration-set artifacts for recipe data builders.

A calibration artifact persists a complete calibration input set together with
the SHA-256 digests of its samples (in order) and the dataset provenance, so a
cached set can only be replayed when it is exactly the set that was saved.

The set composition and order are semantic, not incidental: dataset-wide
observers accumulate FP64 statistics summed over the whole calibration set and
freeze their qparam grid at the last delivered batch. A replay that is
truncated, reordered, or silently repaired can therefore select a different
clipping grid while looking "identical". This module never repairs a mismatched
artifact: every inconsistency raises :class:`CalibrationArtifactError`.

This module is builder-layer only. No recipe config keys exist yet; wiring the
artifact into a calibration stage is a follow-up change.
"""

from __future__ import annotations

import hashlib
import os
import shlex
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

CALIBRATION_ARTIFACT_FORMAT_VERSION = 1

_PAYLOAD_KEYS = (
    "format_version",
    "n_samples",
    "digests",
    "provenance",
    "builder_options",
    "samples",
)


class CalibrationArtifactError(ValueError):
    """Report an invalid or inconsistent calibration artifact."""


@dataclass(frozen=True)
class CalibrationArtifact:
    """Describe a saved calibration artifact without holding its samples."""

    path: str
    n_samples: int
    sample_digests: tuple[str, ...]
    combined_digest: str
    provenance: tuple[Mapping[str, Any], ...]
    builder_options: Mapping[str, Any]

    def describe(self) -> str:
        """Return a compact one-line description of the artifact."""
        source = ""
        if self.provenance:
            first = self.provenance[0]
            canonical_id = first.get("canonical_id")
            if canonical_id is not None:
                source = f", source={canonical_id}"
        return (
            f"calibration artifact: n_samples={self.n_samples}, "
            f"combined_digest={self.combined_digest[:12]}{source}, "
            f"path={self.path}"
        )


def _describe_key_path(key_path: Sequence[Any]) -> str:
    """Render a sample key path such as ``[2]['input_ids']`` for errors."""
    if not key_path:
        return "<root>"
    parts = [
        f"[{part!r}]" if isinstance(part, str) else f"[{part}]" for part in key_path
    ]
    return "".join(parts)


def _validate_artifact_key(key: Any, *, where: str) -> None:
    """
    Reject a mapping key that ``torch.load(..., weights_only=True)`` would
    refuse, so a payload is never saved that could not be loaded back.

    Tuple keys are allowed, but their elements are validated recursively so a
    non-loadable object cannot hide inside an otherwise loadable tuple key.
    """
    if isinstance(key, tuple):
        for element in key:
            _validate_artifact_key(element, where=f"{where} (inside a tuple key)")
        return
    # bool must be tested through int: bool is a subclass of int.
    if not isinstance(key, (str, int, float, type(None))):
        raise CalibrationArtifactError(
            f"Unsupported artifact key type {type(key).__name__} at {where}. "
            "Keys, and every element of a tuple key, must round-trip through "
            "torch.load(..., weights_only=True)."
        )


def _tensor_digest_bytes(tensor: torch.Tensor) -> bytes:
    """
    Return the raw byte content of a canonical CPU tensor.

    The tensor must already be canonicalized (``detach().cpu().contiguous()``).
    The bytes are read through a ``uint8`` reinterpretation of the flattened
    tensor, so every dtype — including ``bfloat16`` and ``float16`` —
    contributes its exact raw bytes without any ``float()`` re-casting (a
    direct ``.numpy()`` on the original tensor would fail for those dtypes,
    but works fine on the ``uint8`` view).
    """
    flat = tensor.flatten()
    return flat.view(torch.uint8).numpy().tobytes()


def _digest_value(
    value: Any,
    *,
    sample_index: int | None,
    key_path: tuple[Any, ...],
) -> str:
    """Compute the structural digest of one sample value."""
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        hasher = hashlib.sha256()
        hasher.update(f"tensor:{tensor.dtype}:{list(tensor.shape)}:".encode("utf-8"))
        hasher.update(_tensor_digest_bytes(tensor))
        return hasher.hexdigest()
    # bool must be tested before int: bool is a subclass of int.
    if isinstance(value, bool):
        return f"bool:{value}"
    if isinstance(value, int):
        return f"int:{value}"
    if isinstance(value, float):
        return f"float:{value!r}"
    if isinstance(value, str):
        return f"str:{value!r}"
    if value is None:
        return "none:"
    if isinstance(value, Mapping):
        keys = sorted(value.keys(), key=lambda key: (type(key).__name__, repr(key)))
        parts = [
            f"{key!r}="
            + _digest_value(
                value[key], sample_index=sample_index, key_path=(*key_path, key)
            )
            for key in keys
        ]
        return "map{" + ",".join(parts) + "}"
    if isinstance(value, (list, tuple)):
        kind = "list" if isinstance(value, list) else "tuple"
        parts = [
            _digest_value(item, sample_index=sample_index, key_path=(*key_path, index))
            for index, item in enumerate(value)
        ]
        return f"{kind}[" + ",".join(parts) + "]"
    where = (
        f" at sample index {sample_index}, key path {_describe_key_path(key_path)}"
        if sample_index is not None
        else f" at key path {_describe_key_path(key_path)}"
    )
    raise CalibrationArtifactError(
        f"Unsupported calibration sample value type {type(value).__name__}"
        f"{where}. Supported types: torch.Tensor, dict/Mapping, list, tuple, "
        "bool, int, float, str, and None."
    )


def _sample_kind(sample: Any, *, sample_index: int | None) -> str:
    """Classify one sample as ``tensor`` or ``mapping``."""
    if isinstance(sample, torch.Tensor):
        return "tensor"
    if isinstance(sample, Mapping):
        return "mapping"
    where = f" (sample index {sample_index})" if sample_index is not None else ""
    raise CalibrationArtifactError(
        f"Unsupported calibration sample type {type(sample).__name__}{where}. "
        "Each sample must be a torch.Tensor or a Mapping."
    )


def _check_tensor_finite(
    tensor: torch.Tensor,
    *,
    sample_index: int,
    key_path: tuple[Any, ...],
) -> None:
    """Reject non-finite float tensors before they are persisted."""
    if tensor.is_floating_point() or tensor.is_complex():
        if not bool(torch.isfinite(tensor).all()):
            raise CalibrationArtifactError(
                "Calibration sample contains a non-finite (NaN or Inf) tensor "
                f"at sample index {sample_index}, key path "
                f"{_describe_key_path(key_path)}."
            )


def _check_value_finite(
    value: Any,
    *,
    sample_index: int,
    key_path: tuple[Any, ...],
) -> None:
    """
    Reject non-finite float tensors anywhere inside a sample value.

    Scoping: only tensor values are checked. A python ``float("nan")`` scalar
    is accepted and digested deterministically (``float:nan``), so it cannot
    corrupt an artifact's identity.
    """
    if isinstance(value, torch.Tensor):
        _check_tensor_finite(value, sample_index=sample_index, key_path=key_path)
        return
    if isinstance(value, Mapping):
        for key in value.keys():
            _check_value_finite(
                value[key], sample_index=sample_index, key_path=(*key_path, key)
            )
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_value_finite(
                item, sample_index=sample_index, key_path=(*key_path, index)
            )


def _canonicalize_value(
    value: Any,
    *,
    sample_index: int,
    key_path: tuple[Any, ...],
) -> Any:
    """
    Return a canonical CPU copy of one sample value.

    Tensors are detached, moved to CPU, and given a tight contiguous storage so
    that ``torch.save`` never serializes a borrowed view storage. Non-finite
    float tensors are rejected here.
    """
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
        tensor = tensor.clone(memory_format=torch.contiguous_format)
        _check_tensor_finite(tensor, sample_index=sample_index, key_path=key_path)
        return tensor
    if isinstance(value, Mapping):
        canon: dict[Any, Any] = {}
        for key in value.keys():
            _validate_artifact_key(
                key,
                where=(
                    f"sample index {sample_index}, key path "
                    f"{_describe_key_path(key_path)}"
                ),
            )
            canon[key] = _canonicalize_value(
                value[key], sample_index=sample_index, key_path=(*key_path, key)
            )
        return canon
    if isinstance(value, list):
        return [
            _canonicalize_value(
                item, sample_index=sample_index, key_path=(*key_path, index)
            )
            for index, item in enumerate(value)
        ]
    if isinstance(value, tuple):
        return tuple(
            _canonicalize_value(
                item, sample_index=sample_index, key_path=(*key_path, index)
            )
            for index, item in enumerate(value)
        )
    return value


def calibration_sample_digest(sample: Any) -> str:
    """
    Compute the deterministic SHA-256 digest of one calibration sample.

    The digest is platform-independent and covers the sample structure
    recursively: tensors contribute dtype, shape, and raw bytes; mappings
    contribute their keys and per-key digests in sorted key order; sequences
    contribute element digests in order (including the container type);
    scalars contribute ``type:value``. The caller's sample order is never
    altered by this function.
    """
    _sample_kind(sample, sample_index=None)
    return _digest_value(sample, sample_index=None, key_path=())


def _combined_digest(digests: Sequence[str]) -> str:
    """Combine ordered per-sample digests into one artifact digest."""
    hasher = hashlib.sha256()
    for digest in digests:
        hasher.update(digest.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _validate_metadata_value(value: Any, *, where: str) -> None:
    """
    Reject metadata values that ``torch.load(..., weights_only=True)`` would
    refuse at load time, so an artifact is never saved that could not be
    loaded back.
    """
    if value is None or isinstance(value, (torch.Tensor, bool, int, float, str)):
        return
    if isinstance(value, Mapping):
        for key in value.keys():
            _validate_artifact_key(key, where=f"{where} key {key!r}")
            _validate_metadata_value(value[key], where=f"{where}[{key!r}]")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_metadata_value(item, where=f"{where}[{index}]")
        return
    raise CalibrationArtifactError(
        f"Unsupported artifact metadata value type {type(value).__name__} at "
        f"{where}. Metadata must contain only torch.Tensor, dict/Mapping, "
        "list, tuple, bool, int, float, str, or None, so that the payload "
        "round-trips through torch.load(..., weights_only=True)."
    )


def _normalize_provenance_entry(entry: Any) -> dict[str, Any]:
    """Normalize one provenance entry to a plain mapping."""
    to_config = getattr(entry, "to_config", None)
    if callable(to_config):
        record = to_config()
        if not isinstance(record, Mapping):
            raise CalibrationArtifactError(
                f"Provenance entry {type(entry).__name__}.to_config() must "
                f"return a mapping, got {type(record).__name__}."
            )
        record = dict(record)
    elif isinstance(entry, Mapping):
        record = dict(entry)
    else:
        raise CalibrationArtifactError(
            f"Unsupported provenance entry type {type(entry).__name__}. Each "
            "entry must be a Mapping or expose to_config() (for example a "
            "DatasetUsage instance)."
        )
    for key in record.keys():
        _validate_artifact_key(key, where="provenance entry")
        _validate_metadata_value(record[key], where=f"provenance entry key {key!r}")
    return record


def _save_payload(path: str | os.PathLike[str], payload: dict[str, Any]) -> None:
    """
    Serialize the payload atomically: write to a temporary file in the same
    directory, fsync, then ``os.replace`` over the destination. A failure at
    any point leaves the existing file untouched and removes the partial
    temporary file.
    """
    target = os.path.abspath(str(path))
    directory = os.path.dirname(target)
    os.makedirs(directory, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{os.path.basename(target)}.",
            suffix=".tmp",
            dir=directory,
            delete=False,
        ) as stream:
            tmp_path = stream.name
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def save_calibration_artifact(
    path: str | os.PathLike[str],
    samples: Sequence[Any],
    *,
    provenance: Sequence[Any] = (),
    builder_options: Mapping[str, Any] | None = None,
) -> CalibrationArtifact:
    """
    Persist a calibration input set with content-addressed identity.

    The sample order is preserved verbatim: never sorted, never deduplicated.
    Every sample is canonicalized to CPU (the payload round-trips through
    ``torch.load(..., weights_only=True)``), digested, and written atomically
    as a single ``.pt`` payload. Passing a ``DatasetUsage`` instance in
    ``provenance`` records its ``to_config()`` mapping; free-form mappings are
    stored verbatim.

    Returns the :class:`CalibrationArtifact` description of what was written.
    """
    if not isinstance(samples, (list, tuple)) or len(samples) == 0:
        raise CalibrationArtifactError(
            "Calibration samples must be a non-empty list; refusing to save "
            "an artifact with no samples."
        )
    kinds = [
        _sample_kind(sample, sample_index=index) for index, sample in enumerate(samples)
    ]
    if len(set(kinds)) > 1:
        first_other = kinds.index(next(kind for kind in kinds if kind != kinds[0]))
        raise CalibrationArtifactError(
            "Calibration samples must have one uniform type (all tensors or "
            f"all mappings); got mixed types: sample 0 is {kinds[0]} while "
            f"sample {first_other} is {kinds[first_other]}."
        )
    canonical_samples = [
        _canonicalize_value(sample, sample_index=index, key_path=())
        for index, sample in enumerate(samples)
    ]
    digests = [
        _digest_value(sample, sample_index=index, key_path=())
        for index, sample in enumerate(canonical_samples)
    ]
    if any(not isinstance(digest, str) or not digest for digest in digests):
        raise CalibrationArtifactError(
            "Calibration sample digests must be non-empty strings."
        )
    provenance_records = tuple(
        _normalize_provenance_entry(entry) for entry in provenance
    )
    options: dict[str, Any] = {} if builder_options is None else dict(builder_options)
    _validate_metadata_value(options, where="builder_options")
    payload = {
        "format_version": CALIBRATION_ARTIFACT_FORMAT_VERSION,
        "n_samples": len(samples),
        "digests": list(digests),
        "provenance": provenance_records,
        "builder_options": options,
        "samples": canonical_samples,
    }
    _save_payload(path, payload)
    return CalibrationArtifact(
        path=os.path.abspath(str(path)),
        n_samples=len(samples),
        sample_digests=tuple(digests),
        combined_digest=_combined_digest(digests),
        provenance=provenance_records,
        builder_options=options,
    )


def _classify_digest_mismatch(
    recorded: Sequence[str],
    recomputed: Sequence[str],
    index: int,
) -> str:
    """Return a human-readable diagnosis for a digest mismatch at ``index``."""
    if sorted(recorded) == sorted(recomputed):
        return (
            "reordered: the loaded sample contents match the recorded set "
            "exactly, but appear in a different order (first mismatch at "
            f"index {index})"
        )
    others = set(recomputed) - {recomputed[index]}
    if recorded[index] in others:
        other = recomputed.index(recorded[index])
        return (
            f"reordered or mutated at index {index}: the recorded digest at "
            f"index {index} matches the recomputed digest at index {other}"
        )
    return (
        f"reordered or mutated at index {index} (a dtype or shape change "
        "produces the same error)"
    )


def load_calibration_artifact(
    path: str | os.PathLike[str],
    *,
    expected: CalibrationArtifact | None = None,
) -> list[Any]:
    """
    Load and fully verify a calibration artifact.

    Every recorded digest is recomputed from the loaded content, so a
    truncated, partially saved, reordered, mutated, or dtype-changed artifact
    is rejected instead of repaired. When ``expected`` (a previously returned
    :class:`CalibrationArtifact`) is given, the loaded set must additionally
    have the same combined digest, sample count, and provenance; a mismatch
    reports both digests so the user can tell which cached set was hit.
    """
    target = os.path.abspath(str(path))
    if not os.path.isfile(target):
        raise CalibrationArtifactError(f"Calibration artifact does not exist: {target}")
    try:
        payload = torch.load(target, map_location="cpu", weights_only=True)
    except Exception as error:
        raise CalibrationArtifactError(
            f"Failed to load calibration artifact {target}: {error}"
        ) from error
    if not isinstance(payload, dict):
        raise CalibrationArtifactError(
            f"Calibration artifact {target} must contain a dict payload, got "
            f"{type(payload).__name__}."
        )
    missing = [key for key in _PAYLOAD_KEYS if key not in payload]
    if missing:
        raise CalibrationArtifactError(
            f"Calibration artifact {target} is missing payload keys: {missing}."
        )
    version = payload["format_version"]
    if version != CALIBRATION_ARTIFACT_FORMAT_VERSION:
        raise CalibrationArtifactError(
            f"Unsupported calibration artifact format_version {version!r} in "
            f"{target}; expected {CALIBRATION_ARTIFACT_FORMAT_VERSION}."
        )
    n_samples = payload["n_samples"]
    digests = payload["digests"]
    samples = payload["samples"]
    if (
        not isinstance(n_samples, int)
        or not isinstance(digests, list)
        or not isinstance(samples, list)
    ):
        raise CalibrationArtifactError(
            f"Corrupted calibration artifact {target}: n_samples, digests, "
            "and samples must be an int and two lists."
        )
    if not (n_samples == len(digests) == len(samples)):
        raise CalibrationArtifactError(
            f"Truncated or partially saved calibration artifact {target}: "
            f"n_samples={n_samples} but digests={len(digests)} and "
            f"samples={len(samples)}. The complete set is required; partial "
            "replay would change dataset-wide observer statistics."
        )
    if n_samples == 0:
        raise CalibrationArtifactError(
            f"Calibration artifact {target} contains no samples."
        )
    recorded = list(digests)
    if any(not isinstance(digest, str) or not digest for digest in recorded):
        raise CalibrationArtifactError(
            f"Corrupted calibration artifact {target}: sample digests must be "
            "non-empty strings."
        )
    recomputed = [
        _digest_value(sample, sample_index=index, key_path=())
        for index, sample in enumerate(samples)
    ]
    for index in range(n_samples):
        if recomputed[index] != recorded[index]:
            diagnosis = _classify_digest_mismatch(recorded, recomputed, index)
            raise CalibrationArtifactError(
                f"Calibration artifact {target} failed content verification: "
                f"{diagnosis}. Recorded digest: {recorded[index]}; recomputed "
                f"digest: {recomputed[index]}."
            )
    # Re-assert the save-time sample invariants so a self-consistent but
    # hand-crafted payload is rejected just like a rejected save would be.
    kinds = [
        _sample_kind(sample, sample_index=index) for index, sample in enumerate(samples)
    ]
    if len(set(kinds)) > 1:
        raise CalibrationArtifactError(
            f"Corrupted calibration artifact {target}: samples must have one "
            "uniform type (all tensors or all mappings); got mixed types."
        )
    for index, sample in enumerate(samples):
        _check_value_finite(sample, sample_index=index, key_path=())
    if expected is not None:
        combined = _combined_digest(recorded)
        loaded_provenance = tuple(
            _normalize_provenance_entry(entry) for entry in payload["provenance"]
        )
        mismatches = []
        if expected.n_samples != n_samples:
            mismatches.append(
                f"n_samples: expected {expected.n_samples}, loaded {n_samples}"
            )
        if expected.combined_digest != combined:
            mismatches.append(
                f"combined_digest: expected {expected.combined_digest}, "
                f"loaded {combined}"
            )
        if tuple(dict(record) for record in expected.provenance) != loaded_provenance:
            mismatches.append(
                "provenance (dataset identity): expected "
                f"{list(expected.provenance)}, loaded {list(loaded_provenance)}"
            )
        if mismatches:
            raise CalibrationArtifactError(
                f"Calibration artifact {target} does not match the expected "
                f"cached set: {'; '.join(mismatches)}."
            )
    return list(samples)


def _mapping_batch_size(sample: Mapping[str, Any]) -> int:
    """Return the batch size of one mapping sample (its tensor values)."""
    for value in sample.values():
        if isinstance(value, torch.Tensor) and value.dim() < 1:
            raise CalibrationArtifactError(
                "Rebatch requires tensor values with a batch dimension; a "
                "0-dimensional tensor has no batch axis."
            )
    sizes = {
        value.shape[0] for value in sample.values() if isinstance(value, torch.Tensor)
    }
    if len(sizes) != 1:
        raise CalibrationArtifactError(
            "Rebatch requires all tensor values in a mapping sample to agree "
            f"on the batch size; got {sorted(sizes)} within one sample."
        )
    return sizes.pop()


def _row_digests(samples: Sequence[Any], *, kind: str) -> list[str]:
    """Return one digest per batch row, in the caller's global row order."""
    rows: list[str] = []
    if kind == "tensor":
        for sample_index, sample in enumerate(samples):
            if sample.dim() < 1:
                raise CalibrationArtifactError(
                    "Rebatch requires samples with a batch dimension; sample "
                    f"index {sample_index} is 0-dimensional."
                )
            for row_index, row in enumerate(sample):
                rows.append(
                    _digest_value(row, sample_index=sample_index, key_path=(row_index,))
                )
        return rows
    for sample_index, sample in enumerate(samples):
        batch_size = _mapping_batch_size(sample)
        for row_index in range(batch_size):
            row = {
                key: value[row_index] if isinstance(value, torch.Tensor) else value
                for key, value in sample.items()
            }
            rows.append(
                _digest_value(row, sample_index=sample_index, key_path=(row_index,))
            )
    return rows


# Marks a mapping key whose values are all tensors and therefore belong to the
# tensor merge path. ``None`` cannot play this role: a key whose identical
# shared value legitimately *is* ``None`` must be carried over verbatim.
_TENSOR_PATH = object()


def _merge_mapping_value(values: Sequence[Any], *, key: Any) -> Any:
    """
    Merge one mapping key across samples for rebatching.

    Values that are identical across every sample are carried over verbatim;
    anything else cannot be merged and is rejected. Returns ``_TENSOR_PATH``
    when the values are tensors (handled by the tensor merge path).
    """
    if all(isinstance(value, torch.Tensor) for value in values):
        return _TENSOR_PATH
    first = values[0]
    for value in values[1:]:
        # Compare types exactly (bool is an int subclass; True == 1 would
        # otherwise pass here and trip the row-digest self-check below).
        if type(first) is not type(value):
            raise CalibrationArtifactError(
                f"Rebatch cannot merge mapping key {key!r}: its non-tensor "
                "values differ across samples and there is no batch axis to "
                "concatenate along."
            )
        equal = first == value
        if isinstance(equal, torch.Tensor):
            equal = bool(equal.all())
        if not isinstance(equal, bool) or not equal:
            raise CalibrationArtifactError(
                f"Rebatch cannot merge mapping key {key!r}: its non-tensor "
                "values differ across samples and there is no batch axis to "
                "concatenate along."
            )
    return first


def rebatch_calibration_samples(
    samples: Sequence[Any],
    *,
    batch_size: int,
    drop_remainder: bool = False,
) -> list[Any]:
    """
    Repartition calibration samples along the batch axis (dim 0) only.

    Dim 0 is the batch axis, so every row keeps exactly the same calibration
    window content; only the grouping of rows into samples changes. The
    complete set is preserved by default (``drop_remainder=False`` keeps the
    final smaller chunk) because dataset-wide observers must replay the whole
    set for every runtime pass. A self-check compares the ordered row digests
    before and after the repartition and raises on any mismatch.
    """
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size <= 0
    ):
        raise CalibrationArtifactError(
            f"batch_size must be a positive integer, got {batch_size!r}."
        )
    if not isinstance(samples, (list, tuple)) or len(samples) == 0:
        raise CalibrationArtifactError(
            "Calibration samples must be a non-empty list to rebatch."
        )
    kinds = {
        _sample_kind(sample, sample_index=index) for index, sample in enumerate(samples)
    }
    if len(kinds) > 1:
        raise CalibrationArtifactError(
            "Rebatch requires one uniform sample type (all tensors or all "
            f"mappings); got mixed types: {sorted(kinds)}."
        )
    kind = kinds.pop()
    input_rows = _row_digests(samples, kind=kind)
    rebatched: list[Any]
    if kind == "tensor":
        rebatched = _rebatch_tensors(samples, batch_size, drop_remainder)
    else:
        rebatched = _rebatch_mappings(samples, batch_size, drop_remainder)
    output_rows = _row_digests(rebatched, kind=kind)
    # The retained rows must be exactly the in-order prefix of the input
    # rows; with drop_remainder=True the dropped rows are exactly the tail.
    if output_rows != input_rows[: len(output_rows)]:
        raise CalibrationArtifactError(
            "Internal rebatch invariant violated: the ordered row digests "
            "changed across the repartition. No data was modified; please "
            "report this as a bug."
        )
    return rebatched


def _rebatch_tensors(
    samples: Sequence[torch.Tensor],
    batch_size: int,
    drop_remainder: bool,
) -> list[torch.Tensor]:
    """Concatenate tensor samples along dim 0 and split into batches."""
    dtypes = {sample.dtype for sample in samples}
    if len(dtypes) > 1:
        raise CalibrationArtifactError(
            "Rebatch requires a uniform tensor dtype; got "
            f"{sorted(str(dtype) for dtype in dtypes)}."
        )
    trailing = {tuple(sample.shape[1:]) for sample in samples}
    if len(trailing) > 1:
        raise CalibrationArtifactError(
            "Rebatch requires uniform trailing shapes; got "
            f"{sorted(trailing)} across samples (ragged trailing shape)."
        )
    merged = torch.cat(list(samples), dim=0)
    total_rows = merged.shape[0]
    bounds = range(0, total_rows, batch_size)
    rebatched = [merged[start : start + batch_size] for start in bounds]
    if drop_remainder and total_rows % batch_size != 0:
        rebatched = rebatched[:-1]
    if not rebatched:
        raise CalibrationArtifactError(
            "drop_remainder=True would discard the entire calibration set: "
            f"{total_rows} rows < batch_size={batch_size}. The complete set "
            "must be replayed."
        )
    return rebatched


def _rebatch_mappings(
    samples: Sequence[Mapping[str, Any]],
    batch_size: int,
    drop_remainder: bool,
) -> list[dict[str, Any]]:
    """Concatenate mapping samples per key along dim 0 and split into batches."""
    key_sets = {
        tuple(sorted(sample.keys(), key=lambda key: (type(key).__name__, repr(key))))
        for sample in samples
    }
    if len(key_sets) > 1:
        raise CalibrationArtifactError(
            "Rebatch requires identical key sets across mapping samples; got "
            f"{len(key_sets)} different key sets: {sorted(map(list, key_sets))}."
        )
    keys = list(key_sets.pop())
    merged_values: dict[Any, Any] = {}
    for key in keys:
        merged = _merge_mapping_value([sample[key] for sample in samples], key=key)
        if merged is not _TENSOR_PATH:
            merged_values[key] = merged
    for key in keys:
        if key in merged_values:
            continue
        # Only tensor-valued keys reach this path: every identical non-tensor
        # value was carried over verbatim above (a differing or mixed-type value
        # was rejected there), and 0-dimensional tensors were already rejected by
        # _row_digests -> _mapping_batch_size before this function ran.
        values = [sample[key] for sample in samples]
        shapes = {tuple(value.shape[1:]) for value in values}
        if len(shapes) > 1:
            raise CalibrationArtifactError(
                f"Rebatch requires uniform trailing shapes for key {key!r}; "
                f"got {sorted(shapes)} (ragged trailing shape)."
            )
        dtypes = {value.dtype for value in values}
        if len(dtypes) > 1:
            raise CalibrationArtifactError(
                f"Rebatch requires a uniform dtype for key {key!r}; got "
                f"{sorted(str(dtype) for dtype in dtypes)}."
            )
        merged_values[key] = torch.cat(values, dim=0)
    batch_sizes = {
        merged_values[key].shape[0]
        for key in keys
        if isinstance(merged_values[key], torch.Tensor)
    }
    if len(batch_sizes) > 1:
        raise CalibrationArtifactError(
            "Rebatch requires all tensor keys to agree on the merged batch "
            f"size; got {sorted(batch_sizes)}."
        )
    merged_rows = batch_sizes.pop() if batch_sizes else 0
    if merged_rows == 0:
        raise CalibrationArtifactError(
            "Rebatch requires at least one tensor value with a batch "
            "dimension in the mapping samples."
        )
    rebatched = []
    for start in range(0, merged_rows, batch_size):
        batch = {
            key: (
                merged_values[key][start : start + batch_size]
                if isinstance(merged_values[key], torch.Tensor)
                else merged_values[key]
            )
            for key in keys
        }
        rebatched.append(batch)
    if drop_remainder and merged_rows % batch_size != 0:
        rebatched = rebatched[:-1]
    if not rebatched:
        raise CalibrationArtifactError(
            "drop_remainder=True would discard the entire calibration set: "
            f"{merged_rows} rows < batch_size={batch_size}. The complete set "
            "must be replayed."
        )
    return rebatched


def format_command(argv: Sequence[str]) -> str:
    """
    Render a copy-paste reproducible shell command from an argv sequence.

    Tokens are shell-quoted with :mod:`shlex` and grouped into
    ``\\``-continued lines: each option token (``-f``, ``--flag``) starts a
    new line, and its values stay on the same line. The function is pure: it
    does not read ``sys.argv`` and does not depend on ``argparse``.
    """
    tokens = [str(token) for token in argv]
    if not tokens:
        return ""
    lines = [shlex.quote(tokens[0])]
    for token in tokens[1:]:
        if token.startswith("-") and len(token) > 1:
            lines.append(shlex.quote(token))
        else:
            lines[-1] += " " + shlex.quote(token)
    return " \\\n    ".join(lines)
