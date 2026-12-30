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

import inspect
import math
from dataclasses import dataclass, field, fields
from typing import Any, Callable, ClassVar, Mapping, Sequence, TYPE_CHECKING, Union

import torch
import torch.nn as nn

from tico.quantization.config.base import BaseConfig
from tico.quantization.config.utils import torch_dtype_from_name

if TYPE_CHECKING:
    from tico.quantization.algorithm.universal_gptq.quantizer import (
        GPTQFactory,
        GPTQProtocol,
    )


GPTQFactoryArg = Union["GPTQFactory", str, None]
"""
Type alias for GPTQ factory argument.

Accepts either:
- A factory callable: `lambda layer: GPTQ(layer)`
- A fully-qualified class path string: `"tico.quantization.algorithm.qwen3_vl_gptq.gptq.GPTQ"`
- None (uses default classic GPTQ v1)
"""


def _normalize_gptq_dtype(value: str | torch.dtype) -> torch.dtype:
    return torch_dtype_from_name(value) if isinstance(value, str) else value


def _validate_gptq_dtype(name: str, value: torch.dtype) -> None:
    if not isinstance(value, torch.dtype):
        raise TypeError(f"{name} must be a torch.dtype. got {type(value)}")
    if value not in (torch.float32, torch.float64):
        raise ValueError(f"{name} must be torch.float32 or torch.float64. got {value}")


def _uses_gptq_dtype_preflight(config_cls: type[BaseConfig]) -> bool:
    # Follow the MRO so preflight is inherited with the dtype parser.
    # A new __post_init__ may accept custom aliases, so it must opt in again.
    for cls in config_cls.__mro__:
        namespace = vars(cls)
        if "_preflight_smse_dtypes" in namespace:
            return bool(namespace["_preflight_smse_dtypes"])
        if "__post_init__" in namespace:
            return False
    return False


def _preflight_gptq_dtypes(
    config_cls: type[BaseConfig], payload: Mapping[str, Any]
) -> None:
    """Check GPTQ dtype options before SMSE can write a cache."""
    if not _uses_gptq_dtype_preflight(config_cls):
        return
    for name in ("hessian_dtype", "inp_dtype"):
        if name in payload:
            _validate_gptq_dtype(name, _normalize_gptq_dtype(payload[name]))


@dataclass
class GPTQConfig(BaseConfig):
    """
    Configuration for GPTQ weight quantization.

    Attributes
    ----------
    weight_bits : int
        Default bit-width applied to quantized weights.
    weight_bits_overrides : dict[str, int]
        Optional per-module bit-width overrides.

        Supported keys are matched in the following order:
          1) Full module name, for example `model.layers.0.self_attn.o_proj`
          2) Layer-local module name, for example `self_attn.o_proj`
          3) Full-name suffix, for example `self_attn.o_proj` or `down_proj`

        This makes it possible to keep a default bit-width for most modules
        while selectively increasing precision for specific projections.
    quantize_lm_head : bool
        Whether to apply GPTQ to the language-model output head. This option
        is disabled by default because many language models tie
        `lm_head.weight` with the input embedding table, and quantizing the
        head can modify the shared embedding weights.
    """

    # general
    verbose: bool = False
    show_progress: bool = True

    # model-specific quantization switches
    quantize_lm_head: bool = False

    # quantizer.configure params (weight quantization spec)
    weight_bits: int = 8
    weight_bits_overrides: dict[str, int] = field(default_factory=dict)
    perchannel: bool = True
    symmetric: bool = False
    mse: str | None = None
    sensitivity: dict[str, torch.Tensor] | None = None

    # Relative tolerance for the MSE grid-search winner. A candidate
    # scale/zero replaces the incumbent only if its error is relatively
    # better by more than this margin (`err < best * (1 - mse_tolerance)`).
    # This reduces sensitivity to small numerical perturbations during
    # winner selection, but does not guarantee identical selected candidates,
    # quantization parameters, or quantized weights across runs, batch sizes,
    # or devices: candidates near the replacement threshold may still change
    # the selection outcome.
    # Default 0.0 reproduces the strict `err < best` comparison exactly;
    # 1e-5 is the recommended opt-in setting.
    mse_tolerance: float = 0.0

    # None (the default) keeps the original sequential per-grid-point
    # iterate_GPTQ grid search used by mse="mse_for_gptq"/"smse_for_gptq"
    # (pre-batching numerics and memory profile).  A positive integer opts
    # into the batched grid search with that many grid points per chunk:
    # larger values are faster on GPU at the cost of memory (peak extra
    # ~ chunk_size x rows x cols x 6 float tensors). The winner comparison
    # and tie-breaking rules are unchanged, but batched and 2-D matmul
    # kernels differ in float rounding, so the selected grid point may
    # differ from the sequential search when candidate errors are close.
    # Applies to the classic GPTQConfig path (also forwarded by
    # UniversalGPTQConfig when its resolved quantizer accepts the knob, and
    # by Qwen3VLGPTQConfig); `Gemma4GPTQConfig` rejects non-default values.
    chunk_size: int | None = None

    # GPTQ.fasterquant params (algorithm hyperparams)
    percdamp: float = 0.01
    groupsize: int = -1
    actorder: bool = True
    static_groups: bool = False

    # Relative precision for bucketing the Hessian diagonal before the
    # activation-ordering sort. When set, `diag(H)` values are rounded to a
    # grid of `max(diag(H)) * actorder_precision` and the columns are sorted
    # with a stable descending argsort, so near-tied columns are ordered by
    # their natural index instead of by float noise. This reduces the
    # sensitivity of the actorder permutation to numerical perturbations
    # across batch sizes/devices but does not guarantee identical
    # permutations: values near a bucket boundary can still change buckets,
    # and the grid depends on `max(diag(H))`. Default None keeps the exact
    # previous sort. Inert unless `actorder` is enabled.
    actorder_precision: float | None = None

    # Per-calibration-batch weights for weighted Hessian accumulation
    # (H = Σ_b w_b · x_b x_bᵀ). Opt-in; the primary use case is calibration
    # set compression, where a K-Means representative sample carries its
    # cluster size so the compressed-set Hessian is not biased, and
    # re-weighting sources in a mixed multi-dataset calibration without
    # changing the set composition. The value is either a bare 1-D tensor
    # (the per-batch scalar shorthand) or a sequence (list/tuple) whose
    # entries are non-negative finite scalars (float or int) or 1-D
    # non-negative finite floating tensors of length
    # inp.shape[0] (sqrt-weighted onto the input before the reshape that
    # merges batch and sequence into rows, so every token of row r gets
    # weight w[r]). A bare 1-D tensor is accepted as the per-batch scalar
    # shorthand. Weights are raw multiplicative coefficients — there is no
    # implicit normalization — and GPTQ's update is invariant to a uniform
    # scale of H as long as no dead columns exist: damping is derived from
    # mean(diag(H)) and thus scales with H, but fasterquant() patches
    # zero-diagonal dead columns with the absolute value 1 (which does not
    # scale), so with dead columns a rescaled H changes the relative
    # damping strength. Either way callers need not renormalize. The
    # length must be >= the number of calibration
    # batches; this is checked when Hessian collection starts (the config
    # cannot know the batch count). None (the default) keeps the exact
    # unweighted behavior.
    sample_weights: Sequence[float | int | torch.Tensor] | torch.Tensor | None = None

    # Capability flag, not a config knob (ClassVar: excluded from the
    # dataclass field surface, not accepted by __init__). Declares whether
    # the quantizer resolved for this config class actually applies
    # `sample_weights` (GPTQ.add_batch weighting). Quantizer-specific config
    # subclasses whose implementation drops the knob (universal, Qwen3-VL,
    # Gemma4, FPI GPTQ) override it to False so that opt-in features built
    # on sample_weights (e.g. the GPTQ stage's calibration-set compression)
    # can fail loudly instead of silently replaying the calibration set
    # unweighted and biasing the Hessian.
    supports_sample_weights: ClassVar[bool] = True

    # use this option to stabilize GPTQ for deep models
    use_orig_model_inference: bool = False

    @property
    def name(self) -> str:
        return "gptq"

    def validate(self) -> None:
        if not isinstance(self.quantize_lm_head, bool):
            raise TypeError(
                f"quantize_lm_head must be bool. got {type(self.quantize_lm_head)}"
            )
        if self.weight_bits <= 0:
            raise ValueError(f"weight_bits must be positive. got {self.weight_bits}")
        for module_name, bits in self.weight_bits_overrides.items():
            if bits <= 0:
                raise ValueError(
                    f"weight_bits_overrides[{module_name!r}] must be positive. got {bits}"
                )
        if self.groupsize != -1 and self.groupsize <= 0:
            raise ValueError(f"groupsize must be -1 or positive. got {self.groupsize}")
        if not (0.0 < self.percdamp <= 1.0):
            raise ValueError(f"percdamp must be in (0, 1]. got {self.percdamp}")
        if not (0.0 <= self.mse_tolerance < 1.0):
            raise ValueError(
                f"mse_tolerance must be in [0, 1). got {self.mse_tolerance}"
            )
        if self.chunk_size is not None:
            if isinstance(self.chunk_size, bool) or not isinstance(
                self.chunk_size, int
            ):
                raise TypeError(
                    f"chunk_size must be int or None. got {type(self.chunk_size)}"
                )
            if self.chunk_size <= 0:
                raise ValueError(f"chunk_size must be positive. got {self.chunk_size}")
        if self.actorder_precision is not None:
            # `<= 0.0` alone lets NaN and +inf through; +inf additionally
            # turns the bucketing grid into NaN sort keys even for a finite
            # Hessian diagonal, so require a finite positive value.
            if not math.isfinite(self.actorder_precision) or (
                self.actorder_precision <= 0.0
            ):
                raise ValueError(
                    f"actorder_precision must be a positive finite number or "
                    f"None. got {self.actorder_precision}"
                )
        if self.sample_weights is not None:
            self._validate_sample_weights(self.sample_weights)

    @staticmethod
    def _validate_sample_weights(sample_weights: Any) -> None:
        """Validate the ``sample_weights`` knob (see the field comment).

        Raises:
            TypeError: If ``sample_weights`` is neither a list/tuple of
                valid entries, nor a 1-D tensor, nor None.
            ValueError: If an entry is a bool, non-numeric, negative,
                non-finite, or a non-1-D / non-floating tensor.
        """
        if isinstance(sample_weights, torch.Tensor):
            # Bare 1-D tensor: the per-batch scalar shorthand.
            if sample_weights.dim() != 1:
                raise ValueError(
                    "sample_weights must be 1-D when given as a tensor. "
                    f"got {sample_weights.dim()} dims"
                )
            if not sample_weights.is_floating_point():
                raise ValueError(
                    "sample_weights must have a floating-point dtype when "
                    f"given as a tensor. got {sample_weights.dtype}"
                )
            if not bool(torch.isfinite(sample_weights).all()) or bool(
                (sample_weights < 0).any()
            ):
                raise ValueError(
                    "sample_weights entries must be non-negative and finite. "
                    f"got {sample_weights}"
                )
            return
        if not isinstance(sample_weights, (list, tuple)):
            raise TypeError(
                "sample_weights must be a list of scalar or 1-D tensor "
                "entries, a 1-D torch.Tensor, or None. got "
                f"{type(sample_weights)}"
            )
        for idx, entry in enumerate(sample_weights):
            if isinstance(entry, bool):
                # bool is a subclass of int and would silently act as 0/1.
                raise ValueError(
                    f"sample_weights[{idx}] must be a non-negative finite "
                    f"number or a 1-D tensor. got bool"
                )
            if isinstance(entry, torch.Tensor):
                if entry.dim() != 1:
                    raise ValueError(
                        f"sample_weights[{idx}] must be a 1-D tensor (one "
                        "weight per row of the batch input). got "
                        f"{entry.dim()} dims"
                    )
                if not entry.is_floating_point():
                    raise ValueError(
                        f"sample_weights[{idx}] must have a floating-point "
                        f"dtype. got {entry.dtype}"
                    )
                if not bool(torch.isfinite(entry).all()) or bool((entry < 0).any()):
                    raise ValueError(
                        f"sample_weights[{idx}] entries must be non-negative "
                        f"and finite. got {entry}"
                    )
                continue
            if not isinstance(entry, (int, float)):
                raise ValueError(
                    f"sample_weights[{idx}] must be a non-negative finite "
                    f"number or a 1-D tensor. got {type(entry)}"
                )
            if not math.isfinite(float(entry)) or float(entry) < 0.0:
                raise ValueError(
                    f"sample_weights[{idx}] must be non-negative and "
                    f"finite. got {entry}"
                )

    # Knobs that only the classic GPTQConfig/GPTQQuantizer path applies.
    _STABILIZER_AND_PERF_KNOBS = ("mse_tolerance", "actorder_precision", "chunk_size")

    def _reject_unsupported_knobs(
        self,
        quantizer_label: str,
        guidance: str,
        knobs: tuple[str, ...] = _STABILIZER_AND_PERF_KNOBS,
    ) -> None:
        """Reject non-default knobs unsupported by this config.

        The named ``GPTQConfig`` fields are only applied by the classic
        ``GPTQConfig``/``GPTQQuantizer`` path (unless a subclass explicitly
        forwards them). Subclasses whose quantizer drops a field must name
        it in ``knobs`` when calling this from ``validate()`` so an
        explicitly set option fails loudly instead of being silently
        ignored. Each knob is compared against its ``GPTQConfig`` field
        default so the guard cannot drift when a default changes.
        """
        defaults = {field.name: field.default for field in fields(self)}
        for knob in knobs:
            default = defaults[knob]
            value = getattr(self, knob)
            if value != default:
                raise ValueError(
                    f"{knob} is not supported by the {quantizer_label} "
                    f"quantizer. got {value}. {guidance}"
                )


@dataclass
class UniversalGPTQConfig(GPTQConfig):
    """
    Configuration for universal GPTQ quantizer.

    This config class is identical to GPTQConfig but maps to the universal
    GPTQ quantizer implementation, which works with any PyTorch model without
    requiring model-specific wrapper classes.

    Inherits all GPTQConfig options:
        - weight_bits, weight_bits_overrides
        - perchannel, symmetric, mse
        - percdamp, groupsize, actorder, static_groups
        - verbose, show_progress

    Usage example:
        from tico.quantization.config.gptq import UniversalGPTQConfig
        from tico.quantization import prepare, convert

        config = UniversalGPTQConfig(
            weight_bits=8,
        )
        model = prepare(model, config)
        # ... calibrate ...
        model = convert(model)
    """

    # Retain gptq_data attributes after quantization finishes (to explore them in debugger)
    debug_mode: bool = False

    # Disable GPTQ quantization of modules that are called multiple times in a single batch
    ignore_multi_call_modules: bool = True

    # The universal quantizer does not forward sample_weights to
    # GPTQ.add_batch (rejected in validate()); see the base-class flag.
    supports_sample_weights: ClassVar[bool] = False

    # Regex patterns specifying full hierarchical module names of modules
    # that should cache their outputs for performance optimization during model replay.
    # Recommendation: enable caching for relatively large repeating blocks of the model,
    # e.g. decoder layers (something like "model\.language_model\.decoder_layers\.[0-9]+").
    # If you also want to allow caching of the large blocks' submodules add ".*" at the end
    # e.g. "model\.language_model\.decoder_layers\.[0-9]+.*". In this case you also need to
    # enable calls between cacheable modules by setting `allow_calls_between_cacheable_modules` to `True`
    cacheable_modules: list[str] = field(default_factory=list)

    # Allow parent cacheable module calls to its cacheable submodules.
    # Switching this option may affect performance depending on specific model.
    allow_calls_between_cacheable_modules: bool = True

    # Factory function for creating GPTQ instances.
    # Allows using different GPTQ implementations (GPTQ v1, GPTQv2, etc.)
    # with the UniversalGPTQQuantizer.
    #
    # Accepts either:
    # - None: Uses default classic GPTQ v1 (lambda layer: GPTQ(layer))
    # - str: Fully-qualified class path, e.g., "tico.quantization.algorithm.qwen3_vl_gptq.gptq.GPTQ"
    # - Callable: Factory function, e.g., lambda layer: GPTQ(layer, normalize_H=True)
    #
    # Default: None (uses classic GPTQ v1).
    gptq_factory: GPTQFactoryArg = None

    # GPTQ (v1) requires collecting only inputs from upstream quantized layers: collect_native_inputs=False.
    # GPTAQ (GPTQ v2) requires collecting the "native" inputs from the original unquantized model: collect_native_inputs=True.
    # Set this flag to True if you are going to use GPTAQ (GPTQ v2).
    # Note that in this case you should also use the appropriate gptq_factory supporting GPTAQ.
    collect_native_inputs: bool = False

    _preflight_smse_dtypes: ClassVar[bool] = True

    # Dtype used for Hessian (H) and dXXT accumulation.
    # Defaults to FP32 for speed and lower memory. Set to torch.float64
    # for higher-precision accumulation.
    hessian_dtype: torch.dtype = torch.float32

    # Dtype of the input Gram matrices (inp @ inp.T) and the GPTQv2 dXXT
    # cross-term (dX @ inp.T). Hessian storage and factorization follow
    # hessian_dtype. Defaults to torch.float32, it is faster and uses
    # less memory.
    inp_dtype: torch.dtype = torch.float32

    # GPTQv2: scaling factor for the asymmetric correction (P matrix)
    # `alpha` is the correction strength for GPTQv2's input-error compensation.
    # It scales the `P` matrix that adjusts weight updates to account for upstream quantization error in the activations.
    # A value of `0` disables the correction (standard GPTQ), while values around `0.25` provide the best empirical results.
    gptq_v2_alpha: float = 0.25

    # Use running average for Hessian accumulation.
    # When False, uses summation.
    normalize_H: bool = True

    def __post_init__(self) -> None:
        """Convert string dtype options (from YAML) to torch.dtype."""
        self.hessian_dtype = _normalize_gptq_dtype(self.hessian_dtype)
        self.inp_dtype = _normalize_gptq_dtype(self.inp_dtype)

    @property
    def name(self) -> str:
        return "universal_gptq"

    def validate(self) -> None:
        # First validate parent class
        super().validate()

        # The universal executor drops the stabilizer knobs before they can
        # reach the GPTQ implementation (GPTQProtocol has no parameters for
        # them), so a non-default value would be silently ignored even though
        # the default factory instantiates the classic GPTQ class that does
        # support them. Reject instead of silently ignoring; remove this
        # guard once GPTQProtocol carries the parameters through.
        # sample_weights is likewise dropped: the executor calls
        # gptq.add_batch(inp, out) with no weight parameter.
        # chunk_size is NOT rejected at config-validation time: whether the
        # knob is supported depends on the per-module quantizer resolved from
        # the (possibly custom) gptq_factory, which is unknown here.
        # finish_collection() forwards it to quantizer.configure() whenever
        # the resolved quantizer accepts it; if it does not, the default
        # keeps the quantizer's own behavior and a non-default value raises
        # ValueError from get_quantizer_configure_kwargs().
        self._reject_unsupported_knobs(
            "universal GPTQ",
            "Use GPTQConfig for the classic quantizer.",
            knobs=("mse_tolerance", "actorder_precision", "sample_weights"),
        )

        if not isinstance(self.gptq_v2_alpha, (int, float)):
            raise TypeError(
                f"gptq_v2_alpha must be a number (int or float). "
                f"got {type(self.gptq_v2_alpha)}"
            )

        self._validate_type(self.normalize_H, "normalize_H", bool)
        self._validate_type(self.debug_mode, "debug_mode", bool)
        self._validate_type(
            self.ignore_multi_call_modules, "ignore_multi_call_modules", bool
        )
        self._validate_type(self.cacheable_modules, "cacheable_modules", list)
        self._validate_type(
            self.allow_calls_between_cacheable_modules,
            "allow_calls_between_cacheable_modules",
            bool,
        )
        self._validate_type(self.collect_native_inputs, "collect_native_inputs", bool)

        # gptq_factory is optional - if provided, it must be str or callable
        if self.gptq_factory is not None:
            if not isinstance(
                self.gptq_factory, (str, Callable)  # type: ignore[arg-type]
            ):
                raise TypeError(
                    f"gptq_factory must be str, callable, or None. got {type(self.gptq_factory)}"
                )

            if isinstance(self.gptq_factory, str) and not self.gptq_factory.strip():
                raise ValueError("gptq_factory string cannot be empty")

        # collect_native_inputs=True requires allow_calls_between_cacheable_modules=True
        # collect_native_inputs=True requires using GPTAQ (GPTQ v2) compatible gptq_factory,
        # specifically, GPTQ instances created with such factory must have 'native_inp' attribute.
        if self.collect_native_inputs:
            if not self.allow_calls_between_cacheable_modules:
                raise ValueError(
                    "collect_native_inputs=True requires allow_calls_between_cacheable_modules to also be True."
                )

            gptq_factory: "GPTQFactory | None" = self.resolve_gptq_factory()
            if gptq_factory is None:
                raise ValueError(
                    "collect_native_inputs=True requires a GPTQ factory that supports native inputs. "
                    "Please provide gptq_factory parameter."
                )

            gptq: "GPTQProtocol" = gptq_factory(
                nn.Linear(1, 1, bias=False, device="cpu")
            )
            if gptq is None:
                raise ValueError(
                    "could not create a GPTQ instance using specified gptq_factory."
                )

            if not hasattr(gptq, "native_inp"):
                raise ValueError(f"{type(gptq)} does not have 'native_inp' attribute.")

        _validate_gptq_dtype("hessian_dtype", self.hessian_dtype)
        _validate_gptq_dtype("inp_dtype", self.inp_dtype)

        # use_orig_model_inference is incompatible with frontier-based execution
        if self.use_orig_model_inference:
            raise ValueError(
                "use_orig_model_inference=True is incompatible with UniversalGPTQConfig. "
                "The universal quantizer uses a frontier-based execution strategy where "
                "downstream modules necessarily receive quantized outputs from upstream "
                "modules during replay. If you need this feature, use GPTQConfig with "
                "the layer-by-layer quantizer instead."
            )

    def resolve_gptq_factory(self) -> "GPTQFactory | None":
        """
        Resolve gptq_factory from string path to callable.

        Returns:
            GPTQFactory if gptq_factory is set, None otherwise.

        Raises:
            ImportError: If the specified class cannot be imported.
            AttributeError: If the specified class does not exist in the module.
        """
        if self.gptq_factory is None:
            return None

        if callable(self.gptq_factory):
            return self.gptq_factory

        if isinstance(self.gptq_factory, str):
            return self._create_factory_from_class_path(self.gptq_factory)

        # Should never reach here due to validation
        raise TypeError(
            f"gptq_factory must be str, callable, or None. "
            f"got {type(self.gptq_factory)}"
        )

    @staticmethod
    def _validate_type(val: Any, name: str, expected_type: type) -> None:
        if not isinstance(val, expected_type):
            if isinstance(expected_type, tuple):
                expected_str = " or ".join(t.__name__ for t in expected_type)
            else:
                expected_str = expected_type.__name__
            raise TypeError(f"{name} must be {expected_str}. got {type(val).__name__}")

    def _create_factory_from_class_path(self, class_path: str) -> "GPTQFactory":
        """
        Create a GPTQ factory from a fully-qualified class path.

        The factory inspects the target class's ``__init__`` signature and
        forwards only the keyword arguments that the class accepts.  This keeps
        the generic config decoupled from any specific GPTQ implementation:
        any class whose constructor accepts ``normalize_H``, ``hessian_dtype``,
        ``inp_dtype``, or ``gptq_v2_alpha`` will receive the corresponding
        config values automatically, while classes that do not accept them
        are simply called with ``layer`` alone.

        Example:
            >>> factory = self._create_factory_from_class_path(
            ...     "tico.quantization.algorithm.qwen3_vl_gptq.gptq.GPTQ"
            ... )
            >>> gptq = factory(nn.Linear(10, 10))

        Args:
            class_path: Fully-qualified Python class path, e.g.,
                "tico.quantization.algorithm.qwen3_vl_gptq.gptq.GPTQ"

        Returns:
            A factory function that takes a layer module and returns a GPTQ instance.

        Raises:
            ImportError: If the module cannot be imported.
            AttributeError: If the class does not exist in the module.
        """
        import importlib

        module_path, class_name = class_path.rsplit(".", 1)
        module = importlib.import_module(module_path)
        gptq_class = getattr(module, class_name)

        # Inspect the constructor signature and forward only the keyword
        # arguments that the target class accepts.  This avoids hard-coding a
        # specific class path and keeps the config generic.
        sig = inspect.signature(gptq_class)
        kwarg_names = (
            "normalize_H",
            "hessian_dtype",
            "inp_dtype",
            "gptq_v2_alpha",
        )
        kwargs = {
            name: getattr(self, name) for name in kwarg_names if name in sig.parameters
        }

        return lambda layer: gptq_class(layer, **kwargs)
