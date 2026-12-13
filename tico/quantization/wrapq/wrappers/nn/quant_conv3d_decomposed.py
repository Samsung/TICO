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

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.base import ObserverBase
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase
from tico.quantization.wrapq.wrappers.registry import register

Padding3D = Tuple[int, int, int, int, int, int]
SpatialPadding2D = Tuple[int, int, int, int]


@register(nn.Conv3d)
class QuantConv3dDecomposed(QuantModuleBase):
    """
    Quantization wrapper for nn.Conv3d with decomposition to Conv2d.

    This class decomposes Conv3d into temporal slices, Conv2d operations and
    accumulation, with explicit fake-quantization sites for their intermediate
    results. Circle export uses the shared quantization and legalization passes.

    Quantization:
    - Per-channel weight quantization (asymmetric)
    - Per-tensor input activation quantization
    - Per-tensor output activation quantization
    - Per-tensor quantization for all intermediate tensors (input slices, conv2d outputs, accumulators)
    """

    def __init__(
        self,
        fp: nn.Conv3d,
        *,
        qcfg: Optional[PTQConfig] = None,
        fp_name: Optional[str] = None,
    ):
        super().__init__(qcfg, fp_name=fp_name)

        # Static observers (always exist)
        self.obs_weight = self._make_obs(
            "weight", qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0
        )
        self.obs_act_in = self._make_obs("act_in")
        self.obs_act_out = self._make_obs("act_out")

        # Store original module
        self.module = fp

        # Profile-local sites, initialized explicitly or by manual calibration.
        self._input_slice_obs: Dict[int, ObserverBase] = {}  # Maps k (int) -> observer
        self._conv2d_obs: Dict[int, ObserverBase] = {}  # Maps k (int) -> observer
        self._acc_obs: Dict[int, ObserverBase] = {}  # Maps t_out (int) -> observer

        self._dynamic_profile: Optional[Tuple[int, int]] = None
        self._full_patch_profile: Optional[bool] = False

    def _clear_dynamic_observers(self) -> None:
        for observers in (self._input_slice_obs, self._conv2d_obs, self._acc_obs):
            for observer in observers.values():
                delattr(self, observer.name)
            observers.clear()
        self._dynamic_profile = None
        self._full_patch_profile = False

    def _profile_is_initialized(self) -> bool:
        if self._dynamic_profile is not None:
            return True
        full_patch = getattr(self, "_full_patch_profile", None)
        if full_patch is not None:
            return full_patch
        if self._mode is Mode.QUANT:
            # Legacy frozen state without intermediate sites could only execute
            # the full-patch path, including no-data boundary policies.
            return True
        # Legacy state dicts and whole-module objects lack the marker. Boundary
        # shape becomes available after child state loads, including manual CALIB
        # checkpoints that can still freeze without another forward.
        shape = self.obs_act_in._observed_shape
        return shape is not None and self._resolve_observation_profile(shape) is None

    def validate_calibration_runner(self) -> None:
        if not self._profile_is_initialized():
            raise RuntimeError(
                "QuantConv3dDecomposed: call initialize_observation_profile(input_shape) "
                "before calibrate(); the Conv3d observer inventory must be known "
                "before planning."
            )
        if self._dynamic_profile is None:
            # Persist an inferred legacy full-patch profile before the runner
            # resets the boundary statistics that identified it.
            self._full_patch_profile = True

    def initialize_observation_profile(self, input_shape: Sequence[int]) -> None:
        """Register input-dependent sites without executing or observing tensors.

        Accept native batched NCTHW or unbatched CTHW geometry. Repeated compatible
        initialization preserves observer identities, statistics and imported grids.
        To change inventory, call enable_calibration() and initialize again before
        collecting a fresh dataset. Full-patch execution has no intermediate sites.
        """
        shape = tuple(input_shape)
        if len(shape) not in (4, 5) or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError(
                "Conv3d input_shape must contain 4 or 5 positive integers."
            )
        profile = self._resolve_observation_profile(shape)
        if self._profile_is_initialized():
            self._check_observation_profile(profile)
            if profile is None:
                self._full_patch_profile = True
            return
        if self._mode is Mode.QUANT:
            raise RuntimeError(
                "Conv3d profile is unavailable; reprepare and recalibrate."
            )
        if profile is None:
            self._full_patch_profile = True
        else:
            self._create_dynamic_observers(*profile)

    def _check_observation_profile(self, profile: Optional[Tuple[int, int]]) -> None:
        expected = self._dynamic_profile
        # With kT=1 there are no per-position accumulators, so T_out may vary.
        compatible = profile == expected or (
            profile is not None
            and expected is not None
            and profile[0] == expected[0] == 1
        )
        if not compatible:
            raise RuntimeError(
                f"Incompatible Conv3d observation profile: initialized {expected} "
                f"({'full-patch' if expected is None else 'decomposed'}), received "
                f"{profile} ({'full-patch' if profile is None else 'decomposed'}). "
                "Call enable_calibration(), initialize_observation_profile(input_shape), "
                "and recalibrate before conversion."
            )

    def _resolve_observation_geometry(
        self, input_shape: Sequence[int]
    ) -> Tuple[Padding3D, Optional[Tuple[int, int]]]:
        """Resolve padding, valid output extents and the execution profile once."""
        if input_shape[-4] != self.module.in_channels:
            raise RuntimeError(
                f"Channels mismatch: input C={input_shape[-4]}, "
                f"expected {self.module.in_channels}"
            )
        spatial = tuple(input_shape[-3:])
        kernel = self.module.kernel_size
        stride = self.module.stride
        dilation = self.module.dilation
        padding = self._parse_padding(self.module.padding)
        output = tuple(
            (n + before + after - d * (k - 1) - 1) // s + 1
            for n, before, after, d, k, s in zip(
                spatial, padding[::2], padding[1::2], dilation, kernel, stride
            )
        )
        if any(n <= 0 for n in output):
            raise RuntimeError(f"Calculated output size is too small: {output}")
        if (
            spatial == kernel
            and stride == kernel
            and not any(padding)
            and dilation == (1, 1, 1)
            and self.module.groups == 1
        ):
            return padding, None
        return padding, (kernel[0], output[0])

    def _resolve_observation_profile(
        self, input_shape: Sequence[int]
    ) -> Optional[Tuple[int, int]]:
        return self._resolve_observation_geometry(input_shape)[1]

    def _validate_freeze(self, plan, available: set[str]) -> None:
        if not self._profile_is_initialized():
            raise RuntimeError(
                "Conv3d profile is unavailable; initialize and recalibrate."
            )

    def observation_sources(self):
        return (
            self._static_observation_source(
                "weight", self.obs_weight, lambda: self.module.weight
            ),
        ) + self._runtime_observation_sources(
            observer
            for observer in self._all_observers()
            if observer is not self.obs_weight
        )

    def _prepare_calibration(self) -> None:
        """Collect fixed weights and discard the previous dynamic profile."""

        # Collect weight statistics immediately (weights are static)
        self._collect_static(self.obs_weight, self.module.weight)

        # Dynamic sites belong to the next observed temporal profile.
        self._clear_dynamic_observers()

    def get_extra_state(self):
        state = super().get_extra_state()
        state["conv3d_profile"] = self._dynamic_profile
        state["conv3d_full_patch"] = (
            self._profile_is_initialized() and self._dynamic_profile is None
        )
        return state

    def set_extra_state(self, state):
        previous = (
            self._mode,
            self._ready_capabilities,
            self._conditional_unavailable,
            self._frozen_schema,
        )
        try:
            super().set_extra_state(state)
            if "conv3d_profile" not in state:
                raise RuntimeError(
                    "Missing Conv3d observer profile; reprepare and recalibrate."
                )
            profile = state["conv3d_profile"]
            if profile is not None and (
                not isinstance(profile, tuple)
                or len(profile) != 2
                or not all(type(n) is int and n > 0 for n in profile)
                or profile[0] != self.module.kernel_size[0]
            ):
                raise RuntimeError(
                    "Incompatible Conv3d observer profile; reprepare and recalibrate."
                )
            full_patch = state.get("conv3d_full_patch")
            if ("conv3d_full_patch" in state and type(full_patch) is not bool) or (
                full_patch and profile is not None
            ):
                raise RuntimeError(
                    "Incompatible Conv3d full-patch profile; recalibrate."
                )
            if profile != self._dynamic_profile:
                if profile is None:
                    self._clear_dynamic_observers()
                else:
                    # Replace ownership before PyTorch descends into child state.
                    # Construction failure must retain the previous valid inventory.
                    self._create_dynamic_observers(*profile)
            self._full_patch_profile = full_patch
        except Exception:
            (
                self._mode,
                self._ready_capabilities,
                self._conditional_unavailable,
                self._frozen_schema,
            ) = previous
            raise

    def _create_dynamic_observers(
        self,
        kT: int,
        T_out: int,
    ):
        """
        Create dynamic observers for intermediate quantization points.

        Args:
            kT: Kernel temporal dimension
            T_out: Number of output temporal positions
        """

        # Constructors may reject configured policies. Stage everything locally
        # so a failure cannot publish an incomplete profile or replace old grids.
        input_slices = {k: self._make_obs(f"input_slice_k{k}") for k in range(kT)}
        conv2d_outputs = {k: self._make_obs(f"conv2d_out_k{k}") for k in range(kT)}
        accumulators = (
            {t: self._make_obs(f"accumulator_t{t}") for t in range(T_out)}
            if kT > 1
            else {}
        )
        previous_modules = self._modules.copy()
        try:
            for observers in (self._input_slice_obs, self._conv2d_obs, self._acc_obs):
                for observer in observers.values():
                    self._modules.pop(observer.name, None)
            for observers in (input_slices, conv2d_outputs, accumulators):
                for observer in observers.values():
                    self.add_module(observer.name, observer)
        except Exception:
            # Restore order and ownership without invoking a failing registration
            # hook again. Existing dictionaries and metadata are still untouched.
            self._modules.clear()
            self._modules.update(previous_modules)
            raise
        self._input_slice_obs = input_slices
        self._conv2d_obs = conv2d_outputs
        self._acc_obs = accumulators
        self._dynamic_profile = (kT, T_out)

    @staticmethod
    def _same_padding_pair(kernel_size: int, dilation: int) -> Tuple[int, int]:
        """
        Return the asymmetric padding pair used by padding='same'.

        PyTorch's same padding is based on the effective kernel size:
        dilation * (kernel_size - 1) + 1. When the required total padding is
        odd, the extra element is placed on the trailing side of the dimension.
        """
        total_padding = dilation * (kernel_size - 1)
        pad_before = total_padding // 2
        pad_after = total_padding - pad_before
        return pad_before, pad_after

    def _parse_padding(self, padding) -> Padding3D:
        """
        Parse padding into explicit per-side 3D padding.

        Returns:
            A tuple of (t_front, t_back, h_top, h_bottom, w_left, w_right).
        """
        if isinstance(padding, str):
            if padding == "same":
                if self.module.stride != (1, 1, 1):
                    raise ValueError(
                        "padding='same' only supports stride=1, matching torch.nn.Conv3d"
                    )

                kT, kH, kW = self.module.kernel_size
                dT, dH, dW = self.module.dilation

                t_front, t_back = self._same_padding_pair(kT, dT)
                h_top, h_bottom = self._same_padding_pair(kH, dH)
                w_left, w_right = self._same_padding_pair(kW, dW)

                return t_front, t_back, h_top, h_bottom, w_left, w_right

            if padding == "valid":
                return 0, 0, 0, 0, 0, 0

            raise ValueError(f"Unsupported padding string: {padding}")

        if isinstance(padding, (list, tuple)):
            if len(padding) == 1:
                p = padding[0]
                return p, p, p, p, p, p

            if len(padding) == 3:
                pT, pH, pW = padding
                return pT, pT, pH, pH, pW, pW

            raise ValueError(f"Unsupported padding format: {padding}")

        if isinstance(padding, int):
            return padding, padding, padding, padding, padding, padding

        raise ValueError(f"Unsupported padding type: {type(padding)}")

    def _apply_temporal_padding(
        self,
        x: torch.Tensor,
        pad_front: int,
        pad_back: int,
    ) -> torch.Tensor:
        """Extend the temporal boundary before observing each kernel slice."""
        if pad_front == 0 and pad_back == 0:
            return x

        if self.module.padding_mode != "zeros":
            return self._extend_boundary(x, 2, pad_front, pad_back)

        N, C_in, _, H_in, W_in = x.shape
        padded_parts = []

        if pad_front > 0:
            padded_parts.append(
                torch.zeros(
                    N,
                    C_in,
                    pad_front,
                    H_in,
                    W_in,
                    dtype=x.dtype,
                    device=x.device,
                )
            )

        padded_parts.append(x)

        if pad_back > 0:
            padded_parts.append(
                torch.zeros(
                    N,
                    C_in,
                    pad_back,
                    H_in,
                    W_in,
                    dtype=x.dtype,
                    device=x.device,
                )
            )

        return torch.cat(padded_parts, dim=2)

    def _extend_boundary(
        self, x: torch.Tensor, axis: int, before: int, after: int
    ) -> torch.Tensor:
        """Copy boundary values using operations that preserve tensor domains."""
        if before == 0 and after == 0:
            return x
        extent = x.shape[axis]
        mode = self.module.padding_mode
        if mode == "reflect":
            if before >= extent or after >= extent:
                raise RuntimeError(
                    "Padding size must be less than the corresponding input dimension"
                )
            leading = [x.narrow(axis, i, 1) for i in range(before, 0, -1)]
            trailing = [x.narrow(axis, extent - 2 - i, 1) for i in range(after)]
        elif mode == "replicate":
            leading = [x.narrow(axis, 0, 1)] * before
            trailing = [x.narrow(axis, extent - 1, 1)] * after
        elif mode == "circular":
            if before > extent or after > extent:
                raise RuntimeError(
                    "Padding value causes wrapping around more than once."
                )
            leading = [x.narrow(axis, extent - before, before)] if before else []
            trailing = [x.narrow(axis, 0, after)] if after else []
        else:
            raise ValueError(f"Unsupported boundary padding mode: {mode}")
        return torch.cat([*leading, x, *trailing], dim=axis)

    def _get_padded_input_slice(
        self,
        padded_x: torch.Tensor,
        t_idx: int,
        k: int,
    ) -> torch.Tensor:
        """
        Get and quantize input slice at temporal position.

        Args:
            padded_x: Temporally padded input tensor (N, C_in, T_padded, H_in, W_in)
            t_idx: Temporal index to slice
            k: Kernel temporal position (for observer lookup)

        Returns:
            Quantized input slice (N, C_in, 1, H_in, W_in)
        """
        # Slice at temporal position
        input_slice = padded_x[:, :, t_idx : t_idx + 1, :, :]

        # Quantize input slice
        input_slice_q = self._fq(input_slice, self._input_slice_obs[k])

        return input_slice_q

    def _apply_conv2d_quantized(
        self,
        input_2d: torch.Tensor,
        weight_slice: torch.Tensor,
        bias: Optional[torch.Tensor],
        k: int,
        spatial_padding: SpatialPadding2D,
    ) -> torch.Tensor:
        """
        Apply a quantized Conv2d operation for one temporal kernel slice.

        Args:
            input_2d: 2D input tensor with shape (N, C_in, H_in, W_in).
            weight_slice: 2D weight slice with shape
                (C_out, C_in / groups, kH, kW).
            bias: Optional bias tensor. This argument is kept for API clarity;
                bias is added after temporal accumulation.
            k: Kernel temporal position used for observer lookup.
            spatial_padding: Explicit padding as
                (h_top, h_bottom, w_left, w_right).

        Returns:
            Quantized Conv2d output with shape (N, C_out, H_out, W_out).
        """
        del bias  # Bias is intentionally added after temporal accumulation.

        h_top, h_bottom, w_left, w_right = spatial_padding

        if self.module.padding_mode != "zeros":
            input_2d = self._extend_boundary(input_2d, 2, h_top, h_bottom)
            input_2d = self._extend_boundary(input_2d, 3, w_left, w_right)
            conv_padding = (0, 0)
        elif h_top == h_bottom and w_left == w_right:
            conv_padding = (h_top, w_left)
        else:
            input_2d = F.pad(input_2d, (w_left, w_right, h_top, h_bottom))
            conv_padding = (0, 0)

        conv_out = F.conv2d(
            input_2d,
            weight_slice,
            bias=None,
            stride=(self.module.stride[1], self.module.stride[2]),
            padding=conv_padding,
            dilation=(self.module.dilation[1], self.module.dilation[2]),
            groups=self.module.groups,
        )

        conv_out_q = self._fq(conv_out, self._conv2d_obs[k])
        return conv_out_q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Preserve native rank at observers and batch only the decomposition."""
        if x.ndim not in (4, 5):
            raise RuntimeError(
                "Expected 4D (unbatched) or 5D (batched) input to conv3d, "
                f"but got input of size: {list(x.shape)}"
            )
        unbatched = x.ndim == 4
        C_in = x.shape[-4]
        C_in_weight = self.module.weight.shape[1]
        groups = self.module.groups
        if C_in != C_in_weight * groups:
            raise RuntimeError(
                f"Channels mismatch: input C={C_in}, weight C/groups={C_in_weight}, groups={groups}"
            )
        padding, profile = self._resolve_observation_geometry(x.shape)
        if self._profile_is_initialized():
            self._check_observation_profile(profile)
        elif self._mode is Mode.QUANT:
            raise RuntimeError(
                "Conv3d profile is unavailable; reprepare and recalibrate."
            )
        elif profile is None:
            self._full_patch_profile = True
        else:
            self._create_dynamic_observers(*profile)
        x_q = self._fq(x, self.obs_act_in)
        result = self._forward_batched(
            x_q.unsqueeze(0) if unbatched else x_q, padding, profile
        )
        if unbatched:
            result = result.squeeze(0)
        return self._fq(result, self.obs_act_out)

    def _forward_batched(
        self,
        x_q: torch.Tensor,
        padding: Padding3D,
        profile: Optional[Tuple[int, int]],
    ) -> torch.Tensor:
        """
        Compute Conv3d on a normalized 5D input between boundary observers.

        The decomposed path performs:
        1. Explicit temporal padding if needed.
        2. Input slicing for each temporal kernel position.
        3. Conv2d over each temporal slice.
        4. Quantized accumulation of Conv2d outputs.
        5. Bias addition if present.

        Special case optimization:
        When kernel_size = input_size, stride = kernel_size,
        padding = 0, groups = 1, and dilation = 1 for all dimensions,
        the Conv3d operation reduces to matrix multiplication and is handled
        with a more efficient direct approach.

        Input slices, Conv2d outputs and temporal accumulations retain their
        dedicated fake-quantization sites.
        """
        N, _, T_in, _, _ = x_q.shape
        C_out, _, kT, _, _ = self.module.weight.shape
        sT = self.module.stride[0]
        dT = self.module.dilation[0]
        (
            pad_t_front,
            pad_t_back,
            pad_h_top,
            pad_h_bottom,
            pad_w_left,
            pad_w_right,
        ) = padding

        # Get quantized weight.
        w = self.module.weight
        if self._mode is Mode.QUANT:
            w = self.obs_weight.fake_quant(w)

        # Full-patch eligibility was resolved together with the observer profile.
        if profile is None:
            # Reshape input: (N, C_in, T_in, H_in, W_in) -> (N, 1, 1, C_in*T_in*H_in*W_in)
            x_q = x_q.reshape(N, 1, 1, -1)

            # Reshape weights: (C_out, C_in, kT, kH, kW) -> (C_out, 1, 1, C_in*kT*kH*kW)
            w = w.reshape(C_out, 1, 1, -1)

            # Apply Conv2d directly
            if self.module.bias is not None:
                conv2d_result = F.conv2d(x_q, w, self.module.bias)
            else:
                conv2d_result = F.conv2d(x_q, w)

            # Reshape output: (1, C_out, N*C_in, 1) -> (N, C_out, 1, 1, 1)
            result = conv2d_result.reshape(N, C_out, 1, 1, 1)

            return result

        # Normal case: Conv3d is decomposed into Conv2d and Add operations.
        T_padded = T_in + pad_t_front + pad_t_back
        T_out = profile[1]

        # Apply temporal padding.
        padded_input = self._apply_temporal_padding(x_q, pad_t_front, pad_t_back)

        # Temporal processing loop.
        temporal_outputs = []
        spatial_padding = (pad_h_top, pad_h_bottom, pad_w_left, pad_w_right)
        for t_out in range(T_out):
            t_in = t_out * sT
            accumulator = None

            for k in range(kT):
                t_idx = t_in + k * dT

                # The output shape formula should keep t_idx in bounds. Keep this guard
                # for defensive behavior if unsupported shapes reach this path.
                if t_idx >= T_padded:
                    continue

                # Get and quantize input slice.
                input_slice_q = self._get_padded_input_slice(padded_input, t_idx, k)

                # Remove temporal dimension: (N, C_in, 1, H_in, W_in) ->
                # (N, C_in, H_in, W_in)
                input_2d = input_slice_q.squeeze(2)

                # Slice weight at temporal position k:
                # (C_out, C_in / groups, kH, kW)
                weight_slice = w[:, :, k, :, :]

                # Apply quantized Conv2d.
                conv_out_q = self._apply_conv2d_quantized(
                    input_2d,
                    weight_slice,
                    self.module.bias,
                    k,
                    spatial_padding,
                )

                # Accumulate with quantization.
                if accumulator is None:
                    accumulator = conv_out_q
                else:
                    accumulator = self._fq(
                        accumulator + conv_out_q, self._acc_obs[t_out]
                    )

            if accumulator is None:
                raise RuntimeError(
                    "No valid temporal kernel positions were processed for "
                    f"output temporal index {t_out}"
                )

            # Add bias if present.
            if self.module.bias is not None:
                bias_reshaped = self.module.bias.reshape(1, C_out, 1, 1)
                accumulator = accumulator + bias_reshaped

            temporal_outputs.append(accumulator)

        # Stack temporal outputs.
        unsqueezed = [t.unsqueeze(2) for t in temporal_outputs]
        stacked = torch.cat(unsqueezed, dim=2)  # (N, C_out, T_out, H_out, W_out)

        return stacked

    def _all_observers(self):
        """Return all observers for this module."""
        # Static observers
        yield from (self.obs_weight, self.obs_act_in, self.obs_act_out)

        # Dynamic observers (if created)
        yield from self._input_slice_obs.values()
        yield from self._conv2d_obs.values()
        yield from self._acc_obs.values()
