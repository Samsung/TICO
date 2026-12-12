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

from typing import Dict, Optional, Tuple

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

        # Dynamic observers (created lazily during first forward pass)
        self._input_slice_obs: Dict[int, ObserverBase] = {}  # Maps k (int) -> observer
        self._conv2d_obs: Dict[int, ObserverBase] = {}  # Maps k (int) -> observer
        self._acc_obs: Dict[int, ObserverBase] = {}  # Maps t_out (int) -> observer

        # Tracking for lazy observer creation
        self._dynamic_obs_calibrated = False
        self._dynamic_profile: Optional[Tuple[int, int]] = None

    def _clear_dynamic_observers(self) -> None:
        for observers in (self._input_slice_obs, self._conv2d_obs, self._acc_obs):
            for observer in observers.values():
                delattr(self, observer.name)
            observers.clear()
        self._dynamic_obs_calibrated = False
        self._dynamic_profile = None

    def validate_calibration_runner(self) -> None:
        raise RuntimeError(
            "QuantConv3dDecomposed creates observation sites during forward; "
            "calibrate() does not support this dynamic observer inventory. "
            "Use the legacy manual calibration workflow."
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
        return state

    def set_extra_state(self, state):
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
        if profile != self._dynamic_profile:
            self._clear_dynamic_observers()
            if profile is not None:
                # Recreate ownership before PyTorch descends into child state.
                self._create_dynamic_observers(*profile)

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

        def create_observer(obs_name_prefix, obs_dictionary, dict_key):
            obs_name = f"{obs_name_prefix}{dict_key}"
            obs = self._make_obs(obs_name)
            obs_dictionary[dict_key] = obs
            self.add_module(obs_name, obs)
            # Profile-local observers must be registered so exported qparam buffers
            # have real module ownership. Plain dictionaries alone are insufficient.

        # Input slice observers (one for each temporal kernel position)
        for k in range(kT):
            create_observer(f"input_slice_k", self._input_slice_obs, k)

        # Conv2d output observers (one for each temporal kernel position)
        for k in range(kT):
            create_observer(f"conv2d_out_k", self._conv2d_obs, k)

        # Accumulator observers (one for each output temporal position)
        if kT > 1:
            for t_out in range(T_out):
                create_observer(f"accumulator_t", self._acc_obs, t_out)

        self._dynamic_obs_calibrated = True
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
        x_q = self._fq(x, self.obs_act_in)
        result = self._forward_batched(x_q.unsqueeze(0) if unbatched else x_q)
        if unbatched:
            result = result.squeeze(0)
        return self._fq(result, self.obs_act_out)

    def _forward_batched(self, x_q: torch.Tensor) -> torch.Tensor:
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
        N, _, T_in, H_in, W_in = x_q.shape
        C_out, _, kT, kH, kW = self.module.weight.shape
        sT, sH, sW = self.module.stride
        dT, dH, dW = self.module.dilation
        groups = self.module.groups

        # Parse padding into explicit per-side values.
        (
            pad_t_front,
            pad_t_back,
            pad_h_top,
            pad_h_bottom,
            pad_w_left,
            pad_w_right,
        ) = self._parse_padding(self.module.padding)

        no_padding = (
            pad_t_front == 0
            and pad_t_back == 0
            and pad_h_top == 0
            and pad_h_bottom == 0
            and pad_w_left == 0
            and pad_w_right == 0
        )

        # Get quantized weight.
        w = self.module.weight
        if self._mode is Mode.QUANT:
            w = self.obs_weight.fake_quant(w)

        # Check for special case:
        # - kernel_size = input_size
        # - stride = kernel_size
        # - padding = 0
        # - dilation = 1
        # - groups = 1
        is_special_case = (
            (kT, kH, kW) == (T_in, H_in, W_in)
            and (sT, sH, sW) == (kT, kH, kW)
            and no_padding
            and (dT, dH, dW) == (1, 1, 1)
            and groups == 1
        )

        # Special case: Conv3d reduces to matrix multiplication
        if is_special_case:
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
        T_out = (T_padded - dT * (kT - 1) - 1) // sT + 1
        H_out = (H_in + pad_h_top + pad_h_bottom - dH * (kH - 1) - 1) // sH + 1
        W_out = (W_in + pad_w_left + pad_w_right - dW * (kW - 1) - 1) // sW + 1

        if T_out <= 0 or H_out <= 0 or W_out <= 0:
            raise RuntimeError(
                "Calculated output size is too small: "
                f"T_out={T_out}, H_out={H_out}, W_out={W_out}"
            )

        # Create dynamic observers on first forward pass.
        if not self._dynamic_obs_calibrated:
            if self._mode is Mode.QUANT:
                raise RuntimeError(
                    "Trying to quantize without calibration. Need to calibrate first."
                )
            self._create_dynamic_observers(kT, T_out)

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
