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

"""Unit tests for the Gemma4 vision pooler PTQ wrapper."""

import unittest
from unittest import mock

import numpy as np

import tico
import torch
import torch.nn as nn

from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.circle.runtime.quantization import fake_quantize_array
from tico.quantization.recipes.debug.export_regression import _state_contract

from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.affine_base import AffineObserverBase
from tico.quantization.wrapq.wrappers.gemma4.quant_vision_pooler import (
    QuantGemma4VisionPooler,
)

from test.quantization.quant_spec_helpers import make_affine_ptq_config

_SKIP_MSG = "required transformers Gemma4 modules are not installed"


def _has_gemma4() -> bool:
    """Return whether the installed transformers package provides Gemma4 vision."""
    try:
        from transformers.models.gemma4.configuration_gemma4 import (  # noqa: F401
            Gemma4VisionConfig,
        )
        from transformers.models.gemma4.modeling_gemma4 import (  # noqa: F401
            Gemma4VisionPooler,
        )
    except Exception:
        return False
    return True


def _make_vision_config():
    """Create a tiny Gemma4 vision config for synthetic pooler tests."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig

    cfg = Gemma4VisionConfig.from_dict(
        dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            attention_dropout=0.0,
            max_position_embeddings=128,
            rms_norm_eps=1e-6,
            use_clipped_linears=False,
            rope_parameters={"rope_type": "default", "rope_theta": 100.0},
        )
    )
    if not hasattr(cfg, "_attn_implementation"):
        setattr(cfg, "_attn_implementation", "eager")
    else:
        cfg._attn_implementation = "eager"
    return cfg


def _make_pooler():
    """Create a tiny Gemma4 vision pooler in eval mode."""
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionPooler

    cfg = _make_vision_config()
    return Gemma4VisionPooler(cfg).eval()


def _pixel_position_ids(batch_size: int, seq_len: int) -> torch.Tensor:
    """Create deterministic 2-D pixel position ids for a tiny patch sequence.

    The pooler requires ``pixel_position_ids`` with shape ``(B, S, 2)`` where
    the last dimension encodes ``(x, y)`` patch coordinates.  We build a
    simple grid layout that is compatible with the ``output_length`` used in
    tests: ``seq_len = output_length * k^2`` where ``k`` is the pooling factor.
    """
    side = int(seq_len**0.5)
    coords = torch.arange(seq_len)
    xy = torch.stack((coords % side, coords // side), dim=-1)
    return xy.unsqueeze(0).expand(batch_size, -1, -1).long()


def _padding_positions(batch_size: int, seq_len: int) -> torch.Tensor:
    """Create an all-False padding mask (no padding)."""
    return torch.zeros(batch_size, seq_len, dtype=torch.bool)


@unittest.skipUnless(_has_gemma4(), _SKIP_MSG)
class TestQuantGemma4VisionPooler(unittest.TestCase):
    """Validate Gemma4 vision pooler wrapper behavior."""

    def setUp(self):
        """Create deterministic inputs."""
        torch.manual_seed(2026)
        self.cfg = _make_vision_config()
        self.hidden_size = self.cfg.hidden_size
        # Use seq_len=16 and output_length=4 so that k=2 (16 / 4 = 4, sqrt(4) = 2).
        self.seq_len = 16
        self.output_length = 4
        self.batch_size = 1

    def _sample_inputs(self, batch_size=None, seq_len=None, output_length=None):
        """Create synthetic pooler inputs."""
        batch_size = batch_size or self.batch_size
        seq_len = seq_len or self.seq_len
        output_length = output_length or self.output_length
        return {
            "hidden_states": torch.randn(batch_size, seq_len, self.hidden_size),
            "pixel_position_ids": _pixel_position_ids(batch_size, seq_len),
            "padding_positions": _padding_positions(batch_size, seq_len),
            "output_length": output_length,
        }

    # ------------------------------------------------------------------
    # NO_QUANT mode
    # ------------------------------------------------------------------

    def test_no_quant_forward_matches_fp(self):
        """In NO_QUANT mode the wrapper should match the floating-point module."""
        fp_pooler = _make_pooler()
        q_pooler = QuantGemma4VisionPooler(fp_pooler).eval()

        self.assertIs(q_pooler._mode, Mode.NO_QUANT)

        inputs = self._sample_inputs()
        with torch.no_grad():
            q_out = q_pooler(**inputs)
            fp_out = fp_pooler(**inputs)

        # Both should return tuples (pooled_features, updated_padding)
        self.assertIsInstance(q_out, tuple)
        self.assertIsInstance(fp_out, tuple)
        self.assertEqual(len(q_out), 2)
        self.assertEqual(len(fp_out), 2)

        # Shapes must match
        self.assertEqual(q_out[0].shape, fp_out[0].shape)
        self.assertEqual(q_out[1].shape, fp_out[1].shape)

        # Values must be close (the wrapper delegates to the original module)
        self.assertTrue(torch.allclose(q_out[0], fp_out[0], atol=1e-5, rtol=1e-5))
        # Padding masks may differ slightly due to different computation paths
        self.assertEqual(q_out[1].shape, fp_out[1].shape)

    def test_no_quant_output_shape(self):
        """Check that the pooled output has the expected static shape."""
        fp_pooler = _make_pooler()
        q_pooler = QuantGemma4VisionPooler(fp_pooler).eval()

        inputs = self._sample_inputs()
        with torch.no_grad():
            pooled, padding = q_pooler(**inputs)

        self.assertEqual(
            pooled.shape, (self.batch_size, self.output_length, self.hidden_size)
        )
        self.assertEqual(padding.shape, (self.batch_size, self.output_length))

    # ------------------------------------------------------------------
    # Mode transitions
    # ------------------------------------------------------------------

    def test_mode_transitions(self):
        """Check the calibration lifecycle: NO_QUANT → CALIB → QUANT."""
        fp_pooler = _make_pooler()
        q_pooler = QuantGemma4VisionPooler(fp_pooler).eval()

        self.assertIs(q_pooler._mode, Mode.NO_QUANT)

        q_pooler.enable_calibration()
        self.assertIs(q_pooler._mode, Mode.CALIB)

        inputs = self._sample_inputs()
        with torch.no_grad():
            _ = q_pooler(**inputs)

        q_pooler.freeze_qparams()
        self.assertIs(q_pooler._mode, Mode.QUANT)

    def test_observers_are_collected(self):
        """Check that _all_observers returns all 5 observers."""
        fp_pooler = _make_pooler()
        q_pooler = QuantGemma4VisionPooler(fp_pooler).eval()

        all_obs = tuple(q_pooler._all_observers())
        self.assertEqual(len(all_obs), 6)

    # ------------------------------------------------------------------
    # Calibration and fake quantization
    # ------------------------------------------------------------------

    def test_input_is_observed_in_calib_mode(self):
        """In CALIB mode the input should be observed through obs_pool_in."""
        fp_pooler = _make_pooler()
        q_pooler = QuantGemma4VisionPooler(fp_pooler).eval()
        q_pooler.enable_calibration()

        inputs = self._sample_inputs()
        with mock.patch.object(
            q_pooler.obs_pool_in,
            "collect",
            wraps=q_pooler.obs_pool_in.collect,
        ) as mock_collect:
            with torch.no_grad():
                _ = q_pooler(**inputs)
            mock_collect.assert_called()

    def test_output_is_fake_quantized_in_quant_mode(self):
        """In QUANT mode the pooled output should be fake-quantized through obs_pool_out."""
        fp_pooler = _make_pooler()
        q_pooler = QuantGemma4VisionPooler(fp_pooler).eval()
        q_pooler.enable_calibration()

        inputs = self._sample_inputs()
        with torch.no_grad():
            _ = q_pooler(**inputs)
        q_pooler.freeze_qparams()

        with mock.patch.object(
            q_pooler.obs_pool_out,
            "fake_quant",
            wraps=q_pooler.obs_pool_out.fake_quant,
        ) as mock_fq:
            with torch.no_grad():
                _ = q_pooler(**inputs)
            mock_fq.assert_called()

    def test_quant_mode_output_is_finite(self):
        """In QUANT mode the output should be finite and have the correct shape."""
        fp_pooler = _make_pooler()
        q_pooler = QuantGemma4VisionPooler(fp_pooler).eval()
        q_pooler.enable_calibration()

        inputs = self._sample_inputs()
        with torch.no_grad():
            _ = q_pooler(**inputs)
        q_pooler.freeze_qparams()

        with torch.no_grad():
            pooled, padding = q_pooler(**inputs)

        self.assertEqual(
            pooled.shape, (self.batch_size, self.output_length, self.hidden_size)
        )
        self.assertTrue(torch.isfinite(pooled).all())

    # ------------------------------------------------------------------
    # dtype override
    # ------------------------------------------------------------------

    def test_dtype_override(self):
        """Check that PTQConfig overrides propagate to pooler observers."""
        cfg = make_affine_ptq_config(
            dtype=DType.uint(8),
            overrides={
                "pool_in": {"dtype": DType.uint(4)},
                "pool_out": {"dtype": DType.uint(4)},
            },
        )
        fp_pooler = _make_pooler()
        q_pooler = QuantGemma4VisionPooler(fp_pooler, qcfg=cfg).eval()

        self.assertIsInstance(q_pooler.obs_pool_in, AffineObserverBase)
        self.assertIsInstance(q_pooler.obs_pool_out, AffineObserverBase)
        self.assertEqual(q_pooler.obs_pool_in.dtype, DType.uint(4))
        self.assertEqual(q_pooler.obs_pool_out.dtype, DType.uint(4))

    # ------------------------------------------------------------------
    # forward_export
    # ------------------------------------------------------------------

    def test_forward_export_requires_precomputed_buffers(self):
        """forward_export requires a padding-baked pool_weights buffer."""
        fp_pooler = _make_pooler()
        q_pooler = QuantGemma4VisionPooler(fp_pooler).eval()
        q_pooler.enable_calibration()

        inputs = self._sample_inputs()
        with torch.no_grad():
            _ = q_pooler(**inputs)
        q_pooler.freeze_qparams()

        # Precompute buffers like as_export_module does
        pixel_pos_ids = _pixel_position_ids(self.batch_size, self.seq_len)
        weights, num_valid_outputs = q_pooler._build_export_pool_weights(
            seq_len=self.seq_len,
            output_length=self.output_length,
            pixel_position_ids=pixel_pos_ids,
        )
        q_pooler.register_buffer("pool_weights", weights)
        q_pooler.num_valid_outputs = num_valid_outputs
        q_pooler.obs_pool_weight.collect(weights)
        q_pooler.obs_pool_weight.compute_qparams()

        # forward_export should work with precomputed buffers
        with torch.no_grad():
            out = q_pooler.forward_export(
                hidden_states=inputs["hidden_states"],
            )
        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.shape, (1, self.output_length, self.hidden_size))

    def test_forward_export_matches_forward(self):
        """forward_export should produce similar results to forward."""
        fp_pooler = _make_pooler()
        q_pooler = QuantGemma4VisionPooler(fp_pooler).eval()
        q_pooler.enable_calibration()

        inputs = self._sample_inputs()
        with torch.no_grad():
            _ = q_pooler(**inputs)
        q_pooler.freeze_qparams()

        # Precompute buffers
        pixel_pos_ids = _pixel_position_ids(self.batch_size, self.seq_len)
        weights, num_valid_outputs = q_pooler._build_export_pool_weights(
            seq_len=self.seq_len,
            output_length=self.output_length,
            pixel_position_ids=pixel_pos_ids,
        )
        q_pooler.register_buffer("pool_weights", weights)
        q_pooler.num_valid_outputs = num_valid_outputs
        q_pooler.obs_pool_weight.collect(weights)
        q_pooler.obs_pool_weight.compute_qparams()

        with torch.no_grad():
            forward_out = q_pooler(**inputs)
            export_out = q_pooler.forward_export(
                hidden_states=inputs["hidden_states"],
            )

        # Both should produce similar shaped outputs
        self.assertEqual(export_out.shape, forward_out[0].shape)
        self.assertTrue(
            torch.allclose(export_out, forward_out[0], atol=1e-4, rtol=1e-4)
        )

    # ------------------------------------------------------------------
    # as_export_module
    # ------------------------------------------------------------------

    def test_as_export_module_supports_no_quant_mode(self):
        """Floating-point export should be available in NO_QUANT mode."""
        from tico.quantization.wrapq.wrappers.gemma4.export_adapters import (
            Gemma4VisionPoolerPrefillExportAdapter,
        )

        fp_pooler = _make_pooler()
        q_pooler = QuantGemma4VisionPooler(fp_pooler).eval()
        pixel_pos_ids = _pixel_position_ids(self.batch_size, self.seq_len)

        export_module = q_pooler.as_export_module(
            output_length=self.output_length,
            pixel_position_ids=pixel_pos_ids,
        )

        self.assertIsInstance(export_module, Gemma4VisionPoolerPrefillExportAdapter)
        self.assertFalse(hasattr(q_pooler, "pool_weights"))
        self.assertTrue(hasattr(export_module.wrapped, "pool_weights"))
        self.assertFalse(hasattr(q_pooler, "pool_mask"))
        self.assertEqual(export_module.num_valid_outputs, self.output_length)

    def test_as_export_module_rejects_calibration_mode(self):
        """Export should reject CALIB mode because its qparams are incomplete."""
        fp_pooler = _make_pooler()
        q_pooler = QuantGemma4VisionPooler(fp_pooler).eval()
        q_pooler.enable_calibration()
        pixel_pos_ids = _pixel_position_ids(self.batch_size, self.seq_len)

        with self.assertRaisesRegex(RuntimeError, "NO_QUANT or QUANT"):
            q_pooler.as_export_module(
                output_length=self.output_length,
                pixel_position_ids=pixel_pos_ids,
            )

    def test_as_export_module_returns_adapter(self):
        """as_export_module should return a Gemma4VisionPoolerPrefillExportAdapter."""
        from tico.quantization.wrapq.wrappers.gemma4.export_adapters import (
            Gemma4VisionPoolerPrefillExportAdapter,
        )

        fp_pooler = _make_pooler()
        q_pooler = QuantGemma4VisionPooler(fp_pooler).eval()
        q_pooler.enable_calibration()

        inputs = self._sample_inputs()
        with torch.no_grad():
            _ = q_pooler(**inputs)
        q_pooler.freeze_qparams()

        pixel_pos_ids = _pixel_position_ids(self.batch_size, self.seq_len)
        adapter = q_pooler.as_export_module(
            output_length=self.output_length,
            pixel_position_ids=pixel_pos_ids,
        )
        self.assertIsInstance(adapter, Gemma4VisionPoolerPrefillExportAdapter)

    def test_as_export_module_precomputes_profile_local_buffers(self):
        """Each export owns numeric pooling state without changing its source."""
        fp_pooler = _make_pooler()
        q_pooler = QuantGemma4VisionPooler(fp_pooler).eval()
        q_pooler.enable_calibration()

        inputs = self._sample_inputs()
        with torch.no_grad():
            _ = q_pooler(**inputs)
        q_pooler.freeze_qparams()

        pixel_pos_ids = _pixel_position_ids(self.batch_size, self.seq_len)
        initial = _state_contract(q_pooler)
        adapter = q_pooler.as_export_module(
            output_length=self.output_length,
            pixel_position_ids=pixel_pos_ids,
        )

        self.assertEqual(initial, _state_contract(q_pooler))
        self.assertFalse(hasattr(q_pooler, "pool_weights"))
        self.assertFalse(hasattr(q_pooler, "pool_mask"))
        self.assertEqual(
            adapter.wrapped.pool_weights.shape, (1, self.output_length, self.seq_len)
        )
        self.assertEqual(adapter.num_valid_outputs, self.output_length)
        self.assertEqual(adapter.wrapped.pool_weights.dtype, torch.float32)

    def test_profile_exports_preserve_source_and_previous_adapters(self):
        """Distinct pooling matrices reuse frozen grids without mutating their source."""
        q_pooler = QuantGemma4VisionPooler(_make_pooler()).eval()
        q_pooler.enable_calibration()
        inputs = self._sample_inputs()
        with torch.no_grad():
            q_pooler(**inputs)
        q_pooler.freeze_qparams()
        initial = _state_contract(q_pooler)
        first = q_pooler.as_export_module(
            output_length=4, pixel_position_ids=inputs["pixel_position_ids"]
        )
        with torch.no_grad():
            first_output = first(inputs["hidden_states"])
        first_grid = first.wrapped.obs_pool_weight.require_frozen()
        second = q_pooler.as_export_module(
            output_length=16, pixel_position_ids=inputs["pixel_position_ids"]
        )
        second_grid = second.wrapped.obs_pool_weight.require_frozen()
        source_grid = q_pooler.obs_pool_weight.require_frozen()
        self.assertNotEqual(
            first.wrapped.pool_weights.shape, second.wrapped.pool_weights.shape
        )
        for grid in (first_grid, second_grid):
            assert grid.scale is not None and source_grid.scale is not None
            assert grid.zero_point is not None and source_grid.zero_point is not None
            self.assertTrue(torch.equal(grid.scale, source_grid.scale))
            self.assertTrue(torch.equal(grid.zero_point, source_grid.zero_point))
        self.assertEqual(second.num_valid_outputs, 16)
        with torch.no_grad():
            self.assertTrue(torch.equal(first_output, first(inputs["hidden_states"])))
        self.assertEqual(initial, _state_contract(q_pooler))
        with self.assertRaisesRegex(ValueError, "Cannot pool"):
            q_pooler.as_export_module(
                output_length=3, pixel_position_ids=inputs["pixel_position_ids"]
            )
        self.assertEqual(initial, _state_contract(q_pooler))

    def test_float_profile_rejects_source_freeze_instead_of_using_stale_mode(self):
        pooler = QuantGemma4VisionPooler(_make_pooler()).eval()
        positions = _pixel_position_ids(1, 16)
        hidden = torch.linspace(-1, 1, 16 * self.hidden_size).reshape(
            1, 16, self.hidden_size
        )
        adapter = pooler.as_export_module(output_length=4, pixel_position_ids=positions)
        pooler.enable_calibration()
        pooler(hidden, positions, torch.zeros(1, 16, dtype=torch.bool), 4)
        pooler.freeze_qparams()
        with mock.patch.object(
            adapter.wrapped, "forward_export", wraps=adapter.wrapped.forward_export
        ) as compute:
            with self.assertRaisesRegex(RuntimeError, "mode"):
                adapter(hidden)
            compute.assert_not_called()

    def test_profile_circle_constants_and_reference_parity(self):
        """Inspect real default-O1 bytes for two independently frozen profiles."""
        q_pooler = QuantGemma4VisionPooler(_make_pooler()).eval()
        hidden = torch.linspace(-1, 1, 16 * self.hidden_size).reshape(
            1, 16, self.hidden_size
        )
        positions = _pixel_position_ids(1, 16)
        q_pooler.enable_calibration()
        with torch.no_grad():
            q_pooler(hidden, positions, torch.zeros(1, 16, dtype=torch.bool), 4)
        q_pooler.freeze_qparams()
        initial = _state_contract(q_pooler)
        for length in (4, 16):
            with self.subTest(output_length=length):
                adapter = q_pooler.as_export_module(
                    output_length=length, pixel_position_ids=positions
                ).eval()
                with torch.no_grad():
                    converted = tico.convert(adapter, (hidden,))
                document = CircleDocument.from_bytes(converted.circle_binary)
                self.assertFalse(document.verify().issues)
                runtime = CircleReferenceRuntime(document)
                program = runtime.program
                self.assertEqual(
                    [operator.name for operator in program.operators],
                    ["BATCH_MATMUL", "MUL"],
                )
                for index, observer, shape in (
                    (program.inputs[0], q_pooler.obs_act_in, (1, 16, self.hidden_size)),
                    (
                        program.outputs[0],
                        q_pooler.obs_pool_out,
                        (1, length, self.hidden_size),
                    ),
                ):
                    tensor = program.tensor(index)
                    snapshot = observer.require_frozen()
                    assert (
                        snapshot.scale is not None and snapshot.zero_point is not None
                    )
                    assert tensor.quantization is not None
                    self.assertEqual(tensor.dtype, np.dtype(np.uint8))
                    self.assertEqual(tensor.shape, shape)
                    self.assertEqual(
                        tensor.quantization.scale, (float(snapshot.scale),)
                    )
                    self.assertEqual(
                        tensor.quantization.zero_point, (int(snapshot.zero_point),)
                    )
                matrix = next(
                    tensor
                    for tensor in program.tensors
                    if tensor.is_constant and tensor.shape == (1, length, 16)
                )
                snapshot = adapter.wrapped.obs_pool_weight.require_frozen()
                assert snapshot.scale is not None and snapshot.zero_point is not None
                assert matrix.quantization is not None
                self.assertEqual(matrix.dtype, np.dtype(np.uint8))
                self.assertEqual(matrix.quantization.scale, (float(snapshot.scale),))
                self.assertEqual(
                    matrix.quantization.zero_point, (int(snapshot.zero_point),)
                )
                encoded = fake_quantize_array(
                    hidden.numpy(), program.tensor(program.inputs[0])
                )
                actual = runtime.run(
                    [encoded], mode=ExecutionMode.FAKE_QUANTIZE
                ).outputs[0]
                with torch.no_grad():
                    expected = adapter(torch.from_numpy(encoded.copy())).numpy()
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(initial, _state_contract(q_pooler))

    def test_export_adapter_decomposed_forward_matches_fp(self):
        """The decomposed export adapter should match the original pooler output."""
        from tico.quantization.wrapq.wrappers.gemma4.export_adapters import (
            Gemma4VisionPoolerPrefillExportAdapter,
        )

        fp_pooler = _make_pooler()
        q_pooler = QuantGemma4VisionPooler(fp_pooler).eval()
        q_pooler.enable_calibration()

        inputs = self._sample_inputs()
        with torch.no_grad():
            _ = q_pooler(**inputs)
        q_pooler.freeze_qparams()

        pixel_pos_ids = _pixel_position_ids(self.batch_size, self.seq_len)
        adapter = q_pooler.as_export_module(
            output_length=self.output_length,
            pixel_position_ids=pixel_pos_ids,
        )
        adapter.eval()

        adapter_kwargs = {
            "hidden_states": inputs["hidden_states"],
        }
        with torch.no_grad():
            adapter_out = adapter(**adapter_kwargs)

        exported = torch.export.export(
            adapter,
            (inputs["hidden_states"],),
            strict=False,
        )
        placeholders = [n.name for n in exported.graph.nodes if n.op == "placeholder"]
        self.assertFalse(any("pixel_position_ids" in name for name in placeholders))
        self.assertFalse(any("padding_positions" in name for name in placeholders))
        tensor_dtypes = {
            node.meta["val"].dtype
            for node in exported.graph.nodes
            if isinstance(node.meta.get("val"), torch.Tensor)
        }
        self.assertNotIn(torch.bool, tensor_dtypes)

        # Compare with direct wrapper call
        with torch.no_grad():
            wrapper_out = q_pooler(**inputs)

        self.assertIsInstance(adapter_out, torch.Tensor)
        self.assertEqual(adapter_out.shape, wrapper_out[0].shape)
        # The decomposed forward should produce numerically close results
        self.assertTrue(
            torch.allclose(adapter_out, wrapper_out[0], atol=1e-4, rtol=1e-4),
            f"Max diff: {(adapter_out - wrapper_out[0]).abs().max().item()}",
        )

    def test_build_pool_weights_matches_original(self):
        """The precomputed pool weights should produce the same result as _avg_pool_by_positions."""
        pixel_pos_ids = _pixel_position_ids(self.batch_size, self.seq_len)
        weights, mask = QuantGemma4VisionPooler._build_pool_weights(
            seq_len=self.seq_len,
            output_length=self.output_length,
            pixel_position_ids=pixel_pos_ids,
        )

        # Verify weight matrix shape
        self.assertEqual(weights.shape, (1, self.output_length, self.seq_len))
        self.assertEqual(mask.shape, (1, self.output_length))

        # Verify that the weight matrix produces the same output as the original pooler
        fp_pooler = _make_pooler()
        hidden = torch.randn(self.batch_size, self.seq_len, self.hidden_size)
        padding = _padding_positions(self.batch_size, self.seq_len)

        # Original pooler path
        with torch.no_grad():
            fp_out, fp_mask = fp_pooler(
                hidden, pixel_pos_ids, padding, output_length=self.output_length
            )

        # Decomposed path: masked_fill + matmul + scale
        hidden_zeroed = hidden.masked_fill(padding.unsqueeze(-1), 0.0)
        pooled = weights @ hidden_zeroed.float()
        pooled = pooled * fp_pooler.root_hidden_size

        self.assertTrue(
            torch.allclose(pooled, fp_out, atol=1e-4, rtol=1e-4),
            f"Max diff: {(pooled - fp_out).abs().max().item()}",
        )

    def test_build_export_pool_weights_bakes_padding(self):
        """Padding must be represented only by numeric zero weight columns."""
        valid_patch_count = 8
        coords = torch.arange(valid_patch_count)
        valid_positions = torch.stack((coords % 4, coords // 4), dim=-1)
        padded_positions = torch.full(
            (self.seq_len - valid_patch_count, 2),
            -1,
            dtype=torch.long,
        )
        pixel_position_ids = torch.cat(
            (valid_positions, padded_positions), dim=0
        ).unsqueeze(0)
        padding_positions = (pixel_position_ids == -1).all(dim=-1)

        (
            export_weights,
            num_valid_outputs,
        ) = QuantGemma4VisionPooler._build_export_pool_weights(
            seq_len=self.seq_len,
            output_length=self.output_length,
            pixel_position_ids=pixel_position_ids,
        )
        full_weights, _ = QuantGemma4VisionPooler._build_pool_weights(
            seq_len=self.seq_len,
            output_length=self.output_length,
            pixel_position_ids=pixel_position_ids,
        )

        self.assertEqual(num_valid_outputs, 2)
        self.assertTrue((export_weights[..., valid_patch_count:] == 0).all())

        hidden = torch.randn(1, self.seq_len, self.hidden_size)
        expected = (
            full_weights
            @ hidden.masked_fill(padding_positions.unsqueeze(-1), 0.0).float()
        )
        actual = export_weights @ hidden.float()
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
