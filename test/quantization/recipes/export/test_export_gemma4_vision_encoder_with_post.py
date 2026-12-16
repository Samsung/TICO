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

"""Checkpoint-free numerical and serialized contracts for the two-stage vision path."""

import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

import tico
import torch

from circle_schema import circle as circle_schema
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode, run_circle
from tico.quantization.recipes.export.gemma4 import _export_gemma4_vision_stages
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
    DEFAULT_GEMMA4_STATIC_VISION_PROFILE,
    Gemma4StaticVisionProfile,
    get_gemma4_static_vision_profile,
)
from tico.quantization.wrapq.wrappers.gemma4.vision_split_export import (
    build_gemma4_vision_split_export_bundle,
)

from test.quantization.quant_spec_helpers import make_affine_ptq_config

try:
    from quantization.recipes.export import (
        test_export_gemma4_vision_encoder as encoder_test,
    )
except ModuleNotFoundError:
    from test.quantization.recipes.export import (
        test_export_gemma4_vision_encoder as encoder_test,
    )


def _profile():
    """One valid pooled token and one padded pooled slot exercise finalization."""
    return Gemma4StaticVisionProfile(
        name="custom",
        visual_start_idx=0,
        num_visual_tokens=1,
        max_soft_tokens=2,
        patch_grid_height=2,
        patch_grid_width=2,
        patch_size=1,
        pooling_kernel_size=2,
    )


@unittest.skipUnless(
    encoder_test._has_gemma4_vision(), "transformers Gemma4 vision is unavailable"
)
class TestGemma4VisionEncoderWithPostExport(unittest.TestCase):
    """Exercise real vision fixtures and their frozen-state comparison helpers."""

    _assert_observer_state = (
        encoder_test.TestGemma4VisionEncoderExport._assert_observer_state
    )

    def _build(self, *, quantized, spatial_pooling=True):
        helper = encoder_test.TestGemma4VisionEncoderExport()
        model, _, pixels, before = helper._build(quantized=quantized, padded=True)
        bundle = build_gemma4_vision_split_export_bundle(
            model,
            pixel_position_ids=_profile().build_image_position_ids(compact=True),
            output_dtype=pixels.dtype,
            spatial_pooling=spatial_pooling,
        )
        for stage in (
            bundle.monolithic,
            bundle.patch_embedder,
            bundle.encoder_with_post,
        ):
            stage.eval()
        self._assert_observer_state(before, model)
        # Include the prepared profile observers when checking execution/export.
        return model, bundle, pixels, encoder_test._observer_state(model)

    def _build_compact(self, *, quantized, spatial_pooling):
        """Collect deployment statistics on compact inputs before static export."""
        torch.manual_seed(17)
        profile = _profile()
        model = encoder_test.TinyVisionOwner(
            qcfg=make_affine_ptq_config(
                dtype=DType.int(16),
                model_args={
                    "vision": {
                        key: value
                        for key, value in profile.to_vision_model_args().items()
                        if key != "profile"
                    }
                },
            )
        ).eval()
        pixels = torch.rand(1, profile.graph_num_patches, profile.patch_vector_size)
        positions = profile.build_image_position_ids(compact=True)
        if quantized:
            model.enable_calibration()
            with torch.no_grad():
                model(pixels, positions)
            model.freeze_qparams()
        bundle = build_gemma4_vision_split_export_bundle(
            model,
            pixel_position_ids=positions,
            output_dtype=pixels.dtype,
            spatial_pooling=spatial_pooling,
            static_profile=profile,
        )
        for stage in (
            bundle.monolithic,
            bundle.patch_embedder,
            bundle.encoder_with_post,
        ):
            stage.eval()
        return model, bundle, pixels, encoder_test._observer_state(model)

    def _build_spatial(self, *, quantized):
        """Keep the supported geometry while shrinking only the real encoder."""
        from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig

        profile = get_gemma4_static_vision_profile(DEFAULT_GEMMA4_STATIC_VISION_PROFILE)
        config = Gemma4VisionConfig(
            hidden_size=4,
            intermediate_size=8,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=4,
            patch_size=profile.patch_size,
            position_embedding_size=max(
                profile.patch_grid_height, profile.patch_grid_width
            ),
            pooling_kernel_size=profile.pooling_kernel_size,
            attention_dropout=0.0,
            use_clipped_linears=False,
            rope_parameters={"rope_type": "default", "rope_theta": 100.0},
            standardize=True,
        )
        profile.validate(vision_config=config)
        torch.manual_seed(17)
        # The standalone spatial-pooler test uses this scalar INT16 policy;
        # its generated pooling-weight grid preserves the coefficient exactly.
        model = encoder_test.TinyVisionOwner(
            vision_config=config,
            qcfg=make_affine_ptq_config(dtype=DType.int(16)),
        ).eval()
        pixels = torch.rand(1, profile.num_patches, profile.patch_vector_size)
        pixels[:, profile.num_valid_patches :] = 0
        positions = profile.build_image_position_ids()
        if quantized:
            model.enable_calibration()
            with torch.no_grad():
                model(pixels, positions)
            model.freeze_qparams()
        pixels, positions = profile.compact_inputs(pixels, positions)
        before = encoder_test._observer_state(model)
        bundle = build_gemma4_vision_split_export_bundle(
            model,
            pixel_position_ids=positions,
            output_dtype=pixels.dtype,
            spatial_pooling=True,
        )
        for stage in (
            bundle.monolithic,
            bundle.patch_embedder,
            bundle.encoder_with_post,
        ):
            stage.eval()
        self._assert_observer_state(before, model)
        return model, bundle, pixels, profile

    def _assert_spatial_circle_matches_pipeline(self, *, quantized):
        """Execute actual AveragePool through the full tail, including padding/std.

        Frozen INT16 runs in reference FAKE_QUANTIZE mode, not a native integer
        or NPU backend. Compare serialized graphs on the same reference runtime;
        eager kernels can accumulate rounding across several quantized stages.
        """
        with torch.no_grad():
            model, bundle, pixels, profile = self._build_spatial(quantized=quantized)
            pooler = bundle.pooler.wrapped
            self.assertIsNotNone(pooler.spatial_profile)
            self.assertEqual(pooler.spatial_profile, profile)
            self.assertEqual(bundle.encoder.quantized, quantized)
            if quantized:
                for observer in (
                    pooler.obs_act_in,
                    pooler.obs_pool_in,
                    pooler.obs_pool_matmul_out,
                    pooler.obs_pool_out,
                ):
                    state = observer.require_frozen()
                    self.assertEqual(observer.dtype, DType.int(16))
                    self.assertIsNone(observer.channel_axis)
                    self.assertEqual(state.kind, "affine")
                    self.assertTrue(state.fake_quant_enabled)
                self.assertTrue(
                    pooler.obs_pool_weight.require_frozen().fake_quant_enabled
                )
                torch.testing.assert_close(
                    pooler.obs_pool_weight.fake_quant(pooler.pool_weights),
                    pooler.pool_weights,
                    rtol=0,
                    atol=0,
                )
            before = encoder_test._observer_state(model)
            hidden = bundle.patch_embedder(pixels)
            context = encoder_test._context(bundle)
            encoded = bundle.encoder(hidden, *context)
            pooled = bundle.pooler(encoded)
            self.assertEqual(
                pooled.shape,
                (1, profile.num_visual_tokens, model.vision_tower.config.hidden_size),
            )
            self.assertEqual(
                torch.count_nonzero(pooled[:, profile.num_visual_tokens :]).item(), 0
            )
            expected = bundle.post_projection(pooled)
            torch.testing.assert_close(
                expected, bundle.monolithic(pixels), rtol=0, atol=0
            )
            args = (hidden, *context)
            torch.testing.assert_close(
                bundle.encoder_with_post(*args), expected, rtol=0, atol=0
            )
            converted = tico.convert(bundle.encoder_with_post, args, strict=False)
            document = CircleDocument.from_bytes(converted.circle_binary)
            document.verify()
            runtime = CircleReferenceRuntime(document)
            program = runtime.program
            self.assertEqual(
                [op.name for op in program.operators].count("AVERAGE_POOL_2D"), 1
            )
            average_pool = next(
                op for op in program.operators if op.name == "AVERAGE_POOL_2D"
            )
            self.assertEqual(
                (average_pool.options.filterHeight, average_pool.options.filterWidth),
                (1, profile.pooling_kernel_size**2),
            )
            if quantized:
                for index in (
                    average_pool.inputs[0],
                    average_pool.outputs[0],
                    program.outputs[0],
                ):
                    self.assertEqual(program.tensor(index).dtype, np.dtype(np.int16))
            mode = ExecutionMode.FAKE_QUANTIZE if quantized else ExecutionMode.NATIVE
            actual = runtime.run(args, mode=mode).outputs[0]
            self.assertEqual(actual.shape, (profile.num_visual_tokens, 4))
            self.assertEqual(actual.dtype, np.dtype(np.float32))
            # The patch stage is shared. Convert only the three existing stages
            # after it, keeping the reference comparison checkpoint-free.
            split_result = hidden.numpy()
            for index, (stage, example_inputs) in enumerate(
                (
                    (bundle.encoder, args),
                    (bundle.pooler, (encoded,)),
                    (bundle.post_projection, (pooled,)),
                )
            ):
                split_circle = tico.convert(stage, example_inputs, strict=False)
                split_document = CircleDocument.from_bytes(split_circle.circle_binary)
                split_document.verify()
                split_runtime = CircleReferenceRuntime(split_document)
                if index == 1:
                    self.assertIn(
                        "AVERAGE_POOL_2D",
                        [op.name for op in split_runtime.program.operators],
                    )
                split_inputs = (
                    (split_result, *context) if index == 0 else (split_result,)
                )
                split_result = split_runtime.run(split_inputs, mode=mode).outputs[0]
            np.testing.assert_allclose(actual, split_result, rtol=1e-5, atol=1e-5)
            if not quantized:
                np.testing.assert_allclose(
                    actual, expected.numpy(), rtol=1e-5, atol=1e-5
                )
            self._assert_observer_state(before, model)

    def test_float_circle_uses_spatial_average_pool(self):
        """Default geometry must export and execute AveragePool in the composite."""
        self._assert_spatial_circle_matches_pipeline(quantized=False)

    def test_int16_circle_uses_spatial_average_pool(self):
        """Scalar frozen INT16 must activate AveragePool and run FAKE_QUANTIZE."""
        self._assert_spatial_circle_matches_pipeline(quantized=True)

    def test_eager_matches_four_stages_and_monolithic_with_padding_and_standardization(
        self,
    ):
        """Float and frozen INT16 retain valid-token slicing and nontrivial scaling."""
        for quantized in (False, True):
            for spatial_pooling in (False, True):
                with (
                    self.subTest(quantized=quantized, spatial_pooling=spatial_pooling),
                    torch.no_grad(),
                ):
                    model, bundle, pixels, before = self._build(
                        quantized=quantized, spatial_pooling=spatial_pooling
                    )
                    composite = bundle.encoder_with_post
                    self.assertIs(composite.encoder, bundle.encoder)
                    self.assertIs(composite.pooler, bundle.pooler)
                    self.assertIs(composite.post_projection, bundle.post_projection)
                    self.assertEqual(
                        tuple(dict(composite.named_children())),
                        ("encoder", "pooler", "post_projection"),
                    )
                    hidden = bundle.patch_embedder(pixels)
                    context = encoder_test._context(bundle)
                    encoded = bundle.encoder(hidden, *context)
                    pooled = bundle.pooler(encoded)
                    self.assertEqual(pooled.shape, (1, 1, 8))
                    four_stages = bundle.post_projection(pooled)
                    two_stages = composite(hidden, *context)
                    self.assertEqual(two_stages.shape, (1, 4))
                    self.assertEqual(two_stages.dtype, pixels.dtype)
                    torch.testing.assert_close(two_stages, four_stages, rtol=0, atol=0)
                    torch.testing.assert_close(
                        two_stages, bundle.monolithic(pixels), rtol=0, atol=0
                    )
                    # This negative comparison makes an embed_vision-only tail fail.
                    projection_only = bundle.post_projection.vision_projection(
                        pooled[:, :1].reshape(1, 8)
                    )
                    self.assertFalse(torch.allclose(two_stages, projection_only))
                    self._assert_observer_state(before, model)

    def test_existing_boundary_observers_are_preserved_inside_composite(self):
        """Joining graphs retains both applications of the frozen boundary grids."""
        model, bundle, pixels, before = self._build(quantized=True)
        pooler = bundle.pooler.wrapped
        with torch.no_grad():
            hidden = bundle.patch_embedder(pixels)
            with ExitStack() as stack:
                spies = [
                    stack.enter_context(
                        patch.object(observer, "fake_quant", wraps=observer.fake_quant)
                    )
                    for observer in (pooler.obs_act_in, pooler.obs_pool_out)
                ]
                bundle.encoder_with_post(hidden, *encoder_test._context(bundle))
                self.assertEqual([spy.call_count for spy in spies], [2, 2])
        self._assert_observer_state(before, model)

    def test_torch_export_uses_external_context_and_only_required_state(self):
        """Every layer and the full tail are captured without owner/template state."""
        for quantized in (False, True):
            with self.subTest(quantized=quantized), torch.no_grad():
                model, bundle, pixels, before = self._build(quantized=quantized)
                args = (bundle.patch_embedder(pixels), *encoder_test._context(bundle))
                composite = bundle.encoder_with_post
                exported = torch.export.export(composite, args, strict=False)
                self.assertEqual(
                    tuple(exported.graph_signature.user_inputs),
                    (
                        "hidden_states",
                        "position_embeddings_cos",
                        "position_embeddings_sin",
                    ),
                )
                placeholders = {
                    str(node.target): node
                    for node in exported.graph.nodes
                    if node.op == "placeholder"
                }
                for name in exported.graph_signature.user_inputs:
                    self.assertTrue(placeholders[name].users, name)
                parameters = tuple(exported.graph_signature.parameters)
                for index in range(2):
                    self.assertTrue(
                        any(
                            name.startswith(f"encoder.layers.{index}.")
                            for name in parameters
                        )
                    )
                self.assertTrue(
                    any(
                        name.startswith("post_projection.vision_projection.")
                        for name in parameters
                    )
                )
                self.assertTrue(
                    all(
                        name.startswith(
                            ("encoder.layers.", "post_projection.vision_projection.")
                        )
                        for name in parameters
                    )
                )
                buffers = tuple(exported.graph_signature.buffers)
                self.assertFalse(any("template" in name for name in buffers))
                self.assertIn("pooler.wrapped.pool_weights", buffers)
                self.assertIn("post_projection.std_bias", buffers)
                self.assertIn("post_projection.std_scale", buffers)
                # Exported operators also prove pooling and valid-token finalization
                # participate; numerical parity alone would miss an unused buffer.
                targets = {
                    str(node.target)
                    for node in exported.graph.nodes
                    if node.op == "call_function"
                }
                self.assertIn("aten.matmul.default", targets)
                self.assertIn("aten.slice.Tensor", targets)
                self.assertIn("aten.reshape.default", targets)
                self.assertIn("aten.sub.Tensor", targets)
                self.assertIn("aten.mul.Tensor", targets)
                torch.testing.assert_close(
                    exported.module()(*args), composite(*args), rtol=0, atol=0
                )
                self._assert_observer_state(before, model)

    def _assert_serialized_boundary(self, patch_graph, composite_graph, bundle):
        output = patch_graph.tensors[patch_graph.outputs[0]]
        input_ = composite_graph.tensors[composite_graph.inputs[0]]
        self.assertEqual(output.type, circle_schema.TensorType.TensorType.INT16)
        self.assertEqual(input_.type, output.type)
        np.testing.assert_array_equal(input_.shape, output.shape)
        for field in ("scale", "zeroPoint"):
            np.testing.assert_array_equal(
                getattr(input_.quantization, field), getattr(output.quantization, field)
            )
        self.assertEqual(
            input_.quantization.quantizedDimension,
            output.quantization.quantizedDimension,
        )
        for tensor_index, observer in zip(
            composite_graph.inputs,
            (
                bundle.encoder.input_observer,
                bundle.encoder.position_cos_observer,
                bundle.encoder.position_sin_observer,
            ),
        ):
            tensor = composite_graph.tensors[tensor_index]
            self.assertEqual(tensor.type, circle_schema.TensorType.TensorType.INT16)
            np.testing.assert_array_equal(
                tensor.quantization.scale,
                observer.frozen_state.scale.reshape(-1).numpy(),
            )
            np.testing.assert_array_equal(
                tensor.quantization.zeroPoint,
                observer.frozen_state.zero_point.reshape(-1).numpy(),
            )

    def test_real_circle_pipeline_routing_contract_and_reference_parity(self):
        """Saved two-stage files execute with external context in both pooler policies.

        INT16 files run in FAKE_QUANTIZE reference mode, exchanging real-valued
        FLOAT32 tensors. This does not validate a native integer backend.
        """
        for quantized in (False, True):
            for spatial_pooling in (False, True):
                with (
                    self.subTest(quantized=quantized, spatial_pooling=spatial_pooling),
                    tempfile.TemporaryDirectory() as tmpdir,
                    torch.no_grad(),
                ):
                    model, bundle, pixels, before = self._build_compact(
                        quantized=quantized, spatial_pooling=spatial_pooling
                    )
                    output_dir = Path(tmpdir)
                    tag = "q" if quantized else "f32"
                    _export_gemma4_vision_stages(
                        gemma_model=model,
                        qvision=model.vision_tower,
                        profile=_profile(),
                        pixel_values=pixels,
                        pixel_position_ids=_profile().build_image_position_ids(
                            compact=True
                        ),
                        text_hidden_size=4,
                        artifact_tag=tag,
                        output_dir=output_dir,
                        granularity="encoder_with_post",
                        spatial_pooling=spatial_pooling,
                        strict=False,
                    )
                    manifest = json.loads(
                        (output_dir / "vision_pipeline.json").read_text()
                    )
                    self.assertEqual(
                        [stage["id"] for stage in manifest["stages"]],
                        ["patch_embedder", "encoder_with_post"],
                    )
                    self.assertEqual(
                        {path.name for path in output_dir.glob("*.circle")},
                        {
                            f"vision_patch_embedder.{tag}.circle",
                            f"vision_encoder_with_post.{tag}.circle",
                        },
                    )
                    self.assertEqual(len(manifest["boundaries"]), 1)
                    boundary = manifest["boundaries"][0]
                    self.assertEqual(boundary["producer"], "patch_embedder")
                    self.assertEqual(boundary["consumer"], "encoder_with_post")
                    stage = manifest["stages"][1]
                    self.assertEqual(stage["num_layers"], 2)
                    self.assertEqual(
                        [entry["name"] for entry in stage["inputs"]],
                        [
                            "hidden_states",
                            "position_embeddings_cos",
                            "position_embeddings_sin",
                        ],
                    )
                    self.assertEqual(stage["outputs"][0]["name"], "visual_embeds")
                    self.assertEqual(stage["outputs"][0]["shape"], [1, 4])
                    self.assertEqual(manifest["profile"], _profile().name)
                    self.assertTrue(manifest["context_externalized"])
                    self.assertEqual(manifest["quantized_export"], quantized)
                    context_dict = torch.load(
                        output_dir / manifest["shared_encoder_inputs_artifact"],
                        weights_only=True,
                    )
                    context = tuple(
                        context_dict[name]
                        for name in (
                            "position_embeddings_cos",
                            "position_embeddings_sin",
                        )
                    )
                    circles = [
                        CircleDocument.load(output_dir / entry["artifact"])
                        for entry in manifest["stages"]
                    ]
                    for document in circles:
                        document.verify()
                    graphs = [document.model.subgraphs[0] for document in circles]
                    self.assertEqual(len(graphs[1].inputs), 3)
                    for index, contract in enumerate(
                        manifest["shared_encoder_inputs"], 1
                    ):
                        self.assertEqual(contract["dtype"], "float32")
                        self.assertEqual(
                            contract["abi_dtype"], "int16" if quantized else "float32"
                        )
                        tensor = graphs[1].tensors[graphs[1].inputs[index]]
                        self.assertEqual(
                            tensor.type,
                            (
                                circle_schema.TensorType.TensorType.INT16
                                if quantized
                                else circle_schema.TensorType.TensorType.FLOAT32
                            ),
                        )
                    for index in graphs[1].inputs:
                        self.assertTrue(
                            any(
                                index in operator.inputs
                                for operator in graphs[1].operators
                            )
                        )
                    final_output = graphs[1].tensors[graphs[1].outputs[0]]
                    np.testing.assert_array_equal(final_output.shape, [1, 4])
                    if quantized:
                        self._assert_serialized_boundary(graphs[0], graphs[1], bundle)
                    else:
                        self.assertEqual(
                            final_output.type,
                            circle_schema.TensorType.TensorType.FLOAT32,
                        )
                    mode = (
                        ExecutionMode.FAKE_QUANTIZE
                        if quantized
                        else ExecutionMode.NATIVE
                    )
                    binaries = [
                        (output_dir / entry["artifact"]).read_bytes()
                        for entry in manifest["stages"]
                    ]
                    patch_output = run_circle(
                        binaries[0], (pixels,), mode=mode
                    ).outputs[0]
                    actual = run_circle(
                        binaries[1], (patch_output, *context), mode=mode
                    ).outputs[0]
                    expected = bundle.monolithic(pixels).numpy()
                    # FP32 attention/matmul kernels may reassociate operations.
                    # INT16 fake-quant reference also uses floating-point kernels;
                    # it is not required to be bit-exact across different graphs.
                    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
                    hidden = bundle.patch_embedder(pixels)
                    encoded = bundle.encoder(hidden, *context)
                    pooled = bundle.pooler(encoded)
                    modules_and_args = (
                        (bundle.encoder, (hidden, *context)),
                        (bundle.pooler, (encoded,)),
                        (bundle.post_projection, (pooled,)),
                    )
                    four_stage = patch_output
                    for index, (module, args) in enumerate(modules_and_args):
                        circle = tico.convert(module, args, strict=False)
                        runtime_args = (
                            (four_stage, *context) if index == 0 else (four_stage,)
                        )
                        four_stage = run_circle(
                            circle.circle_binary, runtime_args, mode=mode
                        ).outputs[0]
                    monolithic = tico.convert(
                        bundle.monolithic, (pixels,), strict=False
                    )
                    monolithic_output = run_circle(
                        monolithic.circle_binary, (pixels,), mode=mode
                    ).outputs[0]
                    np.testing.assert_allclose(actual, four_stage, rtol=1e-5, atol=1e-5)
                    np.testing.assert_allclose(
                        actual, monolithic_output, rtol=1e-5, atol=1e-5
                    )
                    self._assert_observer_state(before, model)


if __name__ == "__main__":
    unittest.main()
