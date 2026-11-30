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
from tico.circle.runtime import ExecutionMode, run_circle
from tico.quantization.recipes.export.gemma4 import _export_gemma4_vision_stages
from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
    Gemma4StaticVisionProfile,
)
from tico.quantization.wrapq.wrappers.gemma4.vision_split_export import (
    build_gemma4_vision_split_export_bundle,
)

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
        name="tiny_padded",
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
    """Reuse the real two-layer fixture and its frozen-state comparison helpers."""

    _assert_observer_state = (
        encoder_test.TestGemma4VisionEncoderExport._assert_observer_state
    )

    def _build(self, *, quantized, spatial_pooling=True):
        helper = encoder_test.TestGemma4VisionEncoderExport()
        model, _, pixels, before = helper._build(quantized=quantized, padded=True)
        bundle = build_gemma4_vision_split_export_bundle(
            model,
            pixel_position_ids=_profile().build_image_position_ids(),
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
                    self.assertEqual(pooled.shape, (1, 2, 8))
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
                        "attention_mask",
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
                bundle.encoder.attention_mask_observer,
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
                    model, bundle, pixels, before = self._build(
                        quantized=quantized, spatial_pooling=spatial_pooling
                    )
                    output_dir = Path(tmpdir)
                    tag = "q" if quantized else "f32"
                    _export_gemma4_vision_stages(
                        gemma_model=model,
                        qvision=model.vision_tower,
                        profile=_profile(),
                        pixel_values=pixels,
                        pixel_position_ids=_profile().build_image_position_ids(),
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
                            "attention_mask",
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
                            "attention_mask",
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
                    self.assertEqual(len(graphs[1].inputs), 4)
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
