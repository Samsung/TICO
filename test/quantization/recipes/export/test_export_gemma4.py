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

try:
    from quantization.recipes.optional_dependency_stubs import (
        install_optional_dependency_stubs,
    )
except ModuleNotFoundError:
    from test.quantization.recipes.optional_dependency_stubs import (
        install_optional_dependency_stubs,
    )

install_optional_dependency_stubs()

import json
import tempfile
import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import tico.quantization.recipes.adapters.gemma4 as gemma_adapter_mod
import tico.quantization.recipes.export.gemma4 as gemma_export

import torch
from tico.config import CompileConfigV1
from tico.quantization.recipes.adapters.gemma4 import Gemma4Adapter
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.identity import IdentityObserver
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.gemma4.export_adapters import (
    Gemma4PLEEmbeddingExportAdapter,
    Gemma4PLEProjectionExportAdapter,
    Gemma4VisionPrefillExportAdapter,
)
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase


class FakePTQWrapper(torch.nn.Module):
    """Minimal PTQWrapper-like container."""

    def __init__(self, wrapped):
        super().__init__()
        self.wrapped = wrapped

    def forward(self, *args, **kwargs):
        """Forward to the wrapped module."""
        return self.wrapped(*args, **kwargs)


class FakeVisionExport(torch.nn.Module):
    """Return a model-output-like object for the vision stage."""

    def forward(self, pixel_values):
        """Return four tiny visual tokens from a pixel-values-only ABI."""
        del pixel_values
        return SimpleNamespace(last_hidden_state=torch.zeros(4, 8))


class FakeVision(torch.nn.Module):
    """Expose the fixed Gemma4 vision geometry."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            patch_size=2,
            pooling_kernel_size=2,
            default_output_length=4,
        )

    def as_export_module(
        self, mode, *, pixel_position_ids, spatial_pooling=False, static_profile=None
    ):
        """Return the trivial static vision module."""
        del mode, pixel_position_ids, spatial_pooling, static_profile
        return FakeVisionExport()


class FakeAttention(torch.nn.Module):
    """Expose one Gemma4 text-attention export contract."""

    def __init__(self, *, layer_idx, is_sliding, is_shared):
        super().__init__()
        self.layer_idx = layer_idx
        self.config = SimpleNamespace(num_attention_heads=2)
        self.num_key_value_groups = 2
        self.head_dim = 4
        self.sliding_window = 2 if is_sliding else None
        self.is_sliding = is_sliding
        self.is_kv_shared_layer = is_shared
        self.layer_type = "sliding_attention" if is_sliding else "full_attention"
        self.store_full_length_kv = not is_shared
        self.max_seq = 4


class FakeDecoderLayer(torch.nn.Module):
    """Expose prefill and decode export modules."""

    def __init__(self, *, layer_idx, is_sliding, is_shared):
        super().__init__()
        self.self_attn = FakePTQWrapper(
            FakeAttention(
                layer_idx=layer_idx,
                is_sliding=is_sliding,
                is_shared=is_shared,
            )
        )
        self.export_calls = []

    def as_export_module(
        self,
        mode,
        *,
        return_kv=True,
        per_layer_input_observer=None,
    ):
        """Return a placeholder module for the requested export mode."""
        self.export_calls.append((mode, bool(return_kv), per_layer_input_observer))
        return torch.nn.Identity()


class FakeText(torch.nn.Module):
    """Minimal Gemma4 text wrapper hierarchy."""

    def __init__(self, *, ple_dim: int = 2):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=8,
            hidden_size_per_layer_input=ple_dim,
            max_position_embeddings=4,
            num_hidden_layers=2,
            vocab_size=32,
            vocab_size_per_layer_input=16,
            enable_moe_block=False,
        )
        self._mode = Mode.NO_QUANT
        self.embed_tokens = torch.nn.Embedding(32, 8)
        self.hidden_size_per_layer_input = ple_dim
        self.embed_tokens_per_layer = None
        self.per_layer_model_projection = None
        self.per_layer_projection_norm = None
        self.per_layer_input_scale = 1.0
        self.per_layer_model_projection_scale = 1.0
        self.obs_per_layer_token_inputs = None
        self.obs_per_layer_projection = None
        self.obs_per_layer_inputs = None
        self.obs_per_layer_model_projection_scale = None
        self.obs_per_layer_input_scale = None
        self.obs_per_layer_sum = None
        if ple_dim:
            packed = self.config.num_hidden_layers * ple_dim
            self.embed_tokens_per_layer = torch.nn.Embedding(16, packed)
            self.per_layer_model_projection = torch.nn.Linear(8, packed, bias=False)
            self.per_layer_projection_norm = torch.nn.Identity()
            self.per_layer_input_scale = 0.5
            self.per_layer_model_projection_scale = 0.25
            self.register_buffer("per_layer_input_scale_tensor", torch.tensor([0.5]))
            self.register_buffer(
                "per_layer_model_projection_scale_tensor",
                torch.tensor([0.25]),
            )
            self.obs_per_layer_token_inputs = IdentityObserver(
                name="per_layer_token_inputs"
            )
            self.obs_per_layer_projection = IdentityObserver(
                name="per_layer_projection"
            )
            self.obs_per_layer_inputs = IdentityObserver(name="per_layer_inputs")
            self.obs_per_layer_model_projection_scale = IdentityObserver(
                name="per_layer_model_projection_scale"
            )
            self.obs_per_layer_input_scale = IdentityObserver(
                name="per_layer_input_scale"
            )
            self.obs_per_layer_sum = IdentityObserver(name="per_layer_sum")
        self.layers = torch.nn.ModuleList(
            [
                FakePTQWrapper(
                    FakeDecoderLayer(
                        layer_idx=0,
                        is_sliding=True,
                        is_shared=False,
                    )
                ),
                FakePTQWrapper(
                    FakeDecoderLayer(
                        layer_idx=1,
                        is_sliding=True,
                        is_shared=True,
                    )
                ),
            ]
        )
        self.norm = torch.nn.Identity()


class FakeGemmaModel(torch.nn.Module):
    """Minimal multimodal Gemma4 wrapper hierarchy."""

    def __init__(self, *, ple_dim: int = 2):
        super().__init__()
        self._mode = Mode.NO_QUANT
        self.vision_tower = FakePTQWrapper(FakeVision())
        self.language_model = FakePTQWrapper(FakeText(ple_dim=ple_dim))
        self.embed_vision = torch.nn.Identity()
        self.visual_start_idx = 0
        self.num_visual_tokens = 4


class FakeTopLevelGemma(torch.nn.Module):
    """Minimal conditional-generation wrapper hierarchy."""

    def __init__(self, *, ple_dim: int = 2):
        super().__init__()
        self.model = FakePTQWrapper(FakeGemmaModel(ple_dim=ple_dim))
        self.lm_head = torch.nn.Linear(8, 32, bias=False)


class FakeExportModel(torch.nn.Module):
    """Outer PTQWrapper-like model returned by prepare/convert."""

    def __init__(self, *, ple_dim: int = 2):
        super().__init__()
        self.wrapped = FakeTopLevelGemma(ple_dim=ple_dim)


def _patch_small_ple_table(estimated_bytes: int = 1024):
    """Bypass the wrapper-based size estimate for the plain fake PLE table."""
    return patch.object(
        gemma_export,
        "estimate_gemma4_ple_embedding_circle_bytes",
        return_value=estimated_bytes,
    )


def _model_args():
    """Return the fixed tiny vision contract used by exporter tests."""
    return {
        "vision": {
            "visual_start_idx": 0,
            "num_visual_tokens": 4,
            "max_soft_tokens": 4,
            "patch_grid_height": 4,
            "patch_grid_width": 4,
            "image_height": 8,
            "image_width": 8,
        }
    }


class TestGemma4PerLayerExport(unittest.TestCase):
    def test_dense_variant_geometry_preserves_layer_and_ple_contracts(self):
        """Both dense variants export every layer with its own KV geometry."""
        for name, hidden, layers, shared, period, kv_heads in (
            ("e2b", 1536, 35, 20, 5, 1),
            ("e4b", 2560, 42, 18, 6, 2),
        ):
            with self.subTest(variant=name):
                torch.manual_seed(2026)
                export_model = FakeExportModel(ple_dim=256)
                text = export_model.wrapped.model.wrapped.language_model.wrapped
                text.config.hidden_size = hidden
                text.config.num_hidden_layers = layers
                text.config.num_kv_shared_layers = shared
                text.config.num_attention_heads = 8
                text.config.num_key_value_heads = kv_heads
                text.config.intermediate_size = hidden * 4
                text.config.use_double_wide_mlp = name == "e2b"
                text.config.layer_types = [
                    "full_attention" if (i + 1) % period == 0 else "sliding_attention"
                    for i in range(layers)
                ]
                # No production-width weights are needed to inspect orchestration.
                text.layers = torch.nn.ModuleList()
                for index, layer_type in enumerate(text.config.layer_types):
                    sliding = layer_type == "sliding_attention"
                    layer = FakeDecoderLayer(
                        layer_idx=index,
                        is_sliding=sliding,
                        is_shared=index >= layers - shared,
                    )
                    attention = layer.self_attn.wrapped
                    attention.config.num_attention_heads = 8
                    attention.num_key_value_groups = 8 // kv_heads
                    attention.head_dim = 256 if sliding else 512
                    text.layers.append(FakePTQWrapper(layer))

                calls = {}

                def capture_stage(module, inputs, save_path, **kwargs):
                    del module
                    calls[save_path.name] = (inputs, kwargs.get("kwargs", {}))

                estimated_bytes = 262144 * layers * 256
                with (
                    tempfile.TemporaryDirectory() as tmpdir,
                    patch.object(
                        gemma_export,
                        "_prepare_gemma4_export_model",
                        return_value=(export_model, "q"),
                    ),
                    _patch_small_ple_table(estimated_bytes),
                    patch.object(gemma_export, "_convert_and_save", capture_stage),
                    patch.object(
                        gemma_export, "save_gemma4_ple_embedding_artifact"
                    ) as save_host,
                ):
                    gemma_export.export_gemma4_per_layer(
                        vision_granularity="monolithic",
                        q_model=export_model,
                        max_seq_len=4,
                        output_dir=tmpdir,
                        model_args=_model_args(),
                    )
                    manifest = json.loads(
                        (gemma_export.Path(tmpdir) / "ple_pipeline.json").read_text()
                    )
                    text_manifest = json.loads(
                        (gemma_export.Path(tmpdir) / "text_pipeline.json").read_text()
                    )
                save_host.assert_called_once()
                self.assertEqual(manifest["schema_version"], 1)
                self.assertEqual(text_manifest["suffix_start"], layers - shared)
                self.assertTrue(text_manifest["finalize_supported"])
                sources = {}
                for index, layer_type in enumerate(text.config.layer_types):
                    contract = text_manifest["layers"][index]
                    if index < layers - shared:
                        sources[layer_type] = index
                        self.assertIsNone(contract["finalize_artifact"])
                    else:
                        self.assertEqual(
                            contract["producer_index"], sources[layer_type]
                        )
                        self.assertEqual(
                            contract["finalize_artifact"], contract["decode_artifact"]
                        )
                self.assertEqual(manifest["embedding"]["format"], "pt")
                self.assertEqual(
                    manifest["embedding"]["estimated_circle_bytes"], estimated_bytes
                )
                self.assertEqual(
                    manifest["embedding"]["outputs"][0]["shape"],
                    [1, "S", layers, 256],
                )
                for projection, seq_len in zip(manifest["projections"], (4, 1)):
                    self.assertEqual(
                        projection["inputs"][0]["shape"], [1, seq_len, hidden]
                    )
                    self.assertEqual(
                        projection["outputs"][0]["shape"], [1, seq_len, layers, 256]
                    )
                for phase, seq_len in (("prefill", 4), ("decode", 1)):
                    layer_names = [
                        key
                        for key in calls
                        if key.startswith(f"decoder_layer_{phase}_")
                    ]
                    self.assertEqual(len(layer_names), layers)
                    for index, layer_type in enumerate(text.config.layer_types):
                        inputs, kwargs = calls[
                            f"decoder_layer_{phase}_{index}.q.circle"
                        ]
                        head_dim = 256 if layer_type == "sliding_attention" else 512
                        self.assertEqual(tuple(inputs[0].shape), (1, seq_len, hidden))
                        key_capacity = (
                            2
                            if phase == "decode" and layer_type == "sliding_attention"
                            else 4
                        )
                        self.assertEqual(
                            tuple(kwargs["attention_mask"].shape),
                            (1, 1, key_capacity) if phase == "decode" else (1, 1, 4, 4),
                        )
                        self.assertEqual(
                            tuple(kwargs["position_embeddings"][0].shape),
                            (1, seq_len, head_dim),
                        )
                        self.assertEqual(
                            tuple(kwargs["per_layer_input"].shape), (1, seq_len, 256)
                        )
                        if index >= layers - shared:
                            cache = kwargs["shared_key_value"]
                            cache_len = (
                                2
                                if phase == "decode"
                                and layer_type == "sliding_attention"
                                else 4
                            )
                        elif phase == "decode":
                            cache = kwargs["past_key_value"]
                            cache_len = 1 if layer_type == "sliding_attention" else 3
                        else:
                            continue
                        for tensor in cache:
                            self.assertEqual(
                                tuple(tensor.shape), (1, kv_heads, cache_len, head_dim)
                            )

    def test_decode_capacity_policy_and_context_are_independent(self):
        text = FakeText()
        for length, expected in ((2, 2), (4, 2)):
            manifest = gemma_export._gemma4_text_pipeline_manifest(
                cast(gemma_export.QuantGemma4TextModel, text),
                max_seq_len=length,
                artifact_tag="f32",
            )
            self.assertEqual(manifest["schema_version"], 2)
            self.assertEqual(manifest["max_seq_len"], length)
            self.assertEqual(manifest["decode_kv_policy"], "compact_sliding_v1")
            self.assertEqual(
                [layer["decode_capacity"] for layer in manifest["layers"]],
                [expected, expected],
            )
        manifest = gemma_export._gemma4_text_pipeline_manifest(
            cast(gemma_export.QuantGemma4TextModel, text),
            max_seq_len=4,
            artifact_tag="f32",
            decode_kv_policy="full_capacity_v1",
        )
        self.assertEqual(
            [layer["decode_capacity"] for layer in manifest["layers"]], [4, 4]
        )
        with self.assertRaisesRegex(ValueError, "decode_kv_policy"):
            gemma_export._gemma4_text_pipeline_manifest(
                cast(gemma_export.QuantGemma4TextModel, text),
                max_seq_len=4,
                artifact_tag="f32",
                decode_kv_policy="unknown",
            )

    def test_unavailable_fusion_rejects_before_any_stage_write(self):
        class FusionOwner(QuantModuleBase):
            def __init__(self, source):
                super().__init__()
                self.vision_tower = source.vision_tower
                self.embed_vision = source.embed_vision
                self.language_model = source.language_model
                self.visual_start_idx = source.visual_start_idx
                self.num_visual_tokens = source.num_visual_tokens
                self.obs_vision = IdentityObserver(name="vision")
                self.obs_mm_fusion = MinMaxObserver(
                    name="mm_fusion",
                    dtype=DType.uint(8),
                    qscheme=QScheme.PER_TENSOR_ASYMM,
                )
                self.freeze_qparams()

            def _all_observers(self):
                return (self.obs_vision, self.obs_mm_fusion)

            def local_observer_groups(self):
                return {
                    "required": (),
                    "vision": (self.obs_vision,),
                    "multimodal_fusion": (self.obs_mm_fusion,),
                }

        export_model = FakeExportModel()
        gemma = FusionOwner(export_model.wrapped.model.wrapped)
        export_model.wrapped.model.wrapped = gemma
        self.assertTrue(gemma.has_capability("vision"))
        self.assertFalse(gemma.has_capability("multimodal_fusion"))
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.object(
                gemma_export,
                "_prepare_gemma4_export_model",
                return_value=(export_model, "q"),
            ),
            _patch_small_ple_table(),
            patch.object(gemma_export, "_convert_and_save") as write_stage,
        ):
            with self.assertRaisesRegex(RuntimeError, "capability.*multimodal_fusion"):
                gemma_export.export_gemma4_per_layer(
                    vision_granularity="monolithic",
                    q_model=export_model,
                    max_seq_len=4,
                    output_dir=tmpdir,
                    model_args=_model_args(),
                )
            write_stage.assert_not_called()

    def test_exports_all_static_runtime_stages(self):
        """Gemma4 staged export should emit vision, PLE, prefill, and decode graphs."""
        calls = []
        modules = {}
        example_shapes = {}
        export_model = FakeExportModel()
        dynamic_shapes = {"input_ids": {1: "S"}}

        def fake_convert_and_save(module, example_inputs, save_path, **kwargs):
            if save_path.name == "vision_prefill.q.circle":
                self.assertEqual(len(example_inputs), 1)
            modules[save_path.name] = module
            example_shapes[save_path.name] = [
                (tuple(tensor.shape), tensor.dtype) for tensor in example_inputs
            ]
            calls.append((save_path.name, kwargs.get("dynamic_shapes")))

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.object(
                gemma_export,
                "_prepare_gemma4_export_model",
                return_value=(export_model, "q"),
            ),
            patch.object(
                gemma_export,
                "make_token_embedding_dynamic_shapes",
                return_value=dynamic_shapes,
            ),
            patch.object(
                gemma_export,
                "register_fake_quant_meta_kernels_for_dynamic_export",
            ) as register_fake_kernels,
            _patch_small_ple_table(),
            patch.object(
                gemma_export,
                "_convert_and_save",
                fake_convert_and_save,
            ),
        ):
            gemma_export.export_gemma4_per_layer(
                vision_granularity="monolithic",
                q_model=torch.nn.Identity(),
                max_seq_len=4,
                output_dir=tmpdir,
                model_args=_model_args(),
                prefill_decode=True,
            )

        self.assertEqual(
            [name for name, _ in calls],
            [
                "vision_prefill.q.circle",
                "token_embedding.q.circle",
                "ple_embedding.q.circle",
                "multimodal_fusion_prefill.q.circle",
                "ple_projection_prefill.q.circle",
                "ple_projection_decode.q.circle",
                "decoder_layer_prefill_0.q.circle",
                "decoder_layer_decode_0.q.circle",
                "decoder_layer_prefill_1.q.circle",
                "decoder_layer_decode_1.q.circle",
                "lm_head.q.circle",
            ],
        )
        register_fake_kernels.assert_called_once_with()

        # Dynamic ``(1, S)`` contract is shared by token and PLE embeddings.
        token_embedding_shapes = [
            shapes for name, shapes in calls if name == "token_embedding.q.circle"
        ]
        self.assertEqual(token_embedding_shapes, [dynamic_shapes])
        ple_embedding_shapes = [
            shapes for name, shapes in calls if name == "ple_embedding.q.circle"
        ]
        self.assertEqual(ple_embedding_shapes, [dynamic_shapes])
        self.assertEqual(
            example_shapes["ple_embedding.q.circle"],
            [((1, 4), torch.long)],
        )

        # Static projection ABI: prefill uses max_seq_len, decode uses one token.
        self.assertEqual(
            example_shapes["ple_projection_prefill.q.circle"],
            [((1, 4, 8), torch.float32), ((1, 4, 2, 2), torch.float32)],
        )
        self.assertEqual(
            example_shapes["ple_projection_decode.q.circle"],
            [((1, 1, 8), torch.float32), ((1, 1, 2, 2), torch.float32)],
        )
        # Static projection artifacts must not carry dynamic shapes.
        for name, shapes in calls:
            if name.startswith("ple_projection"):
                self.assertIsNone(shapes)

        self.assertIsInstance(
            modules["vision_prefill.q.circle"], Gemma4VisionPrefillExportAdapter
        )
        self.assertIsInstance(
            modules["ple_embedding.q.circle"], Gemma4PLEEmbeddingExportAdapter
        )
        self.assertIsInstance(
            modules["ple_projection_prefill.q.circle"],
            Gemma4PLEProjectionExportAdapter,
        )
        self.assertIs(
            modules["ple_projection_prefill.q.circle"],
            modules["ple_projection_decode.q.circle"],
        )

        qtext = export_model.wrapped.model.wrapped.language_model.wrapped
        # The lookup table exists only in the shared embedding stage.
        ple_embedding_params = dict(
            modules["ple_embedding.q.circle"].named_parameters()
        )
        self.assertEqual(
            list(ple_embedding_params),
            ["embed_tokens_per_layer.weight"],
        )
        self.assertIs(
            ple_embedding_params["embed_tokens_per_layer.weight"],
            qtext.embed_tokens_per_layer.weight,
        )
        projection_state = modules["ple_projection_prefill.q.circle"].state_dict()
        self.assertCountEqual(
            [
                name
                for name, value in projection_state.items()
                if isinstance(value, torch.Tensor)
            ],
            [
                "per_layer_model_projection.weight",
                "per_layer_model_projection_scale_tensor",
                "per_layer_input_scale_tensor",
            ],
        )
        for name in projection_state:
            self.assertNotIn("embed_tokens", name)

        for layer in qtext.layers:
            self.assertEqual(
                [call[0] for call in layer.wrapped.export_calls],
                ["prefill", "decode"],
            )
            self.assertTrue(
                all(
                    call[2] is qtext.obs_per_layer_inputs
                    for call in layer.wrapped.export_calls
                )
            )

    def test_ple_disabled_model_skips_ple_artifacts(self):
        """A model without PLE must produce exactly the previous artifact set."""
        names = []
        export_model = FakeExportModel(ple_dim=0)

        def fake_convert_and_save(module, example_inputs, save_path, **kwargs):
            del module, example_inputs, kwargs
            names.append(save_path.name)

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.object(
                gemma_export,
                "_prepare_gemma4_export_model",
                return_value=(export_model, "q"),
            ),
            patch.object(
                gemma_export,
                "_convert_and_save",
                fake_convert_and_save,
            ),
        ):
            gemma_export.export_gemma4_per_layer(
                vision_granularity="monolithic",
                q_model=torch.nn.Identity(),
                max_seq_len=4,
                output_dir=tmpdir,
                model_args=_model_args(),
                prefill_decode=True,
            )

        self.assertEqual(
            names,
            [
                "vision_prefill.q.circle",
                "token_embedding.q.circle",
                "multimodal_fusion_prefill.q.circle",
                "decoder_layer_prefill_0.q.circle",
                "decoder_layer_decode_0.q.circle",
                "decoder_layer_prefill_1.q.circle",
                "decoder_layer_decode_1.q.circle",
                "lm_head.q.circle",
            ],
        )
        qtext = export_model.wrapped.model.wrapped.language_model.wrapped
        for layer in qtext.layers:
            self.assertTrue(all(call[2] is None for call in layer.wrapped.export_calls))

    def test_prefill_only_export_uses_unsuffixed_stage_names(self):
        """Disabling decode export should omit all decode artifacts."""
        names = []
        export_model = FakeExportModel()

        def fake_convert_and_save(module, example_inputs, save_path, **kwargs):
            del module, example_inputs, kwargs
            names.append(save_path.name)

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.object(
                gemma_export,
                "_prepare_gemma4_export_model",
                return_value=(export_model, "f32"),
            ),
            _patch_small_ple_table(),
            patch.object(
                gemma_export,
                "_convert_and_save",
                fake_convert_and_save,
            ),
        ):
            manifest_path = gemma_export.Path(tmpdir) / "text_pipeline.json"
            manifest_path.write_text('{"stale": true}')
            gemma_export.export_gemma4_per_layer(
                vision_granularity="monolithic",
                q_model=torch.nn.Identity(),
                max_seq_len=4,
                output_dir=tmpdir,
                model_args=_model_args(),
                prefill_decode=False,
            )
            self.assertFalse(manifest_path.exists())

        self.assertEqual(
            names,
            [
                "vision_prefill.f32.circle",
                "token_embedding.f32.circle",
                "ple_embedding.f32.circle",
                "multimodal_fusion.f32.circle",
                "ple_projection.f32.circle",
                "decoder_layer_0.f32.circle",
                "decoder_layer_1.f32.circle",
                "lm_head.f32.circle",
            ],
        )

    def test_preflight_failure_preserves_existing_manifests_and_output_directory(self):
        export_model = FakeExportModel()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                gemma_export,
                "_prepare_gemma4_export_model",
                return_value=(export_model, "f32"),
            ),
            patch.object(
                gemma_export,
                "_preflight_vision_export",
                side_effect=ValueError("incompatible frozen extent"),
            ),
            patch.object(
                gemma_export,
                "_convert_and_save",
                side_effect=AssertionError("artifact write before preflight"),
            ),
        ):
            output = gemma_export.Path(directory) / "new"
            for target in (output, gemma_export.Path(directory)):
                _, _, vision, _ = gemma_export._unwrap_gemma4_components(export_model)
                profile = gemma_export.build_gemma4_static_vision_profile(
                    _model_args(), vision_config=vision.config, max_seq_len=4
                )
                manifests = {
                    "text_pipeline.json": '{"existing": true}',
                    "vision_profile.json": json.dumps(profile.to_manifest()),
                }
                if target.exists():
                    for name, contents in manifests.items():
                        (target / name).write_text(contents)
                with self.assertRaisesRegex(ValueError, "incompatible frozen extent"):
                    gemma_export.export_gemma4_per_layer(
                        q_model=export_model,
                        max_seq_len=4,
                        output_dir=target,
                        model_args=_model_args(),
                    )
                if target == output:
                    self.assertFalse(target.exists())
                else:
                    for name, contents in manifests.items():
                        self.assertEqual((target / name).read_text(), contents)

    def test_failed_export_invalidates_previous_text_manifest(self):
        export_model = FakeExportModel()
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.object(
                gemma_export,
                "_prepare_gemma4_export_model",
                return_value=(export_model, "f32"),
            ),
            patch.object(
                gemma_export,
                "_convert_and_save",
                side_effect=RuntimeError("conversion failed"),
            ),
        ):
            manifest_path = gemma_export.Path(tmpdir) / "text_pipeline.json"
            manifest_path.write_text('{"stale": true}')
            with self.assertRaisesRegex(RuntimeError, "conversion failed"):
                gemma_export.export_gemma4_per_layer(
                    vision_granularity="monolithic",
                    q_model=export_model,
                    max_seq_len=4,
                    output_dir=tmpdir,
                    model_args=_model_args(),
                )
            self.assertFalse(manifest_path.exists())

    def _run_export_with_ple_format(
        self, *, artifact_tag, ple_embedding_format, estimated_bytes=None
    ):
        """Run the exporter and return (circle names, saved .pt paths, manifest)."""
        circle_names = []
        pt_saves = []
        export_model = FakeExportModel()

        def fake_convert_and_save(module, example_inputs, save_path, **kwargs):
            del module, example_inputs, kwargs
            circle_names.append(save_path.name)

        def fake_save_pt(module, path):
            pt_saves.append((module, gemma_export.Path(path).name))
            return path

        if estimated_bytes is None:
            estimated_bytes = 1024

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.object(
                gemma_export,
                "_prepare_gemma4_export_model",
                return_value=(export_model, artifact_tag),
            ),
            patch.object(gemma_export, "_convert_and_save", fake_convert_and_save),
            patch.object(
                gemma_export, "save_gemma4_ple_embedding_artifact", fake_save_pt
            ),
            _patch_small_ple_table(estimated_bytes),
        ):
            gemma_export.export_gemma4_per_layer(
                vision_granularity="monolithic",
                q_model=torch.nn.Identity(),
                max_seq_len=4,
                output_dir=tmpdir,
                model_args=_model_args(),
                prefill_decode=True,
                ple_embedding_format=ple_embedding_format,
            )
            manifest = json.loads(
                (gemma_export.Path(tmpdir) / "ple_pipeline.json").read_text()
            )
        return circle_names, pt_saves, manifest

    def test_auto_format_keeps_circle_when_table_fits(self):
        """A small table stays a dynamic Circle graph under ``auto``."""
        circle_names, pt_saves, manifest = self._run_export_with_ple_format(
            artifact_tag="q", ple_embedding_format="auto"
        )

        self.assertIn("ple_embedding.q.circle", circle_names)
        self.assertEqual(pt_saves, [])
        self.assertEqual(manifest["embedding"]["format"], "circle")
        self.assertEqual(manifest["embedding"]["artifact"], "ple_embedding.q.circle")
        self.assertEqual(manifest["embedding"]["inputs"][0]["sequence_range"], [1, 4])
        self.assertEqual(
            [stage["id"] for stage in manifest["projections"]],
            ["ple_projection_prefill", "ple_projection_decode"],
        )
        self.assertEqual(manifest["projections"][0]["inputs"][1]["shape"], [1, 4, 2, 2])
        self.assertEqual(
            [boundary["name"] for boundary in manifest["boundaries"]],
            ["per_layer_token_inputs", "per_layer_projection", "per_layer_inputs"],
        )

    def test_auto_format_falls_back_to_pt_above_circle_limit(self):
        """Tables at or above the flatbuffer limit are saved as host ``.pt``."""
        for artifact_tag in ("f32", "q"):
            with self.subTest(artifact_tag=artifact_tag):
                circle_names, pt_saves, manifest = self._run_export_with_ple_format(
                    artifact_tag=artifact_tag,
                    ple_embedding_format="auto",
                    estimated_bytes=gemma_export.CIRCLE_FLATBUFFER_LIMIT_BYTES,
                )

                self.assertNotIn(f"ple_embedding.{artifact_tag}.circle", circle_names)
                self.assertEqual(len(pt_saves), 1)
                module, name = pt_saves[0]
                self.assertIsInstance(module, Gemma4PLEEmbeddingExportAdapter)
                self.assertEqual(name, f"ple_embedding.{artifact_tag}.pt")
                self.assertEqual(manifest["embedding"]["format"], "pt")
                self.assertEqual(manifest["embedding"]["requested_format"], "auto")
                self.assertEqual(
                    manifest["embedding"]["estimated_circle_bytes"],
                    gemma_export.CIRCLE_FLATBUFFER_LIMIT_BYTES,
                )
                # Projection graphs are unaffected by the lookup format.
                self.assertIn(
                    f"ple_projection_prefill.{artifact_tag}.circle", circle_names
                )
                self.assertIn(
                    f"ple_projection_decode.{artifact_tag}.circle", circle_names
                )

    def test_explicit_pt_and_circle_formats_are_honored(self):
        """Explicit formats override the size heuristic in both directions."""
        circle_names, pt_saves, manifest = self._run_export_with_ple_format(
            artifact_tag="q", ple_embedding_format="pt"
        )
        self.assertNotIn("ple_embedding.q.circle", circle_names)
        self.assertEqual([name for _, name in pt_saves], ["ple_embedding.q.pt"])
        self.assertEqual(manifest["embedding"]["requested_format"], "pt")

        circle_names, pt_saves, manifest = self._run_export_with_ple_format(
            artifact_tag="q",
            ple_embedding_format="circle",
            estimated_bytes=gemma_export.CIRCLE_FLATBUFFER_LIMIT_BYTES * 4,
        )
        self.assertIn("ple_embedding.q.circle", circle_names)
        self.assertEqual(pt_saves, [])
        self.assertEqual(manifest["embedding"]["format"], "circle")

    def test_invalid_ple_embedding_format_is_rejected(self):
        """Unknown formats fail before any artifact is written."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "ple_embedding format"):
                gemma_export.export_gemma4_per_layer(
                    vision_granularity="monolithic",
                    q_model=torch.nn.Identity(),
                    max_seq_len=4,
                    output_dir=tmpdir,
                    model_args=_model_args(),
                    ple_embedding_format="safetensors",
                )

    def test_split_ple_export_shapes_mapping_and_shared_table(self):
        """Split artifacts cover original layers without a duplicate full prefill."""
        model = FakeExportModel()
        model.wrapped.model.wrapped.language_model.wrapped.per_layer_projection_norm = (
            torch.nn.RMSNorm(2)
        )
        modules = {}
        shapes = {}

        def capture(module, inputs, path, **kwargs):
            del kwargs
            modules[path.name] = module
            shapes[path.name] = [list(value.shape) for value in inputs]

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                gemma_export,
                "_prepare_gemma4_export_model",
                return_value=(model, "f32"),
            ),
            _patch_small_ple_table(),
            patch.object(gemma_export, "_convert_and_save", capture),
            patch.object(
                gemma_export, "save_gemma4_ple_embedding_artifact"
            ) as save_table,
        ):
            gemma_export.export_gemma4_per_layer(
                vision_granularity="monolithic",
                q_model=model,
                max_seq_len=4,
                output_dir=directory,
                model_args=_model_args(),
                ple_embedding_format="pt",
                ple_prefill_split=True,
            )
            manifest = json.loads(
                (gemma_export.Path(directory) / "ple_pipeline.json").read_text()
            )
            save_table.assert_called_once()
            self.assertEqual(save_table.call_args.args[1].name, "ple_embedding.f32.pt")
            self.assertNotIn("ple_projection_prefill.f32.circle", modules)
            self.assertEqual(
                shapes["ple_projection_prefill_prefix.f32.circle"],
                [[1, 4, 8], [1, 4, 1, 2]],
            )
            self.assertEqual(
                shapes["ple_projection_prefill_suffix.f32.circle"],
                [[1, 1, 8], [1, 1, 1, 2]],
            )
            self.assertEqual(
                shapes["ple_projection_decode.f32.circle"], [[1, 1, 8], [1, 1, 2, 2]]
            )
            self.assertEqual(manifest["schema_version"], 2)
            self.assertEqual(manifest["suffix_start"], 1)
            self.assertEqual(
                [
                    (entry["layer_start"], entry["layer_end"])
                    for entry in manifest["projections"]
                ],
                [(0, 1), (1, 2), (0, 2)],
            )
            self.assertEqual(
                [entry["original_layer_indices"] for entry in manifest["projections"]],
                [[0], [1], [0, 1]],
            )
            self.assertEqual(
                manifest["prefill_contract"]["suffix_token_index"], "valid_length - 1"
            )
            self.assertFalse(
                manifest["prefill_contract"]["suffix_uses_decoder_prefix_output"]
            )
            self.assertTrue(manifest["embedding"]["layer_range_lookup"])
            self.assertEqual(manifest["embedding"]["artifact"], "ple_embedding.f32.pt")
            for name, module in modules.items():
                if name.startswith("ple_projection"):
                    self.assertFalse(
                        any("embed_tokens" in key for key in module.state_dict())
                    )

    def test_split_ple_resolves_e2b_and_e4b_topologies_at_small_width(self):
        """Production topology patterns use the resolver with tiny producer weights."""
        for layer_count, shared_count, period in ((35, 20, 5), (42, 18, 6)):
            model = FakeExportModel()
            text = model.wrapped.model.wrapped.language_model.wrapped
            text.config.num_hidden_layers = layer_count
            text.layers = torch.nn.ModuleList(
                [
                    FakePTQWrapper(
                        FakeDecoderLayer(
                            layer_idx=index,
                            is_sliding=(index + 1) % period != 0,
                            is_shared=index >= layer_count - shared_count,
                        )
                    )
                    for index in range(layer_count)
                ]
            )
            text.embed_tokens_per_layer = torch.nn.Embedding(16, layer_count * 2)
            text.per_layer_model_projection = torch.nn.Linear(
                8, layer_count * 2, bias=False
            )
            text.per_layer_projection_norm = torch.nn.RMSNorm(2)
            with (
                self.subTest(layers=layer_count),
                tempfile.TemporaryDirectory() as directory,
                patch.object(
                    gemma_export,
                    "_prepare_gemma4_export_model",
                    return_value=(model, "f32"),
                ),
                _patch_small_ple_table(),
                patch.object(gemma_export, "_convert_and_save"),
                patch.object(gemma_export, "save_gemma4_ple_embedding_artifact"),
            ):
                gemma_export.export_gemma4_per_layer(
                    vision_granularity="monolithic",
                    q_model=model,
                    max_seq_len=4,
                    output_dir=directory,
                    model_args=_model_args(),
                    ple_embedding_format="pt",
                    ple_prefill_split=True,
                )
                manifest = json.loads(
                    (gemma_export.Path(directory) / "ple_pipeline.json").read_text()
                )
                k = layer_count - shared_count
                self.assertEqual(manifest["suffix_start"], k)
                self.assertEqual(
                    manifest["projections"][0]["outputs"][0]["shape"], [1, 4, k, 2]
                )
                self.assertEqual(
                    manifest["projections"][1]["outputs"][0]["shape"],
                    [1, 1, shared_count, 2],
                )
                self.assertEqual(
                    manifest["projections"][2]["outputs"][0]["shape"],
                    [1, 1, layer_count, 2],
                )

    def test_split_ple_rejects_circle_before_any_export(self):
        """The all-layer Circle lookup ABI cannot claim selected lookup activation."""
        for lookup_format in ("circle", "auto"):
            with (
                self.subTest(lookup_format=lookup_format),
                tempfile.TemporaryDirectory() as directory,
                patch.object(
                    gemma_export,
                    "_prepare_gemma4_export_model",
                    return_value=(FakeExportModel(), "f32"),
                ),
                _patch_small_ple_table(),
                patch.object(gemma_export, "_convert_and_save") as convert,
                patch.object(
                    gemma_export, "save_gemma4_ple_embedding_artifact"
                ) as save,
            ):
                with self.assertRaisesRegex(ValueError, "shared .pt host lookup"):
                    gemma_export.export_gemma4_per_layer(
                        vision_granularity="monolithic",
                        q_model=torch.nn.Identity(),
                        max_seq_len=4,
                        output_dir=directory,
                        model_args=_model_args(),
                        ple_embedding_format=lookup_format,
                        ple_prefill_split=True,
                    )
                convert.assert_not_called()
                save.assert_not_called()
                self.assertEqual(list(gemma_export.Path(directory).iterdir()), [])

    def test_split_ple_configuration_validation(self):
        for flag in ("true", 1, None):
            with (
                self.subTest(flag=flag),
                self.assertRaisesRegex(
                    TypeError, "ple_prefill_split must be a boolean"
                ),
            ):
                gemma_export.export_gemma4_per_layer(
                    vision_granularity="monolithic",
                    q_model=torch.nn.Identity(),
                    max_seq_len=4,
                    output_dir="unused",
                    model_args=_model_args(),
                    ple_prefill_split=cast(bool, flag),
                )
        with self.assertRaisesRegex(ValueError, "requires export.prefill_decode=true"):
            gemma_export.export_gemma4_per_layer(
                vision_granularity="monolithic",
                q_model=torch.nn.Identity(),
                max_seq_len=4,
                output_dir="unused",
                model_args=_model_args(),
                prefill_decode=False,
                ple_prefill_split=True,
            )

    def test_split_ple_inapplicable_models_keep_legacy_artifacts(self):
        """No PLE and no suffix are valid no-ops even with a Circle lookup."""
        for ple_dim in (0, 2):
            model = FakeExportModel(ple_dim=ple_dim)
            if ple_dim:
                attention = model.wrapped.model.wrapped.language_model.wrapped.layers[
                    1
                ].wrapped.self_attn.wrapped
                attention.is_kv_shared_layer = False
                attention.store_full_length_kv = True
            calls = []
            with (
                self.subTest(ple_dim=ple_dim),
                tempfile.TemporaryDirectory() as directory,
                patch.object(
                    gemma_export,
                    "_prepare_gemma4_export_model",
                    return_value=(model, "f32"),
                ),
                _patch_small_ple_table(),
                patch.object(
                    gemma_export,
                    "_convert_and_save",
                    side_effect=lambda module, inputs, path, **kwargs: calls.append(
                        path.name
                    ),
                ),
            ):
                gemma_export.export_gemma4_per_layer(
                    vision_granularity="monolithic",
                    q_model=model,
                    max_seq_len=4,
                    output_dir=directory,
                    model_args=_model_args(),
                    ple_prefill_split=True,
                )
                self.assertFalse(
                    any("prefix" in name or "suffix" in name for name in calls)
                )
                if ple_dim:
                    self.assertIn("ple_projection_prefill.f32.circle", calls)
                    manifest = json.loads(
                        (gemma_export.Path(directory) / "ple_pipeline.json").read_text()
                    )
                    self.assertEqual(manifest["schema_version"], 1)
                else:
                    self.assertFalse(any(name.startswith("ple_") for name in calls))

    def test_adapter_routes_circle_per_layer_artifact(self):
        """The Gemma4 adapter should dispatch the generic Circle artifact key."""
        model = torch.nn.Identity()
        ctx = RecipeContext(
            cfg={
                "calibration": {"seq_len": 2048},
                "model_args": _model_args(),
                "export": {
                    "enabled": True,
                    "output_dir": "./out/gemma4",
                    "max_seq_len": 1024,
                    "prefill_decode": True,
                    "ple_prefill_split": True,
                    "strict": True,
                    "vision": {"profile": "e2b_57x42_266"},
                    "artifacts": ["circle_per_layer"],
                },
            },
            adapter=Gemma4Adapter(),
            model=model,
        )

        with patch.object(
            gemma_adapter_mod,
            "export_gemma4_per_layer",
        ) as export_per_layer:
            Gemma4Adapter().export(ctx)

        export_per_layer.assert_called_once_with(
            q_model=model,
            max_seq_len=1024,
            output_dir=gemma_adapter_mod.Path("./out/gemma4"),
            model_args=_model_args(),
            prefill_decode=True,
            decode_kv_policy="compact_sliding_v1",
            strict=True,
            vision_granularity="layer",
            spatial_pooling=True,
            vision_export_config={"profile": "e2b_57x42_266"},
            ple_embedding_format="auto",
            ple_prefill_split=True,
            finalize_compatibility="strict",
            compile_config=CompileConfigV1(),
        )

        self.assertEqual(ctx.cfg["model_args"], _model_args())
        self.assertNotIn("profile", ctx.cfg["model_args"]["vision"])


if __name__ == "__main__":
    unittest.main()
