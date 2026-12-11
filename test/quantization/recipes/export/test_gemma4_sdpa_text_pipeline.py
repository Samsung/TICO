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

"""Real saved SDPA prefill graphs retain the selected mask ABI and decode grids."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from circle_schema import circle

from tico.circle import CircleDocument
from tico.quantization import convert, prepare
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import affine
from tico.quantization.recipes.debug.export_regression import _state_contract
from tico.quantization.recipes.export.gemma4 import (
    _prepare_gemma4_export_model,
    _select_export_attention_layouts,
    _unwrap_gemma4_components,
    export_gemma4_per_layer,
)
from tico.quantization.recipes.export.gemma4_text_pipeline import (
    Gemma4CircleTextStage,
    load_gemma4_text_pipeline,
)
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.gemma4.export_adapters import (
    Gemma4LMHeadExportAdapter,
    Gemma4TokenEmbeddingExportAdapter,
)
from tico.quantization.wrapq.wrappers.gemma4.quant_text_attention import (
    QuantGemma4TextAttention,
)
from tico.quantization.wrapq.wrappers.gemma4.quant_text_decoder_layer import (
    QuantGemma4TextDecoderLayer,
)
from tico.quantization.wrapq.wrappers.gemma4.utils import (
    resolve_gemma4_shared_kv_suffix,
)
from tico.quantization.wrapq.wrappers.nn.quant_linear import QuantLinear
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper
from torch import nn

from test.quantization.recipes.debug.test_static_gemma4_finalize import (
    cache_snapshot,
    make_batch,
    make_runtime,
)
from test.quantization.wrapq.wrappers.gemma4.test_quant_for_conditional_generation import (
    _make_vision_config,
)
from test.quantization.wrapq.wrappers.gemma4.test_quant_text_model import (
    _has_gemma4,
    _make_text_config,
)


def _attention(layer: nn.Module) -> QuantGemma4TextAttention:
    decoder = cast(QuantGemma4TextDecoderLayer, cast(PTQWrapper, layer).wrapped)
    return cast(QuantGemma4TextAttention, cast(PTQWrapper, decoder.self_attn).wrapped)


@unittest.skipUnless(_has_gemma4(), "transformers Gemma4 modules are required")
class TestGemma4SDPATextPipeline(unittest.TestCase):
    def setUp(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)

    def _connected(self, *, quantized, shared, all_sdpa=False):
        from transformers.models.gemma4.configuration_gemma4 import Gemma4Config
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4ForConditionalGeneration,
        )

        torch.manual_seed(416)
        config = Gemma4Config(
            text_config=_make_text_config(
                layer_types=(
                    ["full_attention", "sliding_attention", "full_attention"]
                    if shared
                    else ["sliding_attention", "full_attention"]
                ),
                num_kv_shared_layers=1 if shared else 0,
                hidden_size_per_layer_input=0,
                global_head_dim=8,
                sliding_window=3,
            ),
            vision_config=_make_vision_config(),
            audio_config=None,
            image_token_id=10,
        )
        model = Gemma4ForConditionalGeneration(config).eval()
        args: dict[str, Any] = {
            "text": {"max_seq": 10},
            "vision": {
                "visual_start_idx": 0,
                "num_visual_tokens": 4,
                "max_soft_tokens": 4,
                "patch_grid_height": 4,
                "patch_grid_width": 4,
            },
        }
        if quantized:
            model = prepare(
                model,
                PTQConfig(
                    activation=affine(DType.int(16), qscheme=QScheme.PER_TENSOR_SYMM),
                    weight=affine(DType.int(16)),
                    model_args=args,
                ),
            ).eval()
            ids = torch.ones(1, 10, dtype=torch.long)
            ids[:, :4] = 10
            positions = torch.cartesian_prod(torch.arange(4), torch.arange(4))[None]
            with torch.no_grad():
                model(
                    input_ids=ids,
                    pixel_values=torch.randn(1, 16, 48),
                    image_position_ids=positions,
                    use_cache=True,
                )
                _, _, _, text = _unwrap_gemma4_components(model)
                text(inputs_embeds=torch.randn(1, 10, 16), use_cache=True)
            model = convert(model).eval()
            reference = model
        else:
            reference, _ = _prepare_gemma4_export_model(copy.deepcopy(model), args)
        qmodel, _, vision, text = _unwrap_gemma4_components(reference)
        if all_sdpa:
            # Exercise the normal production option, including the shared
            # suffix; the prior mixed fixture deliberately kept it unrolled.
            args["attention"] = {"prefill_layout": "sdpa"}
            _select_export_attention_layouts(text, vision, args)
        for index, layer in enumerate(text.layers) if not all_sdpa else ():

            # A mixed manifest must represent each layer independently. Keep
            # one shared consumer additive, including its decode/finalize alias.
            _attention(layer).select_prefill_export_layout(
                "unrolled" if shared and index == len(text.layers) - 1 else "sdpa"
            )
        if not quantized:
            args["attention"] = {"prefill_layout": "sdpa"}

        runtime = make_runtime(ple=False, shared=shared)
        runtime.text_model = text
        runtime.text_config = text.config
        runtime.token_embedding = Gemma4TokenEmbeddingExportAdapter(text)
        runtime.lm_head = Gemma4LMHeadExportAdapter(qmodel)
        runtime.shared_kv_suffix_start, runtime.shared_kv_producers = (
            resolve_gemma4_shared_kv_suffix(text.layers)
        )
        runtime.prefill_layers = nn.ModuleList(
            cast(
                QuantGemma4TextDecoderLayer, cast(PTQWrapper, layer).wrapped
            ).as_export_module("prefill")
            for layer in text.layers
        )
        runtime.decode_layers = nn.ModuleList(
            cast(
                QuantGemma4TextDecoderLayer, cast(PTQWrapper, layer).wrapped
            ).as_export_module("decode")
            for layer in text.layers
        )
        batch = make_batch(4)
        with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frozen_state = _state_contract(text) if quantized else None
            export_gemma4_per_layer(
                q_model=model, max_seq_len=10, output_dir=root, model_args=args
            )
            if quantized:
                self.assertEqual(_state_contract(text), frozen_state)
            self.assertTrue(
                all(
                    _attention(layer).attn_options.layout == "unrolled"
                    for layer in text.layers
                )
            )
            manifest_path = root / "text_pipeline.json"
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(manifest["schema_version"], 3)
            expected_contracts = ["causal"] * len(text.layers)
            if shared and not all_sdpa:
                expected_contracts[-1] = "additive"
            self.assertEqual(
                [layer["prefill_attention_mask"] for layer in manifest["layers"]],
                expected_contracts,
            )
            pipeline = load_gemma4_text_pipeline(root)
            self.assertEqual(pipeline.finalize_supported, not (shared and all_sdpa))
            if shared and all_sdpa:
                self.assertFalse(manifest["finalize_supported"])
                self.assertIn(
                    "matching prefill/decode", manifest["finalize_unsupported_reason"]
                )
                self.assertIn("layer 2", manifest["finalize_unsupported_reason"])
                self.assertIs(pipeline.finalize_layers[0], pipeline.decode_layers[2])
                # Preserve full-prefill/decode loading for older schema-3
                # writers that incorrectly advertised this optional alias.
                manifest["finalize_supported"] = True
                manifest["finalize_unsupported_reason"] = None
                manifest_path.write_text(json.dumps(manifest))
                contradictory = load_gemma4_text_pipeline(root)
                self.assertFalse(contradictory.finalize_supported)
                reason = contradictory.finalize_unsupported_reason
                assert reason is not None
                self.assertIn("matching prefill/decode", reason)
                self.assertIs(
                    contradictory.finalize_layers[0], contradictory.decode_layers[2]
                )
            wrapper_head_inputs: list[torch.Tensor] = []
            saved_head_inputs: list[torch.Tensor] = []
            handle = runtime.lm_head.register_forward_pre_hook(
                lambda module, args: wrapper_head_inputs.append(args[0].clone())
            )
            self.addCleanup(handle.remove)

            def assert_logits(actual, expected, phase):
                if not quantized:
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
                    return
                head = cast(Gemma4CircleTextStage, pipeline.lm_head)
                projection = next(
                    op
                    for op in head.runtime.program.operators
                    if op.name == "FULLY_CONNECTED"
                )
                traced = head.runtime.run(
                    (saved_head_inputs[phase],), mode=head.execution_mode, trace=True
                )
                assert traced.tensor_values is not None
                values = traced.tensor_values
                linear = cast(QuantLinear, cast(PTQWrapper, qmodel.lm_head).wrapped)
                source_input = linear.obs_act_in.require_frozen()
                source_output = linear.obs_act_out.require_frozen()
                assert (
                    source_input.scale is not None and source_output.scale is not None
                )
                input_grid = head.runtime.program.tensor(
                    projection.inputs[0]
                ).quantization
                output_grid = head.runtime.output_tensors[0].quantization
                assert input_grid is not None and output_grid is not None
                self.assertEqual(
                    list(input_grid.scale), source_input.scale.flatten().tolist()
                )
                self.assertEqual(
                    list(output_grid.scale), source_output.scale.flatten().tolist()
                )
                reference_hidden = wrapper_head_inputs[phase]
                if all_sdpa:
                    # This additional capability test exercises one more fused
                    # shared-consumer layer. Match the head's actual incoming
                    # boundary rather than accumulating independent per-stage
                    # frozen-grid rounding across the entire decoder stack.
                    reference_hidden = saved_head_inputs[phase]
                    expected = runtime._apply_final_logit_softcapping(
                        qmodel.lm_head(text.norm(reference_hidden))[:, -1, :]
                    )
                normalized = linear.obs_act_in.fake_quant(text.norm(reference_hidden))
                # Verify the upstream SDPA/decoder/norm difference is at most
                # one normalized-input quantum before propagating it through
                # the actual serialized projection weights. Host softcapping
                # is 1-Lipschitz and needs no additional error budget.
                input_quantum = max(input_grid.scale)
                epsilon = torch.finfo(torch.float32).eps
                np.testing.assert_allclose(
                    values[projection.inputs[0]],
                    normalized.numpy().reshape(values[projection.inputs[0]].shape),
                    atol=input_quantum + epsilon,
                    rtol=0,
                )
                weights = values[projection.inputs[1]].astype(np.float64)
                row_l1 = float(np.max(np.sum(np.abs(weights), axis=-1)))
                tolerance = input_quantum * row_l1 + max(output_grid.scale) + epsilon
                torch.testing.assert_close(actual, expected, atol=tolerance, rtol=0)

            producer_outputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

            def assert_cache_copies(snapshot, previous=None):
                # The actual serialized producer outputs own host cache state.
                # Whole-wrapper producer inputs can differ after prior SDPA
                # rounding, so compare copies/slices/rolling against these
                # invocation outputs exactly instead of widening tolerances.
                for index, pair in enumerate(snapshot):
                    spec = pipeline.layers[index]
                    if spec["is_shared"]:
                        self.assertTrue(all(value.numel() == 0 for value in pair))
                        continue
                    stage = cast(Gemma4CircleTextStage, pipeline.prefill_layers[index])
                    storage = _attention(text.layers[index]).cache_storage_observers()
                    for role, (actual_value, delta) in enumerate(
                        zip(pair, producer_outputs[index])
                    ):
                        expected_value = torch.zeros_like(actual_value)
                        capacity = actual_value.shape[2]
                        if previous is None:
                            retained = min(4, capacity)
                            start = (
                                4 - retained
                                if spec["sliding_window"] is not None
                                else 0
                            )
                            expected_value[:, :, :retained] = delta[
                                :, :, start : start + retained
                            ]
                        elif spec["sliding_window"] is not None:
                            filled = min(4, capacity)
                            retained = min(filled, capacity - 1)
                            expected_value[:, :, :retained] = previous[index][role][
                                :, :, filled - retained : filled
                            ]
                            expected_value[:, :, retained : retained + 1] = delta
                        else:
                            expected_value.copy_(previous[index][role])
                            expected_value[:, :, 4:5] = delta
                        torch.testing.assert_close(
                            actual_value, expected_value, atol=0, rtol=0
                        )
                        if quantized:
                            tensor = stage.runtime.output_tensors[role + 1]
                            self.assertEqual(
                                tensor.tensor_type, circle.TensorType.TensorType.INT16
                            )
                            grid = tensor.quantization
                            assert grid is not None
                            source = storage[role].require_frozen()
                            assert (
                                source.scale is not None
                                and source.zero_point is not None
                            )
                            self.assertEqual(
                                list(grid.scale), source.scale.flatten().tolist()
                            )
                            self.assertEqual(
                                list(grid.zero_point),
                                source.zero_point.flatten().tolist(),
                            )
                            scale, zero = grid.scale[0], grid.zero_point[0]
                            reconstructed = (
                                torch.round(actual_value / scale + zero) - zero
                            ) * scale
                            torch.testing.assert_close(
                                actual_value, reconstructed, atol=0, rtol=0
                            )

            for index, module in enumerate(pipeline.prefill_layers):
                stage = cast(Gemma4CircleTextStage, module)
                self.assertEqual(
                    "attention_mask" in stage.input_spec.names,
                    expected_contracts[index] == "additive",
                )
                document = CircleDocument.load(
                    root / pipeline.layers[index]["prefill_artifact"]
                )
                graph = document.model.subgraphs[0]
                sdpa = [
                    op
                    for op in graph.operators
                    if document.model.operatorCodes[op.opcodeIndex].customCode
                    in (b"SDPA", "SDPA")
                ]
                self.assertEqual(len(sdpa), int(expected_contracts[index] == "causal"))
                for op in sdpa:
                    for tensor_index in list(op.inputs[:3]) + list(op.outputs):
                        tensor = graph.tensors[tensor_index]
                        self.assertEqual(
                            tensor.type,
                            (
                                circle.TensorType.TensorType.INT16
                                if quantized
                                else circle.TensorType.TensorType.FLOAT32
                            ),
                        )
                        if quantized:
                            self.assertGreater(len(tensor.quantization.scale), 0)
                decode = cast(Gemma4CircleTextStage, pipeline.decode_layers[index])
                self.assertIn("attention_mask", decode.input_spec.names)
                self.assertFalse(
                    any(
                        op.custom_code == "SDPA"
                        for op in decode.runtime.program.operators
                    )
                )
            if shared and not all_sdpa:
                self.assertIs(pipeline.finalize_layers[0], pipeline.decode_layers[2])
            hidden = runtime.token_embedding(batch["llm_input_ids"])
            masks, rope = runtime.build_prefill_masks_and_rope(
                batch["llm_input_ids"], batch["attention_mask"]
            )
            expected = runtime.prefill_decoder(hidden, None, masks, rope, 4)
            if shared and not all_sdpa:
                expected_finalized = runtime.prefill_decoder(
                    hidden, None, masks, rope, 4, last_token_only=True
                )
            if shared and all_sdpa:
                before = cache_snapshot(runtime)
                past_len = runtime.past_len
                with self.assertRaisesRegex(ValueError, "matching prefill/decode"):
                    runtime.prefill_decoder(
                        hidden, None, masks, rope, 4, last_token_only=True
                    )
                self.assertEqual(runtime.past_len, past_len)
                for actual_pair, expected_pair in zip(cache_snapshot(runtime), before):
                    for actual_value, expected_value in zip(actual_pair, expected_pair):
                        torch.testing.assert_close(
                            actual_value, expected_value, atol=0, rtol=0
                        )
            token = torch.tensor([[17]])
            reference_runtime = copy.copy(runtime)
            runtime.use_text_pipeline(str(root))
            for modules in (runtime.prefill_layers, runtime.decode_layers):
                for index, module in enumerate(modules):
                    if pipeline.layers[index]["is_shared"]:
                        continue

                    def capture(module, args, output, index=index):
                        producer_outputs[index] = (output[1].clone(), output[2].clone())

                    handle = module.register_forward_hook(capture)
                    self.addCleanup(handle.remove)

            handle = runtime.lm_head.register_forward_pre_hook(
                lambda module, args: saved_head_inputs.append(args[0].clone())
            )
            self.addCleanup(handle.remove)
            # Artifact metadata owns dispatch even when the source selection
            # changes after loading; Circle execution reads no source weights.
            for layer in text.layers:
                _attention(layer).select_prefill_export_layout(
                    "sdpa" if shared and not all_sdpa else "unrolled"
                )
            actual = runtime.prefill_decoder(hidden, None, masks, rope, 4)
            assert_logits(actual, expected, 0)
            full_cache = cache_snapshot(runtime)
            assert_cache_copies(full_cache)
            if shared and not all_sdpa:
                finalized = runtime.prefill_decoder(
                    hidden, None, masks, rope, 4, last_token_only=True
                )
                assert_logits(finalized, expected_finalized, 1)
                for actual_pair, expected_pair in zip(
                    cache_snapshot(runtime), full_cache
                ):
                    for actual_value, expected_value in zip(actual_pair, expected_pair):
                        torch.testing.assert_close(
                            actual_value, expected_value, atol=0, rtol=0
                        )
                assert_cache_copies(cache_snapshot(runtime))
            if shared and all_sdpa:
                past_len = runtime.past_len
                with self.assertRaisesRegex(ValueError, "matching prefill/decode"):
                    runtime.prefill_decoder(
                        hidden, None, masks, rope, 4, last_token_only=True
                    )
                self.assertEqual(runtime.past_len, past_len)
                for actual_pair, expected_pair in zip(
                    cache_snapshot(runtime), full_cache
                ):
                    for actual_value, expected_value in zip(actual_pair, expected_pair):
                        torch.testing.assert_close(
                            actual_value, expected_value, atol=0, rtol=0
                        )
            # Decode's counterpart must start from the actual saved-prefill
            # storage values. Independent Torch prefill can straddle different
            # frozen thresholds, which would otherwise compare different cache
            # inputs rather than the same decode contract.
            reference_runtime.layer_caches = copy.deepcopy(runtime.layer_caches)
            reference_runtime.past_len = runtime.past_len
            reference_runtime.decode_kv_policy = runtime.decode_kv_policy
            expected_decode = reference_runtime.decode_one(token)
            actual_decode = runtime.decode_one(token)
            assert_logits(
                actual_decode, expected_decode, 2 if shared and not all_sdpa else 1
            )
            assert_cache_copies(cache_snapshot(runtime), previous=full_cache)
            # Removing or contradicting declarations must fail before execution.
            manifest["layers"][0].pop("prefill_attention_mask")
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "per-layer prefill"):
                load_gemma4_text_pipeline(root)
            manifest["layers"][0]["prefill_attention_mask"] = "additive"
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "input contracts"):
                load_gemma4_text_pipeline(root)

    def test_float32_sdpa_prefill_export_load_and_decode(self):
        self._connected(quantized=False, shared=False)

    def test_frozen_int16_mixed_prefill_shared_finalize_and_decode(self):
        self._connected(quantized=True, shared=True)

    def test_frozen_int16_all_sdpa_prefill_supports_full_and_decode_without_finalize(
        self,
    ):
        self._connected(quantized=True, shared=True, all_sdpa=True)
