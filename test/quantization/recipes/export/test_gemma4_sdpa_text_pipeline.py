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
import inspect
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

from test.quantization.recipes.export.gemma4_numerical_reference import (
    assert_stage_numerical_reference,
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
            _, _, vision, text = _unwrap_gemma4_components(model)
            profile = vision.static_vision_profile
            assert profile is not None
            pixels = torch.randn(1, profile.num_patches, profile.patch_vector_size)
            positions = profile.build_image_position_ids()
            with torch.no_grad():
                with vision.static_execution(pixels, positions) as (
                    static_pixels,
                    static_positions,
                ):
                    model(
                        input_ids=ids,
                        pixel_values=static_pixels,
                        image_position_ids=static_positions,
                        use_cache=True,
                    )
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
            saved_head_inputs: list[torch.Tensor] = []
            source_examples: dict[tuple[str, int, int], tuple[tuple, dict]] = {}
            source_modules: dict[tuple[str, int], nn.Module] = {}
            source_contexts: dict[tuple[str, str, int], dict[str, Any]] = {}
            recording_handles: list[Any] = []
            invocation = "prefill"

            def record_source(key: tuple[str, int]):
                def record(module, args, kwargs, output):
                    del output
                    bound = inspect.signature(module.forward).bind(*args, **kwargs)
                    bound.apply_defaults()
                    source_contexts[(invocation, *key)] = torch.utils._pytree.tree_map(
                        lambda value: (
                            value.detach().clone()
                            if isinstance(value, torch.Tensor)
                            else value
                        ),
                        {
                            name: value
                            for name, value in bound.arguments.items()
                            if name
                            not in (
                                "hidden_states",
                                "past_key_value",
                                "shared_key_value",
                            )
                        },
                    )
                    incoming = args[0] if args else kwargs["hidden_states"]
                    example_key = (*key, incoming.shape[1])
                    if example_key not in source_examples:
                        source_examples[example_key] = torch.utils._pytree.tree_map(
                            lambda value: (
                                value.detach().clone()
                                if isinstance(value, torch.Tensor)
                                else value
                            ),
                            (args, kwargs),
                        )

                return record

            for phase, modules in (
                ("prefill", runtime.prefill_layers),
                ("decode", runtime.decode_layers),
                ("head", (runtime.lm_head,)),
            ):
                for index, module in enumerate(modules):
                    key = (phase, index)
                    source_modules[key] = module
                    recording_handles.append(
                        module.register_forward_hook(
                            record_source(key), with_kwargs=True
                        )
                    )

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
                # Every decoder and head operation is checked on identical
                # saved inputs below. Independent frozen-grid rounding can
                # accumulate across layers, so a one-quantum whole-stack bound
                # is not a valid numerical reference.
                reference_hidden = saved_head_inputs[phase]
                expected = runtime._apply_final_logit_softcapping(
                    qmodel.lm_head(text.norm(reference_hidden))[:, -1, :]
                )
                normalized = linear.obs_act_in.fake_quant(text.norm(reference_hidden))
                # Verify the head's local norm difference is at most one
                # normalized-input quantum before propagating it through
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
                invocation = "finalize"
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
            # Capture decode's ABI without changing the reference prefill cache.
            probe = copy.copy(runtime)
            probe.layer_caches = copy.deepcopy(runtime.layer_caches)
            invocation = "decode"
            probe.decode_one(token)
            for handle in recording_handles:
                handle.remove()
            # Resolve graph constants before the deliberate source-layout change
            # below. Replay uses these captured operations and frozen grids.
            source_programs = {
                key: torch.export.export(
                    source_modules[key[:2]], args, kwargs, strict=False
                )
                for key, (args, kwargs) in source_examples.items()
            }
            if quantized:
                self.assertEqual(_state_contract(text), frozen_state)
            reference_runtime = copy.copy(runtime)
            runtime.use_text_pipeline(str(root))
            seen_calls: list[tuple[str, int]] = []
            previous_hidden: torch.Tensor | None = None
            corruption_checked = False
            decode_cache_before = None

            def compare_stage(key: tuple[str, int]):
                def compare(stage, args, kwargs, output):
                    nonlocal previous_hidden, corruption_checked
                    incoming = args[0] if args else kwargs["hidden_states"]
                    original = source_modules[key]
                    bound = inspect.signature(original.forward).bind(*args, **kwargs)
                    bound.apply_defaults()
                    for name, expected_context in source_contexts[
                        (invocation, *key)
                    ].items():
                        if expected_context is None:
                            self.assertIsNone(bound.arguments[name])
                        else:
                            torch.testing.assert_close(
                                bound.arguments[name], expected_context, atol=0, rtol=0
                            )
                    if key[0] != "head":
                        index = key[1]
                        producer = runtime.shared_kv_producers.get(index)
                        expected_past = expected_shared = None
                        if invocation == "decode":
                            assert decode_cache_before is not None
                            if producer is None:
                                expected_past = decode_cache_before[index]
                            else:
                                expected_shared = tuple(
                                    torch.cat(
                                        (
                                            decode_cache_before[producer][role],
                                            producer_outputs[producer][role],
                                        ),
                                        dim=2,
                                    )
                                    for role in (0, 1)
                                )
                        elif producer is not None:
                            # This fixture's shared consumers use full attention
                            # (C=S), including the last prompt token in finalize.
                            expected_shared = producer_outputs[producer]
                        for name, expected_kv in (
                            ("past_key_value", expected_past),
                            ("shared_key_value", expected_shared),
                        ):
                            if expected_kv is None:
                                self.assertIsNone(bound.arguments.get(name))
                            else:
                                torch.testing.assert_close(
                                    bound.arguments[name], expected_kv, atol=0, rtol=0
                                )
                    assert previous_hidden is not None
                    connected = previous_hidden
                    if connected.shape[1] != incoming.shape[1]:
                        connected = connected[:, 3:4, :]
                    torch.testing.assert_close(incoming, connected, atol=0, rtol=0)
                    program = source_programs[(*key, incoming.shape[1])]
                    assert_stage_numerical_reference(
                        stage,
                        original,
                        args,
                        kwargs,
                        exported_program=program,
                        actual_outputs=output,
                    )
                    if quantized and not corruption_checked:
                        bound = stage.input_spec.bind(args, kwargs, check=False)
                        trace = stage.runtime.run(
                            bound, mode=stage.execution_mode, trace=True
                        )
                        assert trace.tensor_values is not None
                        first = stage.runtime.program.operators[0].outputs[0]
                        grid = stage.runtime.program.tensor(first).quantization
                        assert grid is not None and len(grid.scale) == 1
                        for off_grid in (False, True):
                            values = dict(trace.tensor_values)
                            corrupted = values[first].copy()
                            if off_grid:
                                corrupted.flat[0] = np.nextafter(
                                    corrupted.flat[0], np.float32(np.inf)
                                )
                                message = "Off-grid saved boundary"
                            else:
                                code = (
                                    0
                                    if abs(float(corrupted.flat[0])) > grid.scale[0]
                                    else 16384
                                )
                                corrupted.flat[0] = np.float32(code * grid.scale[0])
                                message = "Operation-local numerical reference failed"
                            values[first] = corrupted
                            with (
                                self.subTest(off_grid=off_grid),
                                self.assertRaisesRegex(AssertionError, message),
                            ):
                                assert_stage_numerical_reference(
                                    stage,
                                    original,
                                    args,
                                    kwargs,
                                    exported_program=program,
                                    trace_values=values,
                                )
                        corruption_checked = True
                    previous_hidden = output[0] if isinstance(output, tuple) else output
                    seen_calls.append(key)

                return compare

            for phase, modules in (
                ("prefill", runtime.prefill_layers),
                ("decode", runtime.decode_layers),
                ("head", (runtime.lm_head,)),
            ):
                for index, module in enumerate(modules):
                    handle = module.register_forward_hook(
                        compare_stage((phase, index)), with_kwargs=True
                    )
                    self.addCleanup(handle.remove)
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
            invocation = "prefill"
            producer_outputs.clear()
            previous_hidden = hidden
            actual = runtime.prefill_decoder(hidden, None, masks, rope, 4)
            expected_calls = [
                ("prefill", index) for index in range(len(text.layers))
            ] + [("head", 0)]
            self.assertEqual(seen_calls, expected_calls)
            assert_logits(actual, expected, 0)
            full_cache = cache_snapshot(runtime)
            assert_cache_copies(full_cache)
            if shared and not all_sdpa:
                invocation = "finalize"
                producer_outputs.clear()
                previous_hidden = hidden
                finalized = runtime.prefill_decoder(
                    hidden, None, masks, rope, 4, last_token_only=True
                )
                expected_calls.extend(
                    ("prefill" if index < pipeline.suffix_start else "decode", index)
                    for index in range(len(text.layers))
                )
                expected_calls.append(("head", 0))
                self.assertEqual(seen_calls, expected_calls)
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
            invocation = "decode"
            decode_cache_before = cache_snapshot(runtime)
            producer_outputs.clear()
            previous_hidden = runtime.token_embedding(token)
            actual_decode = runtime.decode_one(token)
            assert_logits(
                actual_decode, expected_decode, 2 if shared and not all_sdpa else 1
            )
            expected_calls.extend(
                ("decode", index) for index in range(len(text.layers))
            )
            expected_calls.append(("head", 0))
            self.assertEqual(seen_calls, expected_calls)
            if quantized:
                self.assertTrue(corruption_checked)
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
