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

"""Real Gemma4 top-level smoke export ABI and frozen-state regressions."""

import copy
import tempfile
import unittest
from pathlib import Path
from typing import cast, TYPE_CHECKING

import numpy as np

import tico
import torch
from circle_schema import circle
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.quantization import prepare
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import affine, no_quant
from tico.quantization.recipes.debug.wrapper_smoke.cases.gemma4 import (
    Gemma4ForCausalLMCase,
    Gemma4ForConditionalGenerationCase,
)
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.wrappers.gemma4.export_adapters import (
    Gemma4TextLogitsPrefillExportAdapter,
)
from torch.utils._pytree import tree_flatten

from test.quantization.wrapq.wrappers.gemma4.test_quant_text_model import (
    _make_text_config as _tiny_text_config,
)

if TYPE_CHECKING:
    from tico.quantization.wrapq.wrappers.gemma4.quant_for_causal_lm import (
        QuantGemma4ForCausalLM,
    )
    from tico.quantization.wrapq.wrappers.gemma4.quant_text_attention import (
        QuantGemma4TextAttention,
    )
    from tico.quantization.wrapq.wrappers.gemma4.quant_text_decoder_layer import (
        QuantGemma4TextDecoderLayer,
    )
    from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper


def _assert_state_equal(test, before, after):
    """Compare nested frozen snapshots, including non-tensor state metadata."""
    if isinstance(before, torch.Tensor):
        torch.testing.assert_close(before, after, atol=0, rtol=0, equal_nan=True)
    elif isinstance(before, dict):
        test.assertEqual(before.keys(), after.keys())
        for key in before:
            _assert_state_equal(test, before[key], after[key])
    elif isinstance(before, (tuple, list)):
        test.assertEqual(len(before), len(after))
        for first, second in zip(before, after):
            _assert_state_equal(test, first, second)
    else:
        test.assertEqual(before, after)


class _PLECausalCase(Gemma4ForCausalLMCase):
    def _make_text_config(self, cfg, **kwargs):
        kwargs["hidden_size_per_layer_input"] = 4
        return super()._make_text_config(cfg, **kwargs)


class _SDPACausalCase(Gemma4ForCausalLMCase):
    seq_len = 4

    def _make_text_config(self, cfg, **kwargs):
        return _tiny_text_config(**kwargs)


class _MixedSDPACausalCase(_SDPACausalCase):
    def _make_text_config(self, cfg, **kwargs):
        kwargs["layer_types"] = [
            "full_attention",
            "sliding_attention",
            "full_attention",
        ]
        return super()._make_text_config(cfg, **kwargs)


@unittest.skipUnless(
    Gemma4ForCausalLMCase().availability().available,
    "installed Transformers does not provide Gemma4 modules",
)
class TestGemma4TopLevelSmokeExport(unittest.TestCase):
    """The external-embedding ABI retains every text layer and logits path."""

    def _mixed_prefill(self, layouts, *, floating=False):
        case = _MixedSDPACausalCase()
        model, _ = case.build({})
        float_config = PTQConfig(activation=no_quant(), weight=no_quant())
        for index in range(case.text_cfg.num_hidden_layers):
            # An affine logits range supplies the clipping attribute while
            # the serialized attention boundaries remain FLOAT32.
            float_config.set_override(
                f"model.layers.{index}.self_attn.logits", affine(DType.int(16))
            )
        prepared = (
            prepare(model, float_config) if floating else case.prepare_model(model, {})
        ).eval()
        with torch.no_grad():
            for sample in case.calibration_inputs(prepared, {}):
                case.forward(prepared, sample)
            quantized = case.convert_model(prepared, {}).eval()
        text = case._text_owner(quantized)
        decoders = [
            cast("QuantGemma4TextDecoderLayer", cast("PTQWrapper", layer).wrapped)
            for layer in text.layers
        ]
        for decoder, layout in zip(decoders, layouts):
            attention = cast("QuantGemma4TextAttention", decoder.self_attn.wrapped)
            attention.select_prefill_export_layout(layout)
        return case, quantized, text, decoders

    def test_logits_prefill_rejects_mixed_contracts_within_layer_type(self):
        case, quantized, text, decoders = self._mixed_prefill(
            ["sdpa", "sdpa", "unrolled"]
        )
        before = copy.deepcopy(quantized.state_dict())
        with self.assertRaisesRegex(ValueError, "full_attention.*layers 0 and 2"):
            Gemma4TextLogitsPrefillExportAdapter(quantized.wrapped, text)
        with self.assertRaisesRegex(ValueError, "full_attention.*layers 0 and 2"):
            case.export_invocation(quantized, case.eval_input(quantized, {}), {})
        # Per-layer stages have separate mask operands, so this restriction
        # belongs only to the composite dictionary ABI.
        with torch.no_grad():
            ids = case.eval_input(quantized, {}).kwargs["input_ids"]
            hidden = text.embed_tokens(ids)
            positions = torch.arange(case.seq_len).unsqueeze(0)
            for index, (decoder, layer_type) in enumerate(
                zip(decoders, case.text_cfg.layer_types)
            ):
                adapter = decoder.as_export_module("prefill", return_kv=False).eval()
                rope = text.rotary_emb(hidden, positions, layer_type)
                mask = (
                    torch.ones(1, case.seq_len, dtype=torch.uint8)
                    if adapter.mask_optional
                    else torch.zeros(1, 1, case.seq_len, case.seq_len)
                )
                output = adapter(hidden, mask, rope)
                self.assertEqual(output.shape, hidden.shape)
                if index in (0, 2):
                    converted = tico.convert(adapter, (hidden, mask, rope))
                    document = CircleDocument.from_bytes(converted.circle_binary)
                    document.verify()
                    graph = document.model.subgraphs[0]
                    sdpa_count = sum(
                        document.model.operatorCodes[operator.opcodeIndex].customCode
                        in ("SDPA", b"SDPA")
                        for operator in graph.operators
                    )
                    self.assertEqual(sdpa_count, int(adapter.mask_optional))
                    has_softmax = any(
                        document.model.operatorCodes[operator.opcodeIndex].builtinCode
                        == circle.BuiltinOperator.BuiltinOperator.SOFTMAX
                        for operator in graph.operators
                    )
                    self.assertEqual(has_softmax, not adapter.mask_optional)
        _assert_state_equal(self, before, quantized.state_dict())

    def test_logits_prefill_allows_mixed_contracts_across_layer_types(self):
        for floating in (True, False):
            with self.subTest(floating=floating), torch.no_grad():
                case, quantized, text, _ = self._mixed_prefill(
                    ["sdpa", "unrolled", "sdpa"], floating=floating
                )
                before = copy.deepcopy(quantized.state_dict())
                invocation = case.export_invocation(
                    quantized, case.eval_input(quantized, {}), {}
                )
                embeds, ple, masks, rope = invocation.inputs.args
                self.assertEqual(
                    invocation.module.mask_optional_by_layer_type,
                    {"full_attention": True, "sliding_attention": False},
                )
                self.assertEqual(masks["full_attention"].dtype, torch.uint8)
                self.assertEqual(masks["full_attention"].shape, (1, case.seq_len))
                self.assertEqual(masks["sliding_attention"].dtype, torch.float32)
                self.assertEqual(
                    masks["sliding_attention"].shape, (1, 1, case.seq_len, case.seq_len)
                )
                masks["full_attention"][:, 1:3] = 0
                expected = invocation.module(embeds, ple, masks, rope)
                converted = tico.convert(invocation.module, invocation.inputs.args)
                document = CircleDocument.from_bytes(converted.circle_binary)
                document.verify()
                graph = document.model.subgraphs[0]
                sdpa = [
                    operator
                    for operator in graph.operators
                    if document.model.operatorCodes[operator.opcodeIndex].customCode
                    in ("SDPA", b"SDPA")
                ]
                self.assertEqual(len(sdpa), 2)
                codes = [
                    document.model.operatorCodes[operator.opcodeIndex].builtinCode
                    for operator in graph.operators
                ]
                self.assertEqual(
                    codes.count(circle.BuiltinOperator.BuiltinOperator.SOFTMAX),
                    case.text_cfg.num_key_value_heads,
                )
                self.assertEqual(
                    codes.count(circle.BuiltinOperator.BuiltinOperator.BATCH_MATMUL), 4
                )
                family = (
                    circle.TensorType.TensorType.FLOAT32
                    if floating
                    else circle.TensorType.TensorType.INT16
                )
                explicit_masks = [
                    graph.tensors[index]
                    for index in graph.inputs
                    if tuple(graph.tensors[index].shape)
                    == (1, 1, case.seq_len, case.seq_len)
                ]
                self.assertEqual(len(explicit_masks), 1)
                self.assertEqual(explicit_masks[0].type, family)
                for operator in sdpa:
                    for index in list(operator.inputs[:3]) + list(operator.outputs):
                        boundary = graph.tensors[index]
                        self.assertEqual(boundary.type, family)
                        if floating:
                            self.assertTrue(
                                boundary.quantization is None
                                or len(boundary.quantization.scale) == 0
                            )
                        else:
                            self.assertGreater(len(boundary.quantization.scale), 0)
                    control = graph.tensors[operator.inputs[3]]
                    self.assertEqual(control.type, circle.TensorType.TensorType.UINT8)
                    self.assertTrue(
                        control.quantization is None
                        or len(control.quantization.scale) == 0
                    )
                leaves, _ = tree_flatten(invocation.inputs.args)
                result = CircleReferenceRuntime(document).run(
                    [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)],
                    mode=ExecutionMode.FAKE_QUANTIZE,
                )
                tolerance = 1e-5
                if not floating:
                    owner = quantized.wrapped
                    scale = owner.obs_logits.require_frozen().scale
                    div = owner.obs_logit_softcapping_div.require_frozen().scale
                    tanh = owner.obs_logit_softcapping_tanh.require_frozen().scale
                    assert scale is not None and div is not None and tanh is not None
                    tolerance = float(scale.max()) + float(
                        case.text_cfg.final_logit_softcapping
                    ) * (float(div.max()) + float(tanh.max()))
                np.testing.assert_allclose(
                    result.outputs[0], expected.numpy(), atol=tolerance, rtol=0
                )
                _assert_state_equal(self, before, quantized.state_dict())

    def test_logits_prefill_uniform_contracts_for_repeated_types(self):
        for layout in ("sdpa", "unrolled"):
            with self.subTest(layout=layout), torch.no_grad():
                case, quantized, _, _ = self._mixed_prefill([layout] * 3)
                invocation = case.export_invocation(
                    quantized, case.eval_input(quantized, {}), {}
                )
                mask_optional = layout == "sdpa"
                self.assertEqual(
                    invocation.module.mask_optional_by_layer_type,
                    {
                        "full_attention": mask_optional,
                        "sliding_attention": mask_optional,
                    },
                )
                masks = invocation.inputs.args[2]
                self.assertEqual(len(masks), 2)
                for mask in masks.values():
                    self.assertEqual(
                        mask.dtype, torch.uint8 if mask_optional else torch.float32
                    )
                    self.assertEqual(mask.ndim, 2 if mask_optional else 4)
                result = invocation.module(*invocation.inputs.args)
                self.assertEqual(
                    result.shape, (1, case.seq_len, case.text_cfg.vocab_size)
                )
                self.assertTrue(torch.isfinite(result).all())

    def _check_export(self, case, *, serialize=True):
        model, _ = case.build({})
        prepared = case.prepare_model(model, {}).eval()
        with torch.no_grad():
            for sample in case.calibration_inputs(prepared, {}):
                case.forward(prepared, sample)
            quantized = case.convert_model(prepared, {}).eval()
            sample = case.eval_input(quantized, {})
            state = copy.deepcopy(quantized.state_dict())
            modes = {
                name: (module.training, getattr(module, "_mode", None))
                for name, module in quantized.named_modules()
            }
            invocation = case.export_invocation(quantized, sample, {})
            # Before the fix this raises: embeds/mask dictionaries were bound
            # to input_ids and pixel_values_videos on an HF-style signature.
            eager = invocation.module(
                *invocation.inputs.args, **dict(invocation.inputs.kwargs)
            )
            self.assertEqual(eager.shape, (1, case.seq_len, case.text_cfg.vocab_size))
            self.assertEqual(
                len(invocation.module.layers), case.text_cfg.num_hidden_layers
            )
            embeds, ple, masks, _ = invocation.inputs.args
            text = case._text_owner(quantized)
            token_ple = (
                text.get_per_layer_inputs(sample.kwargs["input_ids"], embeds)
                if ple is not None
                else None
            )
            expected = quantized(
                inputs_embeds=embeds,
                per_layer_inputs=token_ple,
                attention_mask=masks,
                use_cache=False,
            ).logits
            torch.testing.assert_close(eager, expected, atol=0, rtol=0)
            if serialize:
                with tempfile.TemporaryDirectory() as output:
                    path = Path(output) / "logits.circle"
                    converted = tico.convert(invocation.module, invocation.inputs.args)
                    converted.save(path)
                    self.assertGreater(path.stat().st_size, 0)
                    document = CircleDocument.load(path)
                    document.verify()
                    runtime = CircleReferenceRuntime(document)
                    # Match torch.export's tensor-leaf order, including nested
                    # mask/RoPE dictionaries; None is a specialized constant.
                    leaves, _ = tree_flatten(invocation.inputs.args)
                    inputs = [
                        value for value in leaves if isinstance(value, torch.Tensor)
                    ]
                    self.assertEqual(len(inputs), len(runtime.program.inputs))
                    result = runtime.run(inputs, mode=ExecutionMode.FAKE_QUANTIZE)
                    self.assertEqual(len(result.outputs), 1)
                    self.assertEqual(result.outputs[0].shape, tuple(eager.shape))
                    self.assertTrue(np.isfinite(result.outputs[0]).all())
                    # Reference arithmetic is tested separately from storage and
                    # ABI: the serialized output must retain the source logits grid.
                    graph = document.model.subgraphs[0]
                    actual_grid = graph.tensors[graph.outputs[0]].quantization
                    logits = quantized.wrapped.obs_logits.require_frozen()
                    assert logits.scale is not None and logits.zero_point is not None
                    np.testing.assert_array_equal(
                        actual_grid.scale, logits.scale.numpy().reshape(-1)
                    )
                    np.testing.assert_array_equal(
                        actual_grid.zeroPoint, logits.zero_point.numpy().reshape(-1)
                    )
            _assert_state_equal(self, state, quantized.state_dict())
            self.assertEqual(
                modes,
                {
                    name: (module.training, getattr(module, "_mode", None))
                    for name, module in quantized.named_modules()
                },
            )

    def test_ple_core_matches_external_eager_logits(self):
        """Host-projected PLE retains its producer grid and softcapping semantics."""
        self._check_export(_PLECausalCase(), serialize=False)

    def test_unobserved_external_embedding_route_is_rejected(self):
        """A token-only causal calibration must not admit the external ABI."""
        case = Gemma4ForCausalLMCase()
        model, _ = case.build({})
        prepared = case.prepare_model(model, {}).eval()
        with torch.no_grad():
            for sample in case.calibration_inputs(prepared, {}):
                prepared(**dict(sample.kwargs), use_cache=True)
            quantized = case.convert_model(prepared, {}).eval()
            with self.assertRaisesRegex(RuntimeError, "external_embeddings"):
                case.export_invocation(quantized, case.eval_input(quantized, {}), {})

    def test_causal_lm_real_export(self):
        """Causal LM retains all decoder layers, norm, LM head and softcapping."""
        self._check_export(Gemma4ForCausalLMCase())

    def test_conditional_text_logits_real_export(self):
        """Text-only export uses its adapter without admitting a vision branch."""
        self._check_export(Gemma4ForConditionalGenerationCase())

    def test_sdpa_logits_prefill_preserves_uint8_keep_vector(self):
        case = _SDPACausalCase()
        model, _ = case.build({})
        prepared = case.prepare_model(model, {}).eval()
        with torch.no_grad():
            for sample in case.calibration_inputs(prepared, {}):
                case.forward(prepared, sample)
            quantized = case.convert_model(prepared, {}).eval()
            text = case._text_owner(quantized)
            for layer in text.layers:
                decoder = cast(
                    "QuantGemma4TextDecoderLayer", cast("PTQWrapper", layer).wrapped
                )
                attention = cast("QuantGemma4TextAttention", decoder.self_attn.wrapped)
                attention.select_prefill_export_layout("sdpa")
            invocation = case.export_invocation(
                quantized, case.eval_input(quantized, {}), {}
            )
            embeds, ple, masks, rope = invocation.inputs.args
            self.assertTrue(all(mask.dtype == torch.uint8 for mask in masks.values()))
            before = copy.deepcopy(quantized.state_dict())
            expected = invocation.module(embeds, ple, masks, rope)
            masked = {name: mask.clone() for name, mask in masks.items()}
            for mask in masked.values():
                mask[:, 1:3] = 0
            restricted = invocation.module(embeds, ple, masked, rope)
            owner = cast(
                "QuantGemma4ForCausalLM", cast("PTQWrapper", quantized).wrapped
            )
            logits_grid = owner.obs_logits.require_frozen()
            assert logits_grid.scale is not None
            div_grid = owner.obs_logit_softcapping_div.require_frozen()
            tanh_grid = owner.obs_logit_softcapping_tanh.require_frozen()
            assert div_grid.scale is not None and tanh_grid.scale is not None
            # Float32 reduction order can cross frozen-grid thresholds. Budget
            # one quantum at each of the three softcapping boundaries: tanh
            # is 1-Lipschitz and multiplication by softcap scales the first
            # two grids. Keep-mask sensitivity must greatly exceed this bound.
            softcap = float(case.text_cfg.final_logit_softcapping)
            tolerance = float(logits_grid.scale.max()) + softcap * (
                float(div_grid.scale.max()) + float(tanh_grid.scale.max())
            )
            self.assertGreater(
                torch.max(torch.abs(expected - restricted)).item(), 100 * tolerance
            )
            converted = tico.convert(invocation.module, (embeds, ple, masked, rope))
            document = CircleDocument.from_bytes(converted.circle_binary)
            graph = document.model.subgraphs[0]
            sdpa_count = 0
            for operator in graph.operators:
                code = document.model.operatorCodes[operator.opcodeIndex].customCode
                if code not in ("SDPA", b"SDPA"):
                    continue
                sdpa_count += 1
                keep = graph.tensors[operator.inputs[3]]
                self.assertEqual(keep.type, circle.TensorType.TensorType.UINT8)
                self.assertTrue(
                    keep.quantization is None or len(keep.quantization.scale) == 0
                )
            self.assertEqual(sdpa_count, len(text.layers))
            leaves, _ = tree_flatten((embeds, ple, masked, rope))
            result = CircleReferenceRuntime(document).run(
                [value for value in leaves if isinstance(value, torch.Tensor)],
                mode=ExecutionMode.FAKE_QUANTIZE,
            )
            self.assertTrue(np.isfinite(result.outputs[0]).all())
            np.testing.assert_allclose(
                result.outputs[0], restricted.numpy(), atol=tolerance, rtol=0
            )
            additive = {
                name: mask.float()[:, None, None, :] for name, mask in masks.items()
            }
            with self.assertRaisesRegex(RuntimeError, "cannot export an additive"):
                invocation.module(embeds, ple, additive, rope)
            _assert_state_equal(self, before, quantized.state_dict())


if __name__ == "__main__":
    unittest.main()
