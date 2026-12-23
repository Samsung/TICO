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


"""Real CPU Accelerate hook contracts for raw compact Gemma4 vision."""

import io
import unittest
from contextlib import ExitStack
from copy import deepcopy
from functools import partial
from unittest import mock

import torch
from torch import nn

try:
    from accelerate import cpu_offload
    from accelerate.hooks import (
        add_hook_to_module,
        AlignDevicesHook,
        ModelHook,
        remove_hook_from_module,
        SequentialHook,
    )
except ImportError:
    ACCELERATE_AVAILABLE = False
    ModelHook = object  # type: ignore[misc,assignment]
else:
    ACCELERATE_AVAILABLE = True

from tico.quantization.wrapq.wrappers.gemma4.vision_compaction import (
    forward_computation_slot,
    install_gemma4_compact_vision,
    temporary_forward_computation,
    validate_gemma4_gptq_hooks,
)

from test.quantization.wrapq.wrappers.gemma4.test_quant_vision_model import (
    _has_gemma4_vision,
    _make_vision_config,
)


class _RecordingHook(ModelHook):
    def __init__(self, no_grad=False):
        self.no_grad = no_grad
        self.pre_count = self.post_count = 0

    def pre_forward(self, module, *args, **kwargs):
        self.pre_count += 1
        return args, kwargs

    def post_forward(self, module, output):
        self.post_count += 1
        return output


@unittest.skipUnless(
    ACCELERATE_AVAILABLE and _has_gemma4_vision(),
    "Accelerate and Transformers Gemma4 are required",
)
class TestAccelerateGemma4VisionCompaction(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(1193)
        self.vision = self._model()
        self.pixels = torch.randn(2, 20, 48)
        self.positions = torch.full((2, 20, 2), -1, dtype=torch.long)
        for index, (height, width) in enumerate(((4, 4), (2, 4))):
            coords = torch.arange(height * width)
            self.positions[index, : height * width] = torch.stack(
                (coords % width, coords // width), -1
            )

    @staticmethod
    def _model():
        from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel

        return Gemma4VisionModel(_make_vision_config(standardize=False)).eval()

    def _run(self, model=None):
        model = self.vision if model is None else model
        return model(self.pixels, self.positions).last_hidden_state

    def _assert_compact(self, model, expected):
        lengths, masks = [], []
        with torch.no_grad(), ExitStack() as stack:
            stack.callback(
                model.patch_embedder.register_forward_pre_hook(
                    lambda _m, args: lengths.append(args[0].shape[1])
                ).remove
            )
            stack.callback(
                model.encoder.layers[0]
                .self_attn.register_forward_pre_hook(
                    lambda _m, _args, kwargs: masks.append(
                        kwargs.get("attention_mask")
                    ),
                    with_kwargs=True,
                )
                .remove
            )
            actual = self._run(model)
        self.assertEqual(lengths, [16, 8])
        self.assertEqual(masks, [None, None])
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_tower_encoder_and_both_preserve_real_hooks_and_repeat_install(self):
        for locations in (("tower",), ("encoder",), ("tower", "encoder")):
            for kind in ("model", "align", "sequential"):
                with self.subTest(locations=locations, kind=kind):
                    model = deepcopy(self.vision)
                    selected = [
                        model if name == "tower" else model.encoder
                        for name in locations
                    ]
                    hooks = []
                    for module in selected:
                        hook = (
                            _RecordingHook()
                            if kind == "model"
                            else AlignDevicesHook(
                                execution_device="cpu",
                                io_same_device=True,
                                skip_keys=["unused"],
                            )
                        )
                        if kind == "sequential":
                            hook = SequentialHook(_RecordingHook(), hook)
                        add_hook_to_module(module, hook)
                        hooks.append(hook)
                    with torch.no_grad():
                        expected = self._run(model)
                    outer = [module.forward for module in selected]
                    install_gemma4_compact_vision(model)
                    computations = [
                        forward_computation_slot(module)[1] for module in selected
                    ]
                    install_gemma4_compact_vision(model)
                    with ExitStack() as stack:
                        pre = [
                            stack.enter_context(
                                mock.patch.object(
                                    hook, "pre_forward", wraps=hook.pre_forward
                                )
                            )
                            for hook in hooks
                        ]
                        post = [
                            stack.enter_context(
                                mock.patch.object(
                                    hook, "post_forward", wraps=hook.post_forward
                                )
                            )
                            for hook in hooks
                        ]
                        self._assert_compact(model, expected)
                    for name, module, hook, wrapper, computation, before, after in zip(
                        locations, selected, hooks, outer, computations, pre, post
                    ):
                        self.assertIs(module.forward, wrapper)
                        self.assertIs(module._hf_hook, hook)
                        self.assertIs(module._old_forward, computation)
                        self.assertIsInstance(computation, partial)
                        self.assertEqual(computation.args, (module,))
                        self.assertEqual(before.call_count, 1 if name == "tower" else 2)
                        self.assertEqual(after.call_count, before.call_count)

    def test_model_hook_no_grad_contract_is_preserved(self):
        add_hook_to_module(self.vision, _RecordingHook(no_grad=True))
        flags = []
        handle = self.vision.patch_embedder.register_forward_pre_hook(
            lambda _m, _args: flags.append(torch.is_grad_enabled())
        )
        self.addCleanup(handle.remove)
        install_gemma4_compact_vision(self.vision)
        with torch.enable_grad():
            output = self._run()
        self.assertFalse(output.requires_grad)
        self.assertEqual(flags, [False, False])

    def test_unsupported_later_hook_rejects_before_any_install(self):
        for invalid in (
            "missing_old",
            "missing_hook",
            "fixed_closure",
            "recursive",
            "copied_wrapper",
            "not_callable",
        ):
            with self.subTest(invalid=invalid):
                model = self._model()
                add_hook_to_module(model, _RecordingHook())
                add_hook_to_module(
                    model.encoder, AlignDevicesHook(execution_device="cpu")
                )
                if invalid == "missing_old":
                    del model.encoder._old_forward
                elif invalid == "missing_hook":
                    del model.encoder._hf_hook
                elif invalid == "fixed_closure":
                    old = model.encoder._old_forward
                    model.encoder.forward = lambda *args, **kwargs: old(*args, **kwargs)
                elif invalid == "copied_wrapper":
                    # accelerate replaced forward with a functools.partial;
                    # unwrap the original method for the copied-wrapper case.
                    model.encoder._old_forward = partial(
                        model.encoder.forward.func,
                        model.encoder,  # pylint: disable=no-member
                    )
                elif invalid == "recursive":
                    model.encoder._old_forward = model.encoder.forward
                else:
                    model.encoder._old_forward = None
                snapshots = [dict(module.__dict__) for module in (model, model.encoder)]
                with self.assertRaisesRegex(
                    RuntimeError, "Unsupported Accelerate forward configuration"
                ):
                    install_gemma4_compact_vision(model)
                for module, saved in zip((model, model.encoder), snapshots):
                    self.assertEqual(module.__dict__.keys(), saved.keys())
                    for key in ("forward", "_old_forward", "_hf_hook"):
                        if key in saved:
                            self.assertIs(module.__dict__[key], saved[key])

    def test_temporary_interception_restores_hook_and_computation_after_exception(self):
        add_hook_to_module(
            self.vision, AlignDevicesHook(execution_device="cpu", io_same_device=True)
        )
        install_gemma4_compact_vision(self.vision)
        outer, hook = self.vision.forward, self.vision._hf_hook
        attribute, original = forward_computation_slot(self.vision)
        self.assertEqual(attribute, "_old_forward")
        calls = []

        def capture(*args, **kwargs):
            calls.append("capture")
            return original(*args, **kwargs)

        with torch.no_grad():
            expected = self._run()
            with temporary_forward_computation(self.vision, capture):
                torch.testing.assert_close(self._run(), expected, atol=0, rtol=0)
                self.assertIs(self.vision.forward, outer)
        self.assertEqual(calls, ["capture"])

        def fail(*args, **kwargs):
            raise ValueError("synthetic computation failure")

        with self.assertRaisesRegex(ValueError, "synthetic computation failure"):
            with temporary_forward_computation(self.vision, fail):
                self._run()
        self.assertIs(self.vision.forward, outer)
        self.assertIs(self.vision._hf_hook, hook)
        self.assertIs(self.vision._old_forward, original)
        with torch.no_grad():
            torch.testing.assert_close(self._run(), expected, atol=0, rtol=0)

    def test_temporary_unhooked_forward_restores_inherited_ownership(self):
        module = nn.Linear(2, 2)
        original = module.forward
        self.assertNotIn("forward", module.__dict__)
        with temporary_forward_computation(module, lambda value: original(value) + 1):
            torch.testing.assert_close(
                module(torch.zeros(1, 2)), original(torch.zeros(1, 2)) + 1
            )
        self.assertNotIn("forward", module.__dict__)
        self.assertEqual(module.forward, original)

    def test_real_cpu_offload_preserves_meta_onload_offload_transitions(self):
        for location in ("tower", "encoder", "dispatch"):
            with self.subTest(location=location):
                model = deepcopy(self.vision)
                with torch.no_grad():
                    expected = self._run(model)
                if location == "dispatch":
                    cpu_offload(
                        model,
                        execution_device=torch.device("cpu"),
                        offload_buffers=True,
                    )
                    target = model
                else:
                    target = model if location == "tower" else model.encoder
                    add_hook_to_module(
                        target,
                        AlignDevicesHook(
                            execution_device="cpu",
                            offload=True,
                            place_submodules=True,
                            offload_buffers=False,
                        ),
                    )
                self.assertTrue(
                    any(p.device.type == "meta" for p in target.parameters())
                )
                outer, hook = target.forward, target._hf_hook
                install_gemma4_compact_vision(model)
                self._assert_compact(model, expected)
                self._assert_compact(model, expected)
                self.assertIs(target.forward, outer)
                self.assertIs(target._hf_hook, hook)
                self.assertTrue(
                    all(p.device.type == "meta" for p in target.parameters())
                )
                remove_hook_from_module(model, recurse=True)
                self.assertTrue(all(p.device.type == "cpu" for p in model.parameters()))

    def test_hooked_state_dict_and_detached_whole_checkpoint_round_trip(self):
        add_hook_to_module(
            self.vision, AlignDevicesHook(execution_device="cpu", io_same_device=True)
        )
        add_hook_to_module(self.vision.encoder, _RecordingHook())
        install_gemma4_compact_vision(self.vision)
        with torch.no_grad():
            expected = self._run()
        restored = self._model()
        restored.load_state_dict(self.vision.state_dict())
        add_hook_to_module(
            restored, AlignDevicesHook(execution_device="cpu", io_same_device=True)
        )
        add_hook_to_module(restored.encoder, _RecordingHook())
        install_gemma4_compact_vision(restored)
        self._assert_compact(restored, expected)
        # Accelerate's native local outer closure is not whole-module pickleable.
        # Explicit detach restores our module-local pickle-safe computation.
        remove_hook_from_module(self.vision, recurse=True)
        checkpoint = io.BytesIO()
        torch.save(self.vision, checkpoint)
        checkpoint.seek(0)
        self._assert_compact(torch.load(checkpoint, weights_only=False), expected)

    def test_gptq_rejects_offload_and_meta_before_any_mutation(self):
        from accelerate.hooks import CpuOffload
        from tico.quantization.algorithm.gemma4_gptq.quantizer import (
            Gemma4GPTQQuantizer,
        )
        from tico.quantization.config.gemma4_gptq import Gemma4GPTQConfig

        for kind in ("align", "sequential", "cpu_offload", "meta", "meta_buffer"):
            with self.subTest(kind=kind):
                model = self._model()
                if kind == "meta":
                    model.encoder.to("meta")
                elif kind == "meta_buffer":
                    model.encoder.rotary_emb.inv_freq = (
                        model.encoder.rotary_emb.inv_freq.to("meta")
                    )
                else:
                    hook = (
                        CpuOffload(execution_device="cpu")
                        if kind == "cpu_offload"
                        else AlignDevicesHook(
                            execution_device="cpu", offload=True, place_submodules=True
                        )
                    )
                    if kind == "sequential":
                        hook = SequentialHook(_RecordingHook(), hook)
                    add_hook_to_module(model.encoder, hook)
                before = [dict(module.__dict__) for module in (model, model.encoder)]
                with self.assertRaisesRegex(RuntimeError, "(offload|materialized)"):
                    validate_gemma4_gptq_hooks(model)
                quantizer = Gemma4GPTQQuantizer(Gemma4GPTQConfig(show_progress=False))
                with self.assertRaisesRegex(RuntimeError, "(offload|materialized)"):
                    quantizer.prepare(model)
                self.assertIsNone(quantizer._orig_model_forward)
                self.assertEqual(quantizer.num_batches, 0)
                for module, saved in zip((model, model.encoder), before):
                    self.assertEqual(module.__dict__.keys(), saved.keys())
                    for key in ("forward", "_old_forward", "_hf_hook"):
                        if key in saved:
                            self.assertIs(module.__dict__[key], saved[key])


if __name__ == "__main__":
    unittest.main()
