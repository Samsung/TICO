<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/logo/banner/tico-banner-dark.png">
    <img src="./assets/logo/banner/tico-banner-light.png" alt="TICO — Torch IR to Circle" width="640">
  </picture>
</p>

**TICO** (Torch IR to Circle) converts PyTorch models to the Circle format used by
[Samsung ONE](https://github.com/Samsung/ONE) for on-device inference.
You can quantize a model before export, inspect the resulting `.circle` file,
and use the built-in Python runtime to compare its outputs with PyTorch.

[Quick start](#quick-start) · [Conversion APIs](#conversion-apis) ·
[Circle tools](#circle-artifact-tools) · [Quantization](#quantization) ·
[LLM and VLM recipes](#llm-and-vlm-recipes) · [Documentation](./docs/README.md)

## Installation

Use Python 3.10 or newer in a virtual environment. Conversion and reference
execution work without installing ONE or `onert`.

### From PyPI

```bash
python -m pip install tico
```

### From source

The examples below target `main`. For an editable installation on Linux, run
the following commands.

```bash
git clone https://github.com/Samsung/TICO.git
cd TICO
python3 -m venv .venv
source .venv/bin/activate
./ccex install
```

The source installer can reuse a compatible Torch installation. For CPU-only
Torch, use `./ccex install --cpu_only`. The [version policy](./docs/torch_version_policy.md)
lists supported releases. The development guide explains how to
[select Torch and CUDA versions](./docs/development.md#torch-selection) or
[build and install a wheel](./docs/development.md#build-and-install-a-wheel).

## Quick start

Start with a module that supports `torch.export` and call `eval()` before
conversion. By default, the example inputs determine the input shapes and dtypes.

```python
import numpy as np
import torch

import tico
from tico.utils.model import CircleModel


class Add(torch.nn.Module):
    def forward(self, x, y):
        return x + y


model = Add().eval()
inputs = (torch.arange(4, dtype=torch.float32), torch.ones(4))

circle_model = tico.convert(model, inputs)
circle_model.save("add.circle")

reloaded = CircleModel.load("add.circle")
np.testing.assert_array_equal(reloaded(*inputs), model(*inputs).numpy())
```

The assertion checks that the saved graph returns the same values as PyTorch
for these inputs. The built-in reference runtime returns a NumPy array for a
single output. See [Getting Started](./docs/getting_started.md) for keyword
arguments, dynamic shapes, compile options, and optional external runtimes.

## Conversion APIs

Choose the API by input type and whether you need a callable model or a file.

| Input | Return a `CircleModel` | Write a file and return `None` |
|---|---|---|
| `torch.nn.Module` | `tico.convert` | `tico.convert_to_file` |
| `torch.export.ExportedProgram` | `tico.convert_from_exported_program` | `tico.convert_from_exported_program_to_file` |
| Saved `.pt2` | `tico.convert_from_pt2` | `tico.convert_from_pt2_to_file` |

For example, `tico.convert_to_file(model, inputs, "add.circle")` writes the
result directly. Both paths run Circle O1 optimization by default. The file
APIs avoid building the complete binary in memory, while source tensors and
conversion passes still use RAM. See [Large Circle export](./docs/large_circle_export.md).

If you already have a `.pt2` file, pass it to `pt2-to-circle`. To try the
command with the quick start model, create `add.pt2` in the same Python session.

```python
torch.export.save(torch.export.export(model, inputs), "add.pt2")
```

```bash
pt2-to-circle -i add.pt2 -o from_pt2.circle
```

## Circle artifact tools

Inspect the graph from the quick start, check its structure, then extract and
optimize the first operator.

```bash
tico-circle inspect add.circle --tensors --operators
tico-circle verify add.circle
tico-circle extract add.circle --ops 0 -o region.circle
tico-circle optimize region.circle --preset o1 -o region.o1.circle
```

`verify` checks the file's internal consistency, including graph connections,
buffers and signatures. Use a numerical comparison like the one above for
output parity and run the target backend separately to check compatibility.
The [Circle tools guide](./tico/circle/README.md) covers the `tico.circle`
Python API, graph rewrites, cleanup, and reference execution.

## Quantization

This CPU example calibrates a linear layer with WrapQ post-training quantization
(PTQ) and exports it to Circle. Use representative inputs for your own model.

```python
import torch

import tico
import tico.quantization as tq
from tico.quantization.config import PTQConfig

torch.manual_seed(0)
layer = torch.nn.Linear(8, 4, bias=False).eval()
samples = [torch.randn(2, 8) for _ in range(4)]

prepared = tq.prepare(layer, PTQConfig(), inplace=False).eval()
tq.calibrate(
    prepared,
    data_factory=lambda: iter(samples),
    forward_fn=lambda module, sample: module(sample),
)
quantized = tq.convert(prepared)
tico.convert_to_file(quantized, (samples[0],), "linear.circle")
```

With the default single-step observers, `tq.prepare` enables collection.
You can replace the `tq.calibrate(...)` call above with a forward loop.

```python
with torch.no_grad():
    for sample in samples:
        prepared(sample)
```

Use the [calibration runner](./tico/quantization/README.md#calibration-runner)
for observers that need multiple passes over the same samples. A new runner
call starts fresh collection for unlocked, unfrozen observers. In either
workflow, `tq.convert` freezes the quantization parameters and returns a
PyTorch module that simulates quantization. `tico.convert_to_file` serializes it.

[GPTQ](./tico/quantization/algorithm/gptq/README.md) collects its own statistics.
See the [quantization API](./tico/quantization/README.md) for PTQ configuration
and the [algorithm guides](./tico/quantization/algorithm/README.md) for Universal
GPTQ, SmoothQuant, SpinQuant, CLE, and other methods.

## LLM and VLM recipes

Choose a [YAML preset](./tico/quantization/examples/configs/README.md) and
follow the [command-line examples](./tico/quantization/examples/README.md).
`quantize.py` runs the configured stages. Use `evaluate.py` or `export.py` on a
floating-point model or saved checkpoint to skip those stages.

| Model | Staged export and execution |
|---|---|
| [LLaMA](./tico/quantization/recipes/export/llama_artifacts.md) | Combine prefill and decode graphs with saved host state for [greedy generation from a Circle bundle](./tico/quantization/examples/README.md#generate-from-a-llama-circle-bundle). |
| [Qwen3-VL](./tico/quantization/recipes/export/qwen3_vl_artifacts.md) | Connect fixed-grid vision, multimodal fusion, and text stages with host-managed KV caches. |
| [Gemma4 E2B and E4B](./tico/quantization/recipes/export/gemma4_artifacts.md) | Export vision and per-layer embedding stages, then connect decoder layers that share KV caches. |

## Documentation

The [documentation index](./docs/README.md) links the project guides, examples,
and subsystem references. For implementation details, start with
[system design](./docs/design.md), [requirements](./docs/requirements.md), and
[system tests](./docs/system_test.md).

## Contributing

After installing from source, run `./ccex configure` to set up test and style
dependencies. The [development guide](./docs/development.md) covers focused
tests, formatting, and CI. For subsystem changes, see
[writing a Circle pass](./tico/circle/README.md#writing-a-new-circle-pass),
[adding a quantization algorithm](./tico/quantization/README.md#contributing-adding-a-new-algorithm),
and the [recipe developer guide](./tico/quantization/recipes/README.md).

## License

Licensed under the [Apache License 2.0](./LICENSE).
