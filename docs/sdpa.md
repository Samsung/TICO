# SDPA custom operator

`SDPA` fuses the attention core `QKᵀ → mask → softmax → PV` into one Circle
operator. A backend that sees the whole span can keep attention scores on-chip,
skip key ranges that the mask structure rules out, and choose its own internal
precision. TICO emits it from `torch.ops.circle_custom.sdpa`
(`tico/utils/register_custom_op.py`); nothing emits it implicitly.

## Encoding

| Field | Value |
|---|---|
| `OperatorCode.builtin_code` | `CUSTOM` |
| `OperatorCode.custom_code` | `"SDPA"` |
| `Operator.custom_options` | FlexBuffers map (attributes below) |
| `Operator.custom_options_format` | `FLEXBUFFERS` |

## Operands

All activations are token-major, so the surrounding projections need no head
permute: a `[B, S, H*D]` linear output reshapes to `[B, S, H, D]`.

| # | Name | Shape | Type | Notes |
|---|---|---|---|---|
| in 0 | `query` | `[B, Sq, Hq, D]` | FLOAT32 or affine INT16 | |
| in 1 | `key` | `[B, Skv, Hkv, D]` | same family as `query` | `Hq % Hkv == 0` |
| in 2 | `value` | `[B, Skv, Hkv, Dv]` | same family as `query` | |
| in 3 | `key_valid` | `[B, Skv]` | UINT8, no qparams | optional (`-1`); nonzero = attendable |
| out 0 | `output` | `[B, Sq, Hq, Dv]` | same family as `query` | |

Query head `h` reads key/value head `h // (Hq / Hkv)` (grouped-query attention).

## Attributes

| Key | Type | Default | Meaning |
|---|---|---|---|
| `scale` | float | `1.0` | Multiplier applied to `q·k` |
| `causal` | bool | `false` | Enable the causal band below |
| `diagonal_offset` | int | `0` | Key index of query 0's own position |
| `window` | int | `0` | Sliding-window length; `0` disables it; requires `causal` |
| `logits_absmax` | float | `0.0` | Scores saturate to `±logits_absmax`; `0` disables it |

## Semantics

Keys are ordered by position. Query `i` may attend key `j` when all hold:

- `key_valid[b, j] != 0` (when `key_valid` is present);
- `j <= i + diagonal_offset` (when `causal`);
- `j > i + diagonal_offset - window` (when `window > 0`).

```text
score[b,h,i,j] = clamp(scale * dot(query[b,i,h], key[b,j,h // G]), ±logits_absmax)
weight         = softmax over attendable j
output[b,i,h]  = Σ_j weight[b,h,i,j] * value[b,j,h // G]
```

`key_valid` may be a runtime input or a constant operand; a producer omits it
when every key is valid. A query row with no attendable key has an unspecified
output: a backend may produce any value, and a producer must not rely on it.
The band is static, so a backend can drop excluded key blocks at compile time;
only the per-key `key_valid` vector is data-dependent.

Typical configurations:

| Use | `Sq` / `Skv` | `causal` | `diagonal_offset` | `window` | `key_valid` |
|---|---|---|---|---|---|
| Prefill | `S` / `S` | true | `0` | `0` or `W` | padding, if any |
| Chunk append over a past cache `[past \| chunk]` | `Q` / `P + Q` | true | `P` | `0` or `W` | marks filled past slots |
| Decode | `1` / `Skv` | true | `Skv - 1` | `0` | marks filled slots |
| Bidirectional encoder | `S` / `S` | false | `0` | `0` | padding |

`diagonal_offset` is static, so the current chunk always occupies the same key
slots (the last `Q` in the layouts above). Past-slot placement depends on
`window`:

- `window == 0`: every past slot precedes every query, so valid past rows may
  sit in any past slot; `key_valid` clears the unused ones.
- `window > 0`: the key index is the position. Valid past rows must be in
  positional order and adjacent to the current chunk (right-aligned);
  `key_valid` clears the unused leading slots.

## Quantization

Quantization parameters exist only on `query`, `key`, `value`, and `output`.
Scores and attention weights are internal and carry no qparams; the operator is
defined on dequantized values, and `logits_absmax` conveys the calibrated score
range that an integer backend may use to size its score representation.

All four boundaries must be unquantized FLOAT32, or all four must use affine
INT16 storage. INT16 scales must be finite and positive, with one matching INT16
zero point per scale. Per-channel grids use the declared `quantizedDimension`
and must match that channel extent. Scales and zero points may differ across
boundaries; asymmetric and per-channel grids are supported. `key_valid` must
remain unquantized UINT8. UINT8 activation policies, including the default PTQ
policy, are outside this operator's ABI; select a compatible INT16 activation
policy before calibration when exporting quantized SDPA.

Export validates effective Circle tensor metadata after quantization folding,
including the output boundary. FLOAT32 FX values do not imply FLOAT32 serialized
storage. The reference runtime validates the same serialized contract for
externally supplied files, including in fake-quantize mode where arrays are
dequantized for computation. Unsupported contracts raise diagnostics naming
the operand and the expected and actual storage/qparam contract; they are not
cast or expanded into explicit attention.

The reference runtime executes `SDPA` in FLOAT32 and in
`ExecutionMode.FAKE_QUANTIZE`; that is a semantic reference, not bit-exact
integer-backend behavior.
