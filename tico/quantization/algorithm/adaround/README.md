# AdaRound

`AdaRoundRunner` learns hard floor/ceil decisions for calibrated Conv2d weights
while keeping the weight grid and all activation qparams fixed.
[`JointAdaRoundRunner`](./joint_runner.py) also learns per-output-channel
weight scales. It commits accepted scales back to the original observers and
keeps the calibrated zero-points fixed.

Reconstruction consumes committed observer snapshots. Learned-scale and discrete
code proxies are temporary optimizer state and must be finalized into the original
observers before model freezing or export. Rollback restores the original common
snapshot, including calibration provenance, lock, and fake-quantization policy.

The optimizer uses soft rounding during gradient updates and hard rounding for
checkpoint selection, acceptance, export, and reporting. The selected hard weights are
written back as dequantized affine-grid values, so the existing WrapQ weight observer
and Circle export path remain unchanged.

The validation lifecycle is:

```text
quantized-prefix block cache
-> soft AdaRound optimization
-> hard checkpoint selection
-> separate acceptance-set commit or rollback
-> external evaluation
```

Only `torch.nn.Conv2d` weights with affine per-output-channel qparams and
`channel_axis=0` are supported. PReLU slopes, bias tensors and activation qparams
remain unchanged.

## Full-integer Circle export

The [hand-model AdaRound export workflow](../../../../examples/hand_detector/README.md#adaround-circle-export)
owns the application CLI, diagnostic/deployment profiles, artifact verification,
and sidecar manifest. It exports the accepted hard-rounded weights through the
existing WrapQ/Circle path described above.
