# yolov7-kd

Knowledge distillation for YOLOv7 (yolov7 → yolov7-tiny), built on the official
[WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7) code vendored under `yolov7/`.
KD code is in `kd/`. Checkpoints use the upstream format, so `yolov7/detect.py`, `test.py` and
`export.py` work on them as usual.

## Setup

```bash
make env      # conda env "yolov7kd" (torch 2.5.1 / CUDA 12.4)
make smoke    # downloads coco128 + weights, 2-epoch run, ~2 min
```

## Usage

```bash
make check    CFG=configs/yolov7_to_tiny.yaml   # compatibility + loss scale + memory
make train    CFG=configs/yolov7_to_tiny.yaml   # -> runs/train/<name>/
make baseline CFG=configs/yolov7_to_tiny.yaml   # KD off -> runs/train/<name>_baseline/
make eval     CFG=configs/yolov7_to_tiny.yaml   # teacher / baseline / KD table
make export   WEIGHTS=runs/train/<name>/weights/best.pt
```

Any config key can be overridden with `ARGS`, e.g. `ARGS="train.epochs=100 train.batch_size=64"`.
Multi-GPU: `GPUS=2` (torchrun / DDP).

To resume an interrupted run: `ARGS="train.resume=runs/train/<name>/weights/last.pt"`.

## Results

coco128, yolov7 (COCO release) → yolov7-tiny from scratch, 300 epochs, bs 16, `hyp.scratch.tiny`,
single seed. Latency: fp16, bs 1, no NMS, RTX 5000 Ada.

| config | KD | mAP50-95 | mAP50 | Δ | params (M) | GFLOPs | latency (ms) |
|---|---|---|---|---|---|---|---|
| teacher `yolov7.pt` | - | 0.6122 | 0.8085 | - | 36.91 | 104.5 | 2.89 |
| baseline | - | 0.1173 | 0.2788 | - | 6.22 | 13.7 | ~1.9 |
| `yolov7_to_tiny.yaml` | logit | 0.2114 | 0.4160 | +9.42 | 6.22 | 13.7 | ~1.9 |
| `yolov7_to_tiny_logit_cwd.yaml` | logit + cwd(0.05) | 0.1686 | 0.3138 | +5.13 | 6.22 | 13.7 | ~1.9 |

Note coco128 uses the same images for train and val, and the teacher has seen them during COCO
training, so the teacher number is inflated. Treat this as a sanity check, not a benchmark.

Repro:
```bash
A="name=s300 student.weight=null train.epochs=300 train.batch_size=16"
make baseline CFG=configs/yolov7_to_tiny.yaml ARGS="$A"
make train    CFG=configs/yolov7_to_tiny.yaml ARGS="$A"
make eval     CFG=configs/yolov7_to_tiny.yaml ARGS="name=s300"
```

Sanity check against upstream: same setting with KD off, `yolov7/train.py` gets 0.1291, our loop
0.1271.

TODO: full COCO numbers, and a custom dataset with pretrained student.

## Custom dataset

1. Prepare a yolov7-format `data.yaml` and set `data:` in the config.
2. The teacher must be trained on the same classes. The COCO release weights only work for COCO
   classes (training will refuse a class-count mismatch). Fine-tune one first:
   ```bash
   make baseline CFG=configs/teacher_v7_finetune.yaml ARGS="data=path/to/data.yaml"
   ```
   and set `teacher.weight` to the resulting `best.pt`.
3. The student starts from `yolov7-tiny.pt` by default (head re-init for your `nc`);
   `student.weight: null` trains from scratch.
4. `make check`, then `make baseline` / `make train`.

## KD losses

| type | description | constraint |
|---|---|---|
| `logit` | obj / cls / box on head outputs, weighted by teacher objectness | same levels, strides, anchors/level, nc |
| `cwd` | channel-wise distillation (Shu et al. 2021) | paired layers with the same stride |
| `mgd` | masked generative distillation (Yang et al. 2022) | same as cwd |
| `mimic` | MSE after 1x1 adapter | same as cwd |

Feature layers can be given as `P3/P4/P5` (the inputs of the Detect layer; tiny = 74/75/76,
yolov7 = 102/103/104) or as layer indices. Adapters are created automatically when channels differ.

Notes:
- With a logit loss the student uses the teacher's anchors. This also applies to the baseline run of
  the same config so the comparison stays fair.
- P6 teachers (w6/e6/d6/e6e) can't be used with `logit` on a P5 student; use feature losses.
- Feature losses can easily be 10x+ larger than the detection loss at weight 1.0. `make check`
  prints the ratio and suggests a weight; aim for roughly 0.5x the det loss.

### Adding a loss

Add a module under `kd/losses/`, register it, and import it in `kd/losses/__init__.py`:

```python
from kd.losses.base import KDLoss, register
from kd.losses.adapters import build_adapters

@register("my_loss")
class MyLoss(KDLoss):
    kind = "feature"

    def __init__(self, ctx, beta: float = 1.0):
        super().__init__(ctx)
        self.beta = beta
        self.adapters = build_adapters(ctx.student_channels, ctx.teacher_channels)

    def forward(self, inputs):
        ...
        return {"": loss}
```

Constructor kwargs map to `args:` in the config. For feature losses, subclassing `FeatureKDLoss`
and implementing `pair_loss(i, s, t)` is usually easier.

## GPU memory

The teacher runs online on the same augmented batch (fused, fp16, no_grad). Peak memory per step,
yolov7 → tiny at 640:

| batch | baseline | KD (fp16 teacher) | KD (fp32 teacher) |
|---|---|---|---|
| 8 | 1.22 GB | 1.93 GB | - |
| 16 | 2.32 GB | 3.73 GB | 5.28 GB |
| 32 | 4.49 GB | 7.31 GB | - |

CWD adapters don't change the peak noticeably. If you OOM, lower `train.batch_size` (gradient
accumulation keeps the effective batch at 64).

## Implementation notes

- `kd/trainer.py` is a port of the `train()` loop from `yolov7/train.py` (it has no extension point
  for a teacher). Everything else (model, dataloader, OTA loss, EMA, test) is upstream code.
  Not ported: wandb, `--evolve`, `--image-weights`, `--quad`.
- Unlike upstream, the student keeps the checkpoint anchors when `--cfg` is given. The release
  `yolov7-tiny.pt` was trained with 12,16,... but `cfg/training/yolov7-tiny.yaml` has 10,13,...
- KD loss: `det + ramp * sum(w_i * kd_i) * bs`, ramp goes 0→1 over `kd.warmup_epochs`.
- Adapter grads are all-reduced manually under DDP since they're outside the DDP wrapper.
- Checkpoints additionally store `kd_run` (resolved config) and `provenance` (git commit etc.).

## Known issues

- Requires numpy<1.24 and torch<2.6 because of upstream code (see `requirements.txt`).
- `train_aux.py` models (w6/e6/d6/e6e with aux heads) aren't supported as students.
- Upstream `test.test` converts the EMA model to fp16 in place during validation. Kept as is to match
  upstream behavior.
- One local patch to `yolov7/`, see `patches/`.

## Tests

```bash
make test   # CPU only, ~15 s
```

CI runs the same tests on every push and PR (`.github/workflows/ci.yml`).

## License

GPL-3.0, same as upstream YOLOv7. See `LICENSE`.
