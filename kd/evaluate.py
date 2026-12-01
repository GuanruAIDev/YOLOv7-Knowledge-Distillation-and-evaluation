"""Evaluation helpers for scripts/eval.py.

Models go through attempt_load (fused), so numbers reflect the deployed model.
mAP uses upstream test.test with conf=0.001, iou=0.65 to match the YOLOv7 README.
"""
import json
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional

import torch

from kd import _vendor
from models.experimental import attempt_load
from utils.datasets import create_dataloader
from utils.general import check_img_size, colorstr


@dataclass
class Row:
    label: str
    checkpoint: str
    arch: str = ""
    map50_95: Optional[float] = None
    map50: Optional[float] = None
    params_m: Optional[float] = None
    gflops: Optional[float] = None
    latency_ms: Optional[float] = None


def count_gflops(net, imgsz: int, device) -> Optional[float]:
    try:
        from torch.utils.flop_counter import FlopCounterMode

        p = next(net.parameters())
        x = torch.zeros(1, 3, imgsz, imgsz, device=device, dtype=p.dtype)
        with FlopCounterMode(display=False) as counter, torch.no_grad():
            net(x)
        return counter.get_total_flops() / 1e9
    except Exception:
        return None


@torch.no_grad()
def measure_latency(net, imgsz: int, device, iters=100, warmup=20) -> Optional[float]:
    """Median latency in ms (bs=1, fp16, no NMS). GPU only."""
    if torch.device(device).type != "cuda":
        return None
    net = deepcopy(net).half().eval()
    x = torch.zeros(1, 3, imgsz, imgsz, device=device, dtype=torch.half)
    for _ in range(warmup):
        net(x)
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        net(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return times[len(times) // 2]


class _Limited:
    # test.test divides by len(dataloader), so len() has to match

    def __init__(self, loader, n):
        self.loader, self.n = loader, min(n, len(loader))

    def __iter__(self):
        for i, batch in enumerate(self.loader):
            if i >= self.n:
                return
            yield batch

    def __len__(self):
        return self.n


def evaluate_one(label: str, checkpoint, data: dict, imgsz: int, batch: int, device,
                 max_batches: Optional[int] = None, workers: int = 8) -> Row:
    model = attempt_load(str(checkpoint), map_location=device)
    gs = max(int(model.stride.max()), 32)
    imgsz = check_img_size(imgsz, gs)
    row = Row(label=label, checkpoint=str(checkpoint),
              arch=Path(getattr(model, "yaml_file", "") or "").stem or type(model.model[-1]).__name__,
              params_m=sum(p.numel() for p in model.parameters()) / 1e6,
              gflops=count_gflops(model, imgsz, device), latency_ms=measure_latency(model, imgsz, device))
    loader = create_dataloader(data["val"], imgsz, batch, gs, SimpleNamespace(single_cls=False), pad=0.5,
                               rect=True, workers=workers, prefix=colorstr(f"{label}: "))[0]
    if max_batches:
        loader = _Limited(loader, max_batches)
    results, _, _ = _vendor.official_test().test(data, batch_size=batch, imgsz=imgsz, conf_thres=0.001,
                                                 iou_thres=0.65, model=model, dataloader=loader, plots=False)
    row.map50, row.map50_95 = float(results[2]), float(results[3])
    return row


def _fmt(v, spec):
    return "-" if v is None else format(v, spec)


def to_markdown(rows: List[Row], device_name: str = "") -> str:
    base = next((r for r in rows if r.label == "baseline student"), None)
    lines = ["| model | arch | mAP50-95 | mAP50 | vs baseline | params (M) | GFLOPs | latency (ms) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        delta = "-"
        if base and r is not base and r.label != "teacher" and r.map50_95 is not None and base.map50_95 is not None:
            delta = f"{(r.map50_95 - base.map50_95) * 100:+.2f}"
        lines.append(f"| {r.label} | {r.arch} | {_fmt(r.map50_95, '.4f')} | {_fmt(r.map50, '.4f')} | {delta} | "
                     f"{_fmt(r.params_m, '.2f')} | {_fmt(r.gflops, '.1f')} | {_fmt(r.latency_ms, '.2f')} |")
    lines.append("")
    lines.append("Measured after reparameterization; latency = median fp16 forward, batch 1, no NMS"
                 + (f", on {device_name}" if device_name else "") + ". 'vs baseline' is mAP50-95 points.")
    return "\n".join(lines)


def save(rows: List[Row], out_dir: Path, device_name: str = "") -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    md = to_markdown(rows, device_name)
    (out_dir / "results.md").write_text(md + "\n")
    (out_dir / "results.json").write_text(json.dumps([asdict(r) for r in rows], indent=2))
    return md
