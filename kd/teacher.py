"""Checkpoint loading for the teacher and the student init.

The teacher is deliberately not an nn.Module attribute of anything, so it never
ends up in the optimizer, the EMA or a saved checkpoint.
"""
import logging
from pathlib import Path

import torch
from torch import nn

from kd import _vendor
from models.yolo import Model
from utils.torch_utils import intersect_dicts

logger = logging.getLogger(__name__)


def load_checkpoint(path) -> dict:
    return torch.load(str(path), map_location="cpu", weights_only=False)


def checkpoint_model(ckpt: dict) -> nn.Module:
    return (ckpt.get("ema") or ckpt["model"]).float()


def detect_head(model) -> nn.Module:
    return model.model[-1]


def build_student(cfg, weight, nc: int, hyp: dict, device):
    """Same as the model setup in train.py. Returns (model, load summary string).

    Loading a release (deploy) checkpoint into a training cfg leaves the
    ImplicitA/M layers at identity, which is fine since they were folded.
    """
    path = _vendor.resolve_weight(weight, Path(cfg).stem + ".pt" if cfg else "yolov7-tiny.pt")
    if path is None:
        return Model(cfg, ch=3, nc=nc, anchors=hyp.get("anchors")).to(device), "from scratch (no weights)"
    ckpt = load_checkpoint(path)
    src = checkpoint_model(ckpt)
    model = Model(cfg or src.yaml, ch=3, nc=nc, anchors=hyp.get("anchors")).to(device)
    # train.py drops checkpoint anchors when --cfg is set. Keep them: the release yolov7-tiny.pt
    # was trained with 12,16,... but cfg/training/yolov7-tiny.yaml still says 10,13,...
    exclude = ["anchor"] if hyp.get("anchors") else []
    state = intersect_dicts(src.state_dict(), model.state_dict(), exclude=exclude)
    model.load_state_dict(state, strict=False)
    missing = [k for k in model.state_dict() if k not in state and "anchor" not in k]
    if "model.%d.anchors" % (len(model.model) - 1) in state:
        report_anchor = "anchors from checkpoint"
    else:
        report_anchor = "anchors from cfg"
    implicit = [k for k in missing if ".ia." in k or ".im." in k]
    other = [k for k in missing if k not in implicit]
    report = f"{len(state)}/{len(model.state_dict())} tensors from {path.name}, {report_anchor}"
    if implicit:
        report += f"; {len(implicit)} implicit-layer tensors left at identity (deploy checkpoint, expected)"
    if other:
        heads = all(k.startswith(f"model.{len(model.model) - 1}.") for k in other)
        why = f"class count {detect_head(src).nc} -> {nc}, head re-initialised" if heads else "names/shapes differ"
        report += f"; {len(other)} not loaded ({why}): {other[:4]}{' ...' if len(other) > 4 else ''}"
    return model, report


class Teacher:
    """Frozen, fused teacher. Returns raw head outputs, one [B, na, H, W, 5+nc] per level."""

    def __init__(self, model: nn.Module, half: bool = True):
        model = model.float().eval()
        for p in model.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            model.fuse()
        for p in model.parameters():  # fuse() creates fresh Parameters
            p.requires_grad_(False)
        self.model = model
        self.half = half
        self.device = torch.device("cpu")

    def to(self, device):
        self.device = torch.device(device)
        self.model.to(self.device)
        if self.half and self.device.type == "cuda":
            self.model.half()
        return self

    @property
    def dtype(self):
        return next(self.model.parameters()).dtype

    @torch.no_grad()
    def __call__(self, images):
        self.model.eval()
        with torch.autocast(device_type=self.device.type, enabled=False):
            out = self.model(images.to(self.device, self.dtype))
        return list(out[1] if isinstance(out, tuple) else out)


def load_teacher(weight, nc: int, half: bool = True, device="cpu") -> Teacher:
    path = _vendor.resolve_weight(weight, "yolov7.pt")
    model = checkpoint_model(load_checkpoint(path))
    t_nc = detect_head(model).nc
    if t_nc != nc:
        raise ValueError(
            f"teacher {path.name} predicts {t_nc} classes but the dataset has {nc}. The COCO release weights "
            "only fit COCO-80 data: fine-tune a teacher on your dataset first (configs/teacher_v7_finetune.yaml) "
            "and point teacher.weight at its best.pt.")
    teacher = Teacher(model, half=half).to(device)
    teacher.path = path
    return teacher
