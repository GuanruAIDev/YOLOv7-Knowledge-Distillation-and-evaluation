"""Full KD forward/backward on CPU (v7 -> tiny, all loss types, OTA loss)."""
from copy import deepcopy

import pytest
import torch

from conftest import HYP_TINY, REPO, TINY, V7, build, make_cfg
from kd.compat import Report, check_heads, head_info, sync_anchors
from kd.config import load_run_config
from kd.hooks import FeatureHooks
from kd.losses import KDInputs
from kd.trainer import build_kd_losses, kd_ramp, param_groups


def official_loss(model, nc=80):
    import yaml
    from utils.loss import ComputeLossOTA

    hyp = yaml.safe_load(open(HYP_TINY))
    hyp["label_smoothing"] = 0.0
    model.nc, model.hyp, model.gr = nc, hyp, 1.0
    return ComputeLossOTA(model)


def test_full_kd_step_cpu(student, teacher_v7):
    cfg = make_cfg()
    cfg["kd"]["losses"] += [
        {"type": "mgd", "student_layers": ["P5"], "teacher_layers": ["P5"]},
        {"type": "mimic", "student_layers": [50], "teacher_layers": [75]},   # by layer index
    ]
    run = load_run_config(data=cfg)
    losses, weights = build_kd_losses(student, teacher_v7, run, "cpu")
    assert set(losses) == {"logit", "cwd", "mgd", "mimic"} and set(weights) == set(losses)

    refs = [r for s in run.kd.losses for r in s.student_layers]
    t_refs = [r for s in run.kd.losses for r in s.teacher_layers]
    s_hooks, t_hooks = FeatureHooks(student, refs), FeatureHooks(teacher_v7.model, t_refs)
    det = official_loss(student)

    images = torch.rand(2, 3, 128, 128)
    targets = torch.tensor([[0, 5, 0.5, 0.5, 0.4, 0.3], [1, 0, 0.3, 0.4, 0.2, 0.5]])  # (img, cls, xywh)
    student.train()
    with s_hooks.capture() as s_feats:
        pred = student(images)
    with t_hooks.capture() as t_feats:
        t_heads = teacher_v7(images)
    assert not teacher_v7.model.training
    assert [p.shape for p in pred] == [t.shape for t in t_heads] == [(2, 3, 16, 16, 85), (2, 3, 8, 8, 85), (2, 3, 4, 4, 85)]

    det_loss, items = det(pred, targets, images)
    inputs = KDInputs(pred, t_heads, s_feats, t_feats, targets)
    terms = {f"{n}/{k}": v for n, m in losses.items() for k, v in m(inputs).items()}
    assert len(terms) == 6  # logit obj/cls/box + cwd + mgd + mimic
    total = det_loss + sum(terms.values()) * images.shape[0]
    assert torch.isfinite(total)
    total.backward()
    assert all(p.grad is not None for p in student.parameters() if p.requires_grad)
    assert all(p.grad is not None for p in losses.parameters()), "every adapter must get a gradient"
    assert all(p.grad is None and not p.requires_grad for p in teacher_v7.model.parameters()), "teacher frozen"


def test_param_groups_cover_everything_once(student):
    losses = torch.nn.ModuleDict({"a": torch.nn.Sequential(torch.nn.Conv2d(4, 8, 1), torch.nn.BatchNorm2d(8))})
    pg0, pg1, pg2 = param_groups([student, losses])
    ids = [id(p) for p in pg0 + pg1 + pg2]
    everything = list(student.parameters()) + list(losses.parameters())
    assert len(ids) == len(set(ids)) == len(everything)
    implicit = [p for n, p in student.named_parameters() if ".ia." in n or ".im." in n]
    assert implicit and all(any(p is q for q in pg0) for p in implicit)  # implicit params go to pg0 (no decay)


def test_teacher_anchors_copied_into_student(student, teacher_v7):
    teacher = deepcopy(teacher_v7.model)
    teacher.model[-1].anchors.mul_(1.25)
    teacher.model[-1].anchor_grid.mul_(1.25)
    assert head_info(student).anchors != head_info(teacher).anchors
    assert sync_anchors(student, teacher)
    assert head_info(student).anchors == head_info(teacher).anchors
    assert not sync_anchors(student, teacher)  # already equal


def test_p6_teacher_refused_for_logit(student):
    w6 = build(str(REPO / "yolov7/cfg/training/yolov7-w6.yaml"))
    rep = Report(printer=None)
    check_heads(rep, head_info(student), head_info(w6), 80, needs_logit=True)
    assert rep.errors and "P6 teacher" in rep.errors[0]
    rep = Report(printer=None)
    check_heads(rep, head_info(student), head_info(w6), 80, needs_logit=False)
    assert not rep.errors


def test_class_count_mismatch_refused(student, teacher_v7):
    rep = Report(printer=None)
    check_heads(rep, head_info(student), head_info(teacher_v7.model), 3, needs_logit=True)
    assert any("teacher predicts 80 classes" in e for e in rep.errors)


@pytest.mark.parametrize("cfg", [TINY, V7], ids=["tiny", "v7"])
def test_official_fuse_keeps_outputs(cfg):
    model = build(cfg).eval()
    for m in model.modules():  # randomize BN stats / implicit params so fusing isn't a no-op
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.1, 0.1)
            m.running_var.uniform_(0.5, 1.5)
    for n, p in model.named_parameters():
        if ".ia." in n or ".im." in n:
            p.data.add_(torch.randn_like(p) * 0.05)
    x = torch.rand(1, 3, 128, 128)
    with torch.no_grad():
        ref = model(x)[0]
        fused = deepcopy(model)
        fused.fuse()
        out = fused(x)[0]
    assert (ref - out).abs().max() < 1e-2 * max(1.0, ref.abs().max().item() / 100)


@pytest.mark.skipif(not (REPO / "weights" / "yolov7-tiny.pt").is_file(), reason="needs weights/yolov7-tiny.pt")
def test_release_tiny_loads_into_training_cfg():
    import yaml

    from kd.teacher import build_student

    hyp = yaml.safe_load(open(HYP_TINY))
    model, report = build_student(TINY, True, 80, hyp, "cpu")
    assert "anchors from checkpoint" in report and "implicit-layer tensors left at identity" in report
    assert head_info(model).anchors[0][:2] == [12.0, 16.0]  # release anchors, not the cfg's 10,13
    _, report3 = build_student(TINY, True, 3, hyp, "cpu")
    assert "head re-initialised" in report3


def test_kd_ramp():
    assert kd_ramp(0, 0, 100, 3) == 0
    assert abs(kd_ramp(1, 50, 100, 3) - 0.5) < 1e-9
    assert kd_ramp(5, 0, 100, 3) == 1
    assert kd_ramp(0, 0, 100, 0) == 1
