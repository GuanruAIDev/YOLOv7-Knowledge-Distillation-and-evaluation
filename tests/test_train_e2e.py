"""End-to-end training on CPU: 4 synthetic images, random v7 teacher, 1 epoch at 64px."""
import json

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from conftest import HYP_TINY, TINY, V7, build
from kd.config import load_run_config


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(4):
            Image.fromarray(rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)).save(root / "images" / split / f"{i}.jpg")
            (root / "labels" / split / f"{i}.txt").write_text(f"{i % 2} 0.5 0.5 0.4 0.3\n1 0.25 0.3 0.2 0.2\n")
    data = root / "data.yaml"
    data.write_text(yaml.safe_dump({"train": "images/train", "val": "images/val", "nc": 2, "names": ["a", "b"]}))
    return data


@pytest.fixture(scope="module")
def random_teacher(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("teacher") / "teacher_v7.pt"
    torch.save({"model": build(V7, nc=2).half(), "ema": None}, path)  # official checkpoint layout
    return path


def run_cfg(tmp_path, data, teacher, enable=True, **train):
    return {
        "name": "e2e" if enable else "e2e_baseline",
        "out_dir": str(tmp_path / "runs"),
        "data": str(data),
        "hyp": HYP_TINY,
        "student": {"cfg": TINY, "weight": None},
        "teacher": {"weight": str(teacher), "half": False},
        "train": {"epochs": 1, "batch_size": 2, "img_size": [64, 64], "device": "cpu", "workers": 0, **train},
        "kd": {"enable": enable, "warmup_epochs": 0.5, "log_every_n_steps": 1, "losses": [
            {"type": "logit"},
            {"type": "cwd", "student_layers": ["P3", "P4", "P5"], "teacher_layers": ["P3", "P4", "P5"]},
        ]},
    }


@pytest.mark.parametrize("enable", [True, False], ids=["kd", "baseline"])
def test_train_one_epoch_cpu(tmp_path, tiny_dataset, random_teacher, enable):
    from kd.trainer import train

    run = load_run_config(data=run_cfg(tmp_path, tiny_dataset, random_teacher, enable))
    summary = train(run)

    out = tmp_path / "runs" / run.name
    assert summary["dir"] == str(out) and summary["epochs"] == 1
    rows = (out / "results.csv").read_text().splitlines()
    assert len(rows) == 2, rows  # header + 1 epoch
    header = rows[0].split(",")
    assert {"train/box", "train/obj", "train/cls", "metrics/mAP_0.5:0.95", "val/box_loss", "x/lr0"} <= set(header)
    kd_cols = {"train/KD/logit/obj", "train/KD/logit/cls", "train/KD/logit/box", "train/KD/cwd", "train/kd"}
    assert kd_cols <= set(header) if enable else not (kd_cols & set(header))
    if enable:
        assert float(dict(zip(header, rows[1].split(",")))["train/kd"]) > 0

    for name in ("run_config.yaml", "provenance.json"):
        assert (out / name).is_file() and (out / "weights" / name).is_file()
    assert json.loads((out / "provenance.json").read_text())["git"]["yolov7_commit"]
    assert list(out.glob("events.out.tfevents.*"))

    ckpt = torch.load(out / "weights" / "last.pt", map_location="cpu", weights_only=False)
    assert ckpt["optimizer"] is None and ckpt["ema"] is None and ckpt["kd_state"] is None  # stripped
    assert ckpt["kd_run"]["kd"]["enable"] == enable
    assert not any(m._forward_hooks for m in ckpt["model"].modules())
    assert sum(p.numel() for p in ckpt["model"].parameters()) < 7e6  # student only

    from models.experimental import attempt_load  # what official detect/test/export use

    model = attempt_load(str(out / "weights" / "best.pt"), map_location="cpu")
    assert model(torch.zeros(1, 3, 64, 64))[0].shape[-1] == 2 + 5


def test_resume(tmp_path, tiny_dataset, random_teacher, monkeypatch):
    import kd.trainer as trainer

    monkeypatch.setattr(trainer, "strip_checkpoint", lambda path: None)  # simulate an interrupted run
    run = load_run_config(data=run_cfg(tmp_path, tiny_dataset, random_teacher, epochs=1))
    trainer.train(run)
    last = tmp_path / "runs" / "e2e" / "weights" / "last.pt"
    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    assert ckpt["optimizer"] is not None and ckpt["kd_state"], "unstripped checkpoint keeps optimizer + adapters"

    run = load_run_config(data=run_cfg(tmp_path, tiny_dataset, random_teacher, epochs=2, resume=str(last)))
    summary = trainer.train(run)
    assert summary["epochs"] == 2 and summary["dir"].endswith("/e2e")
    assert [r.split(",")[0] for r in (tmp_path / "runs/e2e/results.csv").read_text().splitlines()[1:]] == ["0", "1"]
