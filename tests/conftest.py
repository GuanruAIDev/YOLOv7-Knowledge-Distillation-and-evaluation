import logging
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import kd  # noqa: E402,F401  (puts the official yolov7/ code on sys.path)

TINY = str(REPO / "yolov7" / "cfg" / "training" / "yolov7-tiny.yaml")
V7 = str(REPO / "yolov7" / "cfg" / "training" / "yolov7.yaml")
HYP_TINY = str(REPO / "yolov7" / "data" / "hyp.scratch.tiny.yaml")
logging.getLogger("models.yolo").setLevel(logging.WARNING)  # model summaries


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def make_cfg(**over):
    """A minimal valid run-config dict (data "mock": no files touched)."""
    cfg = {
        "name": "unit",
        "data": "mock",
        "hyp": HYP_TINY,
        "student": {"cfg": TINY, "weight": None},
        "teacher": {"weight": True, "half": False},
        "train": {"device": "cpu"},
        "kd": {
            "enable": True,
            "losses": [
                {"type": "logit"},
                {"type": "cwd", "student_layers": ["P3", "P4", "P5"], "teacher_layers": ["P3", "P4", "P5"]},
            ],
        },
    }
    cfg.update(over)
    return cfg


def build(cfg_path, nc=80):
    from models.yolo import Model

    return Model(cfg_path, ch=3, nc=nc)


@pytest.fixture
def student():
    return build(TINY)


@pytest.fixture(scope="session")
def teacher_v7():
    from kd.teacher import Teacher

    torch.manual_seed(0)
    return Teacher(build(V7), half=False)
