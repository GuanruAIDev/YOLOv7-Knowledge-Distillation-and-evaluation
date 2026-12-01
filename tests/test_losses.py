"""Generic checks run against every registered loss."""
import pytest
import torch

from kd.losses import BuildContext, KDInputs, KDLoss, get_loss_class, register, registered_losses
from kd.losses import base as losses_base

NC, NA = 3, 3


def anchor_heads(B=2, sizes=((16, 16), (8, 8), (4, 4)), requires_grad=False):
    """Official YOLOv7 training-mode head output: per level [B, na, H, W, 5 + nc]."""
    return [torch.randn(B, NA, h, w, 5 + NC, requires_grad=requires_grad) for h, w in sizes]


FEATURE_LOSSES = [n for n, c in registered_losses().items() if c.kind == "feature"]


def test_registry_has_the_three_families():
    assert {"logit", "cwd", "mgd", "mimic"} <= set(registered_losses())


def test_duplicate_registration_rejected():
    with pytest.raises(ValueError, match="registered twice"):
        @register("cwd")
        class Dup(KDLoss):
            pass


def test_unknown_kind_rejected():
    with pytest.raises(ValueError, match="kind"):
        @register("bad_kind_loss")
        class Bad(KDLoss):
            kind = "pixels"
    losses_base._REGISTRY.pop("bad_kind_loss", None)


def test_logit_shapes_grad_and_zero():
    ctx = BuildContext(num_classes=NC, num_anchors=NA)
    loss = get_loss_class("logit")(ctx)
    s, t = anchor_heads(requires_grad=True), anchor_heads()
    terms = loss(KDInputs(s, t, {}, {}))
    assert set(terms) == {"obj", "cls", "box"}
    total = sum(terms.values())
    assert total.ndim == 0 and torch.isfinite(total) and total > 0
    total.backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in s)

    same = anchor_heads()
    zero = loss(KDInputs(same, same, {}, {}))
    assert all(v.abs() < 1e-5 for v in zero.values()), zero


def test_logit_level_mismatch_is_loud():
    ctx = BuildContext(num_classes=NC, num_anchors=NA)
    loss = get_loss_class("logit")(ctx)
    with pytest.raises(ValueError, match="levels"):
        loss(KDInputs(anchor_heads(), anchor_heads(sizes=((16, 16), (8, 8), (4, 4), (2, 2))), {}, {}))


def feature_ctx(s_ch=(8, 16), t_ch=(16, 32)):
    return BuildContext(num_classes=NC, student_layers=["P3", "P4"], teacher_layers=["P3", "P4"],
                        student_channels=list(s_ch), teacher_channels=list(t_ch))


def feats(channels, sizes=((16, 16), (8, 8)), requires_grad=False):
    return {ref: torch.randn(2, c, h, w, requires_grad=requires_grad)
            for ref, c, (h, w) in zip(["P3", "P4"], channels, sizes)}


@pytest.mark.parametrize("name", FEATURE_LOSSES)
def test_feature_losses_shapes_and_grad(name):
    loss = get_loss_class(name)(feature_ctx())
    s, t = feats((8, 16), requires_grad=True), feats((16, 32))
    terms = loss(KDInputs([], [], s, t))
    assert set(terms) == {""}
    value = terms[""]
    assert value.ndim == 0 and torch.isfinite(value)
    value.backward()
    assert all(x.grad is not None for x in s.values())
    assert any(p.grad is not None for p in loss.parameters()), "adapters must train"


@pytest.mark.parametrize("name", FEATURE_LOSSES)
def test_feature_spatial_mismatch_is_loud(name):
    loss = get_loss_class(name)(feature_ctx())
    with pytest.raises(ValueError, match="same stride"):
        loss(KDInputs([], [], feats((8, 16)), feats((16, 32), sizes=((8, 8), (4, 4)))))


def test_cwd_zero_when_identical_after_identity_adapter():
    loss = get_loss_class("cwd")(feature_ctx(s_ch=(8, 16), t_ch=(8, 16)))
    for a in loss.adapters:  # make the adapter an exact identity
        torch.nn.init.dirac_(a.conv.weight)
        a.bn.eval()
    x = feats((8, 16))
    assert loss(KDInputs([], [], x, x))[""].abs() < 1e-5


def test_adapters_built_from_channels():
    mimic = get_loss_class("mimic")(feature_ctx(s_ch=(16, 16), t_ch=(16, 32)))
    assert isinstance(mimic.adapters[0], torch.nn.Identity)      # same channels -> identity
    assert mimic.adapters[1].conv.weight.shape == (32, 16, 1, 1)  # 16 -> 32
