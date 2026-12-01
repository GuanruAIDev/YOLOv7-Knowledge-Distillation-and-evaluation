"""Training loop, ported from yolov7/train.py with a teacher added.

Upstream train() is one long function with no hook for KD, so the loop is
re-implemented here on top of the upstream building blocks (Model, dataloader,
ComputeLossOTA, ModelEMA, test.test ...). wandb / evolve / image-weights are
not ported. With kd.enable=false this is the stock recipe (used for baselines).

KD loss: det_loss + ramp * sum(w_i * kd_i) * bs. The det loss from upstream
is already scaled by bs, so the KD weights end up relative to it.
"""
import csv
import json
import logging
import math
import os
import platform
import random
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import SGD, Adam, lr_scheduler
from tqdm import tqdm

from kd import _vendor
from kd.compat import PROBE_SIZE, Report, check_heads, check_layers, head_info, sync_anchors
from kd.config import ConfigError, RunConfig
from kd.hooks import FeatureHooks, probe_layers, strip_hooks
from kd.losses import BuildContext, KDInputs, get_loss_class
from kd.teacher import Teacher, build_student, checkpoint_model, load_checkpoint, load_teacher

from models.yolo import Model  # noqa: E402
from utils.autoanchor import check_anchors
from utils.datasets import create_dataloader
from utils.general import (check_dataset, check_img_size, colorstr, fitness, init_seeds, labels_to_class_weights,
                           one_cycle, set_logging)
from utils.loss import ComputeLoss, ComputeLossOTA
from utils.torch_utils import ModelEMA, torch_distributed_zero_first

logger = logging.getLogger("kd")
NBS = 64  # nominal batch size


def load_data(path) -> dict:
    # relative paths: try the yaml's dir first, then repo root, then cwd
    path = Path(path)
    data = yaml.safe_load(path.read_text())

    def fix(p):
        p = Path(p)
        if p.is_absolute():
            return str(p)
        for root in (path.parent, _vendor.REPO_ROOT, Path.cwd()):
            if (root / p).exists():
                return str((root / p).resolve())
        return str(p)

    for split in ("train", "val", "test"):
        v = data.get(split)
        if v:
            data[split] = [fix(x) for x in v] if isinstance(v, list) else fix(v)
    if "nc" not in data or "names" not in data or len(data["names"]) != int(data["nc"]):
        raise ConfigError(f"{path}: needs nc and a names list of length nc")
    check_dataset(data)
    return data


def next_run_dir(out_dir: Path, name: str) -> Path:
    path, n = out_dir / name, 2
    while path.exists():
        path, n = out_dir / f"{name}_{n}", n + 1
    return path


def kd_ramp(epoch: int, i: int, nb: int, warmup_epochs: float) -> float:
    if warmup_epochs <= 0:
        return 1.0
    return min(1.0, (epoch + i / max(nb, 1)) / warmup_epochs)


def kd_key(loss_name: str, term: str) -> str:
    return f"KD/{loss_name}" + (f"/{term}" if term else "")


def param_groups(modules):
    """pg0: BN weights + leftovers, pg1: weights (decayed), pg2: biases. Same split as train.py."""
    pg0, pg1, pg2, seen = [], [], [], set()
    for module in modules:
        for m in module.modules():
            if hasattr(m, "bias") and isinstance(m.bias, nn.Parameter):
                pg2.append(m.bias)
            if isinstance(m, nn.BatchNorm2d):
                pg0.append(m.weight)
            elif hasattr(m, "weight") and isinstance(m.weight, nn.Parameter):
                pg1.append(m.weight)
    seen = {id(p) for p in pg0 + pg1 + pg2}
    for module in modules:
        for p in module.parameters():   # ImplicitA/M etc. (train.py enumerates these by hand)
            if id(p) not in seen:
                pg0.append(p)
                seen.add(id(p))
    return pg0, pg1, pg2


def provenance() -> dict:
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    return {"git": _vendor.git_info(), "time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "argv": sys.argv,
            "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": gpu, "host": platform.node()}


def clean_copy(model) -> nn.Module:
    model = model.module if isinstance(model, DDP) else model
    return strip_hooks(deepcopy(model)).half()


def strip_checkpoint(path: Path):
    """Like utils.general.strip_optimizer, but keeps kd_run / provenance."""
    ckpt = load_checkpoint(path)
    if ckpt.get("ema"):
        ckpt["model"] = ckpt["ema"]
    for k in ("optimizer", "ema", "updates", "kd_state", "training_results", "wandb_id"):
        ckpt[k] = None
    ckpt["epoch"] = -1
    ckpt["model"].half()
    for p in ckpt["model"].parameters():
        p.requires_grad = False
    torch.save(ckpt, path)


@dataclass
class DistInfo:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def main(self) -> bool:
        return self.rank in (-1, 0)

    @property
    def ddp(self) -> bool:
        return self.world_size > 1


def init_device(device: str, total_batch: int) -> DistInfo:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if device == "cpu":
        if world > 1:
            raise ConfigError("DDP needs GPUs; train.device is cpu")
        return DistInfo(-1, -1, 1, torch.device("cpu"))
    if not torch.cuda.is_available():
        raise ConfigError(f"train.device={device!r} but CUDA is not available; use train.device=cpu")
    ids = [int(x) for x in device.split(",")]
    if world > 1:
        if len(ids) != world:
            raise ConfigError(f"train.device={device!r} lists {len(ids)} GPU(s) but {world} processes were launched")
        if total_batch % world:
            raise ConfigError(f"train.batch_size={total_batch} must be a multiple of the GPU count {world}")
        local = int(os.environ["LOCAL_RANK"])
        dev = torch.device("cuda", ids[local])
        torch.cuda.set_device(dev)
        dist.init_process_group(backend="nccl", device_id=dev)
        return DistInfo(int(os.environ["RANK"]), local, world, dev)
    if len(ids) > 1:
        raise ConfigError(f"train.device={device!r} lists {len(ids)} GPUs: launch with "
                          f"`make train GPUS={len(ids)} CFG=...` (torchrun), or give one GPU")
    dev = torch.device("cuda", ids[0])
    torch.cuda.set_device(dev)
    return DistInfo(-1, -1, 1, dev)


def build_kd_losses(student, teacher: Teacher, run: RunConfig, device):
    losses, weights = nn.ModuleDict(), {}
    if teacher is None:
        return losses, weights
    s = head_info(student)
    for spec in run.kd.losses:
        s_shapes = probe_layers(student, spec.student_layers, PROBE_SIZE, device)
        t_shapes = probe_layers(teacher.model, spec.teacher_layers, PROBE_SIZE, device)
        ctx = BuildContext(num_classes=s.nc, num_anchors=s.na, num_levels=s.nl,
                           student_layers=list(spec.student_layers), teacher_layers=list(spec.teacher_layers),
                           student_channels=[s_shapes[r][0] for r in spec.student_layers],
                           teacher_channels=[t_shapes[r][0] for r in spec.teacher_layers])
        losses[spec.log_name] = get_loss_class(spec.type)(ctx, **spec.args)
        weights[spec.log_name] = float(spec.weight)
    return losses.to(device), weights


class Trainer:
    def __init__(self, run: RunConfig, dry_run: bool = False):
        self.run = run
        self.dry = dry_run

    def setup(self):
        run, t = self.run, self.run.train
        self.dist = d = init_device(t.device, t.batch_size)
        set_logging(d.rank)
        self.device, self.cuda = d.device, d.device.type == "cuda"
        init_seeds(t.seed + 2 + d.rank)  # same offset as train.py
        self.hyp = hyp = run.load_hyp()
        with torch_distributed_zero_first(d.rank):
            self.data = load_data(run.data)
        nc = self.nc = int(self.data["nc"])
        self.batch_size = t.batch_size // d.world_size
        say = logger.info if d.main else (lambda *_: None)

        ckpt = None
        if t.resume:
            ckpt = load_checkpoint(t.resume)
            if ckpt.get("optimizer") is None:
                raise ConfigError(f"{t.resume} has no optimizer state (a finished, stripped run): nothing to resume")
            self.save_dir = Path(t.resume).parent.parent
        elif self.dry:
            self.save_dir = None
        else:
            self.save_dir = next_run_dir(Path(run.out_dir), run.name)

        with torch_distributed_zero_first(d.rank):
            model, load_report = build_student(run.student.cfg, run.student.weight, nc, hyp, self.device)
        if ckpt is not None:
            src = ckpt["model"].float()
            model = Model(src.yaml, ch=3, nc=nc).to(self.device)
            model.load_state_dict(src.state_dict())
            load_report = f"resumed from {t.resume} (epoch {ckpt['epoch']})"
        say(f"{colorstr('student: ')}{run.student.cfg or 'from checkpoint'} -- {load_report}")

        self.teacher, anchors_from_teacher = None, False
        if run.kd.enable:
            with torch_distributed_zero_first(d.rank):
                self.teacher = load_teacher(run.teacher.weight, nc, half=run.teacher.half, device=self.device)
            say(f"{colorstr('teacher: ')}{self.teacher.path} ({'fp16' if self.teacher.dtype == torch.half else 'fp32'})")
            rep = Report(printer=None if self.dry else say)  # check_compat prints its own report
            check_heads(rep, head_info(model), head_info(self.teacher.model), nc, run.uses_logit_kd)
            check_layers(rep, run, model, self.teacher.model, self.device)
            if rep.errors:
                raise ConfigError("teacher/student incompatible:\n  " + "\n  ".join(rep.errors))
        # Logit KD needs identical anchors. Apply this to the baseline run of the same config
        # as well, otherwise baseline vs KD isn't a fair comparison.
        has_logit = any(get_loss_class(s.type).kind == "logit" for s in run.kd.losses)
        if ckpt is None and has_logit and run.teacher.weight:
            t_model = self.teacher.model if self.teacher else checkpoint_model(
                load_checkpoint(_vendor.resolve_weight(run.teacher.weight, "yolov7.pt")))
            sync_anchors(model, t_model)
            anchors_from_teacher = True
        self.kd_losses, self.kd_weights = build_kd_losses(model, self.teacher, run, self.device)
        if ckpt is not None and ckpt.get("kd_state"):
            self.kd_losses.load_state_dict(ckpt["kd_state"])

        freeze = t.freeze if isinstance(t.freeze, list) else list(range(t.freeze))
        frozen = [f"model.{x}." for x in freeze]
        for k, v in model.named_parameters():
            v.requires_grad = not any(x in k for x in frozen)

        self.accumulate = max(round(NBS / t.batch_size), 1)
        hyp["weight_decay"] *= t.batch_size * self.accumulate / NBS
        pg0, pg1, pg2 = param_groups([model, self.kd_losses])
        if t.adam:
            opt = Adam(pg0, lr=hyp["lr0"], betas=(hyp["momentum"], 0.999))
        else:
            opt = SGD(pg0, lr=hyp["lr0"], momentum=hyp["momentum"], nesterov=True)
        opt.add_param_group({"params": pg1, "weight_decay": hyp["weight_decay"]})
        opt.add_param_group({"params": pg2})
        self.optimizer = opt
        say(f"optimizer: {type(opt).__name__} groups {len(pg2)} bias, {len(pg1)} weight (decay), {len(pg0)} other"
            + (f"; {sum(p.numel() for p in self.kd_losses.parameters())} adapter params included"
               if len(list(self.kd_losses.parameters())) else ""))
        epochs = t.epochs
        self.lf = ((lambda x: (1 - x / (epochs - 1)) * (1.0 - hyp["lrf"]) + hyp["lrf"]) if t.linear_lr
                   else one_cycle(1, hyp["lrf"], epochs))
        self.scheduler = lr_scheduler.LambdaLR(opt, lr_lambda=self.lf)

        self.gs = gs = max(int(model.stride.max()), 32)
        self.imgsz, self.imgsz_test = [check_img_size(x, gs) for x in t.img_size]
        opt_ns = SimpleNamespace(single_cls=False)
        self.dataloader, self.dataset = create_dataloader(
            self.data["train"], self.imgsz, self.batch_size, gs, opt_ns, hyp=hyp, augment=True,
            cache=t.cache_images, rect=t.rect, rank=d.rank, world_size=d.world_size, workers=t.workers,
            image_weights=False, quad=False, prefix=colorstr("train: "))
        mlc = np.concatenate(self.dataset.labels, 0)[:, 0].max()
        if mlc >= nc:
            raise ConfigError(f"label class {mlc} exceeds nc={nc} in {run.data}")
        self.testloader = None
        if d.main and not self.dry:
            self.testloader = create_dataloader(
                self.data["val"], self.imgsz_test, self.batch_size * 2, gs, opt_ns, hyp=hyp,
                cache=t.cache_images, rect=True, rank=-1, world_size=d.world_size, workers=t.workers,
                pad=0.5, prefix=colorstr("val: "))[0]
        if d.main and ckpt is None:
            if anchors_from_teacher:
                say(f"{colorstr('anchors: ')}using the teacher's anchors (config has a logit loss); autoanchor skipped")
            elif t.autoanchor:
                check_anchors(self.dataset, model=model, thr=hyp["anchor_t"], imgsz=self.imgsz)
            model.half().float()  # pre-reduce anchor precision

        nl = model.model[-1].nl
        hyp["box"] *= 3.0 / nl
        hyp["cls"] *= nc / 80.0 * 3.0 / nl
        hyp["obj"] *= (self.imgsz / 640) ** 2 * 3.0 / nl
        hyp["label_smoothing"] = t.label_smoothing
        model.nc, model.hyp, model.gr = nc, hyp, 1.0
        model.class_weights = labels_to_class_weights(self.dataset.labels, nc).to(self.device) * nc
        model.names = self.data["names"]

        self.ema = ModelEMA(model) if d.main else None
        self.start_epoch, self.best_fitness = 0, 0.0
        if ckpt is not None:
            opt.load_state_dict(ckpt["optimizer"])
            self.best_fitness = float(ckpt.get("best_fitness") or 0.0)
            if self.ema and ckpt.get("ema"):
                self.ema.ema.load_state_dict(ckpt["ema"].float().state_dict())
                self.ema.updates = ckpt["updates"]
            self.start_epoch = ckpt["epoch"] + 1
            if self.start_epoch >= epochs:
                raise ConfigError(f"{t.resume} already finished {epochs} epochs; raise train.epochs to continue")

        # register hooks only after ModelEMA has deep-copied the model
        s_refs = [r for s in run.kd.losses for r in s.student_layers] if self.teacher else []
        t_refs = [r for s in run.kd.losses for r in s.teacher_layers] if self.teacher else []
        self.s_hooks = FeatureHooks(model, s_refs)
        self.t_hooks = FeatureHooks(self.teacher.model, t_refs) if self.teacher else None

        if t.sync_bn and d.ddp:
            model = nn.SyncBatchNorm.convert_sync_batchnorm(model).to(self.device)
        self.student = model
        self.model = DDP(model, device_ids=[self.device.index], output_device=self.device.index) if d.ddp else model
        self.use_ota = hyp.get("loss_ota", 1) == 1
        self.loss_ota = ComputeLossOTA(model)
        self.loss_plain = ComputeLoss(model)
        return self

    def compute_losses(self, imgs, targets, ramp: float, with_kd: bool = True):
        bs = imgs.shape[0]
        with torch.autocast(device_type=self.device.type, enabled=self.cuda):
            with self.s_hooks.capture() as s_feats:
                pred = self.model(imgs)
            if self.use_ota:
                loss, items = self.loss_ota(pred, targets, imgs)
            else:
                loss, items = self.loss_plain(pred, targets)
        logs = {"box": items[0], "obj": items[1], "cls": items[2], "det": items[3]}
        if with_kd and self.teacher is not None:
            with self.t_hooks.capture() as t_feats:
                t_heads = self.teacher(imgs)
            inputs = KDInputs(pred, t_heads, s_feats, t_feats, targets)
            kd_total = 0.0
            for name, module in self.kd_losses.items():
                for term, value in module(inputs).items():
                    value = value * self.kd_weights[name]
                    logs[kd_key(name, term)] = value.detach()
                    kd_total = kd_total + value
            logs["kd"] = kd_total.detach()
            loss = loss + kd_total * ramp * bs
        logs["total"] = loss.detach() / bs
        return loss, logs

    def dry_step(self) -> dict:
        """Used by check_compat: one batch with/without KD, reports losses and peak memory."""
        imgs, targets, _, _ = next(iter(self.dataloader))
        imgs = imgs.to(self.device, non_blocking=True).float() / 255.0
        targets = targets.to(self.device)
        stats = {"batch": imgs.shape[0], "img_size": self.imgsz, "device": str(self.device)}
        self.model.train()

        def step(with_kd):
            loss, logs = self.compute_losses(imgs, targets, 1.0, with_kd=with_kd)
            loss.backward()
            return logs

        if self.cuda:
            # init_seeds turns on cudnn.benchmark; the first pass autotunes and allocates several GB
            # of scratch space, which would inflate the peak. Run once before measuring.
            for with_kd in (False, True):
                step(with_kd)
                self.optimizer.zero_grad(set_to_none=True)
            for with_kd, key in ((False, "peak_student"), (True, "peak_kd")):
                self.optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                logs = step(with_kd)
                torch.cuda.synchronize()
                stats[key] = torch.cuda.max_memory_allocated()
        else:
            logs = step(True)
        # grads from the last (KD) pass are still populated
        missing = [n for n, p in self.kd_losses.named_parameters() if p.requires_grad and p.grad is None]
        if all(p.grad is None for p in self.student.parameters()):
            missing.append("student")
        stats["missing_grads"] = missing
        stats.update({k: float(v) for k, v in logs.items()})
        self.optimizer.zero_grad(set_to_none=True)
        return stats

    def _write_run_files(self):
        self.wdir = self.save_dir / "weights"
        self.wdir.mkdir(parents=True, exist_ok=True)
        self.provenance = provenance()
        cfg_text = yaml.safe_dump(self.run.to_dict(), sort_keys=False)
        prov_text = json.dumps(self.provenance, indent=2)
        for folder in (self.save_dir, self.wdir):
            (folder / "run_config.yaml").write_text(cfg_text)
            (folder / "provenance.json").write_text(prov_text)
        (self.save_dir / "hyp.yaml").write_text(yaml.safe_dump(self.run.load_hyp(), sort_keys=False))

    def _save(self, epoch, fi, final):
        ckpt = {"epoch": epoch, "best_fitness": self.best_fitness, "training_results": None,
                "model": clean_copy(self.model), "ema": clean_copy(self.ema.ema), "updates": self.ema.updates,
                "optimizer": self.optimizer.state_dict(), "wandb_id": None,
                "kd_state": {k: v.cpu() for k, v in self.kd_losses.state_dict().items()},
                "kd_run": self.run.to_dict(), "provenance": self.provenance}
        torch.save(ckpt, self.wdir / "last.pt")
        if fi == self.best_fitness:
            torch.save(ckpt, self.wdir / "best.pt")

    def _log_epoch(self, epoch, means, results, lr):
        p, r, map50, map5095, vbox, vobj, vcls = results
        row = {"epoch": epoch, **{f"train/{k}": v for k, v in means.items()},
               "metrics/precision": p, "metrics/recall": r, "metrics/mAP_0.5": map50, "metrics/mAP_0.5:0.95": map5095,
               "val/box_loss": vbox, "val/obj_loss": vobj, "val/cls_loss": vcls,
               **{f"x/lr{j}": v for j, v in enumerate(lr)}}
        path = self.save_dir / "results.csv"
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
        if self.tb:
            for k, v in row.items():
                if k != "epoch":
                    self.tb.add_scalar(k.replace("train/", "epoch/"), v, epoch)

    def fit(self) -> dict:
        run, t, d, hyp = self.run, self.run.train, self.dist, self.hyp
        epochs, nb = t.epochs, len(self.dataloader)
        nw = max(round(hyp["warmup_epochs"] * nb), t.warmup_min_iters)
        self.tb = None
        if d.main:
            self._write_run_files()
            from torch.utils.tensorboard import SummaryWriter

            self.tb = SummaryWriter(str(self.save_dir))
            logger.info(f"{colorstr('run dir: ')}{self.save_dir}   (tensorboard --logdir {self.save_dir.parent})")
        test = _vendor.official_test()
        is_coco = str(run.data).endswith("coco.yaml")
        results = (0.0,) * 7
        self.scheduler.last_epoch = self.start_epoch - 1
        scaler = torch.amp.GradScaler("cuda", enabled=self.cuda)
        kd_params = [p for p in self.kd_losses.parameters() if p.requires_grad]
        t0 = time.time()
        epoch = self.start_epoch
        for epoch in range(self.start_epoch, epochs):
            self.model.train()
            if d.ddp:
                self.dataloader.sampler.set_epoch(epoch)
            sums, count = {}, 0
            pbar = enumerate(self.dataloader)
            if d.main:
                cols = ["box", "obj", "cls"] + (["kd"] if self.teacher else []) + ["total"]
                extra = ["kd_ramp"] if self.teacher else []
                logger.info(("\n" + "%10s" * (len(cols) + 4 + len(extra))) % (
                    "Epoch", "gpu_mem", *cols, "labels", "img_size", *extra))
                pbar = tqdm(pbar, total=nb)
            self.optimizer.zero_grad()
            for i, (imgs, targets, _paths, _) in pbar:
                ni = i + nb * epoch
                imgs = imgs.to(self.device, non_blocking=True).float() / 255.0
                targets = targets.to(self.device)

                if ni <= nw:  # warmup
                    xi = [0, nw]
                    self.accumulate = max(1, np.interp(ni, xi, [1, NBS / t.batch_size]).round())
                    for j, x in enumerate(self.optimizer.param_groups):
                        x["lr"] = np.interp(ni, xi, [hyp["warmup_bias_lr"] if j == 2 else 0.0,
                                                     x["initial_lr"] * self.lf(epoch)])
                        if "momentum" in x:
                            x["momentum"] = np.interp(ni, xi, [hyp["warmup_momentum"], hyp["momentum"]])
                if t.multi_scale:
                    sz = random.randrange(int(self.imgsz * 0.5), int(self.imgsz * 1.5) + self.gs) // self.gs * self.gs
                    sf = sz / max(imgs.shape[2:])
                    if sf != 1:
                        ns = [math.ceil(x * sf / self.gs) * self.gs for x in imgs.shape[2:]]
                        imgs = nn.functional.interpolate(imgs, size=ns, mode="bilinear", align_corners=False)

                ramp = kd_ramp(epoch, i, nb, run.kd.warmup_epochs)
                loss, logs = self.compute_losses(imgs, targets, ramp)
                if d.ddp:
                    loss = loss * d.world_size
                scaler.scale(loss).backward()

                if ni % self.accumulate == 0:
                    if d.ddp and kd_params:  # adapters aren't wrapped by DDP, sync manually
                        for p in kd_params:
                            if p.grad is not None:
                                dist.all_reduce(p.grad)
                                p.grad /= d.world_size
                    scaler.step(self.optimizer)
                    scaler.update()
                    self.optimizer.zero_grad()
                    if self.ema:
                        self.ema.update(self.model)

                if d.main:
                    count += 1
                    for k, v in logs.items():
                        sums[k] = sums.get(k, 0.0) + v
                    mem = f"{torch.cuda.memory_reserved() / 1e9 if self.cuda else 0:.3g}G"
                    vals = [float(sums[c]) / count for c in cols]
                    desc = ("%10s" * 2 + "%10.4g" * (len(cols) + 2)) % (
                        f"{epoch}/{epochs - 1}", mem, *vals, targets.shape[0], imgs.shape[-1])
                    pbar.set_description(desc + (f"{ramp:10.2f}" if self.teacher else ""))
                    if self.tb and ni % max(run.kd.log_every_n_steps, 1) == 0:
                        for k, v in logs.items():
                            tag = k if k.startswith("KD/") else f"Loss/{k}"
                            self.tb.add_scalar(tag, float(v), ni)
                        self.tb.add_scalar("KD/ramp", ramp, ni)
                        self.tb.add_scalar("x/lr0", self.optimizer.param_groups[0]["lr"], ni)

            lr = [x["lr"] for x in self.optimizer.param_groups]
            self.scheduler.step()

            if d.main:
                self.ema.update_attr(self.student, include=["yaml", "nc", "hyp", "gr", "names", "stride", "class_weights"])
                final = epoch + 1 == epochs
                if final or (epoch + 1 - self.start_epoch) % t.test_every == 0:
                    results, _maps, _ = test.test(self.data, batch_size=self.batch_size * 2, imgsz=self.imgsz_test,
                                                  model=self.ema.ema, single_cls=False, dataloader=self.testloader,
                                                  save_dir=self.save_dir, verbose=self.nc < 50 and final,
                                                  plots=final, compute_loss=self.loss_plain, is_coco=is_coco)
                fi = float(fitness(np.array(results).reshape(1, -1))[0])
                if fi > self.best_fitness:
                    self.best_fitness = fi
                means = {k: float(v) / max(count, 1) for k, v in sums.items()}
                self._log_epoch(epoch, means, results, lr)
                self._save(epoch, fi, final)

        summary = {}
        if d.main:
            hours = (time.time() - t0) / 3600
            logger.info(f"{epoch - self.start_epoch + 1} epochs completed in {hours:.3f} hours.")
            for f in (self.wdir / "last.pt", self.wdir / "best.pt"):
                if f.exists():
                    strip_checkpoint(f)
            if self.tb:
                self.tb.close()
            summary = self._summary()
            logger.info(f"{colorstr('done: ')}best mAP@.5:.95 {summary['best_map50_95']:.4f} "
                        f"(epoch {summary['best_epoch']}) -> {self.wdir / 'best.pt'}")
        if d.ddp:
            dist.destroy_process_group()
        if self.cuda:
            torch.cuda.empty_cache()
        return summary

    def _summary(self) -> dict:
        with (self.save_dir / "results.csv").open() as f:
            rows = list(csv.DictReader(f))
        best = max(rows, key=lambda r: 0.1 * float(r["metrics/mAP_0.5"]) + 0.9 * float(r["metrics/mAP_0.5:0.95"]))
        summary = {"run": self.run.name, "dir": str(self.save_dir), "kd": self.run.kd.enable,
                   "epochs": len(rows), "best_epoch": int(best["epoch"]),
                   "best_map50_95": float(best["metrics/mAP_0.5:0.95"]), "best_map50": float(best["metrics/mAP_0.5"]),
                   "final_map50_95": float(rows[-1]["metrics/mAP_0.5:0.95"]), "best_pt": str(self.wdir / "best.pt")}
        (self.save_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary


def train(run: RunConfig) -> dict:
    return Trainer(run).setup().fit()
