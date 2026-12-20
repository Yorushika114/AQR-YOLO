# -*- coding: utf-8 -*-
"""Unified 5-arm CoatingVision ablation + RAP v2 pruned AQR-YOLO runner & exact PaperValidator eval."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils.metrics import ap_per_class
from ultralytics.utils.torch_utils import get_flops, init_seeds, initialize_weights

from tools.finetune_pruned_mcsr import (
    FineTuneConfig,
    build_structure_preserving_trainer,
    build_train_overrides,
    load_and_audit_pruned_model,
    verify_finetuned_checkpoint,
)
from tools.prune_route_aware import (
    RouteAwareConfig,
    load_calib_tensor,
    prune_model,
    save_pruned_checkpoint,
)

DATA_YAML = ROOT / "dataset/data.yaml"
PRETRAINED = ROOT / "yolo11n.pt"
YAML_BASE = ROOT / "ultralytics/cfg/models/11/yolo11.yaml"
YAML_AMEM = ROOT / "ultralytics/cfg/models/11/yolo11n-adaptive-defect.yaml"


class PaperValidator(DetectionValidator):
    """Matches CoatingVision Table 7-9 protocol: P/R/TP/FP/FN at conf=0.25, mAP at conf=0.001."""

    def init_metrics(self, model):
        super().init_metrics(model)
        self.counts = np.zeros((self.nc, 3), dtype=np.int64)
        self.images = []

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        for i, pred in enumerate(preds):
            truth = self._prepare_batch(i, batch)
            self.images.append(Path(truth["im_file"]).stem)
            keep = pred["conf"] >= 0.25
            chosen = {k: v[keep] for k, v in pred.items()}
            tp = self._process_batch(chosen, truth)["tp"][:, 0]
            pc = chosen["cls"].cpu().numpy()
            tc = truth["cls"].cpu().numpy()
            for c in range(self.nc):
                correct = int(tp[pc == c].sum())
                self.counts[c] += (correct, int((pc == c).sum()) - correct, int((tc == c).sum()) - correct)

    def get_stats(self):
        np.savez_compressed(
            self.save_dir / "raw_metrics.npz",
            **{k: np.concatenate(v, 0) for k, v in self.metrics.stats.items()},
        )
        (self.save_dir / "counts.json").write_text(
            json.dumps({"images": self.images, "counts": self.counts.tolist()})
        )
        return super().get_stats()


def reset_cold_pruned_model(yolo: YOLO, seed: int = 0) -> None:
    """Clean PyTorch reset_parameters + transfer matching yolo11n.pt weights + restore AMEM_v2 init."""
    init_seeds(seed, deterministic=True)
    for m in yolo.model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
            m.reset_parameters()
    initialize_weights(yolo.model)
    yolo.load(str(PRETRAINED))
    head = yolo.model.model[-1]
    if hasattr(head, "bias_init"):
        head.bias_init()
    router = getattr(head, "router", None)
    if router is not None:
        if getattr(router, "p2_inject", None) is not None:
            nn.init.constant_(router.p2_inject[-1].weight, 0.05)
        for seq in router.out_proj:
            nn.init.constant_(seq[-1].weight, 0.02)
            nn.init.zeros_(seq[-1].bias)
        nn.init.normal_(router.router[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(router.router[-1].bias)
        with torch.no_grad():
            router.base_logits.copy_(torch.eye(router.num_scales) * 1.5)


def measure_routing_stats(ckpt_path: Path, n_imgs: int = 30) -> dict | None:
    """Verify pixel-wise and cross-image routing variance of trained AMEM_v2 on test images."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = (ck.get("ema") or ck.get("model")).float().eval()
    router = getattr(m.model[-1], "router", None)
    if router is None:
        return None
    imgs = load_calib_tensor(ROOT / "dataset/images/test", n=n_imgs, imgsz=640)
    if imgs is None:
        return None

    cap = {"rel": []}

    def hk(mod, inp, out):
        feats = inp[0]
        cap["rel"] = [round(((oi - fi).norm() / (fi.norm() + 1e-9)).item(), 4) for fi, oi in zip(feats, out)]

    spatial_maps = [[] for _ in range(3)]
    hooks = [router.register_forward_hook(hk)]
    for t_i, sh in enumerate(router.spatial_heads):
        def make_sh_hk(idx):
            def _sh(mod, inp, out):
                spatial_maps[idx].append(out.detach())
            return _sh
        hooks.append(sh.register_forward_hook(make_sh_hk(t_i)))

    with torch.no_grad():
        _ = m(imgs)
    for h in hooks:
        h.remove()

    spatial_stds = [round(spatial_maps[i][0].std(dim=(2, 3)).mean().item(), 4) for i in range(3) if spatial_maps[i]]
    inter_img_stds = [round(spatial_maps[i][0].mean(dim=(2, 3)).std(dim=0).mean().item(), 4) for i in range(3) if spatial_maps[i]]
    rmat = router._last_routing_mean.cpu().numpy().round(4).tolist() if router._last_routing_mean is not None else None
    out_gammas = [round(seq[-1].weight.detach().abs().mean().item(), 4) for seq in router.out_proj]
    return {
        "rel_delta_norm": cap["rel"],
        "out_bn_gamma_mean": out_gammas,
        "spatial_logit_std_within_img": spatial_stds,
        "spatial_logit_std_across_imgs": inter_img_stds,
        "routing_mean_matrix": rmat,
    }


def eval_arm(arm_name: str, ckpt_path: Path, eval_project: Path) -> dict:
    model = YOLO(str(ckpt_path))
    params = sum(p.numel() for p in model.model.parameters())
    flops = float(get_flops(model.model.float(), imgsz=640))
    metrics = model.val(
        validator=PaperValidator,
        data=str(DATA_YAML),
        split="test",
        imgsz=640,
        batch=32,
        device=0,
        workers=16,
        conf=0.001,
        iou=0.7,
        max_det=300,
        augment=False,
        rect=False,
        plots=True,
        save_json=False,
        verbose=False,
        seed=0,
        half=False,
        project=str(eval_project),
        name=arm_name,
        exist_ok=True,
    )
    save_dir = Path(metrics.save_dir)
    fixed = json.loads((save_dir / "counts.json").read_text())
    tp, fp, fn = np.asarray(fixed["counts"]).T
    p_cls = np.divide(tp, tp + fp, out=np.zeros(3), where=(tp + fp) > 0)
    r_cls = tp / (tp + fn)
    d = np.load(save_dir / "raw_metrics.npz")
    _, _, _, _, _, ap, *_ = ap_per_class(d["tp"], d["conf"], d["pred_cls"], d["target_cls"])

    res = {
        "arm": arm_name,
        "params": params,
        "params_M": round(params / 1e6, 3),
        "GFLOPs": round(flops, 3),
        "P": round(100 * float(p_cls.mean()), 3),
        "R": round(100 * float(r_cls.mean()), 3),
        "mAP50": round(100 * float(metrics.box.map50), 3),
        "mAP50_95": round(100 * float(metrics.box.map), 3),
        "TP": int(tp.sum()),
        "FP": int(fp.sum()),
        "FN": int(fn.sum()),
        "per_class": {
            model.names[i]: {
                "P": round(100 * float(p_cls[i]), 3),
                "R": round(100 * float(r_cls[i]), 3),
                "AP50": round(100 * float(ap[i, 0]), 3),
                "AP50_95": round(100 * float(ap[i].mean()), 3),
                "TP": int(tp[i]),
                "FP": int(fp[i]),
                "FN": int(fn[i]),
            }
            for i in range(3)
        },
        "routing_telemetry": measure_routing_stats(ckpt_path),
        "weights": str(ckpt_path),
    }
    (save_dir / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(
        f"[EVAL {arm_name}] P={res['P']:.3f} R={res['R']:.3f} mAP50={res['mAP50']:.3f} mAP50-95={res['mAP50_95']:.3f} "
        f"| Params={res['params_M']:.3f}M FLOPs={res['GFLOPs']:.3f}G | TP={res['TP']} FP={res['FP']} FN={res['FN']}",
        flush=True,
    )
    return res


def train_standard_arm(
    arm_name: str,
    yaml_path: Path,
    mcsr: bool,
    sa_tal: bool,
    epochs: int,
    project: Path,
    mosaic: float = 1.0,
) -> Path:
    t0 = time.time()
    init_seeds(0, deterministic=True)
    yolo = YOLO(str(yaml_path)).load(str(PRETRAINED))
    yolo.train(
        data=str(DATA_YAML),
        epochs=epochs,
        patience=0,
        batch=32,
        imgsz=640,
        cache="ram",
        device=0,
        workers=16,
        project=str(project),
        name=arm_name,
        exist_ok=True,
        optimizer="auto",
        lr0=0.01,
        lrf=0.01,
        warmup_epochs=1.0,
        mosaic=mosaic,
        close_mosaic=min(10, max(1, epochs // 2)) if epochs < 15 else 10,
        seed=0,
        deterministic=True,
        cls_remap=True,
        auto_augment="randaugment",
        erasing=0.4,
        mcsr=mcsr,
        sa_tal=sa_tal,
        sa_size=40.0,
        val=True,
        plots=True,
    )
    best = project / arm_name / "weights/best.pt"
    if not best.is_file():
        best = project / arm_name / "weights/last.pt"
    print(f"[TRAIN {arm_name}] finished in {(time.time()-t0)/60:.1f} min -> {best}", flush=True)
    return best


def run_pruned_aqr_arm(
    aq_best: Path,
    prune_out: Path,
    epochs: int,
    project: Path,
    mosaic: float = 1.0,
    run_name: str = "05_aqr_yolo_v2_warm",
) -> Path:
    t0 = time.time()
    yolo_src = YOLO(str(aq_best))
    calib = load_calib_tensor(ROOT / "dataset/images/val", n=64, imgsz=640)
    cfg = RouteAwareConfig(p3_ratio=0.04, p4_ratio=0.10, p5_ratio=0.18, bottleneck_scale=1.25)
    rep = prune_model(yolo_src.model, calib, cfg)
    save_pruned_checkpoint(yolo_src, prune_out, rep, mcsr=True)

    # Scheme A: preserve exact sliced surviving weights of AQ-YOLO (NO reset_parameters!)
    yolo, audit = load_and_audit_pruned_model(prune_out)
    expected = audit.after_params
    assert sum(p.numel() for p in yolo.model.parameters()) == expected

    # Explicit SGD + lr0=0.0025 + cos_lr so Ultralytics optimizer="auto" does NOT override lr0 back to 0.01!
    config = FineTuneConfig(
        weights=prune_out,
        data=DATA_YAML,
        epochs=epochs,
        batch=32,
        workers=16,
        imgsz=640,
        device=0,
        project=project,
        name=run_name,
        optimizer="SGD",
        lr0=0.0025,
        lrf=0.01,
        warmup_epochs=3.0,
        close_mosaic=min(15, max(1, epochs // 2)) if epochs < 20 else 15,
        sa_tal=True,
        sa_size=40.0,
        mcsr=True,
        seed=0,
        unpruned=False,
    )
    overrides = build_train_overrides(config)
    overrides["data"] = str(DATA_YAML)
    overrides["cls_remap"] = True
    overrides["cos_lr"] = True
    overrides["auto_augment"] = "randaugment"
    overrides["erasing"] = 0.4
    overrides["patience"] = 0
    overrides["mosaic"] = mosaic
    overrides["cache"] = "ram"
    overrides["exist_ok"] = True

    trainer = build_structure_preserving_trainer(yolo, overrides, trainer_cls=DetectionTrainer)
    trainer.train()

    best = Path(trainer.best).resolve() if Path(trainer.best).is_file() else Path(trainer.last).resolve()
    verify_finetuned_checkpoint(best, expected, mcsr=True)
    print(f"[TRAIN {run_name}] finished in {(time.time()-t0)/60:.1f} min -> {best}", flush=True)
    return best


ARM_SPECS = {
    "01_yolo11n": (YAML_BASE, False, False),
    "02_amem_v2": (YAML_AMEM, True, False),
    "03_qc_tal_v2": (YAML_BASE, False, True),
    "04_aq_yolo_v2": (YAML_AMEM, True, True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=str, default=None, help="Run a single arm in subprocess")
    ap.add_argument("--mosaic", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out-root", type=Path, default=ROOT / "runs/aqr_v5_ablation_e100")
    args = ap.parse_args()

    out_root = args.out_root
    train_proj = out_root / "train"
    eval_proj = out_root / "test"
    out_root.mkdir(parents=True, exist_ok=True)

    if args.arm is not None:
        if args.arm in ARM_SPECS:
            yml, mcsr, satal = ARM_SPECS[args.arm]
            ck = train_standard_arm(args.arm, yml, mcsr, satal, args.epochs, train_proj, args.mosaic)
            eval_arm(args.arm, ck, eval_proj)
        elif args.arm == "05_aqr_yolo_v2_warm":
            aq_best = train_proj / "04_aq_yolo_v2/weights/best.pt"
            if not aq_best.is_file():
                aq_best = train_proj / "04_aq_yolo_v2/weights/last.pt"
            aqr_best = run_pruned_aqr_arm(
                aq_best, out_root / "pruned_aqr_warm.pt", args.epochs, train_proj, args.mosaic, run_name="05_aqr_yolo_v2_warm"
            )
            eval_arm("05_aqr_yolo_v2_warm", aqr_best, eval_proj)
        elif args.arm == "05_aqr_yolo_v2":
            aq_best = train_proj / "04_aq_yolo_v2/weights/best.pt"
            if not aq_best.is_file():
                aq_best = train_proj / "04_aq_yolo_v2/weights/last.pt"
            aqr_best = run_pruned_aqr_arm(
                aq_best, out_root / "pruned_aqr.pt", args.epochs, train_proj, args.mosaic, run_name="05_aqr_yolo_v2"
            )
            eval_arm("05_aqr_yolo_v2", aqr_best, eval_proj)
        else:
            raise ValueError(f"Unknown arm: {args.arm}")
        return

    # Orchestrate all 5 arms sequentially via fresh Python subprocesses (clean RAM release after each arm)
    order = ["01_yolo11n", "02_amem_v2", "03_qc_tal_v2", "04_aq_yolo_v2", "05_aqr_yolo_v2"]
    for arm_name in order:
        summary_file = eval_proj / arm_name / "summary.json"
        if summary_file.is_file():
            print(f"[SKIP] {arm_name} already completed: {summary_file}", flush=True)
            continue
        cmd = [
            sys.executable,
            "-u",
            __file__,
            "--arm",
            arm_name,
            "--mosaic",
            str(args.mosaic),
            "--epochs",
            str(args.epochs),
            "--out-root",
            str(out_root),
        ]
        print(f"\n>>> Launching subprocess for {arm_name} <<<", flush=True)
        subprocess.run(cmd, check=True)

    results = [json.loads((eval_proj / a / "summary.json").read_text()) for a in order]
    (out_root / "ablation_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("\n=== FULL 5-ARM ABLATION SUMMARY ===", flush=True)
    for r in results:
        print(
            f"{r['arm']:16s} | P={r['P']:6.3f} R={r['R']:6.3f} mAP50={r['mAP50']:6.3f} mAP50-95={r['mAP50_95']:6.3f} "
            f"| {r['params_M']:.3f}M / {r['GFLOPs']:.3f}G",
            flush=True,
        )


if __name__ == "__main__":
    main()
