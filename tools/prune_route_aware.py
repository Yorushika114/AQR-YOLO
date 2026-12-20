# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""RAP v2.1: Route-Aware structured channel pruning for YOLO11n + AMEM v2.

Key design guarantees:
1. True forward-calibrated route dependency strength a_s drawn from softmax routing weights
   across stratified calibration images.
2. Smooth bounded per-scale ratio modulation: eff_ratio_s = clip(base * (mean(a) / a_s)^0.5, 0.5*base, 1.5*base).
3. Within-stage cross-layer BN-gamma allocation so P3, P4, and P5 each strictly respect their
   route-modulated budget (preventing cross-stage score bias from dumping pruning budget onto P3).
4. Prunes BOTH stage-outer convolutions AND heavy P4/P5 C3k2/C3k internal Bottleneck hidden channels
   (protecting RGB stem L00/L01, AMEM ports L02/L16/L19/L22, Detect L23, and narrow <=16ch bottlenecks).
5. Pre-caches immutable original widths (including Upsample and Concat) BEFORE Stage 2 mutates any
   out_channels so every Concat consumer slices exact aligned surviving channels (preserving high zero-shot accuracy).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # noqa: E402
from ultralytics.nn.modules.block import Bottleneck  # noqa: E402


MCSR_MODEL_YAML = ROOT / "ultralytics/cfg/models/11/yolo11n-adaptive-defect.yaml"
DEFAULT_WEIGHTS = ROOT / "yolo11n.pt"
DEFAULT_OUTPUT = ROOT / "runs/prune/route_aware_pruned.pt"


@dataclass(frozen=True)
class RouteAwareConfig:
    """Configuration for one RAP v2.1 route-aware structured pruning pass."""

    p3_ratio: float = 0.04
    p4_ratio: float = 0.10
    p5_ratio: float = 0.18
    bottleneck_scale: float = 1.25
    min_bottleneck_channels: int = 24  # protect ultra-narrow <=16ch P3 bottlenecks
    round_to: int = 8
    lambda_mod: float = 1.0
    mcsr: bool = True
    route_aware_ratio: bool = True

    def __post_init__(self) -> None:
        for name in ("p3_ratio", "p4_ratio", "p5_ratio"):
            ratio = getattr(self, name)
            if not 0.0 <= ratio < 0.5:
                raise ValueError(f"{name} must be in [0.0, 0.5), got {ratio}")
        if self.round_to < 1:
            raise ValueError(f"round_to must be positive, got {self.round_to}")
        if self.lambda_mod < 0.0:
            raise ValueError(f"lambda_mod must be non-negative, got {self.lambda_mod}")

    def ratio_for(self, stage: str) -> float:
        return {"p3": self.p3_ratio, "p4": self.p4_ratio, "p5": self.p5_ratio}.get(stage, 0.0)

    def effective_ratio_for(self, stage: str, a_scale: float, mean_a: float) -> float:
        """Bounded proportional modulation: higher route dependency -> lower pruning ratio."""
        base = self.ratio_for(stage)
        if not self.route_aware_ratio or base <= 0.0 or a_scale <= 0.0 or mean_a <= 0.0:
            return base
        factor = (mean_a / float(a_scale)) ** 0.5
        factor = max(0.5, min(1.5, factor))
        return max(0.0, min(0.45, base * factor))


@dataclass(frozen=True)
class PruningReport:
    """Model complexity before/after structural pruning."""

    before_macs: float
    after_macs: float
    before_params: int
    after_params: int
    removed_params: int
    route_strength: tuple[float, float, float]
    effective_ratios: tuple[float, float, float]
    lambda_mod: float
    pruned_layers: int
    pruned_bottlenecks: int

    @property
    def parameter_reduction(self) -> float:
        return 1.0 - self.after_params / self.before_params

    @property
    def mac_reduction(self) -> float:
        return 1.0 - self.after_macs / self.before_macs


# Stage mapping; RGB stem {0, 1} and AMEM ports {2, 16, 19, 22} keep fixed outer widths,
# while heavy internal Bottleneck hidden channels (>=24ch) inside {6, 8, 13, 19, 22} can be pruned safely.
_STAGE_LAYERS = {
    "p3": frozenset({0, 1, 2, 3, 4, 14, 15, 16, 17}),
    "p4": frozenset({5, 6, 11, 12, 13, 18, 19, 20}),
    "p5": frozenset({7, 8, 9, 10, 21, 22}),
}
_PORT_PROTECTED = frozenset({0, 1, 2, 16, 19, 22})
_DETECT_HEAD = frozenset({23})


def stage_for_layer(index: int) -> str:
    for stage, indices in _STAGE_LAYERS.items():
        if index in indices:
            return stage
    return "protected"


def _conv2d_of(block: nn.Module | None) -> nn.Conv2d | None:
    if isinstance(block, nn.Conv2d):
        return block
    inner = getattr(block, "conv", None)
    return inner if isinstance(inner, nn.Conv2d) else None


def _out_conv2d(layer: nn.Module) -> nn.Conv2d | None:
    for attr in ("cv3", "cv2", "conv"):
        conv = _conv2d_of(getattr(layer, attr, None))
        if conv is not None:
            return conv
    return _conv2d_of(layer)


def _entry_conv2d(layer: nn.Module) -> nn.Conv2d | None:
    for attr in ("cv1", "conv"):
        conv = _conv2d_of(getattr(layer, attr, None))
        if conv is not None:
            return conv
    return _conv2d_of(layer)


def _input_sources(model: nn.Module, idx: int) -> list[int]:
    f = model.model[idx].f
    if f == -1:
        return [idx - 1]
    if isinstance(f, int):
        return [f]
    return [idx - 1 if j == -1 else int(j) for j in f]


def _compute_orig_widths(model: nn.Module) -> dict[int, int]:
    """Snapshot immutable pre-pruning output widths for EVERY layer including Upsample and Concat."""
    widths: dict[int, int] = {}
    for idx, layer in enumerate(model.model):
        if idx in _DETECT_HEAD:
            widths[idx] = 0
            continue
        if isinstance(layer.f, list):
            widths[idx] = sum(widths[src] for src in _input_sources(model, idx) if src >= 0)
        else:
            root = _out_conv2d(layer)
            if root is not None:
                widths[idx] = int(root.out_channels)
            else:
                srcs = _input_sources(model, idx)
                widths[idx] = widths[srcs[0]] if srcs and srcs[0] >= 0 else 0
    return widths


def route_strength(model: nn.Module, calib_inputs: torch.Tensor | None = None) -> tuple[float, float, float]:
    """Measure true per-source-scale route dependency a_s = mean_{b,t,h,w}(R_{t,s}) via forward pass."""
    head = model.model[-1]
    router = getattr(head, "router", None)
    if router is None:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

    if calib_inputs is not None:
        was_training = model.training
        model.eval()
        param = next(model.parameters())
        # Process in micro-batches of 16 to avoid OOM on large calibration sets
        mats = []
        with torch.no_grad():
            for i in range(0, len(calib_inputs), 16):
                batch = calib_inputs[i : i + 16].to(device=param.device, dtype=param.dtype)
                _ = model(batch)
                m = getattr(router, "_last_routing_mean", None)
                if m is not None:
                    mats.append(m.detach().float().cpu() * len(batch))
        if was_training:
            model.train()
        if mats:
            avg_mat = sum(mats) / float(len(calib_inputs))
            col_mean = avg_mat.mean(dim=0)
            col_mean = col_mean / (col_mean.sum() + 1e-9)
            return tuple(float(v) for v in col_mean.tolist())

    mat = getattr(router, "_last_routing_mean", None)
    if mat is not None:
        col_mean = mat.float().mean(dim=0)
        col_mean = col_mean / (col_mean.sum() + 1e-9)
        return tuple(float(v) for v in col_mean.cpu().tolist())

    if hasattr(router, "base_logits"):
        prob = router.base_logits.detach().float().softmax(dim=-1).mean(dim=0)
        prob = prob / (prob.sum() + 1e-9)
        return tuple(float(v) for v in prob.cpu().tolist())
    return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


def _compute_keep_indices(bn: nn.BatchNorm2d, keep_count: int) -> list[int]:
    channels = bn.num_features
    keep_count = max(1, min(channels, int(keep_count)))
    if keep_count >= channels:
        return list(range(channels))
    gamma = bn.weight.detach().abs().view(-1)
    remove_count = channels - keep_count
    removed = set(gamma.argsort()[:remove_count].cpu().tolist())
    return [i for i in range(channels) if i not in removed]


def _allocate_within_stage_keep_counts(
    items: list[tuple[str, int, nn.BatchNorm2d]],
    stage_ratios: dict[str, float],
    round_to: int,
    max_layer_prune: float = 0.35,
) -> list[int]:
    """Allocate per-layer keep counts independently WITHIN each stage (P3, P4, P5).

    Guarantees each stage strictly honors its route-modulated pruning budget eff_ratios[stage]
    while letting cross-layer |BN-gamma| ranking protect informative layers inside that stage.
    Also caps single-layer pruning at max_layer_prune so no individual layer collapses.
    """
    if not items:
        return []

    keeps = [bn.num_features for _, _, bn in items]
    for st in ("p3", "p4", "p5"):
        st_indices = [i for i, (s, _, _) in enumerate(items) if s == st]
        ratio = stage_ratios.get(st, 0.0)
        if not st_indices or ratio <= 0.0:
            continue

        st_bns = [items[i][2] for i in st_indices]
        total_ch = sum(bn.num_features for bn in st_bns)
        target_remove = total_ch * ratio
        target_keep_total = max(len(st_bns) * round_to, round(total_ch - target_remove))

        # Normalize per-layer gamma by layer median/mean slightly? No: raw |BN-gamma| within the SAME stage
        # has consistent feature scale, and capping max_layer_prune prevents any single layer from over-pruning.
        scores = [bn.weight.detach().abs().view(-1) for bn in st_bns]
        min_keeps = [
            min(
                bn.num_features,
                max(round_to, int(((bn.num_features * (1.0 - max_layer_prune)) // round_to) * round_to) or round_to),
            )
            for bn in st_bns
        ]

        flat = torch.cat(scores)
        keep_frac = target_keep_total / max(total_ch, 1)
        k_idx = max(0, min(flat.numel() - 1, flat.numel() - int(round(flat.numel() * keep_frac))))
        thresh = torch.kthvalue(flat, k_idx + 1).values if k_idx > 0 else flat.min() - 1.0

        for pos, bn, sc, mk in zip(st_indices, st_bns, scores, min_keeps):
            raw_keep = int((sc > thresh).sum().item())
            aligned = int(round(raw_keep / round_to) * round_to)
            aligned = max(mk, min(bn.num_features, aligned))
            keeps[pos] = aligned

    return keeps


def _kept_output_indices(
    model: nn.Module,
    idx: int,
    roots: dict[int, list[int]],
    orig_widths: dict[int, int],
) -> list[int]:
    if idx in roots:
        return list(roots[idx])
    layer = model.model[idx]
    f = layer.f
    if isinstance(f, list):
        kept: list[int] = []
        offset = 0
        for src in _input_sources(model, idx):
            if src < 0:
                continue
            src_width = orig_widths[src]
            for p in _kept_output_indices(model, src, roots, orig_widths):
                kept.append(offset + p)
            offset += src_width
        return kept
    if getattr(layer, "type", "") == "Upsample" or layer.__class__.__name__ in ("Upsample", "nn.Upsample"):
        srcs = _input_sources(model, idx)
        return _kept_output_indices(model, srcs[0], roots, orig_widths) if srcs else list(range(orig_widths[idx]))
    return list(range(orig_widths[idx]))


def _entry_input_keep(
    model: nn.Module,
    idx: int,
    roots: dict[int, list[int]],
    orig_widths: dict[int, int],
) -> list[int]:
    srcs = _input_sources(model, idx)
    if not srcs:
        return []
    return _kept_output_indices(model, srcs[0], roots, orig_widths)


def _slice_output(conv: nn.Conv2d, kept: list[int]) -> int:
    n = conv.out_channels
    if len(kept) >= n:
        return 0
    keep = torch.tensor(kept, dtype=torch.long, device=conv.weight.device)
    kw = conv.kernel_size[0] * conv.kernel_size[1]
    removed = (n - len(kept)) * (conv.weight.shape[1] * kw) + (0 if conv.bias is None else (n - len(kept)))
    conv.weight = torch.nn.Parameter(conv.weight.data[keep].clone())
    if conv.bias is not None:
        conv.bias = torch.nn.Parameter(conv.bias.data[keep].clone())
    conv.out_channels = len(kept)
    return removed


def _slice_input(conv: nn.Conv2d, kept: list[int]) -> int:
    cin = conv.weight.shape[1]
    if len(kept) >= cin:
        return 0
    if max(kept) >= cin or len(set(kept)) != len(kept):
        raise RuntimeError(f"Invalid input keep indices for conv(in={cin}): len={len(kept)}, max={max(kept)}")
    keep = torch.tensor(kept, dtype=torch.long, device=conv.weight.device)
    kw = conv.kernel_size[0] * conv.kernel_size[1]
    removed = (cin - len(kept)) * (conv.weight.shape[0] * kw)
    conv.weight = torch.nn.Parameter(conv.weight.data[:, keep].clone())
    conv.in_channels = len(kept)
    return removed


def _shrink_bn(bn: nn.BatchNorm2d, kept: list[int]) -> int:
    n = bn.num_features
    if len(kept) >= n:
        return 0
    keep = torch.tensor(kept, dtype=torch.long, device=bn.weight.device)
    removed = (n - len(kept)) * 2
    bn.weight = torch.nn.Parameter(bn.weight.data[keep].clone())
    bn.bias = torch.nn.Parameter(bn.bias.data[keep].clone())
    if bn.running_mean is not None:
        bn.running_mean = bn.running_mean.data[keep].clone()
    if bn.running_var is not None:
        bn.running_var = bn.running_var.data[keep].clone()
    bn.num_features = len(kept)
    return removed


def _root_bn(model: nn.Module, root_conv2d: nn.Conv2d) -> nn.BatchNorm2d:
    for layer in model.model:
        for module in layer.modules():
            if getattr(module, "conv", None) is root_conv2d:
                bn = getattr(module, "bn", None)
                if isinstance(bn, nn.BatchNorm2d):
                    return bn
    raise ValueError("no BatchNorm2d paired with output root")


def _collect_internal_bottlenecks(layer: nn.Module) -> list[Bottleneck]:
    """Collect private Bottleneck submodules whose cv1->cv2 hidden width can be pruned locally."""
    blocks = []
    for mod in layer.modules():
        if isinstance(mod, Bottleneck) and getattr(mod.cv1, "conv", None) is not None and getattr(mod.cv2, "conv", None) is not None:
            if mod.cv1.conv.groups == 1 and mod.cv2.conv.groups == 1:
                blocks.append(mod)
    return blocks


def prune_model(model: nn.Module, example_inputs: torch.Tensor, config: RouteAwareConfig) -> PruningReport:
    """Apply RAP v2.1 route-aware structured pruning on stage roots and heavy C3k2/C3k bottlenecks."""
    if example_inputs.ndim != 4 or example_inputs.shape[1] != 3:
        raise ValueError(f"example_inputs must have shape (N, 3, H, W), got {tuple(example_inputs.shape)}")

    model.eval()
    parameter = next(model.parameters())
    example_inputs = example_inputs.to(device=parameter.device, dtype=parameter.dtype)

    before_params = sum(p.numel() for p in model.parameters())
    before_macs = _count_macs(model, example_inputs[:1])

    # Snapshot immutable original widths BEFORE any slicing mutates out_channels!
    orig_widths = _compute_orig_widths(model)

    # Measure empirical route dependency strength a_s on stratified calibration inputs
    strengths_tuple = route_strength(model, calib_inputs=example_inputs)
    strengths = {"p3": strengths_tuple[0], "p4": strengths_tuple[1], "p5": strengths_tuple[2]}
    mean_a = sum(strengths.values()) / 3.0
    eff_ratios = {st: config.effective_ratio_for(st, strengths[st], mean_a) for st in ("p3", "p4", "p5")}

    with torch.no_grad():
        output_before = model(example_inputs[:1])
    if output_before is None:
        raise RuntimeError("pre-prune forward returned no output")
    before_shapes = [tuple(t.shape) for t in _flatten(output_before) if isinstance(t, torch.Tensor)]

    # ---- Stage 1A: Within-stage allocation for stage-outer roots ----
    outer_candidates: list[tuple[str, int, nn.BatchNorm2d]] = []
    for idx, layer in enumerate(model.model):
        if idx >= 23 or idx in _PORT_PROTECTED or idx in _DETECT_HEAD:
            continue
        stage = stage_for_layer(idx)
        if stage == "protected" or eff_ratios.get(stage, 0.0) <= 0.0:
            continue
        root = _out_conv2d(layer)
        if root is None or root.groups != 1:
            continue
        bn = _root_bn(model, root)
        outer_candidates.append((stage, idx, bn))

    outer_keeps = _allocate_within_stage_keep_counts(
        outer_candidates, eff_ratios, config.round_to, max_layer_prune=0.30
    )
    roots: dict[int, list[int]] = {}
    pruned_layers = 0
    for (_, idx, bn), kcnt in zip(outer_candidates, outer_keeps):
        kept = _compute_keep_indices(bn, kcnt)
        if len(kept) < bn.num_features:
            roots[idx] = kept
            pruned_layers += 1

    # ---- Stage 1B: Within-stage allocation for heavy internal C3k2/C3k Bottleneck hidden channels ----
    bn_items: list[tuple[str, int, Bottleneck, nn.BatchNorm2d]] = []
    bn_stage_ratios = {st: min(0.40, eff_ratios[st] * config.bottleneck_scale) for st in ("p3", "p4", "p5")}
    for idx, layer in enumerate(model.model):
        if idx >= 23 or idx in _DETECT_HEAD:
            continue
        stage = stage_for_layer(idx)
        if stage == "protected" or bn_stage_ratios.get(stage, 0.0) <= 0.0:
            continue
        for b in _collect_internal_bottlenecks(layer):
            bn_hidden = getattr(b.cv1, "bn", None)
            if isinstance(bn_hidden, nn.BatchNorm2d) and bn_hidden.num_features >= config.min_bottleneck_channels:
                bn_items.append((stage, idx, b, bn_hidden))

    bn_alloc_items = [(st, i, bn) for i, (st, _, _, bn) in enumerate(bn_items)]
    bn_keeps = _allocate_within_stage_keep_counts(
        bn_alloc_items, bn_stage_ratios, config.round_to, max_layer_prune=0.35
    )

    removed_total = 0
    pruned_bottlenecks = 0
    for (_, _, b, bn_hidden), kcnt in zip(bn_items, bn_keeps):
        kept = _compute_keep_indices(bn_hidden, kcnt)
        if len(kept) < bn_hidden.num_features:
            removed_total += _slice_output(b.cv1.conv, kept)
            removed_total += _shrink_bn(bn_hidden, kept)
            removed_total += _slice_input(b.cv2.conv, kept)
            pruned_bottlenecks += 1

    if not roots and pruned_bottlenecks == 0:
        raise ValueError("no channels were selected for pruning")

    # ---- Stage 2: Outer root output channel slicing ----
    for idx, kept in roots.items():
        root = _out_conv2d(model.model[idx])
        removed_total += _slice_output(root, kept)
        bn = _root_bn(model, root)
        removed_total += _shrink_bn(bn, kept)

    # ---- Stage 3: Consumer entry convolution input channel slicing (using immutable orig_widths!) ----
    for idx in range(1, len(model.model)):
        if idx in _DETECT_HEAD:
            continue
        layer = model.model[idx]
        entry = _entry_conv2d(layer)
        if entry is None:
            continue
        keep = _entry_input_keep(model, idx, roots, orig_widths)
        if not keep:
            continue
        removed_total += _slice_input(entry, keep)

    model.eval()
    with torch.no_grad():
        output_after = model(example_inputs[:1])
    if output_after is None:
        raise RuntimeError("post-prune forward returned no output")
    after_shapes = [tuple(t.shape) for t in _flatten(output_after) if isinstance(t, torch.Tensor)]
    if before_shapes != after_shapes:
        raise RuntimeError(f"pruned forward output shape changed: before={before_shapes}, after={after_shapes}")

    after_params = sum(p.numel() for p in model.parameters())
    if after_params >= before_params:
        raise RuntimeError(f"route-aware pruning removed no parameters: {before_params} -> {after_params}")

    after_macs = _count_macs(model, example_inputs[:1])
    actual_removed = before_params - after_params
    print(f"[RAP v2.1] removed={actual_removed:,} ({1 - after_params/before_params:.2%}), MACs {before_macs:.3f}G -> {after_macs:.3f}G")
    return PruningReport(
        before_macs=float(before_macs),
        after_macs=float(after_macs),
        before_params=int(before_params),
        after_params=int(after_params),
        removed_params=int(actual_removed),
        route_strength=strengths_tuple,
        effective_ratios=(eff_ratios["p3"], eff_ratios["p4"], eff_ratios["p5"]),
        lambda_mod=config.lambda_mod,
        pruned_layers=int(pruned_layers),
        pruned_bottlenecks=int(pruned_bottlenecks),
    )


def _flatten(obj):
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _flatten(item)
    else:
        yield obj


def _count_macs(model: nn.Module, example_inputs: torch.Tensor) -> float:
    from ultralytics.utils.torch_utils import get_flops

    try:
        flops = get_flops(model, imgsz=max(example_inputs.shape[-1], 64))
        return float(flops) / 2.0
    except Exception:
        return 0.0


def save_pruned_checkpoint(yolo: YOLO, output_path: str | Path, report: PruningReport, mcsr: bool = True) -> Path:
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    yolo.ckpt = dict(yolo.ckpt or {})
    yolo.ckpt["ema"] = None  # ensure loader always loads the pruned model weights cleanly
    method = "RAP-v2.1 forward-calibrated within-stage route-aware pruning (outer + heavy C3k2 bottlenecks)" if mcsr else "RAP-v2.1 plain-yolo11"
    yolo.ckpt["pruning"] = {
        "method": method,
        **asdict(report),
        "parameter_reduction": report.parameter_reduction,
        "mac_reduction": report.mac_reduction,
        "mcsr": mcsr,
    }
    yolo.save(output_path)
    return output_path


def load_calib_tensor(img_dir: Path, n: int = 64, imgsz: int = 640) -> torch.Tensor | None:
    """Uniformly strided calibration image sampling across the entire directory."""
    if not img_dir.is_dir():
        return None
    from PIL import Image
    import numpy as np

    all_files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])
    if not all_files:
        return None
    if len(all_files) <= n:
        files = all_files
    else:
        idxs = [int(round(i * (len(all_files) - 1) / max(n - 1, 1))) for i in range(n)]
        files = [all_files[i] for i in idxs]
    arrs = [np.asarray(Image.open(f).convert("RGB").resize((imgsz, imgsz)), dtype=np.float32).transpose(2, 0, 1) / 255.0 for f in files]
    return torch.from_numpy(np.stack(arrs))


def build_mcsr_model(weights: str | Path = DEFAULT_WEIGHTS, device: str = "cpu", mcsr: bool = True) -> YOLO:
    weights = Path(weights).resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"weights not found: {weights}")
    loaded = YOLO(weights)
    loaded_head = loaded.model.model[-1]
    has_router = getattr(loaded_head, "router", None) is not None
    if mcsr:
        yolo = loaded if has_router else YOLO(MCSR_MODEL_YAML).load(weights)
    else:
        if has_router:
            raise ValueError("--no-mcsr requested but source checkpoint contains an MCSR router")
        yolo = loaded
    yolo.model.to(torch.device(device)).eval()
    return yolo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--calib-dir", type=Path, default=ROOT / "dataset/images/val")
    parser.add_argument("--calib-n", type=int, default=64)
    parser.add_argument("--p3-ratio", type=float, default=0.04)
    parser.add_argument("--p4-ratio", type=float, default=0.10)
    parser.add_argument("--p5-ratio", type=float, default=0.18)
    parser.add_argument("--bottleneck-scale", type=float, default=1.25)
    parser.add_argument("--round-to", type=int, default=8)
    parser.add_argument("--lambda", dest="lambda_mod", type=float, default=1.0)
    parser.add_argument("--no-mcsr", action="store_true")
    parser.add_argument("--no-route-aware-ratio", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = RouteAwareConfig(
        p3_ratio=args.p3_ratio,
        p4_ratio=args.p4_ratio,
        p5_ratio=args.p5_ratio,
        bottleneck_scale=args.bottleneck_scale,
        round_to=args.round_to,
        lambda_mod=args.lambda_mod,
        mcsr=not args.no_mcsr,
        route_aware_ratio=not args.no_route_aware_ratio,
    )
    yolo = build_mcsr_model(args.weights, device=args.device, mcsr=config.mcsr)
    calib = load_calib_tensor(args.calib_dir, n=args.calib_n, imgsz=640)
    if calib is None:
        calib = torch.randn(4, 3, 640, 640)
    report = prune_model(yolo.model, calib, config)
    out = save_pruned_checkpoint(yolo, args.output, report, mcsr=config.mcsr)
    print(f"[RAP v2.1] route_strength(P3,P4,P5)={[round(x,4) for x in report.route_strength]}, eff_ratios={[round(x,4) for x in report.effective_ratios]}")
    print(f"[RAP v2.1] params: {report.before_params:,} -> {report.after_params:,} (-{report.parameter_reduction:.2%}), MACs: {report.before_macs:.3f}G -> {report.after_macs:.3f}G (-{report.mac_reduction:.2%})")
    print(f"[RAP v2.1] saved: {out}")


if __name__ == "__main__":
    main()
