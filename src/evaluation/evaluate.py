"""
Evaluation script for weapon detection models.

Evaluates trained models on the test set and produces a single internal
benchmark across all 5 YOLOv8 variants (n/s/m/l/x) and EfficientViT-YOLOv8,
all trained under the same recipe and the same video-level split.

We do NOT mix paper-reported numbers with our measurements anywhere.

Computes: AP50, AP50:95, Precision, Recall, F1, FPS, Params, GFLOPs.

Usage:
    python -m src.evaluation.evaluate                 # all 6 models
    python -m src.evaluation.evaluate --model efficientvit
    python -m src.evaluation.evaluate --model yolov8n
    python -m src.evaluation.evaluate --model yolov8s
    python -m src.evaluation.evaluate --model yolov8m
    python -m src.evaluation.evaluate --model yolov8l
    python -m src.evaluation.evaluate --model yolov8x
    python -m src.evaluation.evaluate --model baselines    # all 5 YOLOv8 only
"""

import argparse
import json
import sys
import time
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent  # src/evaluation/ -> project root
sys.path.insert(0, str(PROJECT_ROOT / "src"))

DATA_YAML = str(PROJECT_ROOT / "data" / "WeaponSenseV2" / "data.yaml")
RESULTS_DIR = PROJECT_ROOT / "results"

def measure_fps(model, device, imgsz=640, n_warmup=50, n_measure=200):
    """Measure inference FPS with proper CUDA synchronization."""
    model.eval()
    dummy = torch.randn(1, 3, imgsz, imgsz).to(device)

    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(dummy)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_measure):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    fps = n_measure / elapsed
    ms_per_img = (elapsed / n_measure) * 1000
    return fps, ms_per_img


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    return total


def compute_gflops(model, device, imgsz=640):
    try:
        from thop import profile
        dummy = torch.randn(1, 3, imgsz, imgsz).to(device)
        model.eval()
        flops, _ = profile(model, inputs=(dummy,), verbose=False)
        return flops / 1e9
    except Exception as e:
        print(f"GFLOPs computation failed: {e}")
        return None


def evaluate_yolov8_baseline(variant, device="0", imgsz=640, tta=False, iou=0.6):
    """Evaluate trained YOLOv8 baseline on test set.

    Default eval recipe matches the manuscript: imgsz=640 (same as training,
    no resolution shift), no test-time augmentation, iou=0.6 (looser NMS
    for crowded small-object scenes).
    """
    from ultralytics import YOLO

    weights_path = RESULTS_DIR / variant / "weights" / "best.pt"
    if not weights_path.exists():
        for p in RESULTS_DIR.glob(f"{variant}*/weights/best.pt"):
            weights_path = p
            break

    if not weights_path.exists():
        print(f"WARNING: No weights found for {variant} at {weights_path}")
        return None

    print(f"\nEvaluating {variant} from {weights_path}")
    print(f"  imgsz={imgsz}, augment(TTA)={tta}, iou={iou}")
    model = YOLO(str(weights_path))

    # Evaluate on test set
    metrics = model.val(
        data=DATA_YAML,
        split="test",
        device=device,
        batch=1,
        imgsz=imgsz,
        augment=tta,
        iou=iou,
        verbose=True,
    )

    # Measure FPS
    dev = torch.device(f"cuda:{device}" if torch.cuda.is_available() and device != "cpu" else "cpu")
    fps, ms_per_img = measure_fps(model.model.to(dev), dev, imgsz=imgsz)

    # Model stats
    total_params = count_parameters(model.model)
    gflops = compute_gflops(model.model, dev, imgsz=imgsz)

    results = {
        "AP50_handgun": float(metrics.box.ap50[0]) * 100 if len(metrics.box.ap50) > 0 else None,
        "AP50_knife": float(metrics.box.ap50[1]) * 100 if len(metrics.box.ap50) > 1 else None,
        "AP50_all": float(metrics.box.map50) * 100,
        "AP50_95_all": float(metrics.box.map) * 100,
        "Prec_all": float(metrics.box.mp) * 100,
        "Rec_all": float(metrics.box.mr) * 100,
        "F1_all": 2 * (metrics.box.mp * metrics.box.mr) / max(metrics.box.mp + metrics.box.mr, 1e-6) * 100,
        "Params_M": total_params / 1e6,
        "GFLOPs": gflops,
        "FPS": fps,
        "ms_per_img": ms_per_img,
    }

    return results


def evaluate_efficientvit(device="0", imgsz=640, tta=False, iou=0.6,
                          variant="b1"):
    """Evaluate a trained EfficientViT-{B1,B2,B3} + YOLOv8 model on the test set."""
    from ultralytics import YOLO
    from models.efficientvit_modules import register_efficientvit_modules
    register_efficientvit_modules()

    run_name = (
        "efficientvit_yolov8" if variant == "b1"
        else f"efficientvit_{variant}_yolov8"
    )
    weights_path = RESULTS_DIR / run_name / "weights" / "best.pt"
    if not weights_path.exists():
        for p in RESULTS_DIR.glob(f"{run_name}*/weights/best.pt"):
            weights_path = p
            break

    if not weights_path.exists():
        print(f"WARNING: No weights found at {weights_path}")
        return None

    print(f"\nEvaluating EfficientViT-{variant.upper()} + YOLOv8 from {weights_path}")
    print(f"  imgsz={imgsz}, augment(TTA)={tta}, iou={iou}")
    model = YOLO(str(weights_path))

    # Evaluate on test set
    metrics = model.val(
        data=DATA_YAML,
        split="test",
        device=device,
        batch=1,
        imgsz=imgsz,
        augment=tta,
        iou=iou,
        verbose=True,
    )

    # Measure FPS
    dev = torch.device(f"cuda:{device}" if torch.cuda.is_available() and device != "cpu" else "cpu")
    fps, ms_per_img = measure_fps(model.model.to(dev), dev, imgsz=imgsz)

    # Model stats
    total_params = count_parameters(model.model)
    gflops = compute_gflops(model.model, dev, imgsz=imgsz)

    results = {
        "AP50_handgun": float(metrics.box.ap50[0]) * 100 if len(metrics.box.ap50) > 0 else None,
        "AP50_knife": float(metrics.box.ap50[1]) * 100 if len(metrics.box.ap50) > 1 else None,
        "AP50_all": float(metrics.box.map50) * 100,
        "AP50_95_all": float(metrics.box.map) * 100,
        "Prec_all": float(metrics.box.mp) * 100,
        "Rec_all": float(metrics.box.mr) * 100,
        "F1_all": 2 * (metrics.box.mp * metrics.box.mr) / max(metrics.box.mp + metrics.box.mr, 1e-6) * 100,
        "Params_M": total_params / 1e6,
        "GFLOPs": gflops,
        "FPS": fps,
        "ms_per_img": ms_per_img,
    }

    return results


def evaluate_timm_competitor(family, device="0", imgsz=640, tta=False, iou=0.6):
    """Evaluate a trained timm-backbone competitor (MobileViT or EfficientFormer)."""
    from ultralytics import YOLO
    from models.timm_backbone import register_timm_backbone_modules
    register_timm_backbone_modules()

    run_name = f"{family}_yolov8"
    weights_path = RESULTS_DIR / run_name / "weights" / "best.pt"
    if not weights_path.exists():
        for p in RESULTS_DIR.glob(f"{run_name}*/weights/best.pt"):
            weights_path = p
            break

    if not weights_path.exists():
        print(f"WARNING: No weights found at {weights_path}")
        return None

    print(f"\nEvaluating {family} + YOLOv8 from {weights_path}")
    print(f"  imgsz={imgsz}, augment(TTA)={tta}, iou={iou}")
    model = YOLO(str(weights_path))

    metrics = model.val(
        data=DATA_YAML, split="test", device=device,
        batch=1, imgsz=imgsz, augment=tta, iou=iou, verbose=True,
    )

    dev = torch.device(f"cuda:{device}" if torch.cuda.is_available() and device != "cpu" else "cpu")
    fps, ms_per_img = measure_fps(model.model.to(dev), dev, imgsz=imgsz)
    total_params = count_parameters(model.model)
    gflops = compute_gflops(model.model, dev, imgsz=imgsz)

    return {
        "AP50_handgun": float(metrics.box.ap50[0]) * 100 if len(metrics.box.ap50) > 0 else None,
        "AP50_knife":   float(metrics.box.ap50[1]) * 100 if len(metrics.box.ap50) > 1 else None,
        "AP50_all":     float(metrics.box.map50) * 100,
        "AP50_95_all":  float(metrics.box.map) * 100,
        "Prec_all":     float(metrics.box.mp) * 100,
        "Rec_all":      float(metrics.box.mr) * 100,
        "F1_all":       2 * (metrics.box.mp * metrics.box.mr) / max(metrics.box.mp + metrics.box.mr, 1e-6) * 100,
        "Params_M":     total_params / 1e6,
        "GFLOPs":       gflops,
        "FPS":          fps,
        "ms_per_img":   ms_per_img,
    }


def print_comparison_table(our_results):
    """Print formatted internal benchmark table."""
    print("\n" + "=" * 100)
    print("INTERNAL BENCHMARK: all models trained under same recipe and split")
    print("=" * 100)

    header = (f"{'Model':<32} {'AP50(H)':>8} {'AP50(K)':>8} {'AP50':>7} "
              f"{'Prec':>7} {'Rec':>7} {'F1':>7} {'Params':>8} {'GFLOPs':>8} {'FPS':>8}")
    print(header)
    print("-" * 100)

    def fmt(val, suffix=""):
        return f"{val:.1f}{suffix}" if val is not None else "-"

    for name, r in our_results.items():
        if r is None:
            continue
        print(f"{name:<32} {fmt(r.get('AP50_handgun')):>8} {fmt(r.get('AP50_knife')):>8} "
              f"{fmt(r.get('AP50_all')):>7} {fmt(r.get('Prec_all')):>7} {fmt(r.get('Rec_all')):>7} "
              f"{fmt(r.get('F1_all')):>7} {fmt(r.get('Params_M'), 'M'):>8} "
              f"{fmt(r.get('GFLOPs')):>8} {fmt(r.get('FPS')):>8}")

    print("-" * 100)
    print(f"FPS measured on {'GPU' if torch.cuda.is_available() else 'CPU'} (same hardware for all models).")


def save_results(our_results):
    save_path = RESULTS_DIR / "comparison_results.json"
    # Save only "ours" — internal benchmark, no paper-reported numbers mixed in.
    all_results = {"ours": {k: v for k, v in our_results.items() if v}}
    with open(save_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate weapon detection models")
    parser.add_argument("--model", type=str, default="all",
                        choices=["efficientvit", "efficientvit_b1",
                                 "efficientvit_b2", "efficientvit_b3",
                                 "mobilevit", "efficientformer",
                                 "yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x",
                                 "baselines", "competitors", "evit_family", "all"])
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Inference resolution (default 640, matches training)")
    parser.add_argument("--tta", action="store_true", default=False,
                        help="Test-time augmentation (off by default)")
    parser.add_argument("--no-tta", dest="tta", action="store_false")
    parser.add_argument("--iou", type=float, default=0.6,
                        help="NMS IoU threshold (lower = looser; 0.6 helps crowded small-obj scenes)")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    our_results = {}
    eval_kwargs = dict(device=args.device, imgsz=args.imgsz, tta=args.tta, iou=args.iou)

    baseline_variants = ("yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x")
    run_baselines = args.model in ("baselines", "all")
    run_evit_family = args.model in ("evit_family", "all")
    run_competitors = args.model in ("competitors", "all")

    for variant in baseline_variants:
        if args.model == variant or run_baselines:
            display = variant.replace("yolov8", "YOLOv8") + " (ours)"
            our_results[display] = evaluate_yolov8_baseline(variant, **eval_kwargs)

    for evit_variant in ("b1", "b2", "b3"):
        triggered = (
            (args.model == "efficientvit" and evit_variant == "b1")
            or args.model == f"efficientvit_{evit_variant}"
            or run_evit_family
        )
        if triggered:
            display = f"EfficientViT-{evit_variant.upper()}-YOLOv8 (ours)"
            our_results[display] = evaluate_efficientvit(variant=evit_variant, **eval_kwargs)

    for fam in ("mobilevit", "efficientformer"):
        if args.model == fam or run_competitors:
            display = {
                "mobilevit":       "MobileViT-S-YOLOv8 (ours)",
                "efficientformer": "EfficientFormer-L1-YOLOv8 (ours)",
            }[fam]
            our_results[display] = evaluate_timm_competitor(fam, **eval_kwargs)

    print_comparison_table(our_results)
    save_results(our_results)


if __name__ == "__main__":
    main()
