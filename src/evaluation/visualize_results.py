"""
Visualization script for comparing EfficientViT-YOLOv8 against our two
retrained YOLOv8 baselines, all evaluated under one consistent protocol.

Following the benchmark-style approach of Berardini et al. (EAAI 2024 /
M&N 2024), we do NOT mix paper-reported numbers with our measurements
in any plot or table. Published numbers appear only in the Related Work
narrative; everything plotted here was trained and evaluated under the
same recipe and the same video-level test split.

Generates publication-quality plots:
1. Fair comparison bar chart (our 3 models)
2. Per-class AP50 (Handgun vs Knife) — transformer advantage on knife
3. AP50 vs GFLOPs efficiency scatter (our 3 models)
4. AP50 vs Params efficiency scatter (our 3 models)
5. Radar chart (multi-metric overview)
6. AP50 ranking bar chart (our 3 models)
7. Qualitative detection examples on test frames (EfficientViT only, 2x4 grid)
8. Side-by-side detection comparison (GT | YOLOv8m | EfficientViT, 4 rows)

Plots 7 and 8 run inference on the trained checkpoints, so they require
results/{efficientvit_yolov8,yolov8m}/weights/best.pt to exist.

Usage:
    python visualize_results.py
"""

import json
import random
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib
from pathlib import Path
from PIL import Image

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['font.size'] = 11
matplotlib.rcParams['axes.spines.top'] = False
matplotlib.rcParams['axes.spines.right'] = False

PROJECT_ROOT = Path(__file__).parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
TEST_IMG_DIR = PROJECT_ROOT / "data" / "WeaponSenseV2" / "test" / "images"
TEST_LBL_DIR = PROJECT_ROOT / "data" / "WeaponSenseV2" / "test" / "labels"

# Colors
C_EVIT = '#2ecc71'    # green — EfficientViT (ours, highlight)
C_OURS = '#3498db'    # blue — our baselines
C_OURS_M = '#e67e22'  # orange — second baseline distinguishable from C_OURS
C_HANDGUN = '#e74c3c' # red — Handgun class
C_KNIFE = '#3498db'   # blue — Knife class
C_GT = '#f1c40f'      # yellow — ground truth boxes
CLASS_NAMES = ["Handgun", "Knife"]
CLASS_COLORS = [C_HANDGUN, C_KNIFE]

# Display order and per-model colors used by every plot below.
# Order: YOLOv8 family (size-ascending), competitor transformers, then
# EfficientViT family (B1 highlighted green, B2/B3 darker greens).
DISPLAY_ORDER = [
    # YOLOv8 baselines
    "YOLOv8n (ours)",
    "YOLOv8s (ours)",
    "YOLOv8m (ours)",
    "YOLOv8l (ours)",
    "YOLOv8x (ours)",
    # Competitor transformer families
    "MobileViT-S-YOLOv8 (ours)",
    "EfficientFormer-L1-YOLOv8 (ours)",
    # Proposed family (backwards-compat key "EfficientViT-YOLOv8 (ours)" maps to B1)
    "EfficientViT-YOLOv8 (ours)",
    "EfficientViT-B1-YOLOv8 (ours)",
    "EfficientViT-B2-YOLOv8 (ours)",
    "EfficientViT-B3-YOLOv8 (ours)",
]
DISPLAY_NAMES = {
    # Path A framing: this is a benchmark study, no model is "proposed";
    # backbones are labelled by family (CSPDarknet53 / transformer) only.
    "YOLOv8n (ours)":                    "YOLOv8n\n(CSPDarknet53)",
    "YOLOv8s (ours)":                    "YOLOv8s\n(CSPDarknet53)",
    "YOLOv8m (ours)":                    "YOLOv8m\n(CSPDarknet53)",
    "YOLOv8l (ours)":                    "YOLOv8l\n(CSPDarknet53)",
    "YOLOv8x (ours)":                    "YOLOv8x\n(CSPDarknet53)",
    "MobileViT-S-YOLOv8 (ours)":         "MobileViT-S\n(hybrid transformer)",
    "EfficientFormer-L1-YOLOv8 (ours)":  "EfficientFormer-L1\n(transformer)",
    "EfficientViT-YOLOv8 (ours)":        "EfficientViT-B1\n(linear-attention)",
    "EfficientViT-B1-YOLOv8 (ours)":     "EfficientViT-B1\n(linear-attention)",
    "EfficientViT-B2-YOLOv8 (ours)":     "EfficientViT-B2\n(linear-attention)",
    "EfficientViT-B3-YOLOv8 (ours)":     "EfficientViT-B3\n(linear-attention)",
}
# Blues for YOLOv8 family, purples for competitors, greens for our EfficientViT family.
BASELINE_COLORS = ["#a9cce3", "#7fb3d5", "#5499c7", "#2e86c1", "#1b4f72"]
COMPETITOR_COLORS = {
    "MobileViT-S-YOLOv8 (ours)":         "#8e44ad",
    "EfficientFormer-L1-YOLOv8 (ours)":  "#c39bd3",
}
EVIT_FAMILY_COLORS = {
    "EfficientViT-YOLOv8 (ours)":        C_EVIT,        # legacy alias (= B1)
    "EfficientViT-B1-YOLOv8 (ours)":     C_EVIT,
    "EfficientViT-B2-YOLOv8 (ours)":     "#27ae60",
    "EfficientViT-B3-YOLOv8 (ours)":     "#196f3d",
}
MODEL_COLORS = {k: BASELINE_COLORS[i] for i, k in enumerate(DISPLAY_ORDER[:5])}
MODEL_COLORS.update(COMPETITOR_COLORS)
MODEL_COLORS.update(EVIT_FAMILY_COLORS)


def _present_models(results):
    """Return DISPLAY_ORDER filtered to models actually present in results."""
    return [m for m in DISPLAY_ORDER if m in results.get("ours", {})]


# Short labels for scatter / radar annotations — no awkward "-YOLOv8" suffix,
# no two-line wrapping, just the backbone family name.
SHORT_LABELS = {
    "YOLOv8n (ours)":                    "YOLOv8n",
    "YOLOv8s (ours)":                    "YOLOv8s",
    "YOLOv8m (ours)":                    "YOLOv8m",
    "YOLOv8l (ours)":                    "YOLOv8l",
    "YOLOv8x (ours)":                    "YOLOv8x",
    "MobileViT-S-YOLOv8 (ours)":         "MobileViT-S",
    "EfficientFormer-L1-YOLOv8 (ours)":  "EfficientFormer-L1",
    "EfficientViT-YOLOv8 (ours)":        "EfficientViT-B1",
    "EfficientViT-B1-YOLOv8 (ours)":     "EfficientViT-B1",
    "EfficientViT-B2-YOLOv8 (ours)":     "EfficientViT-B2",
    "EfficientViT-B3-YOLOv8 (ours)":     "EfficientViT-B3",
}


def _short_label(name):
    return SHORT_LABELS.get(name, name.replace(" (ours)", "").replace("-YOLOv8", ""))


def load_results():
    results_path = RESULTS_DIR / "comparison_results.json"
    if not results_path.exists():
        print(f"No results file found at {results_path}")
        print("Run evaluate.py first to generate results.")
        return None
    with open(results_path) as f:
        return json.load(f)


def plot_fair_comparison(results):
    """Grouped bar chart of mAP50, Precision, Recall, F1 for every retrained model."""
    ours = results["ours"]
    models = _present_models(results)
    n = len(models)
    fig, ax = plt.subplots(figsize=(max(11, 1.8 * n + 3), 6))

    metrics = ["AP50_all", "Prec_all", "Rec_all", "F1_all"]
    metric_labels = ["mAP50", "Precision", "Recall", "F1"]

    x = np.arange(len(metrics))
    total_width = 0.85
    width = total_width / n

    for i, name in enumerate(models):
        r = ours[name]
        vals = [r.get(m, 0) for m in metrics]
        offset = (i - (n - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width,
                      label=DISPLAY_NAMES[name].replace("\n", " "),
                      color=MODEL_COLORS[name],
                      edgecolor='white', linewidth=0.5, alpha=0.92)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.4,
                    f"{val:.1f}", ha='center', va='bottom', fontsize=7.5,
                    fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=12)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title("Internal benchmark on WeaponSenseV2 test set (video-level split)",
                 fontweight='bold', fontsize=13)
    # Headroom for value labels
    ymax = max(
        ours[m].get(k, 0) for m in models for k in metrics
    )
    ax.set_ylim(0, ymax * 1.15)

    # Move legend OUTSIDE the plot area (was overlapping bars at upper right)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.08),
              fontsize=9, ncol=min(4, n), frameon=False)
    ax.grid(axis='y', alpha=0.3)

    # Annotate the best model per metric with a small gold star
    for mi, metric in enumerate(metrics):
        vals = [ours[m].get(metric, 0) for m in models]
        best_i = int(np.argmax(vals))
        best_x = mi + (best_i - (n - 1) / 2) * width
        ax.scatter(best_x, vals[best_i] + 2.5, marker='*', s=110,
                   color='#f1c40f', edgecolors='black', linewidth=0.6,
                   zorder=5)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "1_fair_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 1_fair_comparison.png")


def plot_per_class(results):
    """Per-class AP50 across every retrained model (Handgun vs Knife)."""
    models = _present_models(results)
    fig, ax = plt.subplots(figsize=(max(11, 1.5 * len(models) + 3), 6))

    rows = []
    for name in models:
        r = results["ours"].get(name, {})
        if r.get("AP50_handgun") is not None and r.get("AP50_knife") is not None:
            rows.append((DISPLAY_NAMES[name], r["AP50_handgun"], r["AP50_knife"]))

    names   = [row[0] for row in rows]
    handgun = [row[1] for row in rows]
    knife   = [row[2] for row in rows]

    x = np.arange(len(names))
    width = 0.35

    bars1 = ax.bar(x - width/2, handgun, width, label='Handgun AP50',
                   color=C_HANDGUN, alpha=0.85, edgecolor='white')
    bars2 = ax.bar(x + width/2, knife, width, label='Knife AP50',
                   color=C_KNIFE, alpha=0.85, edgecolor='white')

    for bar, val in zip(bars1, handgun):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}", ha='center', va='bottom', fontsize=9, fontweight='bold')
    for bar, val in zip(bars2, knife):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}", ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylabel("AP50 (%)", fontsize=12)
    ax.set_title("Per-class AP50 on WeaponSenseV2 test set",
                 fontweight='bold', fontsize=13)
    ax.legend(fontsize=11, loc='upper left')
    y_max = max(max(handgun), max(knife)) * 1.20
    ax.set_ylim(0, y_max)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "2_per_class_ap50.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 2_per_class_ap50.png")


def plot_efficiency_gflops(results):
    """Scatter: AP50 vs GFLOPs across every retrained model."""
    fig, ax = plt.subplots(figsize=(10, 7))

    for name in _present_models(results):
        r = results["ours"][name]
        if not (r.get("AP50_all") and r.get("GFLOPs")):
            continue
        is_evit = "EfficientViT" in name
        color = MODEL_COLORS[name]
        marker = '*' if is_evit else 'D'
        size = 320 if is_evit else 130
        ax.scatter(r["GFLOPs"], r["AP50_all"], c=color, s=size, zorder=5,
                   edgecolors='black', linewidth=1.4, marker=marker)
        # Offset labels per model to prevent overlap with neighboring markers
        offsets = {
            "EfficientViT-B1-YOLOv8 (ours)": (-22, 10),  # left and up
            "YOLOv8m (ours)":                (10, -16),   # right and down
            "MobileViT-S-YOLOv8 (ours)":     (8, 6),
        }
        dx, dy = offsets.get(name, (8, 6))
        ax.annotate(_short_label(name), (r["GFLOPs"], r["AP50_all"]),
                    textcoords="offset points", xytext=(dx, dy), fontsize=10,
                    fontweight='bold',
                    color=color if is_evit else '#1b4f72')

    ax.set_xlabel("GFLOPs (computational cost)", fontsize=12)
    ax.set_ylabel("AP50 (%)", fontsize=12)
    ax.set_title("Accuracy vs computational cost (WeaponSenseV2 test set)",
                 fontweight='bold', fontsize=13)
    ax.grid(alpha=0.3)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='D', color='w', markerfacecolor=C_OURS,
               markersize=10, label='YOLOv8 family (CSPDarknet53)'),
        Line2D([0], [0], marker='D', color='w',
               markerfacecolor=COMPETITOR_COLORS["MobileViT-S-YOLOv8 (ours)"],
               markersize=10, label='MobileViT-S (hybrid transformer)'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor=C_EVIT,
               markersize=15, label='EfficientViT-B1 (linear-attention)'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "3_efficiency_gflops.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 3_efficiency_gflops.png")


def plot_efficiency_params(results):
    """Scatter: AP50 vs Params across every retrained model."""
    fig, ax = plt.subplots(figsize=(10, 7))

    for name in _present_models(results):
        r = results["ours"][name]
        if not (r.get("AP50_all") and r.get("Params_M")):
            continue
        is_evit = "EfficientViT" in name
        color = MODEL_COLORS[name]
        marker = '*' if is_evit else 'D'
        size = 320 if is_evit else 130
        ax.scatter(r["Params_M"], r["AP50_all"], c=color, s=size, zorder=5,
                   edgecolors='black', linewidth=1.4, marker=marker)
        offsets = {
            "EfficientViT-B1-YOLOv8 (ours)": (10, 10),
            "YOLOv8m (ours)":                (10, -16),
            "MobileViT-S-YOLOv8 (ours)":     (8, 10),
        }
        dx, dy = offsets.get(name, (8, 6))
        ax.annotate(_short_label(name), (r["Params_M"], r["AP50_all"]),
                    textcoords="offset points", xytext=(dx, dy), fontsize=10,
                    fontweight='bold',
                    color=color if is_evit else '#1b4f72')

    ax.set_xlabel("Parameters (Millions)", fontsize=12)
    ax.set_ylabel("AP50 (%)", fontsize=12)
    ax.set_title("Accuracy vs model size (WeaponSenseV2 test set)",
                 fontweight='bold', fontsize=13)
    ax.grid(alpha=0.3)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='D', color='w', markerfacecolor=C_OURS,
               markersize=10, label='YOLOv8 family (CSPDarknet53)'),
        Line2D([0], [0], marker='D', color='w',
               markerfacecolor=COMPETITOR_COLORS["MobileViT-S-YOLOv8 (ours)"],
               markersize=10, label='MobileViT-S (hybrid transformer)'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor=C_EVIT,
               markersize=15, label='EfficientViT-B1 (linear-attention)'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "4_efficiency_params.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 4_efficiency_params.png")


def plot_radar(results):
    """Radar chart comparing representative models across multiple metrics.

    With 7+ overlapping lines the radar becomes unreadable, so we restrict
    to ONE representative per family: the largest YOLOv8 variant (best
    CSPDarknet), the hybrid-transformer competitor (MobileViT-S), and the
    linear-attention transformer (EfficientViT-B1). This gives a clean
    one-line-per-family multi-metric comparison.
    """
    ours = results["ours"]

    categories = ['mAP50', 'Precision', 'Recall', 'F1',
                  'Efficiency\n(1/GFLOPs)', 'Compactness\n(1/Params)']
    N = len(categories)

    # Pick best YOLOv8 (by AP50) + the two transformer competitors
    yolov8_keys = [k for k in DISPLAY_ORDER
                   if k in ours and k.startswith("YOLOv8")]
    if yolov8_keys:
        best_yolov8 = max(yolov8_keys,
                          key=lambda k: ours[k].get("AP50_all", 0))
    else:
        best_yolov8 = None

    selected_keys = [k for k in [best_yolov8,
                                 "MobileViT-S-YOLOv8 (ours)",
                                 "EfficientViT-B1-YOLOv8 (ours)",
                                 "EfficientViT-YOLOv8 (ours)"]
                     if k is not None and k in ours]
    # Drop the legacy alias if both forms exist
    if ("EfficientViT-B1-YOLOv8 (ours)" in selected_keys
        and "EfficientViT-YOLOv8 (ours)" in selected_keys):
        selected_keys.remove("EfficientViT-YOLOv8 (ours)")

    models = {_short_label(k): ours[k] for k in selected_keys}

    # Raw values
    raw = {}
    for name, r in models.items():
        raw[name] = [
            r.get("AP50_all", 0),
            r.get("Prec_all", 0),
            r.get("Rec_all", 0),
            r.get("F1_all", 0),
            1.0 / max(r.get("GFLOPs", 1), 0.01),  # inverted: lower GFLOPs = better
            1.0 / max(r.get("Params_M", 1), 0.01),  # inverted: fewer params = better
        ]

    # Normalize each metric to 0-1 range across all models
    all_vals = list(raw.values())
    mins = [min(v[i] for v in all_vals) for i in range(N)]
    maxs = [max(v[i] for v in all_vals) for i in range(N)]

    normed = {}
    for name, vals in raw.items():
        normed[name] = [
            (vals[i] - mins[i]) / max(maxs[i] - mins[i], 1e-9) * 0.6 + 0.3
            for i in range(N)
        ]

    # Radar plot
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))

    colors_map = {_short_label(k): MODEL_COLORS[k] for k in selected_keys}

    for name, vals in normed.items():
        vals_closed = vals + vals[:1]
        ax.plot(angles, vals_closed, 'o-', linewidth=2.5, label=name,
                color=colors_map[name])
        ax.fill(angles, vals_closed, alpha=0.15, color=colors_map[name])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticklabels([])
    ax.set_title("Multi-metric comparison: best representative per family\n"
                 "(WeaponSenseV2 test set; outer is better on all six axes)",
                 fontweight='bold', fontsize=12, pad=24)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.12),
              fontsize=10, ncol=3, frameon=False)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "5_radar_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: 5_radar_comparison.png  ({len(selected_keys)} representatives)")


def plot_internal_ranking(results):
    """AP50 ranking across every retrained model, sorted descending so the
    winner is unambiguous. A small gold star is drawn on the top performer.
    """
    present = _present_models(results)
    # Sort by AP50 descending
    sorted_models = sorted(present,
                           key=lambda n: results["ours"][n].get("AP50_all", 0),
                           reverse=True)
    fig, ax = plt.subplots(figsize=(max(9, 1.4 * len(sorted_models) + 2), 6))

    labels = [DISPLAY_NAMES[n] for n in sorted_models]
    values = [results["ours"][n].get("AP50_all", 0) for n in sorted_models]
    colors = [MODEL_COLORS[n] for n in sorted_models]

    bars = ax.bar(range(len(sorted_models)), values, color=colors,
                  edgecolor='white', linewidth=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}", ha='center', va='bottom', fontsize=11,
                fontweight='bold')

    # Gold star above the top-AP50 model (always index 0 after sort)
    top_x = bars[0].get_x() + bars[0].get_width()/2
    ax.scatter(top_x, values[0] + 3.0, marker='*', s=180,
               color='#f1c40f', edgecolors='black', linewidth=0.8, zorder=6)

    ax.set_xticks(range(len(sorted_models)))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("AP50 (%)", fontsize=12)
    ax.set_title("AP50 ranking on WeaponSenseV2 test set (sorted, gold star = best)",
                 fontweight='bold', fontsize=12)
    ax.set_ylim(0, max(values) * 1.20)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "6_internal_ranking.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 6_internal_ranking.png")


# ─────────────────────────────────────────────────────────────────────────────
# Qualitative detection examples (for publication figures)
# ─────────────────────────────────────────────────────────────────────────────

def _load_yolo_label(lbl_path, img_w, img_h):
    """Read a YOLO-format .txt and return list of (cls, x1, y1, x2, y2) in pixels."""
    if not lbl_path.exists():
        return []
    boxes = []
    for line in lbl_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls = int(parts[0])
        cx, cy, w, h = map(float, parts[1:5])
        x1 = (cx - w / 2) * img_w
        y1 = (cy - h / 2) * img_h
        x2 = (cx + w / 2) * img_w
        y2 = (cy + h / 2) * img_h
        boxes.append((cls, x1, y1, x2, y2))
    return boxes


def _select_example_frames(n=8, seed=42, prefer_balanced=True):
    """Pick N test frames deterministically — prefer a class-balanced mix.

    Returns list of (img_path, gt_boxes) where gt_boxes are pixel coords.
    """
    if not TEST_IMG_DIR.exists():
        print(f"[examples] test image dir not found: {TEST_IMG_DIR}")
        return []

    all_imgs = sorted(TEST_IMG_DIR.glob("*.jpg")) + sorted(TEST_IMG_DIR.glob("*.png"))
    if not all_imgs:
        return []

    # Build (img, gt_boxes, classes_present) tuples
    indexed = []
    for img_path in all_imgs:
        lbl_path = TEST_LBL_DIR / (img_path.stem + ".txt")
        with Image.open(img_path) as im:
            w, h = im.size
        gt = _load_yolo_label(lbl_path, w, h)
        if not gt:
            continue
        classes = {b[0] for b in gt}
        indexed.append((img_path, gt, classes))

    rnd = random.Random(seed)
    rnd.shuffle(indexed)

    if prefer_balanced:
        handgun_imgs = [t for t in indexed if 0 in t[2]]
        knife_imgs = [t for t in indexed if 1 in t[2]]
        half = n // 2
        chosen = handgun_imgs[:half] + knife_imgs[:n - half]
        # Dedup while preserving order
        seen, dedup = set(), []
        for t in chosen:
            if t[0] not in seen:
                seen.add(t[0])
                dedup.append(t)
        chosen = dedup[:n]
        if len(chosen) < n:
            extras = [t for t in indexed if t[0] not in seen][: n - len(chosen)]
            chosen += extras
    else:
        chosen = indexed[:n]

    return [(p, gt) for p, gt, _ in chosen]


def _run_predictions(weights_path, img_paths, imgsz=896, conf=0.25, iou=0.6,
                     register_efficientvit=False, device="0"):
    """Run YOLO inference on a list of image paths.

    Returns dict[Path -> list of (cls, conf, x1, y1, x2, y2)] in pixel coords.
    """
    try:
        from ultralytics import YOLO
        if register_efficientvit:
            sys.path.insert(0, str(PROJECT_ROOT / "src"))
            from models.efficientvit_modules import register_efficientvit_modules
            register_efficientvit_modules()
        model = YOLO(str(weights_path))
        results = model.predict(
            source=[str(p) for p in img_paths],
            imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False,
        )
    except Exception as e:
        print(f"[examples] inference failed for {weights_path}: {e}")
        return {p: [] for p in img_paths}

    out = {}
    for img_path, r in zip(img_paths, results):
        boxes = []
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            scores = r.boxes.conf.cpu().numpy()
            for c, sc, (x1, y1, x2, y2) in zip(cls, scores, xyxy):
                boxes.append((int(c), float(sc), float(x1), float(y1), float(x2), float(y2)))
        out[img_path] = boxes
    return out


def _draw_boxes(ax, img, gt_boxes, pred_boxes, show_gt=True, show_labels=True):
    """Draw an image with GT and prediction boxes overlaid."""
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])

    # Ground truth — yellow dashed
    if show_gt:
        for cls, x1, y1, x2, y2 in gt_boxes:
            rect = mpatches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=1.5, edgecolor=C_GT, facecolor='none', linestyle='--', alpha=0.9,
            )
            ax.add_patch(rect)

    # Predictions — solid, color by class
    for cls, conf, x1, y1, x2, y2 in pred_boxes:
        color = CLASS_COLORS[cls] if cls < len(CLASS_COLORS) else '#9b59b6'
        rect = mpatches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=2.0, edgecolor=color, facecolor='none',
        )
        ax.add_patch(rect)
        if show_labels:
            label = f"{CLASS_NAMES[cls]} {conf:.2f}" if cls < len(CLASS_NAMES) else f"{cls} {conf:.2f}"
            ax.text(
                x1, max(y1 - 4, 8), label,
                fontsize=7, color='white', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.18', facecolor=color, edgecolor='none', alpha=0.85),
            )


def _compute_zoom_region(target_box, img_w, img_h, pad=4.0, min_side=140):
    """Return (zx1, zy1, zx2, zy2) zoom rectangle around a target box.

    target_box: (cls, x1, y1, x2, y2) — pixel coords.
    Output is clipped to image bounds and forced to a minimum size so very
    tiny detections still get a meaningful crop.
    """
    _, x1, y1, x2, y2 = target_box
    bw, bh = x2 - x1, y2 - y1
    side = max(bw * pad, bh * pad, min_side)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    zx1 = max(0, cx - side / 2)
    zy1 = max(0, cy - side / 2)
    zx2 = min(img_w, cx + side / 2)
    zy2 = min(img_h, cy + side / 2)
    return zx1, zy1, zx2, zy2


def _pick_zoom_target(gt_boxes, pred_boxes):
    """Choose the box to zoom on. Prefers the smallest predicted box;
    falls back to the smallest GT box. Returns a (cls, x1, y1, x2, y2) tuple
    or None if no boxes."""
    candidates = []
    for cls, conf, x1, y1, x2, y2 in pred_boxes:
        candidates.append((cls, x1, y1, x2, y2, (x2 - x1) * (y2 - y1)))
    if not candidates and gt_boxes:
        for cls, x1, y1, x2, y2 in gt_boxes:
            candidates.append((cls, x1, y1, x2, y2, (x2 - x1) * (y2 - y1)))
    if not candidates:
        return None
    candidates.sort(key=lambda c: c[5])  # smallest first
    cls, x1, y1, x2, y2, _ = candidates[0]
    return (cls, x1, y1, x2, y2)


def _add_zoom_inset(ax, img, zoom_box, gt_boxes=None, pred_boxes=None,
                    inset_size=0.36, loc='upper right', show_labels=True):
    """Draw a zoomed crop of `zoom_box` as an inset on `ax`, with overlays.

    Also draws a thin dotted marker on the parent axis showing the zoom region.
    """
    img_h, img_w = img.shape[:2]
    zx1, zy1, zx2, zy2 = [int(v) for v in zoom_box]
    zx1 = max(0, zx1); zy1 = max(0, zy1)
    zx2 = min(img_w, zx2); zy2 = min(img_h, zy2)

    pad = 0.012
    positions = {
        'upper right': [1 - inset_size - pad, 1 - inset_size - pad, inset_size, inset_size],
        'upper left':  [pad,                   1 - inset_size - pad, inset_size, inset_size],
        'lower right': [1 - inset_size - pad, pad,                   inset_size, inset_size],
        'lower left':  [pad,                   pad,                   inset_size, inset_size],
    }
    inset = ax.inset_axes(positions[loc])
    inset.imshow(img[zy1:zy2, zx1:zx2])
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_edgecolor('white')
        spine.set_linewidth(2.2)

    # GT boxes (intersecting the zoom region)
    if gt_boxes:
        for cls, x1, y1, x2, y2 in gt_boxes:
            if x2 < zx1 or x1 > zx2 or y2 < zy1 or y1 > zy2:
                continue
            inset.add_patch(mpatches.Rectangle(
                (x1 - zx1, y1 - zy1), x2 - x1, y2 - y1,
                linewidth=1.6, edgecolor=C_GT, facecolor='none', linestyle='--',
            ))

    # Predictions
    if pred_boxes:
        for cls, conf, x1, y1, x2, y2 in pred_boxes:
            if x2 < zx1 or x1 > zx2 or y2 < zy1 or y1 > zy2:
                continue
            color = CLASS_COLORS[cls] if cls < len(CLASS_COLORS) else '#9b59b6'
            inset.add_patch(mpatches.Rectangle(
                (x1 - zx1, y1 - zy1), x2 - x1, y2 - y1,
                linewidth=2.0, edgecolor=color, facecolor='none',
            ))
            if show_labels:
                label = (f"{CLASS_NAMES[cls]} {conf:.2f}"
                         if cls < len(CLASS_NAMES) else f"{cls} {conf:.2f}")
                inset.text(
                    x1 - zx1, max(y1 - zy1 - 3, 8), label,
                    fontsize=6.5, color='white', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.15', facecolor=color,
                              edgecolor='none', alpha=0.9),
                )

    # Marker on parent showing zoom region
    ax.add_patch(mpatches.Rectangle(
        (zx1, zy1), zx2 - zx1, zy2 - zy1,
        linewidth=1.2, edgecolor='white', facecolor='none', linestyle=':', alpha=0.85,
    ))


def plot_detection_examples(n_examples=8, seed=42):
    """Publication figure A: 2x4 grid of qualitative detections on test frames.

    Path A framing: show the best-performing model (MobileViT-S in our run,
    55.1% AP50). Falls back to whichever model has weights if MobileViT-S
    isn't trained yet.
    """
    examples = _select_example_frames(n=n_examples, seed=seed)
    if not examples:
        print("[examples] no test frames available — skipping detection figures")
        return

    # Try the top-AP50 model first, then degrade gracefully.
    candidates = [
        ("mobilevit_yolov8",         "MobileViT-S",        False, True),
        ("efficientvit_yolov8",      "EfficientViT-B1",    True,  False),
        ("yolov8x",                  "YOLOv8x",            False, False),
        ("yolov8m",                  "YOLOv8m",            False, False),
    ]
    weights = None
    chosen_label = None
    register_evit = False
    register_timm = False
    for run_name, label, need_evit, need_timm in candidates:
        candidate = RESULTS_DIR / run_name / "weights" / "best.pt"
        if candidate.exists():
            weights = candidate
            chosen_label = label
            register_evit = need_evit
            register_timm = need_timm
            break
    if weights is None:
        print("[examples] no trained weights found — skipping qualitative figures")
        return

    # Register custom modules if the chosen model needs them
    if register_timm:
        sys.path.insert(0, str(PROJECT_ROOT / "src"))
        from models.timm_backbone import register_timm_backbone_modules
        register_timm_backbone_modules()

    img_paths = [p for p, _ in examples]
    preds = _run_predictions(weights, img_paths, register_efficientvit=register_evit)

    rows, cols = 2, n_examples // 2
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3.2))
    axes = np.atleast_2d(axes)

    for idx, (img_path, gt) in enumerate(examples):
        r, c = divmod(idx, cols)
        ax = axes[r, c]
        with Image.open(img_path) as im:
            img = np.array(im.convert("RGB"))
        pred = preds.get(img_path, [])
        _draw_boxes(ax, img, gt, pred)
        ax.set_title(img_path.name, fontsize=8, color='#555555')

        # Zoomed inset on the smallest detection (or smallest GT if no preds)
        target = _pick_zoom_target(gt, pred)
        if target is not None:
            zoom = _compute_zoom_region(target, img.shape[1], img.shape[0])
            _add_zoom_inset(ax, img, zoom, gt_boxes=gt, pred_boxes=pred,
                            inset_size=0.36, loc='upper right')

    # Shared legend
    legend = [
        mpatches.Patch(facecolor='none', edgecolor=C_GT, linestyle='--', label='Ground truth'),
        mpatches.Patch(facecolor='none', edgecolor=C_HANDGUN, label='Pred: Handgun'),
        mpatches.Patch(facecolor='none', edgecolor=C_KNIFE, label='Pred: Knife'),
    ]
    fig.legend(handles=legend, loc='upper center', ncol=3, fontsize=10,
               bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle(f"Qualitative detections on WeaponSenseV2 test set "
                 f"({chosen_label} backbone)",
                 fontweight='bold', fontsize=13, y=1.06)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "7_detection_examples.png",
                dpi=180, bbox_inches='tight')
    plt.close()
    print(f"Saved: 7_detection_examples.png  (backbone: {chosen_label})")


def plot_detection_comparison(n_examples=4, seed=42):
    """Publication figure B: cross-family qualitative comparison.

    Path A framing: show side-by-side detections from the best CSPDarknet
    model (YOLOv8x), the best transformer (MobileViT-S), and the
    linear-attention representative (EfficientViT-B1) on the same frames.
    Columns auto-degrade if some checkpoints are missing.
    """
    examples = _select_example_frames(n=n_examples, seed=seed)
    if not examples:
        return

    # Build the column spec: (run_dir, display_label, color, register_evit, register_timm)
    column_specs = [
        ("yolov8x",            "YOLOv8x (CSPDarknet53)",        C_OURS_M, False, False),
        ("mobilevit_yolov8",   "MobileViT-S (hybrid)",
            COMPETITOR_COLORS["MobileViT-S-YOLOv8 (ours)"],     False, True),
        ("efficientvit_yolov8","EfficientViT-B1 (linear-attn)", C_EVIT,   True,  False),
    ]
    # Filter to columns with existing weights
    active = [(d, l, c, e, t) for (d, l, c, e, t) in column_specs
              if (RESULTS_DIR / d / "weights" / "best.pt").exists()]
    if not active:
        print("[examples] no model checkpoints available for comparison — skipping")
        return

    img_paths = [p for p, _ in examples]
    # Run inference per column
    preds_by_col = []
    for run_dir, label, color, need_evit, need_timm in active:
        if need_timm:
            sys.path.insert(0, str(PROJECT_ROOT / "src"))
            from models.timm_backbone import register_timm_backbone_modules
            register_timm_backbone_modules()
        weights = RESULTS_DIR / run_dir / "weights" / "best.pt"
        preds = _run_predictions(weights, img_paths,
                                 register_efficientvit=need_evit)
        preds_by_col.append((label, color, preds))

    n_cols = 1 + len(preds_by_col)  # +1 for the ground-truth column
    fig, axes = plt.subplots(n_examples, n_cols,
                             figsize=(n_cols * 4.2, n_examples * 3.2))
    if n_examples == 1:
        axes = axes.reshape(1, n_cols)

    # Column titles
    axes[0, 0].set_title("Ground truth", fontsize=12, fontweight='bold',
                         color=C_GT, pad=8)
    for ci, (label, color, _) in enumerate(preds_by_col, start=1):
        axes[0, ci].set_title(label, fontsize=11, fontweight='bold',
                              color=color, pad=8)

    for r, (img_path, gt) in enumerate(examples):
        with Image.open(img_path) as im:
            img = np.array(im.convert("RGB"))

        # Col 0: GT only
        _draw_boxes(axes[r, 0], img, gt, [], show_gt=True, show_labels=False)

        # Subsequent cols: each model's predictions
        for ci, (label, color, preds) in enumerate(preds_by_col, start=1):
            pred = preds.get(img_path, [])
            _draw_boxes(axes[r, ci], img, gt, pred, show_gt=True)

        # Shared zoom anchored on the smallest GT box so all columns show
        # the same crop and are visually comparable.
        zoom_target = _pick_zoom_target(gt, [])
        if zoom_target is None and preds_by_col:
            # fall back: smallest prediction from the first model
            zoom_target = _pick_zoom_target([], preds_by_col[0][2].get(img_path, []))
        if zoom_target is not None:
            zoom = _compute_zoom_region(zoom_target, img.shape[1], img.shape[0])
            _add_zoom_inset(axes[r, 0], img, zoom, gt_boxes=gt,
                            pred_boxes=None, inset_size=0.36, loc='upper right')
            for ci, (label, color, preds) in enumerate(preds_by_col, start=1):
                _add_zoom_inset(axes[r, ci], img, zoom, gt_boxes=gt,
                                pred_boxes=preds.get(img_path, []),
                                inset_size=0.36, loc='upper right')

        n_gt = len(gt)
        axes[r, 0].set_ylabel(f"Frame {r+1}\nGT: {n_gt} obj",
                              fontsize=9, rotation=0, ha='right',
                              va='center', labelpad=22)

    legend = [
        mpatches.Patch(facecolor='none', edgecolor=C_GT, linestyle='--',
                       label='Ground truth'),
        mpatches.Patch(facecolor='none', edgecolor=C_HANDGUN, label='Pred: Handgun'),
        mpatches.Patch(facecolor='none', edgecolor=C_KNIFE, label='Pred: Knife'),
    ]
    fig.legend(handles=legend, loc='upper center', ncol=3, fontsize=10,
               bbox_to_anchor=(0.5, 1.01), frameon=False)
    fig.suptitle("Cross-family qualitative comparison on WeaponSenseV2 test set",
                 fontweight='bold', fontsize=13, y=1.04)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "8_detection_comparison.png",
                dpi=180, bbox_inches='tight')
    plt.close()
    print(f"Saved: 8_detection_comparison.png  "
          f"(columns: GT + {len(preds_by_col)} models)")


def print_summary_table(results):
    """Print a formatted summary table to console."""
    print("\n" + "=" * 110)
    print("RESULTS SUMMARY")
    print("=" * 110)

    print("\n--- Internal benchmark (same training recipe, same video-level test split) ---")
    header = (f"{'Model':<32} {'AP50':>7} {'AP50(H)':>8} {'AP50(K)':>8} "
              f"{'Prec':>7} {'Rec':>7} {'F1':>7} {'Params':>8} {'GFLOPs':>8}")
    print(header)
    print("-" * 100)

    for name in _present_models(results):
        r = results["ours"][name]
        print(f"{name:<32} {r['AP50_all']:>6.1f}% {r.get('AP50_handgun',0):>7.1f}% "
              f"{r.get('AP50_knife',0):>7.1f}% {r['Prec_all']:>6.1f}% {r['Rec_all']:>6.1f}% "
              f"{r['F1_all']:>6.1f}% {r['Params_M']:>6.2f}M {r.get('GFLOPs',0):>7.1f}")

    print("\n--- Key findings ---")
    evit = results["ours"].get("EfficientViT-YOLOv8 (ours)", {})
    if evit:
        for name, r in results["ours"].items():
            if name == "EfficientViT-YOLOv8 (ours)" or not r:
                continue
            delta = evit["AP50_all"] - r["AP50_all"]
            try:
                param_ratio = (1 - evit["Params_M"] / r["Params_M"]) * 100
                gflops_ratio = (1 - evit.get("GFLOPs", 0) / r.get("GFLOPs", 1)) * 100
                print(f"  - EfficientViT-YOLOv8 vs {name.replace(' (ours)', '')}: "
                      f"{delta:+.1f} pp mAP50, "
                      f"{param_ratio:+.0f}% params, {gflops_ratio:+.0f}% GFLOPs")
            except Exception:
                pass

    print("\n--- Note ---")
    print("  All three models above were trained and evaluated on the same")
    print("  video-level split with the same recipe — a fully internal benchmark.")
    print("=" * 110)


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    results = load_results()
    if results is None:
        return

    print_summary_table(results)

    print(f"\nGenerating comparison plots in {PLOTS_DIR}/\n")

    plot_fair_comparison(results)
    plot_per_class(results)
    plot_efficiency_gflops(results)
    plot_efficiency_params(results)
    plot_radar(results)
    plot_internal_ranking(results)

    # Qualitative detection figures (publication-ready examples on test frames)
    print("\nGenerating qualitative detection figures (this runs inference)...")
    plot_detection_examples(n_examples=8, seed=42)
    plot_detection_comparison(n_examples=4, seed=42)

    print(f"\nAll plots saved to {PLOTS_DIR}/")


if __name__ == "__main__":
    main()
