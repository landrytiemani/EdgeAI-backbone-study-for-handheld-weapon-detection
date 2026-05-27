"""
Render the high-level detection framework (Figure 1 in the manuscript) as a
PNG for embedding in the README. Pure matplotlib so it has no LaTeX
dependency; the canonical, publication-quality version is the TikZ figure
in paper/architecture_figures.tex.

Usage:
    python scripts/render_framework.py
Output:
    assets/framework_overview.png
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).parent.parent
OUT_PATH = ROOT / "assets" / "framework_overview.png"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Colours
IO_FILL = "#ecf0f1"
IO_EDGE = "#7f8c8d"
BB_FILL = "#fde3a7"
BB_EDGE = "#e67e22"
FEAT_FILL = "#f4f4f4"
FEAT_EDGE = "#7f8c8d"
NECK_FILL = "#e8d6f6"
NECK_EDGE = "#9b59b6"
CLS_FILL = "#fadbd8"
CLS_EDGE = "#c0392b"
REG_FILL = "#d6eaf8"
REG_EDGE = "#2874a6"
NMS_FILL = "#fcf3cf"
NMS_EDGE = "#d4ac0d"
ARROW = "#34495e"

fig, ax = plt.subplots(figsize=(14, 6))
ax.set_xlim(0, 100)
ax.set_ylim(0, 36)
ax.set_aspect("equal")
ax.axis("off")


def box(x, y, w, h, label, fill, edge, fontsize=9, weight="normal"):
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.15,rounding_size=0.4",
        linewidth=1.4, facecolor=fill, edgecolor=edge,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=fontsize, fontweight=weight)
    return (x, y, w, h)


def arrow(p1, p2, color=ARROW):
    a = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12,
                        color=color, linewidth=1.2)
    ax.add_patch(a)


# Input
inp = box(2, 14.5, 8, 7, "Input\n640x640", IO_FILL, IO_EDGE)

# Backbone (multi-line listing the three families)
bb_label = ("Backbone\n(one of)\n"
            "CSPDarknet53\nEfficientViT-B1\nMobileViT-S")
bb = box(13, 11, 14, 14, bb_label, BB_FILL, BB_EDGE, fontsize=8.5)

# Three feature taps
p3 = box(31, 25, 12, 4, "P3 (stride 8)",  FEAT_FILL, FEAT_EDGE, fontsize=8.5)
p4 = box(31, 16, 12, 4, "P4 (stride 16)", FEAT_FILL, FEAT_EDGE, fontsize=8.5)
p5 = box(31, 7,  12, 4, "P5 (stride 32)", FEAT_FILL, FEAT_EDGE, fontsize=8.5)

# PANet neck
neck = box(47, 8, 13, 20,
           "PANet neck\ntop-down +\nbottom-up\nfusion",
           NECK_FILL, NECK_EDGE, fontsize=9)

# Three Detect heads, each with Cls + Reg side by side
def detect_head(y, label):
    cls = box(64, y, 8, 4, "Cls", CLS_FILL, CLS_EDGE, fontsize=8.5)
    reg = box(74, y, 9, 4, "Reg (DFL)", REG_FILL, REG_EDGE, fontsize=8.5)
    ax.text(73.5, y + 5.5, label, ha="center", va="center",
            fontsize=8.5, fontweight="bold")
    return cls, reg

cls3, reg3 = detect_head(25, "Detect head (P3)")
cls4, reg4 = detect_head(16, "Detect head (P4)")
cls5, reg5 = detect_head(7,  "Detect head (P5)")

# NMS
nms = box(87, 8, 5, 20, "N\nM\nS", NMS_FILL, NMS_EDGE, fontsize=10,
          weight="bold")

# Output
out = box(94.5, 12, 5, 12, "Boxes\n&\nscores\n(H, K)", IO_FILL, IO_EDGE,
          fontsize=8.5)

# --- Arrows ---
# input -> backbone
arrow((inp[0] + inp[2], inp[1] + inp[3] / 2),
      (bb[0], bb[1] + bb[3] / 2))

# backbone -> 3 features
for f in (p3, p4, p5):
    arrow((bb[0] + bb[2], bb[1] + bb[3] / 2),
          (f[0], f[1] + f[3] / 2))

# features -> neck (per scale, horizontal)
for f in (p3, p4, p5):
    arrow((f[0] + f[2], f[1] + f[3] / 2),
          (neck[0], f[1] + f[3] / 2))

# neck -> head (per scale)
for cls, reg in [(cls3, reg3), (cls4, reg4), (cls5, reg5)]:
    fork = (62.5, cls[1] + cls[3] / 2)
    arrow((neck[0] + neck[2], cls[1] + cls[3] / 2), fork)
    # fork to cls
    arrow(fork, (cls[0], cls[1] + cls[3] / 2))
    # fork to reg (via small bend)
    arrow(fork, (reg[0], reg[1] + reg[3] / 2 - 1))

# heads -> NMS
for cls, reg in [(cls3, reg3), (cls4, reg4), (cls5, reg5)]:
    arrow((cls[0] + cls[2], cls[1] + cls[3] / 2),
          (nms[0], cls[1] + cls[3] / 2))
    arrow((reg[0] + reg[2], reg[1] + reg[3] / 2),
          (nms[0], reg[1] + reg[3] / 2))

# NMS -> output
arrow((nms[0] + nms[2], nms[1] + nms[3] / 2),
      (out[0], out[1] + out[3] / 2))

# Title
ax.text(50, 34,
        "Common detection framework (the backbone is the only varying component)",
        ha="center", va="center", fontsize=11, fontweight="bold")

plt.tight_layout()
plt.savefig(OUT_PATH, dpi=180, bbox_inches="tight",
            facecolor="white")
plt.close()
print(f"Saved: {OUT_PATH}")
