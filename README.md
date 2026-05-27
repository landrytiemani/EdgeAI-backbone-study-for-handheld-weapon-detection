# Edge AI backbone study for handheld weapon detection

Reproducible code, configuration files, and trained checkpoints for the paper:

> **Edge AI backbone study for handheld weapon detection in video surveillance:
> linear-attention and hybrid vision transformers versus the YOLOv8 family.**
> Yves Landry Tiemani Komnang, Daniele Berardini, Srikar Bellur. 2026.
> *arXiv preprint to appear.*

A controlled, single-protocol benchmark of seven detection architectures on
the WeaponSenseV2 dataset: the full five-variant YOLOv8 family
(nano, small, medium, large, extra-large) built on the CSPDarknet53 backbone,
the hybrid CNN-transformer MobileViT-S, and the linear-attention transformer
EfficientViT-B1. The Path Aggregation Network (PANet) neck and the YOLOv8
detection head are kept identical across the seven detectors so that the
backbone is the only varying component.

---

## Common detection framework

![Framework overview](assets/framework_overview.png)

Every model in the benchmark uses the same three-component pipeline:
a backbone, a PANet neck, and three YOLOv8 anchor-free decoupled detection
heads, one per spatial scale. Each head has a classification (Cls) branch
and a Distribution Focal Loss regression (Reg) branch. The six branch outputs
are refined by Non-Maximum Suppression (NMS) into the final bounding boxes
and class scores for the two target classes (*Handgun*, *Knife*).

---

## Benchmark results (WeaponSenseV2 test set)

All seven detectors trained with the same SGD recipe and evaluated on the
same video-level test split (no cross-frame leakage). Bold marks the best
value per column.

| Backbone family            | Model            | AP50 (H) | AP50 (K) | **AP50** | F1   | Prec | Rec  | Params (M) | GFLOPs  | FPS (A100) |
|----------------------------|------------------|---------:|---------:|---------:|-----:|-----:|-----:|-----------:|--------:|-----------:|
| CSPDarknet53 (YOLOv8)      | YOLOv8n          |     35.4 |     24.2 |     29.8 | 42.6 | 36.5 | 51.2 |   **3.01** | **4.00**|    **186** |
| CSPDarknet53 (YOLOv8)      | YOLOv8s          |     38.5 |     41.6 |     40.0 | 48.3 | 46.3 | 50.5 |      11.13 |   14.20 |        182 |
| CSPDarknet53 (YOLOv8)      | YOLOv8m          |     51.8 |     48.9 |     50.3 | 56.2 | 52.4 | 60.5 |      25.84 |   39.30 |        140 |
| CSPDarknet53 (YOLOv8)      | YOLOv8l          |     56.1 |     47.7 |     51.9 | 57.0 | **61.5** | 53.1 | 43.61 |  82.40 |        112 |
| CSPDarknet53 (YOLOv8)      | YOLOv8x          |     60.4 |     49.6 |     55.0 | 56.3 | 52.2 | **61.2** | 68.13 | 128.70 |   109 |
| Hybrid CNN-transformer     | **MobileViT-S**  | **60.6** |     49.5 | **55.1** | **60.7** | 61.4 | 60.1 |  7.34 |  14.49 |        59 |
| Linear-attention transformer | EfficientViT-B1 |   59.1 |     42.9 |     51.0 | 56.6 | 55.4 | 57.9 |      12.51 |   14.00 |         76 |

**Key finding.** MobileViT-S matches the AP50 of YOLOv8-extra-large (55.10 %
vs. 55.00 %) at **less than one-ninth of the parameters and one-ninth of
the GFLOPs**. EfficientViT-B1 matches the AP50 tier of YOLOv8-large
(51.00 % vs. 51.90 %) at less than one-third of the parameter count and
one-sixth of the GFLOPs.

Full per-figure analysis and per-class discussion are in the paper.

---

## Repository layout

```
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore  .gitattributes
├── assets/
│   └── framework_overview.png       README-embedded framework diagram
├── configs/
│   ├── efficientvit_yolov8.yaml     EfficientViT-B1 + YOLOv8 head
│   ├── efficientvit_b2_yolov8.yaml  EfficientViT-B2 (future work)
│   ├── efficientvit_b3_yolov8.yaml  EfficientViT-B3 (future work)
│   ├── mobilevit_yolov8.yaml        MobileViT-S + YOLOv8 head
│   └── efficientformer_yolov8.yaml  EfficientFormerV2 (future work)
├── data/WeaponSenseV2/              dataset directory (payload distributed separately)
│   ├── data.yaml
│   ├── README.md
│   └── {train,val,test}/{images,labels}/.gitkeep
├── scripts/
│   ├── train.py                     unified trainer for all seven detectors
│   ├── discover_timm_channels.py    utility for timm-backbone configs
│   └── render_framework.py          regenerates assets/framework_overview.png
├── src/
│   ├── evaluation/
│   │   ├── evaluate.py              test-set evaluation, FPS measurement
│   │   └── visualize_results.py     produces the 8 publication figures
│   └── models/
│       ├── efficientvit_modules.py  LiteMLA, MBConv, EfficientViT blocks
│       ├── efficientvit_backbone.py
│       ├── efficientvit_yolov8.py
│       ├── pretrained_init.py       weight remapping for the B1/B2/B3 variants
│       └── timm_backbone.py         adapter for MobileViT-S / EfficientFormer
└── results/
    ├── comparison_results.json      all metrics from Table 3
    ├── plots/                       8 publication figures (PNG)
    └── {yolov8n,s,m,l,x,mobilevit_yolov8,efficientvit_yolov8}/weights/best.pt   LFS
```

---

## Setup

```bash
git clone https://github.com/landrytiemani/LinearAttention-Weapon-Detection-EdgeAI.git
cd LinearAttention-Weapon-Detection-EdgeAI
git lfs install
git lfs pull              # downloads the trained checkpoints (~600 MB)

python -m venv .venv
source .venv/bin/activate # Linux/macOS
# .venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

**Dataset.** The WeaponSenseV2 dataset is not distributed in this
repository. Place the train, validation, and test images and labels under
`data/WeaponSenseV2/{train,val,test}/{images,labels}/` and follow the YOLO
format described in `data/WeaponSenseV2/README.md`.

---

## Reproducing the benchmark

### Train all seven detectors (sequentially)

```bash
python scripts/train.py --model yolov8n         --epochs 300 --batch 32 --device 0
python scripts/train.py --model yolov8s         --epochs 300 --batch 32 --device 0
python scripts/train.py --model yolov8m         --epochs 300 --batch 24 --device 0
python scripts/train.py --model yolov8l         --epochs 300 --batch 16 --device 0
python scripts/train.py --model yolov8x         --epochs 300 --batch 8  --device 0
python scripts/train.py --model efficientvit_b1 --epochs 300 --batch 16 --device 0
python scripts/train.py --model mobilevit       --epochs 300 --batch 8  --device 0
```

Per-model checkpoints land in `results/<model>/weights/best.pt`. The two
transformer backbones use a slightly milder learning rate (`lr0 = 0.025`
instead of `0.05`) and an extended warm-up phase for numerical stability.

### Evaluate all seven and regenerate the metric table

```bash
python -m src.evaluation.evaluate --model all --device 0
```

Writes `results/comparison_results.json` (the data behind Table 3 of the
paper).

### Regenerate the eight publication figures

```bash
python -m src.evaluation.visualize_results
```

Writes PNGs to `results/plots/`:

1. `1_fair_comparison.png`     four-metric grouped bars
2. `2_per_class_ap50.png`      per-class AP50 bars
3. `3_efficiency_gflops.png`   AP50 vs GFLOPs scatter
4. `4_efficiency_params.png`   AP50 vs parameters scatter
5. `5_radar_comparison.png`    multi-metric radar (best per family)
6. `6_internal_ranking.png`    AP50 ranking sorted
7. `7_detection_examples.png`  qualitative detections from the winning model
8. `8_detection_comparison.png` cross-family qualitative comparison

---

## Citation

If you use this code, please cite the paper:

```bibtex
@article{tiemani2026edgeai,
  title   = {Edge AI backbone study for handheld weapon detection in video
             surveillance: linear-attention and hybrid vision transformers
             versus the {YOLOv8} family},
  author  = {Tiemani Komnang, Yves Landry and Berardini, Daniele and
             Bellur, Srikar},
  journal = {arXiv preprint},
  year    = {2026},
  note    = {arXiv ID to appear}
}
```

---

## License

Code released under the terms of the `LICENSE` file in the repository
root. Trained checkpoints inherit the license terms of the WeaponSenseV2
dataset they were trained on.
