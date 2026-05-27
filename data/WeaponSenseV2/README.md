# WeaponSenseV2 dataset

The WeaponSenseV2 dataset is a video-frame corpus for handheld weapon
detection in indoor video surveillance, introduced in:

> Berardini, D., Migliorelli, L., Cardoni, L., Parente, C., Rongoni, A.,
> Sergiacomi, D., Mancini, A. (2024).
> *Benchmark analysis of YOLOv8 for edge AI video-surveillance
> applications.* 20th IEEE/ASME International Conference on Mechatronic
> and Embedded Systems and Applications (MESA).

The corpus is **not redistributed in this repository**. To obtain access,
please contact the original authors (`daniele.berardini@iit.it`).

## Expected layout

Once obtained, the dataset must be placed under this directory in the
following YOLO-format structure:

```
data/WeaponSenseV2/
├── data.yaml                provided
├── README.md                this file
├── train/
│   ├── images/  *.jpg
│   └── labels/  *.txt        YOLO format: <class> <x_c> <y_c> <w> <h> per line
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

## Class IDs

| Class ID | Class    |
|---------:|----------|
|        0 | Handgun  |
|        1 | Knife    |

## Split

The split used for the benchmark in this repository is the same
**video-level split** as in the original publication:

| Subset      | Videos | Frames |
|-------------|-------:|-------:|
| Train       |     41 |   2098 |
| Validation  |      8 |    474 |
| Test        |      7 |    451 |
| **Total**   | **56** | **3023** |

Frames from a single video appear in exactly one subset, so no
cross-frame leakage is possible.
