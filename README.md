# Object Dimension Measurement with a ZED Stereo Camera

Real-time 3D measurement of object **width, height, depth and distance** in centimetres, using a ZED stereo camera and YOLO11 — with a geometric correction for the perspective distortion that inflates measurements of off-centre objects.

Part of a thesis project on accurate real-time 3D object measurement.

---

## The Problem

A stereo camera gives you depth, and YOLO tells you where the object is. Combining them is easy. Getting a *trustworthy number* out of them is not.

Axis-aligned 3D bounding boxes grow when an object is not directly in front of the lens. This is not depth noise — it is geometry. An object viewed at an angle needs a larger axis-aligned box to contain it, the same way a tilted book takes up more shelf space than one sitting flat.

Measured on this setup: an object 50 cm off-centre at 50 cm depth reported **45 % wider** than the identical object at the centre of the frame.

## The Correction

```
θx = atan2(|X|, |Z|)              # horizontal viewing angle
θy = atan2(|Y|, |Z|)              # vertical viewing angle

corrected_width  = raw_width  × cos(θx)
corrected_height = raw_height × cos(θy)
```

Both scripts apply this identically, and both log the **raw and corrected values side by side** so the effect can be quantified rather than assumed.

---

## Two Approaches

This repository implements the measurement two different ways, so they can be compared against each other.

| | **Bounding Box** | **Segmentation** |
|---|---|---|
| Folder | [`Bounding box/`](./Bounding%20box) | [`Segmentation/`](./Segmentation) |
| Model | `yolo11n.pt` (detection) | `yolo11n-seg.pt` (segmentation) |
| Measures from | ZED SDK's fitted 3D box | 3D points inside the object mask |
| Detection route | YOLO in Python → `ingest_custom_box_objects()` → `CUSTOM_BOX_OBJECTS` | YOLO masks → point-cloud boolean indexing |
| Tracking | ZED SDK positional tracking | ByteTrack / BoT-SORT |
| Outlier handling | Dimension validity gate (0.01–1.5 m) | MAD depth filtering |
| Distance | Euclidean to centroid + Z-axis depth | Front-surface + centroid |
| Best for | Speed, box-shaped objects | Irregular shapes, tighter fit |

**Bounding box** is faster and simpler — the SDK does the 3D fitting. It inherits the SDK's assumption that objects are box-shaped.

**Segmentation** selects only the points genuinely on the object, so it fits irregular shapes far more tightly. It costs more per frame and depends on mask quality.

---

## Requirements

**Hardware**

- ZED X camera
- NVIDIA GPU (required for `NEURAL` depth mode)
- USB 3.0

**Software**

- Python ≥ 3.8
- [ZED SDK ≥ 4.0](https://www.stereolabs.com/developers/release/) — provides `pyzed`
- CUDA ≥ 11.x

```bash
pip install opencv-python numpy ultralytics openpyxl
```

---

## Installation

```bash
git clone https://github.com/dudhathardik/object_dimension_measurement.git
cd object_dimension_measurement
pip install opencv-python numpy ultralytics openpyxl
```

Ultralytics downloads the default model on first run. The ZED SDK must be installed separately — `pyzed` is not available through pip.

---

## Quick Start

```bash
# Bounding-box measurement
python "Bounding box/bounding_box.py" --model yolo11n.pt

# Segmentation-based measurement
python Segmentation/segmentation.py --model yolo11n-seg.pt
```

Each run writes a timestamped Excel workbook to the working directory.

---

## Measurement Output

Both scripts log every detection of every frame to Excel, so measurements can be analysed statistically instead of read off the screen. Workbooks autosave every N frames (`--save-every`), so a crash or an unplugged camera does not cost you the session.

```
Session Info    run configuration, model, frame and detection counts
Detections      one row per detection per frame — raw + corrected, positions,
                distances, correction factors, viewing angles
Summary         aggregated statistics
```

The bounding-box script additionally splits detections into **one sheet per Track ID** (`ID3_cup`, `ID7_bottle`), and its summary reports **Mean / MAE / STD** per track:

```
MAE = mean( |xi − mean(x)| )     measurement stability — how repeatable
STD = sqrt( mean( (xi − mean(x))² ) )   spread — more sensitive to outliers
```

MAE is the more useful number for repeatability, since it is not dominated by a single bad frame. Both are reported so they can be compared.

---

## Repository Structure

```
object_dimension_measurement/
├── README.md                      ← you are here
├── Bounding box/
│   ├── bounding_box.py            ZED SDK 3D box + perspective correction
│   └── README_bounding_box.md
└── Segmentation/
    ├── segmentation.py            mask → point cloud + perspective correction
    └── README_segmentation.md
```

Each folder's README covers that script's pipeline, arguments and Excel schema in detail.

---

## Using Your Own Model

Neither script is tied to COCO. Point `--model` at any YOLO11 checkpoint trained on your own classes and the measurement pipeline works unchanged — nothing downstream depends on which classes the model knows.

For a construction site where only workers and equipment matter, fine-tune a model on those classes, swap the file, and the full pipeline runs as-is.

---

## References

- Hartley, R., & Zisserman, A. (2004). *Multiple View Geometry in Computer Vision*. Cambridge University Press.
- Mousavian, A., Anguelov, D., Flynn, J., & Košecká, J. (2017). 3D Bounding Box Estimation Using Deep Learning and Geometry. *CVPR*. https://doi.org/10.1109/CVPR.2017.597
- Hampel, F. R. (1974). The influence curve and its role in robust estimation. *Journal of the American Statistical Association*, 69(346), 383–393.
- Zhang, Y. et al. (2022). ByteTrack: Multi-Object Tracking by Associating Every Detection Box. *ECCV*. https://doi.org/10.1007/978-3-031-20047-2_1
- Ultralytics. (2024). *YOLO11*. https://docs.ultralytics.com/models/yolo11/
- Stereolabs ZED SDK Documentation — https://www.stereolabs.com/docs/object-detection/
