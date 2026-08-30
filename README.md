# Object Dimension Measurement with a ZED Stereo Camera

Real-time measurement of object **width, height, depth and distance** in centimetres, using a ZED stereo camera together with YOLO11.

Part of a thesis project on accurate real-time 3D object measurement.

---

## About This Project

This project performs **custom object detection** — the detection model is chosen to match the objects that need to be measured, rather than being fixed to a preset list of classes.

It combines two things:

- **YOLO11** detects the object and tells you which pixels belong to it.
- **The ZED stereo camera** provides depth, giving the real-world 3D coordinate of every pixel.

Combining the two makes it possible to calculate an object's real dimensions in centimetres, without contact and without a reference marker in the scene. A geometric correction is then applied, because objects that are not directly in front of the lens otherwise measure larger than they really are.

**CUDA is used** for both parts of the pipeline — the ZED SDK's `NEURAL` depth mode and YOLO11 inference both run on the GPU, which is what makes real-time operation possible.

Measurements are logged to Excel during the run, so results can be analysed statistically instead of being read off the screen.

---

## The Correction Applied

Axis-aligned 3D bounding boxes grow when an object is not directly in front of the lens. This is geometry, not depth noise — an object viewed at an angle needs a larger axis-aligned box to contain it, the same way a tilted book takes up more shelf space than one sitting flat.

```
θx = atan2(|X|, |Z|)              # horizontal viewing angle
θy = atan2(|Y|, |Z|)              # vertical viewing angle

corrected_width  = raw_width  × cos(θx)
corrected_height = raw_height × cos(θy)
```

Both scripts apply this identically, and both log the **raw and corrected values side by side**, so the size of the correction is visible in the results.

---

## Two Approaches

The measurement is implemented two different ways so they can be compared.

| | **Bounding Box** | **Segmentation** |
|---|---|---|
| Folder | [`Bounding box/`](./Bounding%20box) | [`Segmentation/`](./Segmentation) |
| Model | `yolo11n.pt` (detection) | `yolo11n-seg.pt` (segmentation) |
| Measures from | ZED SDK's fitted 3D box | 3D points inside the object mask |
| Tracking | ZED SDK positional tracking | ByteTrack / BoT-SORT |
| Outlier handling | Dimension validity gate (0.01–1.5 m) | MAD depth filtering |
| Distance reported | Euclidean to centroid + Z-axis depth | Front-surface + centroid |

**Bounding box** is faster and simpler, since the ZED SDK does the 3D fitting. It works on the assumption that objects are box-shaped.

**Segmentation** uses only the points genuinely on the object, so it fits irregular shapes more tightly. It costs more per frame and depends on the quality of the mask.

---

## Detailed Documentation

Each folder has its own README covering that script's pipeline, arguments, camera configuration and Excel output in full:

- **[`Bounding box/README_bounding_box.md`](./Bounding%20box/README_bounding_box.md)** — the bounding-box script
- **[`Segmentation/README_segmentation.md`](./Segmentation/README_segmentation.md)** — the segmentation (mask) script

Read the one matching the approach you want to run.

---

## Hardware Requirements

| | |
|---|---|
| Camera | ZED X stereo camera |
| GPU | NVIDIA GPU with CUDA support — required for `NEURAL` depth mode and YOLO11 inference |
| Connection | USB 3.0 |

A CUDA-capable NVIDIA GPU is not optional. The ZED SDK's `NEURAL` depth mode will not run without one.

---

## Software Requirements

| | |
|---|---|
| Python | ≥ 3.8 |
| ZED SDK | ≥ 4.0 — provides the `pyzed` Python module |
| CUDA | ≥ 11.x |

Python packages:

```bash
pip install opencv-python numpy ultralytics openpyxl
```

| Package | Used for |
|---|---|
| `opencv-python` | image handling and the on-screen overlay |
| `numpy` | point cloud and measurement maths |
| `ultralytics` | YOLO11 detection and segmentation |
| `openpyxl` | Excel logging |

The ZED SDK must be installed separately from [stereolabs.com](https://www.stereolabs.com/developers/release/) — `pyzed` is not available through pip.

---

## Installation

```bash
git clone https://github.com/dudhathardik/object_dimension_measurement.git
cd object_dimension_measurement
pip install opencv-python numpy ultralytics openpyxl
```

Ultralytics downloads the default YOLO11 model automatically on first run.

---

## Quick Start

```bash
# Bounding-box measurement
python "Bounding box/bounding_box.py" --model yolo11n.pt

# Segmentation-based measurement
python Segmentation/segmentation.py --model yolo11n-seg.pt
```

Each run writes a timestamped Excel workbook to the working directory. See the folder READMEs for the full argument list.

---

## Measurement Output

Both scripts log every detection of every frame to Excel. Workbooks autosave every N frames (`--save-every`), so an interrupted session does not lose its data.

```
Session Info    run configuration, model, frame and detection counts
Detections      one row per detection per frame — raw and corrected values,
                positions, distances, correction factors, viewing angles
Summary         aggregated statistics
```

The bounding-box script additionally writes **one sheet per Track ID** (`ID3_cup`, `ID7_bottle`), so each object's measurement history is kept separate, and reports **Mean / MAE / STD** per track:

```
MAE = mean( |xi − mean(x)| )              measurement stability
STD = sqrt( mean( (xi − mean(x))² ) )     spread, more affected by outliers
```

MAE is the more useful repeatability figure, since a single bad frame moves it far less than it moves STD. Both are reported so they can be compared.

---

## Using Your Own Model

Neither script is tied to a fixed set of classes. Point `--model` at any YOLO11 checkpoint trained on your own objects and the measurement pipeline works unchanged — nothing after detection depends on which classes the model knows.

If only certain objects matter for your application, train or fine-tune a YOLO11 model on those classes, replace the model file, and the rest of the pipeline runs as-is.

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
