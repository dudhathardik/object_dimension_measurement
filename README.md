# Accurate 3D Object Measurement Through Instance Segmentation and Stereo Depth Sensing for Robotics Applications

Real-time measurement of object **width, height, depth and distance** in centimetres, using a ZED X stereo camera together with YOLO11 on an NVIDIA Jetson AGX Orin.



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

**Example:** If the raw width is 40 cm and the horizontal viewing angle is 30°, the corrected width is 40 cm × cos(30°) ≈ **34.64 cm**.

Both scripts apply this identically, and both log the **raw and corrected values side by side**, so the size of the correction is visible in the results.

---

## Three Approaches

The measurement is implemented three different ways so they can be compared.

| | **Bounding Box** | **Bounding Box (ONNX)** | **Segmentation** |
|---|---|---|---|
| Folder | [`Bounding box/`](./Bounding%20box) | [`Bounding box ONNX/`](./Bounding%20box%20ONNX) | [`Segmentation/`](./Segmentation) |
| Status | tested | **experimental** | tested |
| Model format | `.pt` (detection) | `.onnx` (detection) | `.pt` (segmentation) |
| Inference runs in | Python (Ultralytics) | ZED SDK | Python (Ultralytics) |
| Measures from | ZED SDK's fitted 3D box | ZED SDK's fitted 3D box | 3D points inside the object mask |
| Tracking | ZED SDK positional tracking | ZED SDK positional tracking | ByteTrack / BoT-SORT |
| Outlier handling | Dimension validity gate (0.01–1.5 m) | — | MAD depth filtering |
| Distance reported | Euclidean to centroid + Z-axis depth | Euclidean to centroid | Front-surface + centroid |

**Bounding box** runs YOLO11 in Python and passes the detections to the SDK. You can use `.pt` checkpoints directly and inspect detections before the SDK sees them. It also applies a validity gate that flags implausible measurements.

**Bounding box (ONNX)** gives the SDK an ONNX model and lets it handle inference itself, so no detection code runs in Python. Requires exporting the model to ONNX first. **This version is experimental** — see [Project Status](#project-status) below.

**Segmentation** uses only the points genuinely on the object, so it fits irregular shapes more tightly. It costs more per frame and depends on the quality of the mask.

The first two both read dimensions from the SDK's fitted 3D box and differ only in *where inference happens*. All three apply the same perspective correction.

---

## Results

Headline findings from the thesis evaluation, measured on the Jetson AGX Orin with the ZED X at HD1080 and `NEURAL` depth:

| | |
|---|---|
| Depth error | reduced from **13.93 cm to 1.64 cm** by MAD outlier filtering |
| Width MAE | reduced from **0.96 cm to 0.68 cm** by the perspective correction |
| Overall | sub-centimetre accuracy for most dimensional measurements |
| vs. baseline | segmentation outperforms the bounding-box baseline, particularly on **thin and irregular objects** |




---

## Project Status

The **bounding-box** and **segmentation** scripts are the two approaches the thesis work is based on. Both have been run and used to collect measurements.

The **ONNX version is experimental and should be treated as work in progress.** It is included because the approach is worth documenting, not because it is finished.

What that means in practice:

- It has **not been tested across the full range of conditions** the other two scripts have — different objects, distances, lighting and camera placements.
- Its measurements have **not been validated against the other approaches**, so results from it should not be mixed into the same analysis without checking them first.
- It runs at different camera settings from the other scripts (60 FPS, 50 m depth ceiling, against 30 FPS and 10 m). These have not been verified as working correctly on the camera, and the SDK may fall back silently if a setting is unsupported.
- It has **no dimension validity gate**, unlike the Python-inference bounding-box script, so implausible measurements are logged without being flagged.

**Future work.** Testing this version properly, validating its output against the other two approaches, and measuring whether SDK-side inference actually gives a throughput advantage are all still to be done. Until then, use the bounding-box or segmentation scripts for results you intend to rely on.

---

## Future Work: Polygon Masks Instead of Raster Masks

The segmentation script currently takes the mask as a raster tensor from `results[0].masks.data`. That tensor is kept at the model's **internal input shape** (e.g. 640 × 640) and still contains the letterbox padding YOLO adds to make the image square. It has to be resized to the camera image before it can be used, and unless the padding is removed first the mask does not land exactly on the object.

Ultralytics also exposes the mask as **polygon contours** through `results[0].masks.xy`, and those points are **already mapped back to the original image dimensions** — the scaling and padding are handled for you.

```python
# Raster — internal model shape, padding included, needs manual handling
mask = results[0].masks.data       # (N, 640, 640) tensor

# Polygon — already in original image coordinates
polys = results[0].masks.xy        # list of (M, 2) point arrays
```

Why this is worth pursuing:

- **The mask lands on the object exactly**, because no manual rescaling step is involved and there is no padding to account for.
- **It is visible on screen during testing.** The polygon can be drawn straight onto the camera image, so mask alignment can be checked by eye while the camera is running — instead of only showing up later as an unexplained measurement error.

The measurement step needs a per-pixel boolean grid to index the point cloud, so the polygon would be filled into one (for example with `cv2.fillPoly`) before selecting points. Making that change, and comparing the resulting measurements against the current raster path, is **future work**.

---

## Detailed Documentation

Each folder has its own README covering that script's pipeline, arguments, camera configuration and Excel output in full:

- **[`Bounding box/README_bounding_box.md`](./Bounding%20box/README_bounding_box.md)** — the bounding-box script (Python inference)
- **[`Bounding box ONNX/README_bounding_box_onnx.md`](./Bounding%20box%20ONNX/README_bounding_box_onnx.md)** — the ONNX variant (SDK inference)
- **[`Segmentation/README_segmentation.md`](./Segmentation/README_segmentation.md)** — the segmentation (mask) script

Read the one matching the approach you want to run.

---

## Hardware Requirements

The platform this work was developed and evaluated on:

| | |
|---|---|
| Compute | NVIDIA Jetson AGX Orin — 12-core Arm Cortex-A78AE CPU, Ampere GPU, 32 GB unified LPDDR5 |
| Camera | Stereolabs ZED X — global-shutter CMOS, 120 mm stereo baseline |
| Interface | ZED Link Capture Card Quad (GMSL2) |

The ZED X connects over **GMSL2** through the ZED Link Capture Card Quad, not USB. Experiments were run in MAXN power mode (60 W) to keep clock frequencies — and therefore latency measurements — consistent.

A CUDA-capable NVIDIA GPU is not optional: the ZED SDK's `NEURAL` depth mode and YOLO11 inference both require one. The code also runs on a desktop NVIDIA GPU, which exposes the same CUDA programming model — that is where preliminary development was done.

---

## Software Requirements

| | |
|---|---|
| OS | Ubuntu 22.04 LTS (ARM64), under **JetPack 6.1** on the Jetson |
| ZED SDK | provides the `pyzed` Python module, neural depth and point-cloud retrieval |
| GPU libraries | CUDA, cuDNN and TensorRT — supplied by JetPack |

Python packages:

```bash
pip install opencv-python numpy ultralytics openpyxl
```

| Package | Used for |
|---|---|
| `opencv-python` (4.x) | mask resampling and on-screen visualisation |
| `numpy` | vectorised point-cloud and measurement operations |
| `ultralytics` | loading and inference of YOLO11n / YOLO11n-seg |
| `torch` (CUDA) | inference backend used by Ultralytics |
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
# Bounding-box measurement (Python inference)
python "Bounding box/bounding_box.py" --model yolo11n.pt

# Bounding-box measurement (SDK inference, ONNX model) — experimental
python "Bounding box ONNX/bounding_box_onnx.py" --model yolo11n.onnx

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
│   ├── bounding_box.py            YOLO11 in Python → SDK 3D box
│   └── README_bounding_box.md
├── Bounding box ONNX/             (experimental — see Project Status)
│   ├── bounding_box_onnx.py       ONNX model run by the SDK → SDK 3D box
│   └── README_bounding_box_onnx.md
└── Segmentation/
    ├── segmentation.py            mask → point cloud + perspective correction
    └── README_segmentation.md
```
