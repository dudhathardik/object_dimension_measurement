# ZED + YOLO ONNX 3D Measurement (SDK-Native Inference)

Part of a thesis project on accurate real-time 3D object measurement using a ZED stereo camera.
See the [main README](../README.md) for how this compares to the other approaches.

---

## Status: Experimental

**This script is work in progress and has not been fully tested.** It is included because the approach is worth documenting, not because it is finished.

- It has not been tested across the full range of objects, distances, lighting and camera placements that the other two scripts have.
- Its measurements have not been validated against the other approaches — do not mix results from it into the same analysis without checking them first.
- It runs at different camera settings from the other scripts (60 FPS and a 50 m depth ceiling, against 30 FPS and 10 m), and those have not been confirmed as working correctly on the camera.
- It has no dimension validity gate, so implausible measurements are logged without being flagged.

Testing it properly, validating its output against the other two approaches, and measuring whether SDK-side inference gives a real throughput advantage are **future work**. For results you intend to rely on, use the [bounding-box](../Bounding%20box) or [segmentation](../Segmentation) scripts.

---

## What This Does

Measures each detected object's **width, height, depth, position and distance** in centimetres, with perspective distortion corrected and every measurement logged to Excel.

What makes this version different: **detection runs entirely inside the ZED SDK.** Instead of running YOLO in Python and passing boxes to the camera, the SDK is given an ONNX model file and handles inference itself.

```python
obj_param.detection_model  = sl.OBJECT_DETECTION_MODEL.CUSTOM_YOLOLIKE_BOX_OBJECTS
obj_param.custom_onnx_file = onnx_model_path
```

Everything after that — inference, tracking, 3D box fitting — happens inside the SDK. This Python file never touches the model.

---

## Inference and TensorRT

The model is supplied as an **ONNX file**. The ZED SDK loads it, optimises it for the GPU, and runs inference internally through its own pipeline — this script contains no inference code and no TensorRT code of its own.

The practical consequences:

- The Python process stays light. It configures the camera, reads results, corrects, and logs.
- Model optimisation is the SDK's responsibility, not yours.
- You must export to ONNX before running. A `.pt` checkpoint will not work here.

> **First run may be slow.** The SDK performs its optimisation step when it first encounters a model. If you see a long pause on startup, that is expected — verify the behaviour on your own setup before relying on it for timing measurements.

**Compared to the other bounding-box script:** [`Bounding box/`](../Bounding%20box) runs YOLO11 in Python via Ultralytics and feeds boxes to the SDK with `ingest_custom_box_objects()`. That approach accepts `.pt` files directly and lets you inspect detections before the SDK sees them. This one hands the whole job to the SDK. The measurement maths in both is identical.

---

## Exporting Your Model to ONNX

```bash
yolo export model=yolo11n.pt format=onnx
```

This produces `yolo11n.onnx`, which is what `--model` expects. Custom and fine-tuned models work the same way — export them to ONNX and point `--model` at the result.

---

## The Correction Applied

Axis-aligned 3D bounding boxes grow when an object is not directly in front of the lens. This is geometry, not depth noise — an object viewed at an angle needs a larger axis-aligned box to contain it, the same way a tilted book takes up more shelf space than one sitting flat.

```
θx = atan2(|X|, |Z|)          # horizontal viewing angle
θy = atan2(|Y|, |Z|)          # vertical viewing angle

corrected_width  = raw_width  × cos(θx)
corrected_height = raw_height × cos(θy)
```

Depth is left uncorrected — it is measured along the optical axis and is not inflated by off-centre position in the same way.

Raw and corrected values are both logged, so the size of the correction is visible in the data rather than hidden inside it.

---

## Requirements

**Hardware**

- ZED X stereo camera
- NVIDIA GPU with CUDA support — required for `NEURAL` depth mode and for SDK inference
- USB 3.0

**Software**

- Python ≥ 3.8
- [ZED SDK ≥ 4.0](https://www.stereolabs.com/developers/release/) — provides `pyzed`
- CUDA ≥ 11.x

```bash
pip install opencv-python numpy openpyxl
```

This script does **not** require `ultralytics` at runtime — the SDK does the inference. You only need Ultralytics if you are using it to export your model to ONNX.

**Model** — a YOLO model exported to ONNX, trained on COCO's 80 classes or on your own classes.

---

## Usage

```bash
# Basic — live feed with overlay, Excel logging on
python bounding_box_onnx.py --model yolo11n.onnx

# Adjust confidence
python bounding_box_onnx.py --model yolo11n.onnx --confidence 60.0

# Headless run — useful for long capture sessions
python bounding_box_onnx.py --model yolo11n.onnx --no-display

# Record video alongside the Excel log
python bounding_box_onnx.py --model yolo11n.onnx --save-video --output run1.avi

# Autosave Excel every 50 frames instead of 100
python bounding_box_onnx.py --model yolo11n.onnx --save-every 50
```

**While running:** `q` quits · `s` saves a snapshot PNG

---

## Arguments

| Argument | Default | Description |
|---|---|---|
| `--model` | *(required)* | Path to the YOLO `.onnx` model |
| `--confidence` | `50.0` | Detection threshold, **0–100 scale** |
| `--no-display` | off | Run without the preview window |
| `--save-video` | off | Write an annotated `.avi` |
| `--output` | `output_corrected.avi` | Video output path |
| `--save-every` | `100` | Autosave Excel every N frames (`0` = only on exit) |

> `--confidence` is on a **0–100** scale here, matching the ZED SDK. The script in [`Bounding box/`](../Bounding%20box) uses a 0–1 scale, matching Ultralytics. Passing `0.45` here would accept effectively every detection.

---

## Camera Configuration

| Setting | Value |
|---|---|
| Resolution | HD1080 |
| FPS | 60 |
| Depth mode | `NEURAL` |
| Maximum depth | 50.0 m |
| Units | metres (converted to cm on output) |
| Coordinate system | `RIGHT_HANDED_Y_UP` |

> These differ from the other scripts, which run at 30 FPS with a 10 m depth ceiling. If you are comparing results across approaches, confirm your camera actually delivers 60 FPS at HD1080 — the SDK falls back silently if it does not, and the two datasets would then be captured at different rates.

---

## Excel Output

Written to `zed_detections_YYYYMMDD_HHMMSS.xlsx`, autosaved during the run.

**One sheet per Track ID** — `ID3_cup`, `ID7_bottle` — so each physical object's measurement history is isolated and directly plottable. 21 columns per row, colour-grouped:

| Group | Columns |
|---|---|
| Session | Timestamp, Frame, Detection # |
| Identity | Track ID, Class Name, Confidence, Tracking State |
| Position | Pos X, Pos Y, Pos Z (cm) |
| Distance | Distance (cm) |
| Raw | Raw Width, Raw Height, Raw Depth (cm) |
| Corrected | Corr Width, Corr Height, Corr Depth (cm) |
| Correction | CF Width, CF Height, View Angle X, View Angle Y |

**`Summary – All Tracks`** — one row per Track ID with the mean and standard deviation of every logged value: raw and corrected width, height and depth, distance, both viewing angles, and mean confidence.

**`Session Info`** — start and end time, ONNX model path, confidence threshold, frame and detection counts, and every Track ID seen.

---

## What You See

Each detected object is drawn with:

- Track ID and class name
- Corrected width and height, with raw values in brackets
- Depth and distance
- 3D position (X, Y, Z) in cm
- Viewing angles and correction factors
- Confidence score
- FPS counter (top-right), and a `CORRECTED` label confirming the correction is active

Box colour: **green** = tracking OK · **orange** = tracking lost.
