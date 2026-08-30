# ZED + YOLO11 Bounding-Box 3D Measurement

Part of a thesis project on accurate real-time 3D object measurement using a ZED stereo camera.
See the [main README](../README.md) for how this compares to the segmentation approach.

---

## What This Does

Detects objects in real time with YOLO11, hands the 2D boxes to the ZED SDK, and reads back each object's **width, height, depth, position and distance** in centimetres — with perspective distortion corrected and every measurement logged to Excel.

The problem it solves: the ZED SDK's 3D bounding boxes get artificially larger when an object is off-centre in the frame — not because of bad depth data, but because of how the camera projects 3D space. An object 50 cm to the side at 50 cm depth measured **45 % wider** than the same object at the centre. This script corrects that using viewing-angle geometry, so measurements stay consistent wherever the object appears.

---

## Architecture

YOLO runs in Python; the ZED SDK does the 3D fitting and tracking.

```
YOLO11 (.pt, ultralytics)
      ↓  2D boxes
sl.CustomBoxObjectData  →  zed.ingest_custom_box_objects()
      ↓
CUSTOM_BOX_OBJECTS  →  SDK tracking + 3D box fitting
      ↓
obj.dimensions, obj.position
      ↓
perspective correction  →  validity gate  →  Excel
```

Running YOLO in Python rather than handing an ONNX file to the SDK means you can swap models freely — any `.pt` checkpoint works without re-exporting — and you see exactly what was detected before the SDK touches it.

Because YOLO has already filtered by confidence, the SDK's own threshold is set to `1` to avoid thresholding twice.

---

## Why This Correction Is Needed

The ZED SDK returns axis-aligned bounding boxes. When an object is off-centre, the camera sees it at an angle and the box has to grow to contain it — similar to how a tilted book takes up more shelf space than one sitting flat.

The fix is straightforward geometry:

```
θx = atan2(|X|, |Z|)          # how far off-centre horizontally
θy = atan2(|Y|, |Z|)          # how far off-centre vertically

corrected_width  = raw_width  × cos(θx)
corrected_height = raw_height × cos(θy)
```

Depth is left uncorrected — it is measured along the optical axis and is not inflated by off-centre position in the same way.

Raw and corrected values are both logged, so the size of the correction is visible in the data rather than hidden inside it.

---

## Measurement Reliability

Two features exist specifically to make the numbers defensible.

**Factory calibration is locked.**

```python
init_params.camera_disable_self_calib = True
```

The ZED normally refines its own calibration at runtime, which means two runs of the same scene can produce slightly different geometry. Disabling it pins the camera to factory calibration so results are reproducible across sessions. The intrinsics in use (`fx`, `fy`, `cx`, `cy`) are printed at startup for the record.

**Implausible dimensions are flagged, not averaged.**

```
MIN_VALID_DIMENSION_M = 0.01     # 1 cm
MAX_VALID_DIMENSION_M = 1.5      # 150 cm
```

When the SDK produces a degenerate 3D fit, the row is marked `NO` in the `Valid Dims` column and drawn on screen as `[BAD]`. The measurement is still recorded — it is never silently dropped — but it is visibly distinguishable, so bad frames can be excluded from analysis instead of quietly shifting the mean.

---

## Requirements

**Hardware**

- ZED X camera
- NVIDIA GPU (required for `NEURAL` depth mode)
- USB 3.0

**Software**

- Python ≥ 3.8
- [ZED SDK ≥ 4.0](https://www.stereolabs.com/developers/release/) — includes `pyzed`
- CUDA ≥ 11.x

```bash
pip install opencv-python numpy ultralytics openpyxl
```

**Model** — any YOLO11 detection checkpoint (`.pt`). Default is `yolo11n.pt`, downloaded automatically on first run. Custom and fine-tuned models work without any change to the pipeline.

---

## Usage

```bash
# Basic — live feed with overlay, Excel logging on
python bounding_box.py --model yolo11n.pt

# Adjust confidence
python bounding_box.py --model yolo11n.pt --confidence 0.6

# Headless run (no window) — useful for long capture sessions
python bounding_box.py --model yolo11n.pt --no-display

# Record video alongside the Excel log
python bounding_box.py --model yolo11n.pt --save-video --output run1.avi

# Autosave Excel every 50 frames instead of 100
python bounding_box.py --model yolo11n.pt --save-every 50
```

**While running:** `q` quits · `s` saves a snapshot PNG

---

## Arguments

| Argument | Default | Description |
|---|---|---|
| `--model` | `yolo11n.pt` | Path to YOLO11 detection model |
| `--confidence` | `0.45` | Detection threshold, **0–1 scale** |
| `--no-display` | off | Run without the preview window |
| `--save-video` | off | Write an annotated `.avi` |
| `--output` | `output.avi` | Video output path |
| `--save-every` | `100` | Autosave Excel every N frames (`0` = only on exit) |

> `--confidence` is on a 0–1 scale here, matching Ultralytics. Passing a value like `50` will accept every detection.

---

## Camera Configuration

| Setting | Value |
|---|---|
| Resolution | HD1080 |
| FPS | 30 |
| Depth mode | `NEURAL` |
| Depth range | 0.2 m – 10.0 m |
| Units | metres (converted to cm on output) |
| Coordinate system | `RIGHT_HANDED_Y_UP` |
| Self-calibration | disabled (factory only) |

---

## Excel Output

Written to `zed_detections_YYYYMMDD_HHMMSS.xlsx`, autosaved during the run.

**One sheet per Track ID** — `ID3_cup`, `ID7_bottle` — so each physical object's measurement history is isolated and directly plottable. 23 columns per row, colour-grouped:

| Group | Columns |
|---|---|
| Session | Timestamp, Frame, Detection # |
| Identity | Track ID, Class Name, Class ID, Confidence, Tracking State |
| Position | Pos X, Pos Y, Pos Z (cm) |
| Distance | Distance (Euclidean), Depth Z (cm) |
| Raw | Raw Width, Raw Height, Raw Depth3D (cm) |
| Corrected | Corr Width, Corr Height (cm) |
| Correction | CF Width, CF Height, View Angle X, View Angle Y |
| Validity | Valid Dims (YES / NO) |

**`Summary – MAE & STD`** — one row per Track ID, with Mean / MAE / STD for Raw Width, Raw Height, Corr Width, Corr Height, Distance and Depth Z:

```
MAE = mean( |xi − mean(x)| )              measurement stability
STD = sqrt( mean( (xi − mean(x))² ) )     spread, outlier-sensitive
```

MAE is the better repeatability figure — a single bad frame moves it far less than it moves STD. Both are reported so they can be compared directly.

**`Session Info`** — start and end time, model, threshold, calibration mode, depth range, frame and detection counts, and every Track ID seen.

---

## What You See

Each detected object is drawn with:

- Track ID and class name, plus `[BAD]` if dimensions failed the validity gate
- Corrected width and height, with raw values in brackets
- Depth, Euclidean distance, and 3D position (X, Y, Z) in cm
- Viewing angles
- Confidence score
- FPS counter (top-right)

Box colour: **green** = tracking OK · **orange** = tracking lost.

---

## References

- Hartley, R., & Zisserman, A. (2004). *Multiple View Geometry in Computer Vision*. Cambridge University Press.
- Mousavian, A., Anguelov, D., Flynn, J., & Košecká, J. (2017). 3D Bounding Box Estimation Using Deep Learning and Geometry. *CVPR*. https://doi.org/10.1109/CVPR.2017.597
- Ultralytics. (2024). *YOLO11*. https://docs.ultralytics.com/models/yolo11/
- Stereolabs ZED SDK Docs — https://www.stereolabs.com/docs/object-detection/
