# ZED + YOLO11 Segmentation-Based 3D Measurement

Part of a thesis project on accurate real-time 3D object measurement using a ZED stereo camera.
See the [main README](../README.md) for how this compares to the bounding-box approach.

---

## What This Does

Uses **YOLO11 segmentation masks** together with the ZED camera's point cloud to measure the real-world **width, height, depth and distance** of detected objects in centimetres, tracking each object across frames and logging every measurement to Excel.

The key difference from bounding-box detection: instead of using the SDK's axis-aligned 3D box, this approach extracts only the 3D points falling **inside the object's segmentation mask**. That gives a much tighter set of points to measure from, especially for irregularly shaped objects.

The same perspective distortion correction is applied on top — because even with accurate point clouds, an off-centre object still produces an inflated axis-aligned measurement without it.

---

## How the Mask Becomes a Measurement

The ZED point cloud is retrieved as an array the same shape as the image, where every pixel holds its real-world `(X, Y, Z)` in metres. The YOLO mask is a boolean array of the same shape. Indexing one by the other yields a point cloud of that object alone:

```python
mask_bool        = mask_resized > 0.5
object_points_3d = point_cloud[mask_bool]     # (N, 3) — only points on the object
```

Background is discarded before a single measurement is taken.

---

## Processing Pipeline

Each detected object goes through five stages before a measurement is reported:

```
1. Extract point cloud points inside the segmentation mask
2. Remove invalid / zero-depth points
3. Skip the object if fewer than 10 valid points remain
4. Remove depth outliers using MAD filtering
5. Apply perspective distortion correction
```

**Why MAD filtering?** Standard-deviation filtering is pulled toward the very outliers it is meant to remove. MAD (Median Absolute Deviation) is built on the median, so outliers do not move the threshold. It is what removes "flying pixels" — the false depth readings stereo cameras produce at object edges — without eroding real points.

```python
mad  = median(|z − median(z)|)
keep = |z − median(z)| ≤ 3 × mad
```

**Why perspective correction?** Even with clean point data, the axis-aligned box around those points expands when the object is off-centre:

```
θx = atan2(|X|, |Z|)
θy = atan2(|Y|, |Z|)

corrected_width  = raw_width  × cos(θx)
corrected_height = raw_height × cos(θy)
```

Raw and corrected values are both logged, so the size of the correction is visible in the data.

---

## Two Distance Measurements

A single "distance to object" is ambiguous — the right answer depends on what the robot is about to do. Both are computed and logged:

| Measurement | How | Use it for |
|---|---|---|
| **Front surface** | median of the closest 5 % of points, by `√(x²+y²+z²)` | **Obstacle avoidance** — how near is the nearest part of the object |
| **Centroid** | Euclidean distance to the object's median point | **Pick & place** — where the robot should actually reach |

Taking the median of the closest 5 %, rather than the single nearest point, keeps the front-surface figure robust against any flying pixel that survived MAD filtering.

---

## Object Tracking

Detection uses `.track()` with a persistent tracker, so each object keeps a stable **Track ID** across frames:

```python
results = yolo_model.track(img, conf=..., tracker=args.tracker, persist=True)
```

This is what makes repeated measurement meaningful — frame 300's cup is identifiably the same cup as frame 1's, so its measurements form a time series rather than a pile of unrelated readings. Both ByteTrack and BoT-SORT are selectable via `--tracker`.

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

**Model** — a YOLO11 segmentation model (`.pt`). Default is `yolo11n-seg.pt`, downloaded automatically by Ultralytics on first run.

Custom and fine-tuned models work without any change to the pipeline. If you only need specific classes, train a YOLO11-seg model on those and point `--model` at it — nothing downstream depends on which classes the model knows. For a construction site where only workers and equipment matter, swap the model file and the full measurement pipeline runs as-is.

---

## Usage

```bash
# Basic — live feed with overlay, Excel logging on
python segmentation.py

# Use a larger model
python segmentation.py --model yolo11s-seg.pt

# Adjust confidence
python segmentation.py --conf 0.6

# Switch tracker
python segmentation.py --tracker botsort.yaml

# Lower resolution for higher frame rate
python segmentation.py --resolution HD720

# Autosave Excel every 50 frames instead of 100
python segmentation.py --save-every 50
```

**While running:** press `q` or `ESC` to quit.

---

## Arguments

| Argument | Default | Description |
|---|---|---|
| `--model` | `yolo11n-seg.pt` | Path to YOLO11 segmentation model |
| `--conf` | `0.5` | Detection confidence threshold (0–1) |
| `--tracker` | `bytetrack.yaml` | Tracker config: `bytetrack.yaml` or `botsort.yaml` |
| `--resolution` | `HD1080` | ZED resolution: `HD2K`, `HD1080`, `HD720`, `VGA` |
| `--save-every` | `100` | Autosave Excel every N frames (`0` = only on exit) |

---

## Camera Configuration

| Setting | Value |
|---|---|
| Resolution | HD1080 (configurable) |
| FPS | 30 |
| Depth mode | `NEURAL` |
| Depth range | 0.3 m – 10.0 m |
| Units | metres (converted to cm on output) |

---

## Excel Output

Written to `detections_YYYYMMDD_HHMMSS.xlsx`, autosaved during the run.

**`Detections`** — one row per detection per frame, 28 colour-grouped columns:

| Group | Columns |
|---|---|
| Session | Timestamp, Frame, Detection # |
| Tracking | Track ID |
| Identity | Class Name, Class ID, Confidence |
| Position | Pos X, Pos Y, Pos Z (cm) |
| Distances | Front Surface Dist, Centroid Dist (cm) |
| Raw | Raw Width, Raw Height, Raw Depth (cm) |
| Corrected | Corr Width, Corr Height, Corr Depth (cm) |
| Correction | CF Width, CF Height |
| Angles | View Angle X, View Angle Y (°) |
| Volume | Volume (cm³) |
| Quality | Num Points (points surviving MAD filtering) |
| BBox | X1, Y1, X2, Y2 (pixels) |

`Num Points` is worth watching — it records how many 3D points the measurement was actually computed from. A row backed by 40 000 points is far more trustworthy than one backed by 40.

**`Summary Stats`** — mean and standard deviation per class for corrected width, height, depth, front-surface distance, centroid distance and confidence.

> Summary rows are grouped by **class**, not Track ID. Two objects of the same class in frame are pooled into one row. The per-row `Track ID` column in `Detections` is available if you need to separate them — a pivot table on that column does it.

**`Session Info`** — start and end time, model, tracker, threshold, resolution, frame and detection counts.

---

## Future Work: Polygon Masks Instead of Raster Masks

The script currently takes the mask as a **raster tensor**:

```python
mask_array   = mask.data[0].cpu().numpy()
mask_resized = cv2.resize(mask_array, target_size, interpolation=cv2.INTER_LINEAR)
mask_bool    = mask_resized > 0.5
```

`masks.data` is kept at the model's **internal input shape** (e.g. 640 × 640) and still contains the letterbox padding YOLO adds to make the image square. Resizing it straight to the camera resolution therefore stretches it, and the mask does not land exactly on the object — which matters here, because the mask is what selects the 3D points the measurement is computed from.

Ultralytics also exposes the mask as **polygon contours** through `masks.xy`, and those points are **already mapped back to the original image dimensions**. The scaling and the padding are handled for you:

```python
# Raster — internal model shape, padding included
mask = results[0].masks.data       # (N, 640, 640) tensor

# Polygon — already in original image coordinates
polys = results[0].masks.xy        # list of (M, 2) point arrays
```

Two reasons this is worth moving to:

- **The mask lands on the object exactly.** No manual rescaling step, no padding to account for, so no opportunity for the mask to drift off the object and pull background points into the measurement.
- **It can be checked visually while testing.** The polygon can be drawn straight onto the camera image, so mask alignment is verifiable by eye during a live run — rather than surfacing later as a measurement error with no obvious cause.

The measurement step needs a per-pixel boolean grid to index the point cloud (`point_cloud[mask_bool]`), so the polygon would first be filled into one — for example with `cv2.fillPoly` — before points are selected. The rest of the pipeline, MAD filtering onward, is unchanged.

Making this change and comparing the resulting measurements against the current raster path is **future work**.

---

## What You See

Each detected object is drawn with:

- Track ID and class name
- Corrected width and height, with raw values in brackets
- Depth
- Front-surface distance, labelled `[Obstacle]`
- Centroid distance, labelled `[Pick&Place]`
- 3D position (X, Y, Z) in cm
- Viewing angles
- Confidence score
- FPS counter (top-right)
