# ZED + YOLO11 Segmentation-based 3D Object Measurement

Part of a thesis project on accurate real-time 3D object measurement using a ZED stereo camera.

---

## What This Does

This script uses **YOLO11 segmentation masks** combined with the ZED camera's point cloud to measure the real-world **width, height, depth, and distance** of detected objects in centimetres.

The key difference from bounding-box-based detection: instead of using the SDK's axis-aligned 3D box, this approach extracts only the 3D points that fall **inside the object's segmentation mask**. This gives a much tighter and more accurate set of points to measure from, especially for irregularly shaped objects.

On top of that, the same perspective distortion correction is applied — because even with accurate point clouds, objects off-center in the frame still produce inflated axis-aligned measurements without it.

---

## Processing Pipeline

Each detected object goes through 5 steps before a measurement is reported:

```
1. Extract point cloud points inside the segmentation mask
2. Remove invalid / zero-depth points
3. Skip object if fewer than 10 valid points remain
4. Remove depth outliers using MAD filtering
5. Apply perspective distortion correction
```

**Why MAD filtering?** Standard deviation filtering is pulled toward outliers, making it less effective on noisy depth data. MAD (Median Absolute Deviation) is based on the median so outliers don't affect the threshold — it removes bad depth readings without touching the real points.

**Why perspective correction?** Even with clean point data, the axis-aligned bounding box around those points expands when the object is off-center. The correction:

```
θ_x = atan2(|X|, |Z|)
θ_y = atan2(|Y|, |Z|)

corrected_width  = raw_width  × cos(θ_x)
corrected_height = raw_height × cos(θ_y)
```

---

## Requirements

**Hardware**

- ZED 2 or ZED 2i camera
- NVIDIA GPU (required for NEURAL depth mode)
- USB 3.0

**Software**

- Python ≥ 3.8
- [ZED SDK ≥ 4.0](https://www.stereolabs.com/developers/release/) — includes `pyzed`
- CUDA ≥ 11.x

```bash
pip install opencv-python numpy ultralytics
```

**Model** — a YOLO11 segmentation model (`.pt`), trained on COCO 80 classes. Default is `yolo11n-seg.pt`.

You can also use your own custom or fine-tuned model depending on your application. If you only need to detect specific classes, train or fine-tune a YOLO11 model on those classes and point `--model` to that file — no other changes needed in the pipeline.

For example, on a construction site you may only care about detecting workers, objects, and measuring their distances. Train a model for those classes, replace the model file, and the full measurement pipeline works as-is.

---

## Installation

```bash
# 1. Install ZED SDK from https://www.stereolabs.com/developers/release/

# 2. Install Python dependencies
pip install opencv-python numpy ultralytics

# 3. Clone this repo
git clone https://github.com/dudhathardik/object_dimension_measurement.git
cd object_dimension_measurement
```

The default model `yolo11n-seg.pt` will be downloaded automatically by Ultralytics on first run. To use a custom model, pass it with `--model`.

---

## Usage

```bash
# Basic — live camera feed with overlay
python segmentation_final.py

# Use a different model
python segmentation_final.py --model yolo11s-seg.pt

# Adjust confidence threshold
python segmentation_final.py --conf 0.6

# Change camera resolution
python segmentation_final.py --resolution HD720
```

**While running:** press `q` or `ESC` to quit.

---

## Arguments

| Argument       | Default          | Description                                      |
| -------------- | ---------------- | ------------------------------------------------ |
| `--model`      | `yolo11n-seg.pt` | Path to YOLO11 segmentation model                |
| `--conf`       | `0.5`            | Detection confidence threshold (0–1)             |
| `--resolution` | `HD1080`         | ZED resolution: `HD2K`, `HD1080`, `HD720`, `VGA` |

---

## What You See

Each detected object gets a bounding box overlay showing:

- Class name
- Corrected dimensions + raw values in brackets
- Distance and 3D position (X, Y, Z) in cm
- Viewing angle and correction factor
- Confidence score
- FPS counter (top-right corner)

Every 30 frames, the console prints a summary per detection showing raw vs. corrected dimensions and the standard deviation of the last 30 width measurements, useful for checking measurement stability during experiments.

At the end of the session, a summary prints the total measurement count, mean width, and standard deviation across the full run.

---

## Limitations

- Requires at least 10 valid depth points inside the mask to produce a measurement. Very small or distant objects may be skipped.
- Depth is not perspective-corrected, only width and height.
- Correction assumes objects are roughly face-on to the camera. Heavily rotated objects will still have some residual error.
- NEURAL depth mode requires a CUDA GPU. You can change to `DEPTH_MODE.PERFORMANCE` in the source if unavailable, though accuracy will drop.

---

## References

- Hartley, R., & Zisserman, A. (2004). _Multiple View Geometry in Computer Vision_. Cambridge University Press.
- Mousavian et al. (2017). 3D Bounding Box Estimation Using Deep Learning and Geometry. _CVPR_. https://doi.org/10.1109/CVPR.2017.597
- Hampel, F. R. (1974). The influence curve and its role in robust estimation. _Journal of the American Statistical Association_, 69(346), 383–393. MAD filtering theory
- Ultralytics. (2024). _YOLO11_. https://docs.ultralytics.com/models/yolo11/
- Stereolabs ZED SDK Docs — https://www.stereolabs.com/docs/object-detection/
