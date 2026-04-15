# ZED + YOLO 3D Object Detection with Perspective Correction

Part of a thesis project on accurate real-time 3D object measurement using a ZED stereo camera.

---

## What This Does

This script detects objects in real time using a ZED stereo camera and a YOLO model, then measures each object's **width, height, and distance** using the camera's depth data.

The main problem it solves: the ZED SDK's 3D bounding boxes get artificially larger when an object is off-center in the frame — not because of bad depth data, but because of how the camera projects 3D space. An object sitting 50 cm to the side at 50 cm depth measured **45% wider** than the same object at the centre. This script corrects that using the viewing angle geometry so measurements stay consistent wherever the object appears in the frame.

---

## Why This Correction Is Needed

The ZED SDK returns axis-aligned bounding boxes. When an object is off-center, the camera sees it at an angle, and the box has to grow to contain it — similar to how a tilted book takes up more shelf space than one sitting flat.

The fix is straightforward geometry:

```
θ_x = atan2(|X|, |Z|)          # how far off-center horizontally
θ_y = atan2(|Y|, |Z|)          # how far off-center vertically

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
pip install opencv-python numpy
```

**Model** — a YOLO model exported to ONNX format, trained on COCO 80 classes.

---

## Installation

```bash
# 1. Install ZED SDK from https://www.stereolabs.com/developers/release/

# 2. Install Python dependencies
pip install opencv-python numpy

# 3. Clone this repo
git clone https://github.com/dudhathardik/object_dimension_measurement.git
cd object_dimension_measurement

# 4. Export your YOLO model to ONNX (if using Ultralytics)
yolo export model=yolo11n.pt format=onnx
```

---

## Usage

```bash
# Basic — live camera feed with overlay
python bounding_box_final_code.py --model path/to/model.onnx

# Adjust confidence threshold
python bounding_box_final_code.py --model path/to/model.onnx --confidence 60.0

# Run without display (e.g. headless server)
python bounding_box_final_code.py --model path/to/model.onnx --no-display

# Save output to video
python bounding_box_final_code.py --model path/to/model.onnx --save-video --output results.avi
```

**While running:** press `q` to quit, `s` to save the current frame as a PNG.

---

## Arguments

| Argument       | Default                | Description                 |
| -------------- | ---------------------- | --------------------------- |
| `--model`      | _(required)_           | Path to YOLO `.onnx` model  |
| `--confidence` | `50.0`                 | Detection threshold (0–100) |
| `--no-display` | off                    | Disable preview window      |
| `--save-video` | off                    | Record output to video      |
| `--output`     | `output_corrected.avi` | Output video filename       |

---

## What You See

Each detected object gets a bounding box overlay showing:

- Class name and tracking ID
- Corrected dimensions + original raw values in brackets
- Distance and 3D position (X, Y, Z) in cm
- Viewing angle and correction factor applied
- Confidence score

Box colour: **green** = object being tracked, **orange** = tracking lost.

Console prints a raw vs. corrected dimension table for every detection, including the percentage change and corrected volume.

---

## Limitations

- Correction assumes objects are roughly face-on to the camera. Heavily rotated objects will still have some error.
- Depth is not corrected — only width and height.
- NEURAL depth mode requires a CUDA GPU. You can switch to `DEPTH_MODE.PERFORMANCE` in the source if no GPU is available, though accuracy will drop.

---

## References

- Hartley, R., & Zisserman, A. (2004). _Multiple View Geometry in Computer Vision_. Cambridge University Press.
- Mousavian et al. (2017). 3D Bounding Box Estimation Using Deep Learning and Geometry. _CVPR_. https://doi.org/10.1109/CVPR.2017.597
- Stereolabs ZED SDK Docs — https://www.stereolabs.com/docs/object-detection/
