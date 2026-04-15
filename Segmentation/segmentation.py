#!/usr/bin/env python3
"""
ZED + YOLO Segmentation-based 3D Object Measurement
with Perspective Distortion Correction

Uses YOLO segmentation masks to extract point cloud subsets per object,
then applies a series of filters to get accurate 3D dimensions.

Processing pipeline:
    1. Extract points within segmentation mask
    2. Remove invalid / zero-depth points
    3. Require a minimum of 10 valid points
    4. Remove depth outliers using MAD filtering
    5. Apply perspective distortion correction for off-center objects
"""

import pyzed.sl as sl
from ultralytics import YOLO
import cv2
import numpy as np
import argparse
import time
from typing import Tuple

COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
    'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
    'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant',
    'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors',
    'teddy bear', 'hair drier', 'toothbrush'
]


def correct_perspective_distortion(dimensions: dict, position: Tuple[float, float, float]) -> dict:
    """
    Correct for the apparent inflation of axis-aligned bounding boxes
    when an object is viewed off-center.

    Axis-aligned boxes must be large enough to contain the object at whatever
    angle the camera views it. The further off-center the object, the larger
    the box relative to the object's true size.

    Correction:
        theta_x = atan2(|X|, |Z|)   horizontal viewing angle
        theta_y = atan2(|Y|, |Z|)   vertical viewing angle

        corrected_width  = measured_width  * cos(theta_x)
        corrected_height = measured_height * cos(theta_y)

    Example: object at X=50cm, Z=50cm gives theta_x=45°
        Measured width: 10.50cm
        Corrected: 10.50 * cos(45°) = 7.42cm  (matches center measurement)

    Args:
        dimensions: dict with 'width', 'height', 'depth' (meters)
        position: (x, y, z) object centroid in camera frame (meters)

    Returns:
        dict with raw measurements, corrected measurements, and correction metadata
    """
    x, y, z = position

    theta_x = np.arctan2(abs(x), abs(z))
    theta_y = np.arctan2(abs(y), abs(z))

    correction_factor_width = np.cos(theta_x)
    correction_factor_height = np.cos(theta_y)

    raw_width = dimensions['width']
    raw_height = dimensions['height']
    raw_depth = dimensions['depth']

    corrected_width = raw_width * correction_factor_width
    corrected_height = raw_height * correction_factor_height
    corrected_depth = raw_depth  # depth is not significantly affected by lateral offset

    return {
        'raw_width': raw_width,
        'raw_height': raw_height,
        'raw_depth': raw_depth,
        'width': corrected_width,
        'height': corrected_height,
        'depth': corrected_depth,
        'correction_factor_width': correction_factor_width,
        'correction_factor_height': correction_factor_height,
        'viewing_angle_x_deg': np.degrees(theta_x),
        'viewing_angle_y_deg': np.degrees(theta_y),
        'volume': corrected_width * corrected_height * corrected_depth
    }


def mad_filter_depth_points(points: np.ndarray, k: float = 3.0) -> np.ndarray:
    """
    Remove depth outliers using Median Absolute Deviation (MAD).

    More robust than standard deviation filtering for point clouds
    because it's not affected by the outliers themselves.

    Args:
        points: Nx3 array of (x, y, z) points
        k: Rejection threshold in MAD units (default 3.0)

    Returns:
        Filtered Nx3 array with outliers removed
    """
    if len(points) == 0:
        return points

    z = points[:, 2]
    median_z = np.median(z)
    mad = np.median(np.abs(z - median_z))

    if mad == 0:
        return points

    mask = np.abs(z - median_z) <= (k * mad)
    return points[mask]


def calculate_3d_dimensions(points: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Compute axis-aligned bounding box dimensions and median depth.

    Args:
        points: Nx3 array of (x, y, z) points

    Returns:
        Tuple of (width, height, depth, distance) in meters
    """
    if len(points) == 0:
        return 0.0, 0.0, 0.0, 0.0

    x_min, y_min, z_min = points.min(axis=0)
    x_max, y_max, z_max = points.max(axis=0)

    width = x_max - x_min
    height = y_max - y_min
    depth = z_max - z_min
    distance = np.median(points[:, 2])

    return width, height, depth, distance


def process_segmentation_masks(
    masks: 'ultralytics.engine.results.Masks',
    boxes: 'ultralytics.engine.results.Boxes',
    point_cloud: np.ndarray,
    target_size: Tuple[int, int]
) -> list:
    """
    Run the full measurement pipeline on YOLO segmentation results.

    For each detected object:
        1. Resize the mask to match the point cloud resolution
        2. Extract points inside the mask
        3. Drop invalid / zero-depth points
        4. Skip objects with fewer than 10 valid points
        5. Remove depth outliers via MAD filtering
        6. Compute raw dimensions, then apply perspective correction

    Args:
        masks: YOLO segmentation masks
        boxes: YOLO bounding boxes
        point_cloud: HxWx3 array of (x, y, z) values from ZED
        target_size: (width, height) matching point cloud resolution

    Returns:
        List of detection dicts with corrected 3D measurements
    """
    detections = []

    for i, (box, mask) in enumerate(zip(boxes, masks)):
        try:
            mask_array = mask.data[0].cpu().numpy()

            mask_resized = cv2.resize(
                mask_array,
                target_size,
                interpolation=cv2.INTER_LINEAR
            )
            mask_bool = mask_resized > 0.5

            object_points_3d = point_cloud[mask_bool]

            # Drop invalid depth points
            valid_mask = (object_points_3d[:, 2] > 0) & ~np.isnan(object_points_3d[:, 2])
            valid_points = object_points_3d[valid_mask]

            if len(valid_points) < 10:
                continue

            filtered_points = mad_filter_depth_points(valid_points, k=3.0)

            if len(filtered_points) < 5:
                continue

            width, height, depth, distance = calculate_3d_dimensions(filtered_points)

            pos_x = np.median(filtered_points[:, 0])
            pos_y = np.median(filtered_points[:, 1])
            pos_z = np.median(filtered_points[:, 2])
            position = (pos_x, pos_y, pos_z)

            raw_dimensions = {'width': width, 'height': height, 'depth': depth}
            corrected_dimensions = correct_perspective_distortion(raw_dimensions, position)

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = COCO_CLASSES[class_id] if class_id < len(COCO_CLASSES) else f"class_{class_id}"

            detections.append({
                'class_id': class_id,
                'class_name': class_name,
                'confidence': confidence,
                'dimensions': corrected_dimensions,
                'distance': distance,
                'position': position,
                'num_points': len(filtered_points),
                'bbox': box.xyxy[0].cpu().numpy()
            })

        except Exception as e:
            print(f"Error processing detection {i}: {e}")
            continue

    return detections


def draw_detections(image: np.ndarray, detections: list, fps: float = 0.0) -> np.ndarray:
    """
    Draw bounding boxes and measurement overlays onto the image.

    Args:
        image: BGR image array
        detections: List of detection dicts from process_segmentation_masks()
        fps: Current frame rate for display

    Returns:
        Annotated image
    """
    img_display = image.copy()

    for det in detections:
        x1, y1, x2, y2 = det['bbox'].astype(int)
        cv2.rectangle(img_display, (x1, y1), (x2, y2), (0, 255, 0), 2)

        dims = det['dimensions']
        pos = det['position']

        texts = [
            f"ID: {det['class_name']}",
            f"Width: {dims['width']*100:.3f}cm (raw:{dims['raw_width']*100:.3f})",
            f"Height: {dims['height']*100:.3f}cm (raw:{dims['raw_height']*100:.3f})",
            f"Depth: {dims['depth']*100:.3f}cm",
            f"Distance: {det['distance']*100:.3f}cm",
            f"Pos: X:{pos[0]*100:.3f} Y:{pos[1]*100:.3f} Z:{pos[2]*100:.3f}cm",
            f"View: {dims['viewing_angle_x_deg']:.1f}° / {dims['viewing_angle_y_deg']:.1f}°",
            f"Conf: {det['confidence']*100:.1f}%"
        ]

        y_offset = y1 - 10
        for i, text in enumerate(texts):
            y_pos = y_offset - (i * 20)
            if y_pos < 20:
                y_pos = y1 + 20 + (i * 20)

            (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(img_display,
                          (x1, y_pos - text_height - 2),
                          (x1 + text_width + 4, y_pos + 2),
                          (0, 0, 0), -1)
            cv2.putText(img_display, text, (x1 + 2, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

    if fps > 0:
        fps_text = f"FPS: {fps:.1f}"
        (text_width, text_height), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
        x_pos = img_display.shape[1] - text_width - 20
        y_pos = 40
        cv2.rectangle(img_display,
                      (x_pos - 5, y_pos - text_height - 5),
                      (x_pos + text_width + 5, y_pos + 5),
                      (0, 0, 0), -1)
        cv2.putText(img_display, fps_text, (x_pos, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    return img_display


def main():
    parser = argparse.ArgumentParser(
        description='ZED + YOLO segmentation-based 3D measurement with perspective correction'
    )
    parser.add_argument('--model', type=str, default='yolo11n-seg.pt',
                        help='Path to YOLO segmentation model')
    parser.add_argument('--conf', type=float, default=0.5,
                        help='Confidence threshold')
    parser.add_argument('--resolution', type=str, default='HD1080',
                        choices=['HD2K', 'HD1080', 'HD720', 'VGA'],
                        help='ZED camera resolution')
    args = parser.parse_args()

    yolo_model = YOLO(args.model)

    print("Initializing ZED camera...")
    zed = sl.Camera()

    init_params = sl.InitParameters()
    init_params.camera_resolution = getattr(sl.RESOLUTION, args.resolution)
    init_params.camera_fps = 30
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL
    init_params.coordinate_units = sl.UNIT.METER
    init_params.depth_minimum_distance = 0.3
    init_params.depth_maximum_distance = 10.0

    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"Failed to open ZED camera: {err}")
        return

    camera_info = zed.get_camera_information()
    print(f"ZED camera opened: {camera_info.camera_model}")
    print("Perspective distortion correction: enabled")
    print("\nPress 'q' or ESC to quit\n")

    image = sl.Mat()
    point_cloud = sl.Mat()
    runtime_params = sl.RuntimeParameters()

    frame_count = 0
    fps = 0.0
    frame_times = []
    max_history = 30
    measurement_history = []

    try:
        while True:
            frame_start = time.time()

            if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
                zed.retrieve_image(image, sl.VIEW.LEFT)
                img_np = image.get_data()[:, :, :3]

                zed.retrieve_measure(point_cloud, sl.MEASURE.XYZRGBA)
                pc_np = point_cloud.get_data()
                pc_xyz = pc_np[:, :, :3]

                results = yolo_model(img_np, conf=args.conf, verbose=False)

                detections = []
                for result in results:
                    boxes = result.boxes
                    masks = result.masks

                    if masks is not None and len(masks) > 0:
                        target_size = (pc_xyz.shape[1], pc_xyz.shape[0])
                        detections = process_segmentation_masks(
                            masks, boxes, pc_xyz, target_size
                        )

                frame_time = time.time() - frame_start
                frame_times.append(frame_time)

                if len(frame_times) > max_history:
                    frame_times.pop(0)

                if frame_times:
                    avg_time = sum(frame_times) / len(frame_times)
                    fps = 1.0 / avg_time if avg_time > 0 else 0.0

                for det in detections:
                    measurement_history.append({
                        'frame': frame_count,
                        'width': det['dimensions']['width'] * 100
                    })

                # Print a summary every 30 frames
                if frame_count % 30 == 0 and detections:
                    print(f"\nFrame {frame_count}:")
                    for det in detections:
                        dims = det['dimensions']
                        pos = det['position']
                        print(f"  {det['class_name']}:")
                        print(f"    Position: X={pos[0]*100:.1f}cm Y={pos[1]*100:.1f}cm Z={pos[2]*100:.1f}cm")
                        print(f"    View angle: {dims['viewing_angle_x_deg']:.1f}° / {dims['viewing_angle_y_deg']:.1f}°")
                        print(f"    Raw:       W={dims['raw_width']*100:.2f}cm H={dims['raw_height']*100:.2f}cm")
                        print(f"    Corrected: W={dims['width']*100:.2f}cm H={dims['height']*100:.2f}cm")
                        print(f"    Correction factor: {dims['correction_factor_width']:.4f}")

                    if len(measurement_history) > 10:
                        widths = [m['width'] for m in measurement_history[-30:]]
                        print(f"  Last 30 width measurements: std={np.std(widths):.3f}cm")

                img_display = draw_detections(img_np, detections, fps)
                cv2.imshow('ZED YOLO Segmentation 3D Measurement', img_display)

                key = cv2.waitKey(1)
                if key == ord('q') or key == 27:
                    break

                frame_count += 1

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        if measurement_history:
            widths = [m['width'] for m in measurement_history]
            print("\n" + "="*60)
            print("Session summary")
            print("="*60)
            print(f"Total measurements: {len(measurement_history)}")
            print(f"Width — mean: {np.mean(widths):.2f}cm, std: {np.std(widths):.3f}cm")
            print("="*60)

        cv2.destroyAllWindows()
        zed.close()
        print("Camera closed")


if __name__ == "__main__":
    main()