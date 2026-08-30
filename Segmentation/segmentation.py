import pyzed.sl as sl
from ultralytics import YOLO
import cv2
import numpy as np
import argparse
import time
from typing import Tuple
from datetime import datetime
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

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

# ─────────────────────────────────────────────
# Excel logger
# ─────────────────────────────────────────────

EXCEL_COLUMNS = [
    # Session info
    ("Timestamp",                 "A"),
    ("Frame",                     "B"),
    ("Detection #",               "C"),
    # Tracking
    ("Track ID",                  "D"),
    # Object identity
    ("Class Name",                "E"),
    ("Class ID",                  "F"),
    ("Confidence (%)",            "G"),
    # Position (cm)
    ("Pos X (cm)",                "H"),
    ("Pos Y (cm)",                "I"),
    ("Pos Z (cm)",                "J"),
    # Distances (cm)
    ("Front Surface Dist (cm)",   "K"),   # obstacle avoidance – nearest surface Euclidean
    ("Centroid Dist (cm)",        "L"),   # pick & place – centroid Euclidean
    # Raw dimensions (cm)
    ("Raw Width (cm)",            "M"),
    ("Raw Height (cm)",           "N"),
    ("Raw Depth (cm)",            "O"),
    # Corrected dimensions (cm)
    ("Corr Width (cm)",           "P"),
    ("Corr Height (cm)",          "Q"),
    ("Corr Depth (cm)",           "R"),
    # Correction factors
    ("CF Width",                  "S"),
    ("CF Height",                 "T"),
    # Viewing angles
    ("View Angle X (°)",          "U"),
    ("View Angle Y (°)",          "V"),
    # Volume
    ("Volume (cm³)",              "W"),
    # Points used
    ("Num Points",                "X"),
    # Bounding box pixels
    ("BBox X1",                   "Y"),
    ("BBox Y1",                   "Z"),
    ("BBox X2",                   "AA"),
    ("BBox Y2",                   "AB"),
]

COL_NAMES   = [c[0] for c in EXCEL_COLUMNS]
COL_LETTERS = [c[1] for c in EXCEL_COLUMNS]

# Colour palette
HEADER_BG    = "1F3864"
HEADER_FG    = "FFFFFF"
GROUP_COLORS = {
    "session":    "D9E1F2",
    "tracking":   "C9DAF8",   # light blue for Track ID
    "identity":   "E2EFDA",
    "position":   "FFF2CC",
    "distances":  "FCE4D6",
    "raw":        "F4CCCC",
    "corrected":  "D0E4F7",
    "correction": "EAD1DC",
    "angles":     "D9EAD3",
    "volume":     "FFF2CC",
    "points":     "F3F3F3",
    "bbox":       "F3F3F3",
}

# Map each column index (0-based) to its group key
COL_GROUPS = (
    ["session"]    * 3 +   # A–C
    ["tracking"]   * 1 +   # D  ← Track ID
    ["identity"]   * 3 +   # E–G
    ["position"]   * 3 +   # H–J
    ["distances"]  * 2 +   # K–L  (front-surface + centroid)
    ["raw"]        * 3 +   # M–O
    ["corrected"]  * 3 +   # P–R
    ["correction"] * 2 +   # S–T
    ["angles"]     * 2 +   # U–V
    ["volume"]     * 1 +   # W
    ["points"]     * 1 +   # X
    ["bbox"]       * 4     # Y–AB
)

thin   = Side(border_style="thin", color="AAAAAA")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)


def _make_header_cell(ws, col_letter: str, col_name: str, group: str):
    cell = ws[f"{col_letter}1"]
    cell.value     = col_name
    cell.font      = Font(name="Arial", bold=True, color=HEADER_FG, size=10)
    cell.fill      = PatternFill("solid", start_color=HEADER_BG)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border    = BORDER


def _make_subheader_cell(ws, col_letter: str, group: str):
    cell        = ws[f"{col_letter}2"]
    cell.fill   = PatternFill("solid", start_color=GROUP_COLORS[group])
    cell.border = BORDER


def init_excel_workbook():
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Detections"
    ws.row_dimensions[1].height = 40
    ws.row_dimensions[2].height = 6   # thin colour band

    for (name, letter), group in zip(EXCEL_COLUMNS, COL_GROUPS):
        _make_header_cell(ws, letter, name, group)
        _make_subheader_cell(ws, letter, group)

    widths = {
        "A": 22, "B": 8,  "C": 10,
        "D": 10,                            # Track ID
        "E": 14, "F": 9,  "G": 13,
        "H": 11, "I": 11, "J": 11,
        "K": 20, "L": 18,                   # Front Surface Dist / Centroid Dist
        "M": 13, "N": 14, "O": 13,
        "P": 14, "Q": 15, "R": 14,
        "S": 10, "T": 11,
        "U": 14, "V": 14,
        "W": 13,
        "X": 11,
        "Y": 9, "Z": 9, "AA": 9, "AB": 9,
    }
    for col, w in widths.items():
        ws.column_dimensions[col].width = w

    ws.freeze_panes = "A3"
    return wb, ws


def append_detections_to_sheet(ws, frame_count: int, detections: list, timestamp: str):
    for det_idx, det in enumerate(detections):
        dims = det['dimensions']
        pos  = det['position']
        bbox = det['bbox'].astype(int)

        group_fills = {g: PatternFill("solid", start_color=c) for g, c in GROUP_COLORS.items()}

        row = [
            timestamp,                                            # A
            frame_count,                                          # B
            det_idx + 1,                                          # C
            det['track_id'],                                      # D – Track ID
            det['class_name'],                                    # E
            det['class_id'],                                      # F
            round(det['confidence'] * 100, 2),                   # G
            round(pos[0] * 100, 4),                              # H
            round(pos[1] * 100, 4),                              # I
            round(pos[2] * 100, 4),                              # J
            round(det['front_surface_dist'] * 100, 4),           # K – obstacle avoidance
            round(det['centroid_dist'] * 100, 4),                # L – pick & place
            round(dims['raw_width']  * 100, 4),                  # M
            round(dims['raw_height'] * 100, 4),                  # N
            round(dims['raw_depth']  * 100, 4),                  # O
            round(dims['width']  * 100, 4),                      # P
            round(dims['height'] * 100, 4),                      # Q
            round(dims['depth']  * 100, 4),                      # R
            round(dims['correction_factor_width'],  6),          # S
            round(dims['correction_factor_height'], 6),          # T
            round(dims['viewing_angle_x_deg'], 4),               # U
            round(dims['viewing_angle_y_deg'], 4),               # V
            round(dims['volume'] * 1_000_000, 4),                # W – m³ → cm³
            det['num_points'],                                    # X
            int(bbox[0]),                                         # Y
            int(bbox[1]),                                         # Z
            int(bbox[2]),                                         # AA
            int(bbox[3]),                                         # AB
        ]

        excel_row = ws.max_row + 1
        for col_idx, (value, group) in enumerate(zip(row, COL_GROUPS)):
            cell           = ws.cell(row=excel_row, column=col_idx + 1, value=value)
            cell.font      = Font(name="Arial", size=9)
            cell.fill      = group_fills[group]
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border    = BORDER


def add_summary_sheet(wb, all_records: list):
    """Adds a Stats sheet with per-class summary statistics."""
    if not all_records:
        return

    ws = wb.create_sheet("Summary Stats")
    ws.column_dimensions["A"].width = 16
    for col in ["B","C","D","E","F","G","H","I","J","K","L","M"]:
        ws.column_dimensions[col].width = 18

    headers = [
        "Class", "Count",
        "Mean Corr W (cm)",        "Std Corr W (cm)",
        "Mean Corr H (cm)",        "Std Corr H (cm)",
        "Mean Corr D (cm)",        "Std Corr D (cm)",
        "Mean Front Surf Dist (cm)", "Std Front Surf Dist (cm)",   # obstacle avoidance
        "Mean Centroid Dist (cm)",   "Std Centroid Dist (cm)",     # pick & place
        "Mean Confidence (%)",
    ]
    for col_idx, h in enumerate(headers, 1):
        cell           = ws.cell(row=1, column=col_idx, value=h)
        cell.font      = Font(name="Arial", bold=True, color="FFFFFF", size=10)
        cell.fill      = PatternFill("solid", start_color=HEADER_BG)
        cell.alignment = Alignment(horizontal="center")
        cell.border    = BORDER

    from collections import defaultdict
    groups = defaultdict(list)
    for r in all_records:
        groups[r['class_name']].append(r)

    for row_idx, (cls, recs) in enumerate(sorted(groups.items()), 2):
        corr_w     = [r['corr_width']         for r in recs]
        corr_h     = [r['corr_height']        for r in recs]
        corr_d     = [r['corr_depth']         for r in recs]
        front_surf = [r['front_surface_dist'] for r in recs]
        centroid   = [r['centroid_dist']      for r in recs]
        conf       = [r['confidence']         for r in recs]

        row_data = [
            cls,
            len(recs),
            round(np.mean(corr_w),     3), round(np.std(corr_w),     3),
            round(np.mean(corr_h),     3), round(np.std(corr_h),     3),
            round(np.mean(corr_d),     3), round(np.std(corr_d),     3),
            round(np.mean(front_surf), 3), round(np.std(front_surf), 3),
            round(np.mean(centroid),   3), round(np.std(centroid),   3),
            round(np.mean(conf),       2),
        ]
        alt_fill = "EEF2FF" if row_idx % 2 == 0 else "FFFFFF"
        for col_idx, val in enumerate(row_data, 1):
            cell           = ws.cell(row=row_idx, column=col_idx, value=val)
            cell.font      = Font(name="Arial", size=9)
            cell.fill      = PatternFill("solid", start_color=alt_fill)
            cell.alignment = Alignment(horizontal="center")
            cell.border    = BORDER

    ws.freeze_panes = "A2"


# ─────────────────────────────────────────────
# Core detection logic
# ─────────────────────────────────────────────

def correct_perspective_distortion(dimensions: dict, position: Tuple[float, float, float]) -> dict:
    x, y, z = position
    theta_x = np.arctan2(abs(x), abs(z))
    theta_y = np.arctan2(abs(y), abs(z))
    correction_factor_width  = np.cos(theta_x)
    correction_factor_height = np.cos(theta_y)
    raw_width  = dimensions['width']
    raw_height = dimensions['height']
    raw_depth  = dimensions['depth']
    corrected_width  = raw_width  * correction_factor_width
    corrected_height = raw_height * correction_factor_height
    corrected_depth  = raw_depth
    return {
        'raw_width':  raw_width,  'raw_height': raw_height, 'raw_depth': raw_depth,
        'width':  corrected_width, 'height': corrected_height, 'depth': corrected_depth,
        'correction_factor_width':  correction_factor_width,
        'correction_factor_height': correction_factor_height,
        'viewing_angle_x_deg': np.degrees(theta_x),
        'viewing_angle_y_deg': np.degrees(theta_y),
        'volume': corrected_width * corrected_height * corrected_depth,
    }


def mad_filter_depth_points(points: np.ndarray, k: float = 3.0) -> np.ndarray:
    if len(points) == 0:
        return points
    z        = points[:, 2]
    median_z = np.median(z)
    mad      = np.median(np.abs(z - median_z))
    if mad == 0:
        return points
    return points[np.abs(z - median_z) <= (k * mad)]


def calculate_3d_dimensions(points: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Returns: width, height, depth, front_surface_dist

    front_surface_dist — Euclidean distance (sqrt(x²+y²+z²)) to the nearest
    surface of the object, computed as the median of the closest 5% of points.
    Use this for obstacle avoidance: it tells you how close the nearest part
    of the object is to the camera lens.
    """
    if len(points) == 0:
        return 0.0, 0.0, 0.0, 0.0

    x_min, y_min, z_min = points.min(axis=0)
    x_max, y_max, z_max = points.max(axis=0)

    width  = x_max - x_min
    height = y_max - y_min
    depth  = z_max - z_min

    # True physical distance from camera to every point in the mask
    euclidean_dists = np.sqrt(
        points[:, 0]**2 + points[:, 1]**2 + points[:, 2]**2
    )

    # Front surface = median of closest 5% (robust against flying pixels)
    n_front            = max(int(len(euclidean_dists) * 0.05), 5)
    front_dists        = np.partition(euclidean_dists, n_front)[:n_front]
    front_surface_dist = float(np.median(front_dists))

    return width, height, depth, front_surface_dist


def process_segmentation_masks_complete(masks, boxes, point_cloud, target_size):
    detections = []
    for i, (box, mask) in enumerate(zip(boxes, masks)):
        try:
            mask_array   = mask.data[0].cpu().numpy()
            mask_resized = cv2.resize(mask_array, target_size, interpolation=cv2.INTER_LINEAR)
            mask_bool    = mask_resized > 0.5

            object_points_3d = point_cloud[mask_bool]
            valid_mask   = (object_points_3d[:, 2] > 0) & ~np.isnan(object_points_3d[:, 2])
            valid_points = object_points_3d[valid_mask]
            if len(valid_points) < 10:
                continue

            filtered_points = mad_filter_depth_points(valid_points, k=3.0)
            if len(filtered_points) < 5:
                continue

            width, height, depth, front_surface_dist = calculate_3d_dimensions(filtered_points)

            # Centroid position (median of each axis → robust to outliers)
            pos_x = float(np.median(filtered_points[:, 0]))
            pos_y = float(np.median(filtered_points[:, 1]))
            pos_z = float(np.median(filtered_points[:, 2]))
            position = (pos_x, pos_y, pos_z)

            # Centroid Euclidean distance → distance to object centre
            # Use for pick & place: the robot must reach the object's centre
            centroid_dist = float(np.sqrt(pos_x**2 + pos_y**2 + pos_z**2))

            corrected_dimensions = correct_perspective_distortion(
                {'width': width, 'height': height, 'depth': depth}, position
            )

            class_id   = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = COCO_CLASSES[class_id] if class_id < len(COCO_CLASSES) else f"class_{class_id}"

            # Track ID from YOLO tracker; -1 when tracker not active
            track_id = int(box.id[0]) if (box.id is not None) else -1

            detections.append({
                'class_id':           class_id,
                'class_name':         class_name,
                'confidence':         confidence,
                'track_id':           track_id,
                'dimensions':         corrected_dimensions,
                'front_surface_dist': front_surface_dist,   # obstacle avoidance
                'centroid_dist':      centroid_dist,         # pick & place
                'position':           position,
                'num_points':         len(filtered_points),
                'bbox':               box.xyxy[0].cpu().numpy(),
            })

        except Exception as e:
            print(f"Error processing detection {i}: {e}")
    return detections


def draw_detections(image: np.ndarray, detections: list, fps: float = 0.0) -> np.ndarray:
    img_display = image.copy()

    for det in detections:
        x1, y1, x2, y2 = det['bbox'].astype(int)
        cv2.rectangle(img_display, (x1, y1), (x2, y2), (0, 255, 0), 2)
        dims = det['dimensions']
        pos  = det['position']

        track_id = det.get('track_id', -1)
        texts = [
            f"Track ID: {track_id}" if track_id != -1 else "Track ID: --",
            f"ID: {det['class_name']}  Conf:{det['confidence']*100:.1f}%",
            f"Width:  {dims['width']*100:.3f}cm (raw:{dims['raw_width']*100:.3f})",
            f"Height: {dims['height']*100:.3f}cm (raw:{dims['raw_height']*100:.3f})",
            f"Depth:  {dims['depth']*100:.3f}cm",
            f"[Obstacle] Front Surface: {det['front_surface_dist']*100:.3f}cm",
            f"[Pick&Place] Centroid:    {det['centroid_dist']*100:.3f}cm",
            f"Pos: X:{pos[0]*100:.3f} Y:{pos[1]*100:.3f} Z:{pos[2]*100:.3f}cm",
            f"View: {dims['viewing_angle_x_deg']:.1f}° / {dims['viewing_angle_y_deg']:.1f}°",
        ]

        y_offset = y1 - 10
        for idx, text in enumerate(texts):
            y_pos = y_offset - (idx * 20)
            if y_pos < 20:
                y_pos = y1 + 20 + (idx * 20)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(img_display, (x1, y_pos - th - 2), (x1 + tw + 4, y_pos + 2), (0, 0, 0), -1)
            cv2.putText(img_display, text, (x1 + 2, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

    if fps > 0:
        fps_text = f"FPS: {fps:.1f}"
        (tw, th), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
        x_pos = img_display.shape[1] - tw - 20
        cv2.rectangle(img_display, (x_pos - 5, 35 - th - 5), (x_pos + tw + 5, 45), (0, 0, 0), -1)
        cv2.putText(img_display, fps_text, (x_pos, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(img_display, "STEP 6: COMPLETE (TRACKING + DUAL DISTANCE)",
                (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return img_display


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Step 6: Tracking + Dual Distance + Excel Export')
    parser.add_argument('--model',      type=str,   default='yolo11n-seg.pt')
    parser.add_argument('--conf',       type=float, default=0.5)
    parser.add_argument('--tracker',    type=str,   default='bytetrack.yaml',
                        choices=['bytetrack.yaml', 'botsort.yaml'],
                        help='Tracker config file')
    parser.add_argument('--resolution', type=str,   default='HD1080',
                        choices=['HD2K', 'HD1080', 'HD720', 'VGA'])
    parser.add_argument('--save-every', type=int,   default=100,
                        help='Auto-save Excel every N frames (0 = only on exit)')
    args = parser.parse_args()

    yolo_model = YOLO(args.model)

    print("Initializing ZED camera...")
    zed         = sl.Camera()
    init_params = sl.InitParameters()
    init_params.camera_resolution       = getattr(sl.RESOLUTION, args.resolution)
    init_params.camera_fps              = 30
    init_params.depth_mode              = sl.DEPTH_MODE.NEURAL
    init_params.coordinate_units        = sl.UNIT.METER
    init_params.depth_minimum_distance  = 0.3
    init_params.depth_maximum_distance  = 10.0

    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"Failed to open ZED camera: {err}")
        return

    camera_info = zed.get_camera_information()
    print(f"ZED Camera opened: {camera_info.camera_model}")
    print(f"✓ Tracker: {args.tracker}")
    print("✓ Perspective distortion correction: ENABLED")
    print("✓ Front surface distance (obstacle avoidance): ENABLED")
    print("✓ Centroid Euclidean distance (pick & place): ENABLED")
    print("✓ Excel logging: ENABLED")

    session_start  = datetime.now()
    excel_filename = f"detections_{session_start.strftime('%Y%m%d_%H%M%S')}.xlsx"
    wb, ws         = init_excel_workbook()
    all_records    = []

    image          = sl.Mat()
    point_cloud    = sl.Mat()
    runtime_params = sl.RuntimeParameters()

    print(f"\nOutput file: {excel_filename}")
    print("Starting detection... Press 'q' to quit\n")

    frame_count         = 0
    fps                 = 0.0
    frame_times         = []
    measurement_history = []

    try:
        while True:
            frame_start = time.time()

            if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
                zed.retrieve_image(image, sl.VIEW.LEFT)
                img_np = image.get_data()[:, :, :3]

                zed.retrieve_measure(point_cloud, sl.MEASURE.XYZRGBA)
                pc_np  = point_cloud.get_data()
                pc_xyz = pc_np[:, :, :3]

                # Use .track() for persistent object tracking across frames
                results = yolo_model.track(
                    img_np,
                    conf=args.conf,
                    tracker=args.tracker,
                    persist=True,
                    verbose=False
                )

                detections = []
                for result in results:
                    if result.masks is not None and len(result.masks) > 0:
                        target_size = (pc_xyz.shape[1], pc_xyz.shape[0])
                        detections  = process_segmentation_masks_complete(
                            result.masks, result.boxes, pc_xyz, target_size
                        )

                # ── Log to Excel ──────────────────────────────────────────
                ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
                if detections:
                    append_detections_to_sheet(ws, frame_count, detections, ts)

                    for det in detections:
                        dims = det['dimensions']
                        all_records.append({
                            'class_name':        det['class_name'],
                            'corr_width':        dims['width']  * 100,
                            'corr_height':       dims['height'] * 100,
                            'corr_depth':        dims['depth']  * 100,
                            'front_surface_dist': det['front_surface_dist'] * 100,
                            'centroid_dist':      det['centroid_dist'] * 100,
                            'confidence':         det['confidence'] * 100,
                        })

                # Auto-save
                if args.save_every > 0 and frame_count > 0 and frame_count % args.save_every == 0:
                    wb.save(excel_filename)
                    print(f"  [Excel] Auto-saved at frame {frame_count} → {excel_filename}")

                frame_end = time.time()
                frame_times.append(frame_end - frame_start)
                if len(frame_times) > 30:
                    frame_times.pop(0)
                fps = 1.0 / (sum(frame_times) / len(frame_times)) if frame_times else 0.0

                for det in detections:
                    measurement_history.append({
                        'frame': frame_count,
                        'width': det['dimensions']['width'] * 100
                    })

                if frame_count % 30 == 0 and detections:
                    print(f"\n✓ Frame {frame_count}:")
                    for det in detections:
                        dims = det['dimensions']
                        print(f"  [{det['track_id']}] {det['class_name']}: "
                              f"W={dims['width']*100:.2f}cm  "
                              f"FrontSurf={det['front_surface_dist']*100:.2f}cm  "
                              f"Centroid={det['centroid_dist']*100:.2f}cm")

                img_display = draw_detections(img_np, detections, fps)
                cv2.imshow('Step 6: Tracking + Dual Distance', img_display)

                key = cv2.waitKey(1)
                if key == ord('q') or key == 27:
                    break

                frame_count += 1

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        # ── Final Excel save ──────────────────────────────────────────────
        print(f"\nSaving Excel file: {excel_filename} ...")
        add_summary_sheet(wb, all_records)

        ws_info = wb.create_sheet("Session Info", 0)
        ws_info.column_dimensions["A"].width = 24
        ws_info.column_dimensions["B"].width = 32
        info_rows = [
            ("Session Start",    session_start.strftime('%Y-%m-%d %H:%M:%S')),
            ("Session End",      datetime.now().strftime('%Y-%m-%d %H:%M:%S')),
            ("YOLO Model",       args.model),
            ("Tracker",          args.tracker),
            ("Confidence Thr",   args.conf),
            ("Resolution",       args.resolution),
            ("Total Frames",     frame_count),
            ("Total Detections", len(all_records)),
        ]
        for r_idx, (k, v) in enumerate(info_rows, 1):
            ws_info.cell(row=r_idx, column=1, value=k).font = Font(name="Arial", bold=True, size=10)
            ws_info.cell(row=r_idx, column=2, value=v).font = Font(name="Arial", size=10)

        wb.save(excel_filename)
        print(f"✓ Saved: {excel_filename}")
        print(f"  Sheets: Session Info | Detections | Summary Stats")
        print(f"  Rows in Detections: {len(all_records)}")

        if measurement_history:
            widths = [m['width'] for m in measurement_history]
            print(f"\nWidth — Mean: {np.mean(widths):.2f}cm  Std: {np.std(widths):.3f}cm")

        cv2.destroyAllWindows()
        zed.close()
        print("Camera closed")


if __name__ == "__main__":
    main()