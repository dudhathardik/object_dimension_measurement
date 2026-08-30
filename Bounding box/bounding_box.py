"""
ZED + YOLO11n Detection — Correct Architecture
================================================
Per-Track Excel export with MAE + STD in Summary sheet.

MAE (Mean Absolute Error / Mean Absolute Deviation):
    MAE = mean( |xi - mean(x)| )
    Measures average deviation from the mean measurement.
    Lower = more stable measurements.

STD (Standard Deviation):
    STD = sqrt( mean( (xi - mean(x))² ) )
    Another spread measure, more sensitive to large outliers.

Both are computed per Track ID for:
    Raw Width, Raw Height,
    Corrected Width, Corrected Height,
    Distance (Euclidean), Depth Z
"""

import pyzed.sl as sl
import cv2
import numpy as np
import sys
import time
from datetime import datetime
from ultralytics import YOLO
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side


# ─────────────────────────────────────────────────────────────────────────────
# COCO class names
# ─────────────────────────────────────────────────────────────────────────────
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train',
    'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag',
    'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon',
    'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
    'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant',
    'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
    'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush',
]

MAX_VALID_DIMENSION_M = 1.5
MIN_VALID_DIMENSION_M = 0.01


# ─────────────────────────────────────────────────────────────────────────────
# Excel column definitions
# ─────────────────────────────────────────────────────────────────────────────
EXCEL_COLUMNS = [
    ("Timestamp",         "A"),
    ("Frame",             "B"),
    ("Detection #",       "C"),
    ("Track ID",          "D"),
    ("Class Name",        "E"),
    ("Class ID",          "F"),
    ("Confidence (%)",    "G"),
    ("Tracking State",    "H"),
    ("Pos X (cm)",        "I"),
    ("Pos Y (cm)",        "J"),
    ("Pos Z (cm)",        "K"),
    ("Distance (cm)",     "L"),   # Euclidean sqrt(x²+y²+z²)
    ("Depth Z (cm)",      "M"),   # Z-axis only
    ("Raw Width (cm)",    "N"),
    ("Raw Height (cm)",   "O"),
    ("Raw Depth3D (cm)",  "P"),
    ("Corr Width (cm)",   "Q"),
    ("Corr Height (cm)",  "R"),
    ("CF Width",          "S"),
    ("CF Height",         "T"),
    ("View Angle X (°)",  "U"),
    ("View Angle Y (°)",  "V"),
    ("Valid Dims",        "W"),
]

COL_NAMES   = [c[0] for c in EXCEL_COLUMNS]
COL_LETTERS = [c[1] for c in EXCEL_COLUMNS]

HEADER_BG = "1F3864"; HEADER_FG = "FFFFFF"
GROUP_COLORS = {
    "session":    "D9E1F2",
    "identity":   "E2EFDA",
    "position":   "FFF2CC",
    "distance":   "FCE4D6",
    "raw":        "F4CCCC",
    "corrected":  "D0E4F7",
    "correction": "EAD1DC",
    "valid":      "F3F3F3",
}
COL_GROUPS = (
    ["session"]    * 3 +
    ["identity"]   * 5 +
    ["position"]   * 3 +
    ["distance"]   * 2 +
    ["raw"]        * 3 +
    ["corrected"]  * 2 +
    ["correction"] * 4 +
    ["valid"]      * 1
)

thin   = Side(border_style="thin", color="AAAAAA")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)
ROW_FILLS = ["FFFFFF", "EEF2FF"]


# ─────────────────────────────────────────────────────────────────────────────
# MAE helper
# ─────────────────────────────────────────────────────────────────────────────

def _mae(values: list) -> float:
    """
    Mean Absolute Error / Mean Absolute Deviation from the mean.
        MAE = mean( |xi - mean(x)| )
    Lower value = more stable, repeatable measurement.
    """
    if not values:
        return 0.0
    arr  = np.array(values, dtype=float)
    return float(np.mean(np.abs(arr - np.mean(arr))))


# ─────────────────────────────────────────────────────────────────────────────
# Excel helpers
# ─────────────────────────────────────────────────────────────────────────────

def _sheet_name_for_track(track_id, class_name):
    raw = f"ID{track_id}_{class_name}"
    for ch in r'\/*?:[]': raw = raw.replace(ch, '')
    return raw[:31]


def _write_track_sheet_headers(ws, track_id, class_name):
    group_fills = {g: PatternFill("solid", start_color=c)
                   for g, c in GROUP_COLORS.items()}

    ws.row_dimensions[1].height = 22
    for col_idx in range(1, len(EXCEL_COLUMNS) + 1):
        c = ws.cell(row=1, column=col_idx)
        c.fill = PatternFill("solid", start_color="2E4057"); c.border = BORDER
    tc = ws.cell(row=1, column=1)
    tc.value = f"Track ID: {track_id}   |   Class: {class_name}"
    tc.font  = Font(name="Arial", bold=True, size=11, color="FFFFFF")
    tc.alignment = Alignment(horizontal="left", vertical="center")

    ws.row_dimensions[2].height = 40
    ws.row_dimensions[3].height = 6
    for (name, letter), group in zip(EXCEL_COLUMNS, COL_GROUPS):
        h = ws[f"{letter}2"]
        h.value = name
        h.font  = Font(name="Arial", bold=True, color=HEADER_FG, size=10)
        h.fill  = PatternFill("solid", start_color=HEADER_BG)
        h.alignment = Alignment(horizontal="center", vertical="center",
                                wrap_text=True)
        h.border = BORDER
        b = ws[f"{letter}3"]
        b.fill = group_fills[group]; b.border = BORDER

    widths = {
        "A": 22, "B": 8,  "C": 10,
        "D": 10, "E": 14, "F": 9,  "G": 13, "H": 14,
        "I": 11, "J": 11, "K": 11,
        "L": 14, "M": 14,
        "N": 14, "O": 15, "P": 14,
        "Q": 15, "R": 15,
        "S": 10, "T": 11, "U": 15, "V": 15,
        "W": 10,
    }
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A4"


def _build_row(frame_count, det_idx, det, timestamp):
    dims = det['dimensions']
    pos  = det['position_3d']
    ts_val = det['tracking_state']
    ts_str = ("OK"        if ts_val == sl.OBJECT_TRACKING_STATE.OK
              else "SEARCHING" if ts_val == sl.OBJECT_TRACKING_STATE.SEARCHING
              else "OFF")
    return [
        timestamp,
        frame_count,
        det_idx + 1,
        det['id'],
        det['class_name'],
        det['label'],
        round(det['confidence'], 2),
        ts_str,
        round(pos['x'] * 100, 4),
        round(pos['y'] * 100, 4),
        round(pos['z'] * 100, 4),
        round(det['distance_euclidean'] * 100, 4),
        round(pos['z'] * 100, 4),
        round(dims['raw_width']               * 100, 4),
        round(dims['raw_height']              * 100, 4),
        round(dims['raw_depth']               * 100, 4),
        round(dims['width']                   * 100, 4),
        round(dims['height']                  * 100, 4),
        round(dims['correction_factor_width'],      6),
        round(dims['correction_factor_height'],     6),
        round(dims['viewing_angle_x_deg'],          4),
        round(dims['viewing_angle_y_deg'],          4),
        "YES" if det['valid_dims'] else "NO",
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Summary sheet  — MAE + STD for W / H / Distance / Depth
# ─────────────────────────────────────────────────────────────────────────────

def add_summary_sheet(wb, all_records):
    """
    One row per Track ID.
    For each key metric (Raw W, Raw H, Corr W, Corr H, Distance, Depth Z):
        Mean  — average value
        MAE   — mean(|xi - mean(x)|)  → measurement stability
        STD   — std(xi)               → spread / repeatability
    """
    if not all_records:
        return

    ws = wb.create_sheet("Summary – MAE & STD")

    # ── Column widths ─────────────────────────────────────────────────────
    ws.column_dimensions["A"].width = 10   # Track ID
    ws.column_dimensions["B"].width = 14   # Class Name
    ws.column_dimensions["C"].width = 8    # Count

    # Groups of 3: Mean / MAE / STD  for each metric
    metric_cols = [
        "D","E","F",    # Raw Width
        "G","H","I",    # Raw Height
        "J","K","L",    # Corr Width
        "M","N","O",    # Corr Height
        "P","Q","R",    # Distance (Euclidean)
        "S","T","U",    # Depth Z
    ]
    for col in metric_cols:
        ws.column_dimensions[col].width = 14
    ws.column_dimensions["V"].width = 14   # Mean Confidence

    # ── Header row ────────────────────────────────────────────────────────
    # Colour groups for visual separation
    METRIC_HEADER_COLORS = {
        "raw_w":    "F4CCCC",
        "raw_h":    "F9D8D8",
        "corr_w":   "D0E4F7",
        "corr_h":   "DCEcF9",
        "dist":     "FCE4D6",
        "depth":    "FFF2CC",
        "conf":     "E2EFDA",
        "id":       "D9E1F2",
    }

    headers = [
        ("Track ID",         "id"),
        ("Class Name",       "id"),
        ("Count",            "id"),
        ("Mean Raw W (cm)",  "raw_w"),
        ("MAE  Raw W (cm)",  "raw_w"),
        ("STD  Raw W (cm)",  "raw_w"),
        ("Mean Raw H (cm)",  "raw_h"),
        ("MAE  Raw H (cm)",  "raw_h"),
        ("STD  Raw H (cm)",  "raw_h"),
        ("Mean Corr W (cm)", "corr_w"),
        ("MAE  Corr W (cm)", "corr_w"),
        ("STD  Corr W (cm)", "corr_w"),
        ("Mean Corr H (cm)", "corr_h"),
        ("MAE  Corr H (cm)", "corr_h"),
        ("STD  Corr H (cm)", "corr_h"),
        ("Mean Dist (cm)",   "dist"),
        ("MAE  Dist (cm)",   "dist"),
        ("STD  Dist (cm)",   "dist"),
        ("Mean Depth Z(cm)", "depth"),
        ("MAE  Depth Z(cm)", "depth"),
        ("STD  Depth Z(cm)", "depth"),
        ("Mean Conf (%)",    "conf"),
    ]

    ws.row_dimensions[1].height = 44
    for col_idx, (h_text, color_key) in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col_idx, value=h_text)
        cell.font      = Font(name="Arial", bold=True, color=HEADER_FG, size=10)
        cell.fill      = PatternFill("solid", start_color=HEADER_BG)
        cell.alignment = Alignment(horizontal="center", vertical="center",
                                   wrap_text=True)
        cell.border    = BORDER

    # ── Thin colour band under header ─────────────────────────────────────
    ws.row_dimensions[2].height = 6
    for col_idx, (_, color_key) in enumerate(headers, 1):
        b = ws.cell(row=2, column=col_idx)
        b.fill   = PatternFill("solid",
                               start_color=METRIC_HEADER_COLORS[color_key])
        b.border = BORDER

    ws.freeze_panes = "A3"

    # ── Data rows — one per Track ID ──────────────────────────────────────
    from collections import defaultdict
    groups = defaultdict(list)
    for r in all_records:
        groups[r['track_id']].append(r)

    for row_idx, (tid, recs) in enumerate(sorted(groups.items()), 3):
        raw_w  = [r['raw_width']  for r in recs]
        raw_h  = [r['raw_height'] for r in recs]
        corr_w = [r['corr_width'] for r in recs]
        corr_h = [r['corr_height']for r in recs]
        dist   = [r['distance']   for r in recs]
        depth  = [r['depth_z']    for r in recs]
        conf   = [r['confidence'] for r in recs]

        row_data = [
            tid,
            recs[0]['class_name'],
            len(recs),
            round(np.mean(raw_w), 3),
            round(_mae(raw_w),    3),
            round(np.std(raw_w),  3),
            round(np.mean(raw_h), 3),
            round(_mae(raw_h),    3),
            round(np.std(raw_h),  3),
            round(np.mean(corr_w), 3),
            round(_mae(corr_w),    3),
            round(np.std(corr_w),  3),
            round(np.mean(corr_h), 3),
            round(_mae(corr_h),    3),
            round(np.std(corr_h),  3),
            round(np.mean(dist), 3),
            round(_mae(dist),    3),
            round(np.std(dist),  3),
            round(np.mean(depth), 3),
            round(_mae(depth),    3),
            round(np.std(depth),  3),
            round(np.mean(conf), 2),
        ]

        alt_fill = "EEF2FF" if row_idx % 2 == 0 else "FFFFFF"
        for col_idx, val in enumerate(row_data, 1):
            cell = ws.cell(row=row_idx, column=col_idx, value=val)
            cell.font      = Font(name="Arial", size=9)
            cell.fill      = PatternFill("solid", start_color=alt_fill)
            cell.alignment = Alignment(horizontal="center")
            cell.border    = BORDER


# ─────────────────────────────────────────────────────────────────────────────
# Main detector class
# ─────────────────────────────────────────────────────────────────────────────

class ZEDYOLODetector:
    def __init__(self, yolo_model_path, confidence_threshold=0.5, save_every=100):
        self.conf_threshold = confidence_threshold
        self.save_every     = save_every

        print(f"Loading YOLO model: {yolo_model_path}")
        self.yolo = YOLO(yolo_model_path)
        print("YOLO model loaded")

        self.zed   = sl.Camera()
        init_params = sl.InitParameters()
        init_params.camera_resolution          = sl.RESOLUTION.HD1080
        init_params.camera_fps                 = 30
        init_params.depth_mode                 = sl.DEPTH_MODE.NEURAL
        init_params.coordinate_units           = sl.UNIT.METER
        init_params.coordinate_system          = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
        init_params.depth_minimum_distance     = 0.2
        init_params.depth_maximum_distance     = 10.0
        init_params.camera_disable_self_calib  = True   # factory cal only

        status = self.zed.open(init_params)
        if status != sl.ERROR_CODE.SUCCESS:
            print(f"Camera Open failed: {status}"); sys.exit(1)

        cam_info = self.zed.get_camera_information()
        print(f"ZED opened  |  {cam_info.camera_model}  "
              f"{cam_info.camera_configuration.resolution}")
        print("✓ Factory calibration (self-calib disabled)")
        calib = cam_info.camera_configuration.calibration_parameters
        print(f"  fx={calib.left_cam.fx:.2f}  fy={calib.left_cam.fy:.2f}  "
              f"cx={calib.left_cam.cx:.2f}  cy={calib.left_cam.cy:.2f}")

        tp = sl.PositionalTrackingParameters()
        tp.set_as_static = False
        st = self.zed.enable_positional_tracking(tp)
        print("Positional tracking: " +
              ("OK" if st == sl.ERROR_CODE.SUCCESS else f"FAILED ({st})"))

        obj_param = sl.ObjectDetectionParameters()
        obj_param.detection_model     = sl.OBJECT_DETECTION_MODEL.CUSTOM_BOX_OBJECTS
        obj_param.enable_tracking     = True
        obj_param.enable_segmentation = False
        status = self.zed.enable_object_detection(obj_param)
        if status != sl.ERROR_CODE.SUCCESS:
            print(f"OD enable failed: {status}"); self.zed.close(); sys.exit(1)
        print("✓ CUSTOM_BOX_OBJECTS enabled")

        self.obj_runtime_param = sl.ObjectDetectionRuntimeParameters()
        self.obj_runtime_param.detection_confidence_threshold = 1

        self.image      = sl.Mat()
        self.objects    = sl.Objects()
        self.image_cv   = None
        self.fps        = 0.0
        self._ftimes    = []

        self.wb              = None
        self.track_sheets    = {}
        self.track_row_count = {}
        self.all_records     = []
        self.excel_filename  = ""

    def _correct_perspective(self, raw_w, raw_h, raw_d, px, py, pz):
        z = abs(pz) if abs(pz) > 1e-6 else 1e-6
        tx = np.arctan2(abs(px), z);  ty = np.arctan2(abs(py), z)
        cfw = np.cos(tx);              cfh = np.cos(ty)
        return {
            'raw_width':  raw_w, 'raw_height': raw_h, 'raw_depth': raw_d,
            'width':  raw_w * cfw, 'height': raw_h * cfh, 'depth': raw_d,
            'correction_factor_width':  cfw, 'correction_factor_height': cfh,
            'viewing_angle_x_deg': np.degrees(tx),
            'viewing_angle_y_deg': np.degrees(ty),
        }

    def _is_valid_dim(self, v):
        return np.isfinite(v) and MIN_VALID_DIMENSION_M <= v <= MAX_VALID_DIMENSION_M

    def _run_yolo_and_ingest(self, img_bgr):
        results    = self.yolo(img_bgr, conf=self.conf_threshold, verbose=False)
        objects_in = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(float)
                tmp = sl.CustomBoxObjectData()
                tmp.unique_object_id = sl.generate_unique_id()
                tmp.probability      = float(box.conf[0])
                tmp.label            = int(box.cls[0])
                tmp.bounding_box_2d  = np.array(
                    [[x1,y1],[x2,y1],[x2,y2],[x1,y2]], dtype=np.uint32)
                tmp.is_grounded = False
                objects_in.append(tmp)
        self.zed.ingest_custom_box_objects(objects_in)

    def process_frame(self):
        rt = sl.RuntimeParameters()
        rt.confidence_threshold         = 50
        rt.texture_confidence_threshold = 100
        if self.zed.grab(rt) != sl.ERROR_CODE.SUCCESS:
            return False, []

        self.zed.retrieve_image(self.image, sl.VIEW.LEFT)
        self.image_cv = self.image.get_data()[:, :, :3]
        self._run_yolo_and_ingest(self.image_cv)
        self.zed.retrieve_objects(self.objects, self.obj_runtime_param)

        detections_info = []
        if self.objects.is_new:
            for obj in self.objects.object_list:
                cls_id     = obj.raw_label
                class_name = (COCO_CLASSES[cls_id]
                              if 0 <= cls_id < len(COCO_CLASSES)
                              else f"class_{cls_id}")
                pos   = obj.position
                px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
                dist  = float(np.sqrt(px**2 + py**2 + pz**2))
                rd    = obj.dimensions
                rw, rh, rd3 = float(rd[0]), float(rd[1]), float(rd[2])
                valid = self._is_valid_dim(rw) and self._is_valid_dim(rh)
                dims  = self._correct_perspective(rw, rh, rd3, px, py, pz)
                det   = {
                    'id':                 obj.id,
                    'label':              cls_id,
                    'class_name':         class_name,
                    'confidence':         obj.confidence,
                    'tracking_state':     obj.tracking_state,
                    'position_3d':        {'x': px, 'y': py, 'z': pz},
                    'distance_euclidean': dist,
                    'dimensions':         dims,
                    'valid_dims':         valid,
                    'bbox_2d':            obj.bounding_box_2d,
                }
                detections_info.append(det)
                flag = "✓" if valid else "⚠ BAD"
                print(f"  [{obj.id}] {class_name} "
                      f"dist={dist*100:.1f}cm "
                      f"W={rw*100:.1f} H={rh*100:.1f} D={rd3*100:.1f}cm {flag}")
        return True, detections_info

    def _update_fps(self, dt):
        self._ftimes.append(dt)
        if len(self._ftimes) > 30: self._ftimes.pop(0)
        avg = sum(self._ftimes) / len(self._ftimes)
        self.fps = 1.0 / avg if avg > 0 else 0.0

    def _draw(self, detections_info):
        if self.image_cv is None: return None
        img = self.image_cv.copy()
        for det in detections_info:
            bbox  = det['bbox_2d']
            pt1   = (int(bbox[0][0]), int(bbox[0][1]))
            pt2   = (int(bbox[2][0]), int(bbox[2][1]))
            color = ((0,255,0) if det['tracking_state'] == sl.OBJECT_TRACKING_STATE.OK
                     else (0,165,255))
            cv2.rectangle(img, pt1, pt2, color, 2)
            dims = det['dimensions']; pos = det['position_3d']
            flag = "" if det['valid_dims'] else " [BAD]"
            texts = [
                f"ID:{det['id']} {det['class_name']}{flag}",
                f"Width:  {dims['width']*100:.2f}cm (raw:{dims['raw_width']*100:.2f})",
                f"Height: {dims['height']*100:.2f}cm (raw:{dims['raw_height']*100:.2f})",
                f"Depth:  {dims['depth']*100:.2f}cm",
                f"Distance: {det['distance_euclidean']*100:.1f}cm",
                f"Pos: X:{pos['x']*100:.1f} Y:{pos['y']*100:.1f} Z:{pos['z']*100:.1f}cm",
                f"View: {dims['viewing_angle_x_deg']:.1f}/{dims['viewing_angle_y_deg']:.1f}",
                f"Conf: {det['confidence']:.1f}%",
            ]
            y_off = pt1[1] - 10
            for i, text in enumerate(texts):
                yp = y_off - i * 20
                if yp < 20: yp = pt1[1] + 20 + i * 20
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(img,(pt1[0],yp-th-2),(pt1[0]+tw+4,yp+2),(0,0,0),-1)
                cv2.putText(img, text, (pt1[0]+2, yp),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        return img

    def _get_or_create_sheet(self, track_id, class_name):
        if track_id not in self.track_sheets:
            name = _sheet_name_for_track(track_id, class_name)
            base = name; suf = 2
            while name in [s.title for s in self.wb.worksheets]:
                name = f"{base[:28]}_{suf}"; suf += 1
            ws = self.wb.create_sheet(title=name)
            _write_track_sheet_headers(ws, track_id, class_name)
            self.track_sheets[track_id]    = ws
            self.track_row_count[track_id] = 0
            print(f"  [Excel] New sheet: '{name}'")
        return self.track_sheets[track_id]

    def _log(self, frame_count, detections, timestamp):
        for det_idx, det in enumerate(detections):
            tid = det['id']; cls = det['class_name']
            ws  = self._get_or_create_sheet(tid, cls)
            row = _build_row(frame_count, det_idx, det, timestamp)
            rc  = self.track_row_count[tid]
            fill = PatternFill("solid", start_color=ROW_FILLS[rc % 2])
            er   = ws.max_row + 1
            for ci, val in enumerate(row, 1):
                c = ws.cell(row=er, column=ci, value=val)
                c.font = Font(name="Arial", size=9); c.fill = fill
                c.alignment = Alignment(horizontal="center", vertical="center")
                c.border = BORDER
            self.track_row_count[tid] += 1

            dims = det['dimensions']; pos = det['position_3d']
            self.all_records.append({
                'track_id':   tid,
                'class_name': cls,
                'raw_width':  dims['raw_width']  * 100,
                'raw_height': dims['raw_height'] * 100,
                'corr_width': dims['width']      * 100,
                'corr_height':dims['height']     * 100,
                'distance':   det['distance_euclidean'] * 100,
                'depth_z':    pos['z']           * 100,
                'confidence': det['confidence'],
            })

    def _finalize_excel(self, session_start, frame_count, args_dict):
        print(f"\nSaving {self.excel_filename} ...")
        add_summary_sheet(self.wb, self.all_records)

        ws_info = self.wb.create_sheet("Session Info", 0)
        ws_info.column_dimensions["A"].width = 30
        ws_info.column_dimensions["B"].width = 42
        info = [
            ("Session Start",        session_start.strftime('%Y-%m-%d %H:%M:%S')),
            ("Session End",          datetime.now().strftime('%Y-%m-%d %H:%M:%S')),
            ("YOLO Model",           args_dict.get('model', '')),
            ("Confidence Threshold", args_dict.get('confidence', '')),
            ("Calibration",          "Factory only (self-calib disabled)"),
            ("Depth Min / Max",      "0.2 m / 10.0 m"),
            ("Total Frames",         frame_count),
            ("Total Detections",     len(self.all_records)),
            ("Unique Track IDs",     len(self.track_sheets)),
            ("Track IDs",            ", ".join(str(k) for k in sorted(self.track_sheets))),
            ("Summary sheet note",   "MAE = mean(|xi - mean(x)|)  STD = std(xi)"),
        ]
        for r, (k, v) in enumerate(info, 1):
            ws_info.cell(row=r, column=1, value=k).font = Font(name="Arial", bold=True, size=10)
            ws_info.cell(row=r, column=2, value=v).font = Font(name="Arial", size=10)

        if "Sheet" in self.wb.sheetnames:
            del self.wb["Sheet"]

        self.wb.save(self.excel_filename)
        print(f"✓ Saved: {self.excel_filename}")
        print(f"  Sheets : {', '.join(s.title for s in self.wb.worksheets)}")
        print(f"  Rows   : {len(self.all_records)}")

    def run(self, display=True, save_video=False, output_path="output.avi",
            args_dict=None):
        if args_dict is None: args_dict = {}
        video_writer  = None
        session_start = datetime.now()

        self.excel_filename = f"zed_detections_{session_start.strftime('%Y%m%d_%H%M%S')}.xlsx"
        self.wb = openpyxl.Workbook()

        print("\n" + "="*65)
        print("ZED + YOLO11n  |  CUSTOM_BOX_OBJECTS  |  Per-Track Excel + MAE/STD")
        print("="*65)
        print(f"Excel: {self.excel_filename}")
        print("Press 'q' to quit | 's' to snapshot\n")

        frame_count = 0
        try:
            while True:
                t0 = time.time()
                ok, detections = self.process_frame()
                if not ok: continue

                frame_count += 1
                self._update_fps(time.time() - t0)

                ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
                self._log(frame_count, detections, ts)

                if self.save_every > 0 and frame_count % self.save_every == 0:
                    self.wb.save(self.excel_filename)
                    print(f"  [Excel] Auto-saved frame {frame_count}")

                if display or save_video:
                    vis = self._draw(detections)
                    if vis is not None:
                        fps_txt = f"FPS:{self.fps:.1f}"
                        (tw, th), _ = cv2.getTextSize(
                            fps_txt, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
                        xp = vis.shape[1] - tw - 20
                        cv2.rectangle(vis,(xp-5,35-th-5),(xp+tw+5,45),(0,0,0),-1)
                        cv2.putText(vis, fps_txt, (xp,40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                        cv2.putText(vis, "ZED+YOLO11n", (20,40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
                        if display:
                            cv2.imshow("ZED + YOLO11n", vis)
                        if save_video:
                            if video_writer is None:
                                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                                fps_c  = (self.zed.get_camera_information()
                                         .camera_configuration.fps)
                                video_writer = cv2.VideoWriter(
                                    output_path, fourcc, fps_c,
                                    (vis.shape[1], vis.shape[0]))
                            video_writer.write(vis)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("Quit"); break
                    elif key == ord('s'):
                        fname = f"snap_{frame_count}.png"
                        cv2.imwrite(fname, vis)
                        print(f"Snapshot: {fname}")

        except KeyboardInterrupt:
            print("\nInterrupted")
        finally:
            if video_writer: video_writer.release()
            cv2.destroyAllWindows()
            self._finalize_excel(session_start, frame_count, args_dict)
            self.zed.disable_object_detection()
            self.zed.close()
            print("Camera closed")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import argparse
    p = argparse.ArgumentParser(description='ZED + YOLO11n — Per-Track Excel + MAE/STD')
    p.add_argument('--model',      default='yolo11n.pt')
    p.add_argument('--confidence', type=float, default=0.45)
    p.add_argument('--no-display', action='store_true')
    p.add_argument('--save-video', action='store_true')
    p.add_argument('--output',     default='output.avi')
    p.add_argument('--save-every', type=int, default=100)
    args = p.parse_args()

    det = ZEDYOLODetector(
        yolo_model_path=args.model,
        confidence_threshold=args.confidence,
        save_every=args.save_every,
    )
    det.run(
        display=not args.no_display,
        save_video=args.save_video,
        output_path=args.output,
        args_dict=vars(args),
    )


if __name__ == "__main__":
    main()