import pyzed.sl as sl
import cv2
import numpy as np
import sys
import time
from datetime import datetime
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side


# ─────────────────────────────────────────────
# Excel column definitions
# (only values shown on the display)
# ─────────────────────────────────────────────

EXCEL_COLUMNS = [
    # Session info
    ("Timestamp",              "A"),
    ("Frame",                  "B"),
    ("Detection #",            "C"),
    # Identity — shown on screen: "ID:x ClassName"
    ("Track ID",               "D"),
    ("Class Name",             "E"),
    ("Confidence (%)",         "F"),
    ("Tracking State",         "G"),
    # Position — shown on screen: "Pos: X Y Z"
    ("Pos X (cm)",             "H"),
    ("Pos Y (cm)",             "I"),
    ("Pos Z (cm)",             "J"),
    # Distance — shown on screen: "Distance:"
    ("Distance (cm)",          "K"),
    # Raw dimensions — shown on screen: "(raw:xx)"
    ("Raw Width (cm)",         "L"),
    ("Raw Height (cm)",        "M"),
    ("Raw Depth (cm)",         "N"),
    # Corrected dimensions — shown on screen: "Width / Height / Depth:"
    ("Corr Width (cm)",        "O"),
    ("Corr Height (cm)",       "P"),
    ("Corr Depth (cm)",        "Q"),
    # Correction factors — shown on screen: "CF: W= H="
    ("CF Width",               "R"),
    ("CF Height",              "S"),
    # Viewing angles — shown on screen: "View: x° / y°"
    ("View Angle X (°)",       "T"),
    ("View Angle Y (°)",       "U"),
]

COL_NAMES   = [c[0] for c in EXCEL_COLUMNS]
COL_LETTERS = [c[1] for c in EXCEL_COLUMNS]

HEADER_BG    = "1F3864"
HEADER_FG    = "FFFFFF"
GROUP_COLORS = {
    "session":    "D9E1F2",
    "identity":   "E2EFDA",
    "position":   "FFF2CC",
    "distance":   "FCE4D6",
    "raw":        "F4CCCC",
    "corrected":  "D0E4F7",
    "correction": "EAD1DC",
}

COL_GROUPS = (
    ["session"]    * 3 +   # A–C
    ["identity"]   * 4 +   # D–G
    ["position"]   * 3 +   # H–J
    ["distance"]   * 1 +   # K
    ["raw"]        * 3 +   # L–N
    ["corrected"]  * 3 +   # O–Q
    ["correction"] * 4     # R–U  (CF W, CF H, Angle X, Angle Y)
)

thin   = Side(border_style="thin", color="AAAAAA")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)

# Alternating row colours within each track sheet
ROW_FILLS = ["FFFFFF", "EEF2FF"]


# ─────────────────────────────────────────────
# Excel helpers
# ─────────────────────────────────────────────

def _sheet_name_for_track(track_id, class_name):
    """
    Build a valid Excel sheet name.
    Format: 'ID{n}_{classname}'  e.g. 'ID3_cup', 'ID7_bottle'
    Max 31 chars (Excel limit).
    """
    raw = f"ID{track_id}_{class_name}"
    for ch in r'\/*?:[]':
        raw = raw.replace(ch, '')
    return raw[:31]


def _build_row(frame_count, det_idx, det, timestamp):
    """Build the flat value list matching COL_GROUPS order."""
    dims = det['dimensions']
    pos  = det['position_3d']
    bbox = det['bbox_2d']

    ts_val = det['tracking_state']
    if   ts_val == sl.OBJECT_TRACKING_STATE.OK:        tracking_str = "OK"
    elif ts_val == sl.OBJECT_TRACKING_STATE.SEARCHING: tracking_str = "SEARCHING"
    else:                                              tracking_str = "OFF"

    return [
        timestamp,                                          # A
        frame_count,                                        # B
        det_idx + 1,                                        # C
        det['id'],                                          # D  Track ID
        det['class_name'],                                  # E
        round(det['confidence'], 2),                        # F
        tracking_str,                                       # G
        round(pos['x'] * 100, 4),                           # H
        round(pos['y'] * 100, 4),                           # I
        round(pos['z'] * 100, 4),                           # J
        round(det['distance']          * 100, 4),           # K  Distance
        round(dims['raw_width']        * 100, 4),           # L  Raw W
        round(dims['raw_height']       * 100, 4),           # M  Raw H
        round(dims['raw_depth']        * 100, 4),           # N  Raw D
        round(dims['width']            * 100, 4),           # O  Corr W
        round(dims['height']           * 100, 4),           # P  Corr H
        round(dims['depth']            * 100, 4),           # Q  Corr D
        round(dims['correction_factor_width'],  6),         # R  CF W
        round(dims['correction_factor_height'], 6),         # S  CF H
        round(dims['viewing_angle_x_deg'], 4),              # T  Angle X
        round(dims['viewing_angle_y_deg'], 4),              # U  Angle Y
    ]


def add_summary_sheet(wb, all_records):
    """One summary row per Track ID with mean/std of every display value."""
    if not all_records:
        return

    ws = wb.create_sheet("Summary – All Tracks")
    for col in ["A","B","C"]:
        ws.column_dimensions[col].width = 12
    for col in ["D","E","F","G","H","I","J","K","L","M","N","O","P","Q","R","S","T","U","V"]:
        ws.column_dimensions[col].width = 17

    headers = [
        "Track ID",            "Class Name",           "Count",
        "Mean Raw W (cm)",     "Std Raw W (cm)",
        "Mean Raw H (cm)",     "Std Raw H (cm)",
        "Mean Raw D (cm)",     "Std Raw D (cm)",
        "Mean Corr W (cm)",    "Std Corr W (cm)",
        "Mean Corr H (cm)",    "Std Corr H (cm)",
        "Mean Corr D (cm)",    "Std Corr D (cm)",
        "Mean Distance (cm)",  "Std Distance (cm)",
        "Mean View X (°)",     "Std View X (°)",
        "Mean View Y (°)",     "Std View Y (°)",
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
        groups[r['track_id']].append(r)

    for row_idx, (tid, recs) in enumerate(sorted(groups.items()), 2):
        raw_w  = [r['raw_width']          for r in recs]
        raw_h  = [r['raw_height']         for r in recs]
        raw_d  = [r['raw_depth']          for r in recs]
        corr_w = [r['corr_width']         for r in recs]
        corr_h = [r['corr_height']        for r in recs]
        corr_d = [r['corr_depth']         for r in recs]
        dists  = [r['distance']           for r in recs]
        ang_x  = [r['viewing_angle_x_deg'] for r in recs]
        ang_y  = [r['viewing_angle_y_deg'] for r in recs]
        conf   = [r['confidence']         for r in recs]

        row_data = [
            tid,
            recs[0]['class_name'],
            len(recs),
            round(np.mean(raw_w),  3), round(np.std(raw_w),  3),
            round(np.mean(raw_h),  3), round(np.std(raw_h),  3),
            round(np.mean(raw_d),  3), round(np.std(raw_d),  3),
            round(np.mean(corr_w), 3), round(np.std(corr_w), 3),
            round(np.mean(corr_h), 3), round(np.std(corr_h), 3),
            round(np.mean(corr_d), 3), round(np.std(corr_d), 3),
            round(np.mean(dists),  3), round(np.std(dists),  3),
            round(np.mean(ang_x),  2), round(np.std(ang_x),  2),
            round(np.mean(ang_y),  2), round(np.std(ang_y),  2),
            round(np.mean(conf),   2),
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
# Main detector class
# ─────────────────────────────────────────────

class ZEDYOLODetector:
    def __init__(self, onnx_model_path, confidence_threshold=0.5, save_every=100):
        self.zed                  = sl.Camera()
        self.confidence_threshold = confidence_threshold
        self.save_every           = save_every

        self.class_names = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
            'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
            'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
            'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
            'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
            'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
            'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
            'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
            'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
            'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]

        init_params = sl.InitParameters()
        init_params.camera_resolution      = sl.RESOLUTION.HD1080
        init_params.camera_fps             = 60
        init_params.depth_mode             = sl.DEPTH_MODE.NEURAL
        init_params.coordinate_units       = sl.UNIT.METER
        init_params.depth_maximum_distance = 50.0
        init_params.coordinate_system      = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP

        status = self.zed.open(init_params)
        if status != sl.ERROR_CODE.SUCCESS:
            print(f"Camera Open: {status}"); sys.exit(1)

        print("ZED Camera opened successfully")
        print(f"Resolution: {self.zed.get_camera_information().camera_configuration.resolution}")
        print(f"FPS: {self.zed.get_camera_information().camera_configuration.fps}")

        tracking_params = sl.PositionalTrackingParameters()
        tracking_params.set_as_static = False
        status = self.zed.enable_positional_tracking(tracking_params)
        if status != sl.ERROR_CODE.SUCCESS:
            print(f"Warning: Positional Tracking: {status} — continuing without it")
        else:
            print("Positional Tracking enabled")

        obj_param = sl.ObjectDetectionParameters()
        obj_param.enable_tracking     = True
        obj_param.enable_segmentation = False
        obj_param.detection_model     = sl.OBJECT_DETECTION_MODEL.CUSTOM_YOLOLIKE_BOX_OBJECTS
        obj_param.custom_onnx_file    = onnx_model_path

        self.obj_runtime_param = sl.ObjectDetectionRuntimeParameters()
        self.obj_runtime_param.detection_confidence_threshold = confidence_threshold
        self.obj_runtime_param.object_class_filter = []

        status = self.zed.enable_object_detection(obj_param)
        if status != sl.ERROR_CODE.SUCCESS:
            print(f"Object Detection Enable: {status}"); self.zed.close(); sys.exit(1)

        print("Object Detection enabled")
        print("✓ Perspective distortion correction: ENABLED")
        print("✓ Excel export per Track ID: ENABLED")

        self.image       = sl.Mat()
        self.depth       = sl.Mat()
        self.point_cloud = sl.Mat()
        self.objects     = sl.Objects()
        self.image_cv    = None

        self.fps                = 0.0
        self.frame_time_history = []
        self.max_history        = 30

        # ── Per-Track-ID Excel state ──────────────────────────────────────
        self.wb              = None
        self.track_sheets    = {}   # { track_id : worksheet }
        self.track_row_count = {}   # { track_id : int }  for alternating fill
        self.all_records     = []   # flat list for Summary sheet
        self.excel_filename  = ""

    # ── Perspective correction (unchanged) ────────────────────────────────

    def correct_perspective_distortion(self, dimensions, position):
        x, y, z = position[0], position[1], position[2]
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

    def get_object_dimensions(self, obj):
        d = obj.dimensions
        return {'width': d[0], 'height': d[1], 'depth': d[2],
                'volume': d[0] * d[1] * d[2]}

    def get_object_distance(self, obj):
        p = obj.position
        return float(np.sqrt(p[0]**2 + p[1]**2 + p[2]**2))

    # ── Frame processing (unchanged) ──────────────────────────────────────

    def process_frame(self):
        runtime_params = sl.RuntimeParameters()
        runtime_params.confidence_threshold = 50

        if self.zed.grab(runtime_params) != sl.ERROR_CODE.SUCCESS:
            return False, []

        self.zed.retrieve_image(self.image,        sl.VIEW.LEFT)
        self.zed.retrieve_measure(self.depth,       sl.MEASURE.DEPTH)
        self.zed.retrieve_measure(self.point_cloud, sl.MEASURE.XYZRGBA)
        self.zed.retrieve_objects(self.objects,     self.obj_runtime_param)

        self.image_cv   = self.image.get_data()
        detections_info = []

        if self.objects.is_new:
            obj_array = self.objects.object_list
            print(f"\nDetected {len(obj_array)} objects")

            for obj in obj_array:
                label          = obj.raw_label
                confidence     = obj.confidence
                tracking_id    = obj.id
                tracking_state = obj.tracking_state
                position       = obj.position

                raw_dimensions       = self.get_object_dimensions(obj)
                corrected_dimensions = self.correct_perspective_distortion(raw_dimensions, position)
                distance             = self.get_object_distance(obj)
                bounding_box_2d      = obj.bounding_box_2d
                class_name = self.class_names[label] if 0 <= label < len(self.class_names) else f"Class_{label}"

                detection_info = {
                    'id':             tracking_id,
                    'label':          label,
                    'class_name':     class_name,
                    'confidence':     confidence,
                    'tracking_state': tracking_state,
                    'position_3d':    {'x': position[0], 'y': position[1], 'z': position[2]},
                    'dimensions':     corrected_dimensions,
                    'distance':       distance,
                    'bbox_2d':        bounding_box_2d,
                }
                detections_info.append(detection_info)

                dims = corrected_dimensions
                print(f"\n{'='*60}")
                print(f"Object ID: {tracking_id} | Class: {class_name} (ID: {label})")
                print(f"Confidence: {confidence:.2f}% | Tracking: {tracking_state}")
                print(f"{'='*60}")
                print(f"3D Position (X,Y,Z): ({position[0]*100:.1f}, {position[1]*100:.1f}, {position[2]*100:.1f}) cm")
                print(f"Distance from camera: {distance*100:.2f} cm")
                print(f"Viewing Angles: H={dims['viewing_angle_x_deg']:.2f}°  V={dims['viewing_angle_y_deg']:.2f}°")
                print(f"Correction Factors: W={dims['correction_factor_width']:.4f}  H={dims['correction_factor_height']:.4f}")
                print(f"\n{'Dimension':<12} {'Raw (cm)':<12} {'Corrected (cm)':<15} {'Change'}")
                print(f"{'-'*55}")
                for key, rk, ck in [('Width','raw_width','width'), ('Height','raw_height','height'), ('Depth','raw_depth','depth')]:
                    rv = dims[rk]*100; cv_ = dims[ck]*100
                    chg = ((cv_-rv)/rv*100) if rv > 0 else 0
                    suffix = f"{chg:+.1f}%" if key != 'Depth' else "(unchanged)"
                    print(f"{key:<12} {rv:<12.3f} {cv_:<15.3f} {suffix}")
                print(f"Corrected Volume: {dims['volume']*1e6:.2f} cm³")

        return True, detections_info

    # ── FPS (unchanged) ───────────────────────────────────────────────────

    def update_fps(self, frame_time):
        self.frame_time_history.append(frame_time)
        if len(self.frame_time_history) > self.max_history:
            self.frame_time_history.pop(0)
        avg = sum(self.frame_time_history) / len(self.frame_time_history)
        self.fps = 1.0 / avg if avg > 0 else 0.0

    # ── Visualisation (unchanged from uploaded file) ───────────────────────

    def visualize_detections(self, detections_info):
        if self.image_cv is None:
            return None

        img = self.image_cv.copy()

        for det in detections_info:
            bbox = det['bbox_2d']

            pt1 = (int(bbox[0][0]), int(bbox[0][1]))
            pt2 = (int(bbox[2][0]), int(bbox[2][1]))

            if det['tracking_state'] == sl.OBJECT_TRACKING_STATE.OK:
                color = (0, 255, 0)
            else:
                color = (0, 165, 255)

            cv2.rectangle(img, pt1, pt2, color, 2)

            label_id   = det['label']
            class_name = self.class_names[label_id] if 0 <= label_id < len(self.class_names) else f"Class_{label_id}"

            dims = det['dimensions']
            pos  = det['position_3d']

            texts = [
                f"ID:{det['id']} {class_name}",
                f"Width:  {dims['width']*100:.2f}cm  (raw:{dims['raw_width']*100:.2f})",
                f"Height: {dims['height']*100:.2f}cm  (raw:{dims['raw_height']*100:.2f})",
                f"Depth:  {dims['depth']*100:.2f}cm  (raw:{dims['raw_depth']*100:.2f})",
                f"Distance: {det['distance']*100:.1f}cm",
                f"Pos: X:{pos['x']*100:.1f} Y:{pos['y']*100:.1f} Z:{pos['z']*100:.1f}cm",
                f"View: {dims['viewing_angle_x_deg']:.1f}° / {dims['viewing_angle_y_deg']:.1f}°",
                f"CF: W={dims['correction_factor_width']:.3f} H={dims['correction_factor_height']:.3f}",
                f"Conf: {det['confidence']:.1f}%",
            ]

            y_offset = pt1[1] - 10

            for i, text in enumerate(texts):
                y_pos = y_offset - (i * 20)
                if y_pos < 20:
                    y_pos = pt1[1] + 20 + (i * 20)

                (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(img,
                              (pt1[0], y_pos - text_height - 2),
                              (pt1[0] + text_width + 4, y_pos + 2),
                              (0, 0, 0), -1)
                cv2.putText(img, text, (pt1[0] + 2, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        return img

    # ── Per-Track-ID Excel ────────────────────────────────────────────────

    def _get_or_create_track_sheet(self, track_id, class_name):
        """
        Return the worksheet for this Track ID.
        Creates a new sheet (with title row + headers) the first time
        the Track ID is seen.
        Sheet name: 'ID{n}_{classname}'  e.g. 'ID3_cup', 'ID7_bottle'
        """
        if track_id not in self.track_sheets:
            sheet_name = _sheet_name_for_track(track_id, class_name)

            # Guard against duplicate names
            base   = sheet_name
            suffix = 2
            while sheet_name in [s.title for s in self.wb.worksheets]:
                sheet_name = f"{base[:28]}_{suffix}"
                suffix    += 1

            ws = self.wb.create_sheet(title=sheet_name)

            # Row 1: coloured title bar
            ws.row_dimensions[1].height = 22
            for col_idx in range(1, len(EXCEL_COLUMNS) + 1):
                c        = ws.cell(row=1, column=col_idx)
                c.fill   = PatternFill("solid", start_color="2E4057")
                c.border = BORDER
            title_cell           = ws.cell(row=1, column=1)
            title_cell.value     = f"Track ID: {track_id}   |   Class: {class_name}"
            title_cell.font      = Font(name="Arial", bold=True, size=11, color="FFFFFF")
            title_cell.alignment = Alignment(horizontal="left", vertical="center")

            # Rows 2-3: standard column headers (inserted below title)
            # We use insert_rows so the header writer targets rows 2 & 3
            ws.insert_rows(2, amount=2)   # push data area to row 4+

            # Write headers into row 2 & colour band into row 3
            ws.row_dimensions[2].height = 40
            ws.row_dimensions[3].height = 6
            group_fills = {g: PatternFill("solid", start_color=c_)
                           for g, c_ in GROUP_COLORS.items()}
            for (name, letter), group in zip(EXCEL_COLUMNS, COL_GROUPS):
                h_cell           = ws[f"{letter}2"]
                h_cell.value     = name
                h_cell.font      = Font(name="Arial", bold=True, color=HEADER_FG, size=10)
                h_cell.fill      = PatternFill("solid", start_color=HEADER_BG)
                h_cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                h_cell.border    = BORDER

                b_cell        = ws[f"{letter}3"]
                b_cell.fill   = group_fills[group]
                b_cell.border = BORDER

            # Column widths
            widths = {
                "A": 22, "B": 8,  "C": 10,
                "D": 10, "E": 14, "F": 13, "G": 14,
                "H": 11, "I": 11, "J": 11,
                "K": 14,
                "L": 14, "M": 15, "N": 14,
                "O": 15, "P": 16, "Q": 15,
                "R": 10, "S": 11, "T": 15, "U": 15,
            }
            for col, w in widths.items():
                ws.column_dimensions[col].width = w

            ws.freeze_panes = "A4"   # freeze title + header rows

            self.track_sheets[track_id]    = ws
            self.track_row_count[track_id] = 0
            print(f"  [Excel] New sheet: '{sheet_name}'")

        return self.track_sheets[track_id]

    def _log_to_excel(self, frame_count, detections_info, timestamp):
        """Route each detection to its Track-ID sheet."""
        for det_idx, det in enumerate(detections_info):
            track_id   = det['id']
            class_name = det['class_name']

            ws       = self._get_or_create_track_sheet(track_id, class_name)
            row_data = _build_row(frame_count, det_idx, det, timestamp)
            row_idx  = self.track_row_count[track_id]

            # Write row (data starts at row 4 due to title + 2 header rows)
            excel_row   = ws.max_row + 1
            alt_fill    = PatternFill("solid", start_color=ROW_FILLS[row_idx % 2])
            for col_idx, value in enumerate(row_data, 1):
                cell           = ws.cell(row=excel_row, column=col_idx, value=value)
                cell.font      = Font(name="Arial", size=9)
                cell.fill      = alt_fill
                cell.alignment = Alignment(horizontal="center", vertical="center")
                cell.border    = BORDER

            self.track_row_count[track_id] += 1

            # Flat record for Summary sheet
            dims = det['dimensions']
            self.all_records.append({
                'track_id':            track_id,
                'class_name':          class_name,
                'raw_width':           dims['raw_width']  * 100,
                'raw_height':          dims['raw_height'] * 100,
                'raw_depth':           dims['raw_depth']  * 100,
                'corr_width':          dims['width']      * 100,
                'corr_height':         dims['height']     * 100,
                'corr_depth':          dims['depth']      * 100,
                'distance':            det['distance']    * 100,
                'viewing_angle_x_deg': dims['viewing_angle_x_deg'],
                'viewing_angle_y_deg': dims['viewing_angle_y_deg'],
                'confidence':          det['confidence'],
            })

    def _finalize_excel(self, session_start, frame_count, args_dict):
        print(f"\nSaving Excel file: {self.excel_filename} ...")

        add_summary_sheet(self.wb, self.all_records)

        ws_info = self.wb.create_sheet("Session Info", 0)
        ws_info.column_dimensions["A"].width = 28
        ws_info.column_dimensions["B"].width = 40
        info_rows = [
            ("Session Start",    session_start.strftime('%Y-%m-%d %H:%M:%S')),
            ("Session End",      datetime.now().strftime('%Y-%m-%d %H:%M:%S')),
            ("ONNX Model",       args_dict.get('model', '')),
            ("Confidence Thr",   args_dict.get('confidence', '')),
            ("Total Frames",     frame_count),
            ("Total Detections", len(self.all_records)),
            ("Unique Track IDs", len(self.track_sheets)),
            ("Track IDs seen",   ", ".join(str(k) for k in sorted(self.track_sheets.keys()))),
        ]
        for r_idx, (k, v) in enumerate(info_rows, 1):
            ws_info.cell(row=r_idx, column=1, value=k).font = Font(name="Arial", bold=True, size=10)
            ws_info.cell(row=r_idx, column=2, value=v).font = Font(name="Arial", size=10)

        # Remove blank default sheet openpyxl creates
        if "Sheet" in self.wb.sheetnames:
            del self.wb["Sheet"]

        self.wb.save(self.excel_filename)
        print(f"✓ Saved: {self.excel_filename}")
        print(f"  Unique Track IDs : {len(self.track_sheets)}")
        print(f"  Sheets: {', '.join(s.title for s in self.wb.worksheets)}")
        print(f"  Total rows logged: {len(self.all_records)}")

    # ── Main loop ─────────────────────────────────────────────────────────

    def run(self, display=True, save_video=False, output_path="output.avi", args_dict=None):
        if args_dict is None:
            args_dict = {}

        video_writer  = None
        session_start = datetime.now()

        self.excel_filename = f"zed_detections_{session_start.strftime('%Y%m%d_%H%M%S')}.xlsx"
        self.wb             = openpyxl.Workbook()   # sheets created per Track ID

        print("\n" + "="*60)
        print("ZED YOLO 3D Detection — Per-Track-ID Excel Export")
        print("="*60)
        print(f"Output Excel : {self.excel_filename}")
        print("Each Track ID gets its own sheet  (e.g. ID3_cup, ID7_bottle)")
        print("Press 'q' to quit, 's' to save current frame")
        print("="*60 + "\n")

        frame_count = 0

        try:
            while True:
                frame_start_time = time.time()
                success, detections = self.process_frame()
                if not success:
                    continue

                frame_count += 1
                self.update_fps(time.time() - frame_start_time)

                # ── Log to per-Track-ID sheets ────────────────────────
                ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
                self._log_to_excel(frame_count, detections, ts)

                if self.save_every > 0 and frame_count % self.save_every == 0:
                    self.wb.save(self.excel_filename)
                    print(f"  [Excel] Auto-saved frame {frame_count} "
                          f"({len(self.track_sheets)} track sheets)")
                # ─────────────────────────────────────────────────────

                if display or save_video:
                    vis_img = self.visualize_detections(detections)

                    if vis_img is not None:
                        fps_text = f"FPS: {self.fps:.1f}"
                        (tw, th), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
                        x_pos = vis_img.shape[1] - tw - 20
                        y_pos = 40
                        cv2.rectangle(vis_img,
                                      (x_pos - 5, y_pos - th - 5),
                                      (x_pos + tw + 5, y_pos + 5),
                                      (0, 0, 0), -1)
                        cv2.putText(vis_img, fps_text, (x_pos, y_pos),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        cv2.putText(vis_img, "CORRECTED", (20, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                        if display:
                            cv2.imshow("ZED YOLO 3D Detection (Perspective Corrected)", vis_img)

                        if save_video:
                            if video_writer is None:
                                fourcc  = cv2.VideoWriter_fourcc(*'XVID')
                                fps_cam = self.zed.get_camera_information().camera_configuration.fps
                                video_writer = cv2.VideoWriter(
                                    output_path, fourcc, fps_cam,
                                    (vis_img.shape[1], vis_img.shape[0]))
                            video_writer.write(vis_img)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("Quit requested"); break
                    elif key == ord('s'):
                        fname = f"detection_frame_{frame_count}.png"
                        if vis_img is not None:
                            cv2.imwrite(fname, vis_img)
                            print(f"Saved frame to {fname}")

        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            if video_writer is not None:
                video_writer.release()
            cv2.destroyAllWindows()
            self._finalize_excel(session_start, frame_count, args_dict)
            self.close()

    def close(self):
        self.zed.disable_object_detection()
        self.zed.close()
        print("ZED Camera closed")


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='ZED YOLO 3D Detection with Perspective Correction + Per-Track Excel'
    )
    parser.add_argument('--model',      type=str,   required=True,
                        help='Path to YOLO ONNX model file')
    parser.add_argument('--confidence', type=float, default=50.0,
                        help='Detection confidence threshold (0–100)')
    parser.add_argument('--no-display', action='store_true',
                        help='Run without display window')
    parser.add_argument('--save-video', action='store_true',
                        help='Save output to video file')
    parser.add_argument('--output',     type=str,   default='output_corrected.avi',
                        help='Output video path')
    parser.add_argument('--save-every', type=int,   default=100,
                        help='Auto-save Excel every N frames (0 = only on exit)')
    args = parser.parse_args()

    detector = ZEDYOLODetector(
        onnx_model_path=args.model,
        confidence_threshold=args.confidence,
        save_every=args.save_every,
    )
    detector.run(
        display=not args.no_display,
        save_video=args.save_video,
        output_path=args.output,
        args_dict=vars(args),
    )


if __name__ == "__main__":
    main()