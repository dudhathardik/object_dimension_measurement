#!/usr/bin/env python3
"""
ZED camera integration with YOLO object detection.

Provides 3D bounding box measurements with perspective correction
for objects that appear off-center in the frame.
"""

import pyzed.sl as sl
import cv2
import numpy as np
import sys
import time


class ZEDYOLODetector:
    def __init__(self, onnx_model_path, confidence_threshold=0.5):
        """
        Initialize ZED camera with native YOLO object detection
        
        Args:
            onnx_model_path: Path to YOLO ONNX model file
            confidence_threshold: Detection confidence threshold (0-100)
        """
        self.zed = sl.Camera()
        self.confidence_threshold = confidence_threshold
        
        # COCO dataset class names (80 classes)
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
        
        # Camera configuration
        init_params = sl.InitParameters()
        init_params.camera_resolution = sl.RESOLUTION.HD1080
        init_params.camera_fps = 60
        init_params.depth_mode = sl.DEPTH_MODE.NEURAL
        init_params.coordinate_units = sl.UNIT.METER
        init_params.depth_maximum_distance = 10.0
        init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
        
        # Open camera
        status = self.zed.open(init_params)
        if status != sl.ERROR_CODE.SUCCESS:
            print(f"Camera Open: {status}")
            sys.exit(1)
            
        
        # Enable Positional Tracking
        tracking_params = sl.PositionalTrackingParameters()
        tracking_params.set_as_static = False
        
        status = self.zed.enable_positional_tracking(tracking_params)
        if status != sl.ERROR_CODE.SUCCESS:
            print(f"Warning: Positional Tracking Enable: {status}")
            print("Continuing without tracking...")
        else:
            print("Positional Tracking enabled successfully")
        
        # Object Detection configuration
        obj_param = sl.ObjectDetectionParameters()
        obj_param.enable_tracking = True
        obj_param.enable_segmentation = False
        obj_param.detection_model = sl.OBJECT_DETECTION_MODEL.CUSTOM_YOLOLIKE_BOX_OBJECTS
        obj_param.custom_onnx_file = onnx_model_path
        
        # Runtime parameters
        obj_runtime_param = sl.ObjectDetectionRuntimeParameters()
        obj_runtime_param.detection_confidence_threshold = confidence_threshold
        obj_runtime_param.object_class_filter = []
        
        # Enable Object Detection module
        status = self.zed.enable_object_detection(obj_param)
        if status != sl.ERROR_CODE.SUCCESS:
            print(f"Object Detection Enable: {status}")
            self.zed.close()
            sys.exit(1)
            
        
        # Runtime parameters for detection
        self.obj_runtime_param = obj_runtime_param
        
        # Prepare data containers
        self.image = sl.Mat()
        self.depth = sl.Mat()
        self.point_cloud = sl.Mat()
        self.objects = sl.Objects()
        
        # For visualization
        self.image_cv = None
        
        # FPS tracking
        self.fps = 0.0
        self.frame_time_history = []
        self.max_history = 30
        
    def correct_perspective_distortion(self, dimensions, position):
        """
        Correct perspective distortion for off-center objects.

        Axis-aligned bounding boxes inflate when an object is viewed at an angle.
        This applies a cosine correction based on the horizontal and vertical
        viewing angles from the optical axis.

        Args:
            dimensions: dict with keys 'width', 'height', 'depth' (metres)
            position:   object 3D position [x, y, z] in camera frame (metres)

        Returns:
            dict with corrected 'width', 'height', 'depth', raw values,
            correction factors, viewing angles, and volume.
        """
        x, y, z = position[0], position[1], position[2]
        
        # Calculate viewing angles from optical axis
        # θ_x: horizontal angle (X-Z plane)
        # θ_y: vertical angle (Y-Z plane)
        theta_x = np.arctan2(abs(x), abs(z))  # Angle in radians
        theta_y = np.arctan2(abs(y), abs(z))
        
        # Correction factors using cosine of viewing angle
        # As object moves off-center, viewing angle increases, cos decreases
        correction_factor_width = np.cos(theta_x)
        correction_factor_height = np.cos(theta_y)
        
        # Apply corrections
        raw_width = dimensions['width']
        raw_height = dimensions['height']
        raw_depth = dimensions['depth']
        
        corrected_width = raw_width * correction_factor_width
        corrected_height = raw_height * correction_factor_height
        # Depth is less affected by off-center position, but can apply similar logic
        corrected_depth = raw_depth  # Keep depth as-is for now
        
        return {
            # Raw measurements (uncorrected)
            'raw_width': raw_width,
            'raw_height': raw_height,
            'raw_depth': raw_depth,
            
            # Corrected measurements
            'width': corrected_width,
            'height': corrected_height,
            'depth': corrected_depth,
            
            # Correction factors (for debugging/validation)
            'correction_factor_width': correction_factor_width,
            'correction_factor_height': correction_factor_height,
            
            # Viewing angles (in degrees, for debugging)
            'viewing_angle_x_deg': np.degrees(theta_x),
            'viewing_angle_y_deg': np.degrees(theta_y),
            
            # Volume (using corrected dimensions)
            'volume': corrected_width * corrected_height * corrected_depth
        }
    
    def get_object_dimensions(self, obj):
        """
        Calculate 3D dimensions of detected object (RAW from ZED SDK)
        
        Args:
            obj: Detected object from ZED SDK
            
        Returns:
            dict: Dictionary containing width, height, depth in meters
        """
        dimensions = obj.dimensions
        
        return {
            'width': dimensions[0],   # X dimension in meters
            'height': dimensions[1],  # Y dimension in meters
            'depth': dimensions[2],   # Z dimension in meters
            'volume': dimensions[0] * dimensions[1] * dimensions[2]
        }
    
    def get_object_distance(self, obj):
        """
        Get distance from camera to object center
        
        Args:
            obj: Detected object from ZED SDK
            
        Returns:
            float: Distance in meters
        """
        position = obj.position
        distance = np.sqrt(position[0]**2 + position[1]**2 + position[2]**2)
        return distance
    
    def process_frame(self):
        """
        Capture and process a single frame with perspective correction
        
        Returns:
            tuple: (success, detections_info)
        """
        runtime_params = sl.RuntimeParameters()
        runtime_params.confidence_threshold = 50
        
        if self.zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
            # Retrieve image, depth, and point cloud
            self.zed.retrieve_image(self.image, sl.VIEW.LEFT)
            self.zed.retrieve_measure(self.depth, sl.MEASURE.DEPTH)
            self.zed.retrieve_measure(self.point_cloud, sl.MEASURE.XYZRGBA)
            
            # Retrieve detected objects
            self.zed.retrieve_objects(self.objects, self.obj_runtime_param)
            
            # Convert image for OpenCV display
            self.image_cv = self.image.get_data()
            
            # Process detections
            detections_info = []
            
            if self.objects.is_new:
                obj_array = self.objects.object_list
                print(f"\nDetected {len(obj_array)} objects")
                
                for obj in obj_array:
                    # Get object information
                    label = obj.raw_label
                    confidence = obj.confidence
                    tracking_id = obj.id
                    tracking_state = obj.tracking_state
                    
                    # Get 3D position
                    position = obj.position
                    
                    # Get RAW dimensions (uncorrected)
                    raw_dimensions = self.get_object_dimensions(obj)
                    
                    # Apply perspective correction
                    corrected_dimensions = self.correct_perspective_distortion(
                        raw_dimensions, position
                    )
                    
                    # Get distance
                    distance = self.get_object_distance(obj)
                    
                    # Get 2D bounding box for visualization
                    bounding_box_2d = obj.bounding_box_2d
                    
                    detection_info = {
                        'id': tracking_id,
                        'label': label,
                        'confidence': confidence,
                        'tracking_state': tracking_state,
                        'position_3d': {
                            'x': position[0],
                            'y': position[1],
                            'z': position[2]
                        },
                        'dimensions': corrected_dimensions,  # Now includes both raw and corrected
                        'distance': distance,
                        'bbox_2d': bounding_box_2d
                    }
                    
                    detections_info.append(detection_info)
                    
                    # Get class name
                    class_name = self.class_names[label] if 0 <= label < len(self.class_names) else f"Class_{label}"
                    
                    # Print detailed information with comparison
                    print(f"\n{'='*60}")
                    print(f"Object ID: {tracking_id} | Class: {class_name} (ID: {label})")
                    print(f"Confidence: {confidence:.2f}% | Tracking: {tracking_state}")
                    print(f"{'='*60}")
                    
                    # Position information
                    print(f"3D Position (X, Y, Z): ({position[0]*100:.1f}, {position[1]*100:.1f}, {position[2]*100:.1f}) cm")
                    print(f"Distance from camera: {distance*100:.2f} cm")
                    
                    # Viewing angles
                    print(f"\nViewing Angles:")
                    print(f"  Horizontal (X-axis): {corrected_dimensions['viewing_angle_x_deg']:.2f}°")
                    print(f"  Vertical (Y-axis):   {corrected_dimensions['viewing_angle_y_deg']:.2f}°")
                    
                    # Correction factors
                    print(f"\nCorrection Factors:")
                    print(f"  Width correction:  {corrected_dimensions['correction_factor_width']:.4f}")
                    print(f"  Height correction: {corrected_dimensions['correction_factor_height']:.4f}")
                    
                    # Dimension comparison (RAW vs CORRECTED)
                    print(f"\n{'Dimension':<12} {'Raw (cm)':<12} {'Corrected (cm)':<15} {'Change':<10}")
                    print(f"{'-'*55}")
                    
                    raw_w = corrected_dimensions['raw_width'] * 100
                    corr_w = corrected_dimensions['width'] * 100
                    change_w = ((corr_w - raw_w) / raw_w * 100) if raw_w > 0 else 0
                    print(f"{'Width':<12} {raw_w:<12.3f} {corr_w:<15.3f} {change_w:+.1f}%")
                    
                    raw_h = corrected_dimensions['raw_height'] * 100
                    corr_h = corrected_dimensions['height'] * 100
                    change_h = ((corr_h - raw_h) / raw_h * 100) if raw_h > 0 else 0
                    print(f"{'Height':<12} {raw_h:<12.3f} {corr_h:<15.3f} {change_h:+.1f}%")
                    
                    raw_d = corrected_dimensions['raw_depth'] * 100
                    corr_d = corrected_dimensions['depth'] * 100
                    print(f"{'Depth':<12} {raw_d:<12.3f} {corr_d:<15.3f} (unchanged)")
                    
                    print(f"\nCorrected Volume: {corrected_dimensions['volume']*1e6:.2f} cm³")
                
            return True, detections_info
        
        return False, []
    
    def update_fps(self, frame_time):
        """Update FPS calculation using rolling average"""
        self.frame_time_history.append(frame_time)
        
        if len(self.frame_time_history) > self.max_history:
            self.frame_time_history.pop(0)
        
        if len(self.frame_time_history) > 0:
            avg_time = sum(self.frame_time_history) / len(self.frame_time_history)
            self.fps = 1.0 / avg_time if avg_time > 0 else 0.0
    
    def visualize_detections(self, detections_info):
        """
        Draw detections on image with CORRECTED 3D information
        
        Args:
            detections_info: List of detection dictionaries
        """
        if self.image_cv is None:
            return None
        
        img = self.image_cv.copy()
        
        for det in detections_info:
            bbox = det['bbox_2d']
            
            # Draw 2D bounding box
            pt1 = (int(bbox[0][0]), int(bbox[0][1]))
            pt2 = (int(bbox[2][0]), int(bbox[2][1]))
            
            # Color based on tracking state
            if det['tracking_state'] == sl.OBJECT_TRACKING_STATE.OK:
                color = (0, 255, 0)  # Green
            else:
                color = (0, 165, 255)  # Orange
            
            cv2.rectangle(img, pt1, pt2, color, 2)
            
            # Get class name
            label_id = det['label']
            class_name = self.class_names[label_id] if 0 <= label_id < len(self.class_names) else f"Class_{label_id}"
            
            # Prepare text with CORRECTED dimensions
            dims = det['dimensions']
            pos = det['position_3d']
            
            # Show both raw and corrected (corrected is primary)
            texts = [
                f"ID:{det['id']} {class_name}",
                f"Width: {dims['width']*100:.2f}cm (raw:{dims['raw_width']*100:.2f})",
                f"Height: {dims['height']*100:.2f}cm (raw:{dims['raw_height']*100:.2f})", 
                f"Depth: {dims['depth']*100:.2f}cm",
                f"Distance: {det['distance']*100:.1f}cm",
                f"Pos: X:{pos['x']*100:.1f} Y:{pos['y']*100:.1f} Z:{pos['z']*100:.1f}cm",
                f"View angle: {dims['viewing_angle_x_deg']:.1f}° / {dims['viewing_angle_y_deg']:.1f}°",
                f"Conf: {det['confidence']:.1f}%"
            ]
            
            # Draw text with background
            y_offset = pt1[1] - 10
            
            for i, text in enumerate(texts):
                y_pos = y_offset - (i * 20)
                if y_pos < 20:
                    y_pos = pt1[1] + 20 + (i * 20)
                
                # Text background
                (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(img, 
                            (pt1[0], y_pos - text_height - 2),
                            (pt1[0] + text_width + 4, y_pos + 2),
                            (0, 0, 0), -1)
                
                # Text
                cv2.putText(img, text, (pt1[0] + 2, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        
        return img
    
    def run(self, display=True, save_video=False, output_path="output.avi"):
        """
        Main processing loop
        
        Args:
            display: Show visualization window
            save_video: Save output to video file
            output_path: Path for output video
        """
        video_writer = None
        
        if save_video and self.image_cv is not None:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            fps = self.zed.get_camera_information().camera_configuration.fps
            frame_size = (self.image_cv.shape[1], self.image_cv.shape[0])
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
        
        print("\n" + "="*60)
        print("ZED YOLO 3D Detection with Perspective Correction")
        print("="*60)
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
                
                frame_end_time = time.time()
                frame_time = frame_end_time - frame_start_time
                
                self.update_fps(frame_time)
                
                if display or save_video:
                    vis_img = self.visualize_detections(detections)
                    
                    if vis_img is not None:
                        # Display FPS
                        fps_text = f"FPS: {self.fps:.1f}"
                        (text_width, text_height), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
                        
                        x_pos = vis_img.shape[1] - text_width - 20
                        y_pos = 40
                        
                        cv2.rectangle(vis_img,
                                    (x_pos - 5, y_pos - text_height - 5),
                                    (x_pos + text_width + 5, y_pos + 5),
                                    (0, 0, 0), -1)
                        
                        cv2.putText(vis_img, fps_text, (x_pos, y_pos),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                                           
                        
                        if display:
                            cv2.imshow("ZED YOLO 3D Detection (Perspective Corrected)", vis_img)
                        
                        if save_video and video_writer is not None:
                            video_writer.write(vis_img)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("Quit requested")
                        break
                    elif key == ord('s'):
                        filename = f"detection_frame_{frame_count}.png"
                        if vis_img is not None:
                            cv2.imwrite(filename, vis_img)
                            print(f"Saved frame to {filename}")
                
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        
        finally:
            if video_writer is not None:
                video_writer.release()
            cv2.destroyAllWindows()
            self.close()
    
    def close(self):
        """Clean up resources"""
        self.zed.disable_object_detection()
        self.zed.close()
        print("ZED Camera closed")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='ZED YOLO 3D Object Detection with Perspective Distortion Correction'
    )
    parser.add_argument('--model', type=str, required=True,
                       help='Path to YOLO ONNX model file')
    parser.add_argument('--confidence', type=float, default=50.0,
                       help='Detection confidence threshold (0-100)')
    parser.add_argument('--no-display', action='store_true',
                       help='Run without display window')
    parser.add_argument('--save-video', action='store_true',
                       help='Save output to video file')
    parser.add_argument('--output', type=str, default='output_corrected.avi',
                       help='Output video path')
    
    args = parser.parse_args()
    
    detector = ZEDYOLODetector(
        onnx_model_path=args.model,
        confidence_threshold=args.confidence
    )
    
    detector.run(
        display=not args.no_display,
        save_video=args.save_video,
        output_path=args.output
    )


if __name__ == "__main__":
    main()
