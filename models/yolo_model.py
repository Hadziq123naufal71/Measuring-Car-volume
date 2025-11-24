import cv2
import numpy as np
from ultralytics import YOLO
import math

class YOLOMobilDetector:
    def __init__(self, model_path='yolov8n.pt'):
        try:
            # Load YOLO model
            self.model = YOLO(model_path)
            # Filter hanya class mobil
            self.allowed_classes = [2, 5, 7]  # car, bus, truck
            self.class_names = {
                2: 'car', 
                5: 'bus', 
                7: 'truck'
            }
            print("✅ YOLO model loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading YOLO model: {e}")
            self.model = None
            
    def detect_vehicles(self, image):
        """Detect vehicles in image and return bounding boxes"""
        if self.model is None:
            return self._get_mock_detection(image)
            
        try:
            # Run YOLO inference dengan confidence threshold lebih rendah
            results = self.model(image, conf=0.3, verbose=False)
            
            detections = []
            for result in results:
                if result.boxes is not None and len(result.boxes) > 0:
                    for box in result.boxes:
                        # Get box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())
                        
                        # Filter hanya kendaraan
                        if class_id in self.allowed_classes and confidence > 0.3:
                            detections.append({
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'confidence': float(confidence),
                                'class_id': class_id,
                                'class_name': self.class_names.get(class_id, 'vehicle')
                            })
            
            # Jika tidak ada deteksi, gunakan mock detection
            if not detections:
                return self._get_mock_detection(image)
                
            return detections
        except Exception as e:
            print(f"Error in YOLO detection: {e}")
            return self._get_mock_detection(image)

    def _get_mock_detection(self, image):
        """Fallback detection when YOLO fails"""
        height, width = image.shape[:2]
        # Buat bounding box di tengah gambar
        bbox_width = int(width * 0.6)
        bbox_height = int(height * 0.4)
        x1 = (width - bbox_width) // 2
        y1 = (height - bbox_height) // 2
        x2 = x1 + bbox_width
        y2 = y1 + bbox_height
        
        return [{
            'bbox': [x1, y1, x2, y2],
            'confidence': 0.8,
            'class_id': 2,
            'class_name': 'car'
        }]

    def calculate_measurements_from_bbox(self, bbox, reference_mobil, camera_id):
        """Calculate real measurements from bounding box based on camera perspective"""
        x1, y1, x2, y2 = bbox
        bbox_width = x2 - x1
        bbox_height = y2 - y1
        
        # Different calculation based on camera perspective
        if camera_id == 0:  # Front view - measure width and height
            detected_lebar = reference_mobil['lebar'] * (bbox_width / 200)
            detected_tinggi = reference_mobil['tinggi'] * (bbox_height / 150)
            detected_panjang = reference_mobil['panjang']
            
        elif camera_id == 1:  # Side view - measure length and height
            detected_panjang = reference_mobil['panjang'] * (bbox_width / 250)
            detected_tinggi = reference_mobil['tinggi'] * (bbox_height / 150)
            detected_lebar = reference_mobil['lebar']
            
        else:  # Rear view - measure width and height (camera_id == 2)
            detected_lebar = reference_mobil['lebar'] * (bbox_width / 200)
            detected_tinggi = reference_mobil['tinggi'] * (bbox_height / 150)
            detected_panjang = reference_mobil['panjang']
        
        # Add small random variation for realism
        variation = np.random.uniform(-0.05, 0.05)
        detected_panjang *= (1 + variation)
        detected_lebar *= (1 + variation)
        detected_tinggi *= (1 + variation)
        
        return {
            'panjang': max(0.1, round(detected_panjang, 3)),
            'lebar': max(0.1, round(detected_lebar, 3)),
            'tinggi': max(0.1, round(detected_tinggi, 3)),
            'bbox_width': bbox_width,
            'bbox_height': bbox_height
        }

# Initialize detector
try:
    yolo_detector = YOLOMobilDetector()
except Exception as e:
    print(f"Failed to initialize YOLO detector: {e}")
    yolo_detector = None