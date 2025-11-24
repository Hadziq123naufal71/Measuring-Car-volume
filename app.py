from flask import Flask, render_template, request, jsonify, session, Response
import json
import os
import cv2
import numpy as np
import base64
import threading
import time
from models.yolo_model import yolo_detector
from database import db_manager

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'

# Global variables for 3 cameras
latest_frames = [None, None, None]
measurement_results = {}
is_measuring = False

# Camera configuration - Skip laptop camera (usually camera 0)
CAMERA_MAPPING = {
    0: 1,  # Use external camera 1 for position 0
    1: 2,  # Use external camera 2 for position 1  
    2: 3   # Use external camera 3 for position 2
}

# Local storage for vehicles (sebelum sync ke database)
local_vehicles = []

class MultiCameraMeasurementSystem:
    def __init__(self):
        self.reference_mobil = None
        self.is_active = False
        self.tolerance = 0.15  # 15% tolerance
        self.camera_measurements = {}
        
    def set_reference(self, mobil_data):
        self.reference_mobil = mobil_data
        self.is_active = True
        self.camera_measurements = {}
        print(f"Reference set: {mobil_data['merk']} {mobil_data['tipe']}")
        
    def stop_measurement(self):
        self.is_active = False
        self.reference_mobil = None
        self.camera_measurements = {}
        print("Measurement stopped")
    
    def add_camera_measurement(self, camera_id, measurements, bbox_info):
        """Add measurement from specific camera with bbox info"""
        if measurements:
            self.camera_measurements[camera_id] = {
                'measurements': measurements,
                'bbox': bbox_info,
                'timestamp': time.time()
            }
            print(f"Camera {camera_id} measurement added: {measurements}")
    
    def get_combined_measurements(self):
        """Combine measurements from all cameras"""
        if not self.camera_measurements:
            return None
            
        total_panjang = 0
        total_lebar = 0
        total_tinggi = 0
        count = 0
        
        for cam_id, data in self.camera_measurements.items():
            measurements = data['measurements']
            total_panjang += measurements['panjang']
            total_lebar += measurements['lebar']
            total_tinggi += measurements['tinggi']
            count += 1
        
        if count == 0:
            return None
            
        return {
            'panjang': round(total_panjang / count, 3),
            'lebar': round(total_lebar / count, 3),
            'tinggi': round(total_tinggi / count, 3),
            'cameras_used': count
        }
    
    def validate_measurements(self):
        if not self.reference_mobil:
            return {"valid": False, "message": "Tidak ada referensi mobil"}
        
        combined = self.get_combined_measurements()
        if not combined:
            return {"valid": False, "message": "Belum ada data dari kamera"}
        
        errors = []
        
        # Check each dimension with tolerance
        panjang_diff = abs(combined['panjang'] - self.reference_mobil['panjang'])
        lebar_diff = abs(combined['lebar'] - self.reference_mobil['lebar'])
        tinggi_diff = abs(combined['tinggi'] - self.reference_mobil['tinggi'])
        
        panjang_valid = panjang_diff <= (self.reference_mobil['panjang'] * self.tolerance)
        lebar_valid = lebar_diff <= (self.reference_mobil['lebar'] * self.tolerance)
        tinggi_valid = tinggi_diff <= (self.reference_mobil['tinggi'] * self.tolerance)
        
        if not panjang_valid:
            errors.append(f"Panjang tidak sesuai: {combined['panjang']:.3f}m (harus: {self.reference_mobil['panjang']:.3f}m)")
        if not lebar_valid:
            errors.append(f"Lebar tidak sesuai: {combined['lebar']:.3f}m (harus: {self.reference_mobil['lebar']:.3f}m)")
        if not tinggi_valid:
            errors.append(f"Tinggi tidak sesuai: {combined['tinggi']:.3f}m (harus: {self.reference_mobil['tinggi']:.3f}m)")
        
        valid = len(errors) == 0
        message = "✅ Ukuran sesuai dengan referensi!" if valid else "❌ Ukuran tidak sesuai!"
        
        return {
            "valid": valid,
            "message": message,
            "errors": errors,
            "detected": combined,
            "reference": self.reference_mobil,
            "differences": {
                "panjang": round(panjang_diff, 3),
                "lebar": round(lebar_diff, 3),
                "tinggi": round(tinggi_diff, 3)
            },
            "cameras_used": combined['cameras_used']
        }

# Initialize measurement system
measurement_system = MultiCameraMeasurementSystem()

def get_external_camera_id(display_id):
    """Get actual camera ID for display position"""
    return CAMERA_MAPPING.get(display_id, display_id + 1)

def generate_frames(camera_id):
    """Generate frames for specific camera display position"""
    global latest_frames, measurement_results, is_measuring
    
    # Get actual camera ID (skip laptop camera)
    actual_camera_id = get_external_camera_id(camera_id)
    
    # Try to open external camera
    cap = cv2.VideoCapture(actual_camera_id)
    
    # Set camera properties for better detection
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
    
    while True:
        if cap.isOpened():
            success, frame = cap.read()
            if not success:
                frame = generate_synthetic_frame(camera_id)
            else:
                frame = cv2.resize(frame, (320, 240))
        else:
            frame = generate_synthetic_frame(camera_id)
        
        latest_frames[camera_id] = frame.copy()
        
        if is_measuring and measurement_system.reference_mobil:
            processed_frame, measurements, bbox_info = process_frame_with_yolo(
                frame, measurement_system.reference_mobil, camera_id
            )
            
            if measurements:
                measurement_system.add_camera_measurement(camera_id, measurements, bbox_info)
                validation_result = measurement_system.validate_measurements()
                measurement_results = validation_result
            
            ret, buffer = cv2.imencode('.jpg', processed_frame)
            frame_bytes = buffer.tobytes()
        else:
            # Still process frame to show detection even when not measuring
            processed_frame, _, _ = process_frame_with_yolo(frame, None, camera_id)
            ret, buffer = cv2.imencode('.jpg', processed_frame)
            frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    if cap.isOpened():
        cap.release()

def process_frame_with_yolo(frame, reference_mobil, camera_id):
    """Process frame with YOLO detection and dynamic bounding boxes"""
    processed_frame = frame.copy()
    measurements = None
    bbox_info = None
    
    try:
        # Detect vehicles using YOLO
        detections = yolo_detector.detect_vehicles(frame) if yolo_detector else []
        
        if detections:
            # Use the detection with highest confidence
            best_detection = max(detections, key=lambda x: x['confidence'])
            bbox = best_detection['bbox']
            
            # Draw dynamic bounding box
            color = (0, 255, 0)  # Green for detection
            x1, y1, x2, y2 = bbox
            
            # Draw bounding box with thickness based on confidence
            thickness = max(2, int(3 * best_detection['confidence']))
            cv2.rectangle(processed_frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw label background
            label = f"{best_detection['class_name']} {best_detection['confidence']:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(processed_frame, (x1, y1-label_size[1]-10), (x1+label_size[0], y1), color, -1)
            cv2.putText(processed_frame, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            
            # Calculate measurements if reference available
            if reference_mobil:
                measurements = yolo_detector.calculate_measurements_from_bbox(
                    bbox, reference_mobil, camera_id
                )
                
                bbox_info = {
                    'coordinates': bbox,
                    'confidence': best_detection['confidence'],
                    'class_name': best_detection['class_name']
                }
            
            # Add camera info text
            angle_names = ["DEPAN", "SAMPING", "BELAKANG"]
            camera_name = angle_names[camera_id] if camera_id < len(angle_names) else f"KAMERA {camera_id}"
            cv2.putText(processed_frame, f"Cam {camera_id + 1} - {camera_name}", 
                       (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # Show measurements if available
            if measurements:
                if camera_id == 0:  # Front
                    cv2.putText(processed_frame, f"L: {measurements['lebar']:.2f}m", 
                               (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    cv2.putText(processed_frame, f"T: {measurements['tinggi']:.2f}m", 
                               (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                elif camera_id == 1:  # Side
                    cv2.putText(processed_frame, f"P: {measurements['panjang']:.2f}m", 
                               (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    cv2.putText(processed_frame, f"T: {measurements['tinggi']:.2f}m", 
                               (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                else:  # Rear
                    cv2.putText(processed_frame, f"L: {measurements['lebar']:.2f}m", 
                               (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    cv2.putText(processed_frame, f"T: {measurements['tinggi']:.2f}m", 
                               (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        else:
            # No detection found
            cv2.putText(processed_frame, "Tidak ada mobil terdeteksi", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
    except Exception as e:
        print(f"Error processing frame: {e}")
        cv2.putText(processed_frame, "Error processing", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    
    return processed_frame, measurements, bbox_info

def generate_synthetic_frame(camera_id):
    """Generate synthetic frame when camera is not available"""
    frame = np.ones((240, 320, 3), dtype=np.uint8) * 50
    colors = [(0, 255, 0), (0, 255, 255), (255, 255, 0)]
    angle_names = ["DEPAN", "SAMPING", "BELAKANG"]
    
    camera_name = angle_names[camera_id] if camera_id < len(angle_names) else f"KAMERA {camera_id}"
    
    cv2.putText(frame, f"Kamera {camera_id + 1} - {camera_name}", 
               (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[camera_id], 1)
    cv2.putText(frame, "Kamera Eksternal", 
               (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, "Mode Simulasi", 
               (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Draw mock bounding box
    cv2.rectangle(frame, (80, 60), (240, 180), colors[camera_id], 2)
    cv2.putText(frame, "car 0.85", (80, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    
    return frame

def detect_available_cameras():
    """Detect and list available cameras"""
    available_cameras = []
    
    # Test cameras from ID 1 to 5 (skip 0 - laptop camera)
    for i in range(1, 6):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            available_cameras.append(i)
            cap.release()
    
    return available_cameras

def load_local_vehicles():
    """Load vehicles from local JSON file"""
    global local_vehicles
    try:
        if os.path.exists('data/local_vehicles.json'):
            with open('data/local_vehicles.json', 'r', encoding='utf-8') as f:
                local_vehicles = json.load(f)
        else:
            local_vehicles = []
    except:
        local_vehicles = []

def save_local_vehicles():
    """Save vehicles to local JSON file"""
    os.makedirs('data', exist_ok=True)
    with open('data/local_vehicles.json', 'w', encoding='utf-8') as f:
        json.dump(local_vehicles, f, indent=4, ensure_ascii=False)

# Initialize local vehicles
load_local_vehicles()

# ==================== ROUTES ====================

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

# Vehicle Management Routes
@app.route('/get_vehicles')
def get_vehicles():
    """Get all vehicles from local storage"""
    return jsonify(local_vehicles)

@app.route('/add_vehicle', methods=['POST'])
def add_vehicle():
    """Add new vehicle to local storage"""
    try:
        data = request.json
        
        # Generate ID
        new_id = max([v['id'] for v in local_vehicles]) + 1 if local_vehicles else 1
        
        new_vehicle = {
            'id': new_id,
            'merk': data.get('merk', ''),
            'tipe': data.get('tipe', ''),
            'panjang': float(data.get('panjang', 0)),
            'lebar': float(data.get('lebar', 0)),
            'tinggi': float(data.get('tinggi', 0)),
            'wheelbase': float(data.get('wheelbase', 0)),
            'jenis_kendaraan': data.get('jenis_kendaraan', 'Mobil Penumpang'),
            'created_at': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        local_vehicles.append(new_vehicle)
        save_local_vehicles()
        
        return jsonify({'success': True, 'vehicle': new_vehicle})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/get_vehicle_details/<int:vehicle_id>')
def get_vehicle_details(vehicle_id):
    """Get specific vehicle details"""
    vehicle = next((v for v in local_vehicles if v['id'] == vehicle_id), None)
    if vehicle:
        return jsonify(vehicle)
    return jsonify({'error': 'Kendaraan tidak ditemukan'}), 404

@app.route('/sync_to_database', methods=['POST'])
def sync_to_database():
    """Sync local vehicles to database"""
    try:
        if not db_manager.test_connection():
            return jsonify({'success': False, 'error': 'Database tidak terhubung'})
        
        synced_count = 0
        for vehicle in local_vehicles:
            # Cek apakah vehicle sudah ada di database
            existing = db_manager.get_vehicle_by_merk_tipe(vehicle['merk'], vehicle['tipe'])
            if not existing:
                # Tambah ke database
                if db_manager.add_vehicle(vehicle):
                    synced_count += 1
        
        return jsonify({
            'success': True, 
            'synced_count': synced_count,
            'total_local': len(local_vehicles),
            'message': f'Berhasil sinkronisasi {synced_count} kendaraan ke database'
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/import_from_database', methods=['POST'])
def import_from_database():
    """Import vehicles from database to local storage"""
    try:
        if not db_manager.test_connection():
            return jsonify({'success': False, 'error': 'Database tidak terhubung'})
        
        db_vehicles = db_manager.get_all_vehicles()
        imported_count = 0
        
        for db_vehicle in db_vehicles:
            # Cek apakah sudah ada di local
            existing = next((v for v in local_vehicles 
                           if v['merk'] == db_vehicle.get('merk') and 
                           v['tipe'] == db_vehicle.get('tipe')), None)
            
            if not existing:
                new_vehicle = {
                    'id': max([v['id'] for v in local_vehicles]) + 1 if local_vehicles else 1,
                    'merk': db_vehicle.get('merk', ''),
                    'tipe': db_vehicle.get('tipe', ''),
                    'panjang': db_vehicle.get('panjang', 0),
                    'lebar': db_vehicle.get('lebar', 0),
                    'tinggi': db_vehicle.get('tinggi', 0),
                    'wheelbase': db_vehicle.get('wheelbase', 0),
                    'jenis_kendaraan': db_vehicle.get('jenis_kendaraan', 'Mobil Penumpang'),
                    'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                    'imported_from_db': True
                }
                local_vehicles.append(new_vehicle)
                imported_count += 1
        
        save_local_vehicles()
        
        return jsonify({
            'success': True,
            'imported_count': imported_count,
            'message': f'Berhasil import {imported_count} kendaraan dari database'
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# Database Status Routes
@app.route('/db_status')
def db_status():
    """Check database connection status"""
    try:
        is_connected = db_manager.test_connection()
        db_vehicles_count = len(db_manager.get_all_vehicles()) if is_connected else 0
        
        return jsonify({
            'status': 'connected' if is_connected else 'disconnected',
            'local_vehicle_count': len(local_vehicles),
            'database_vehicle_count': db_vehicles_count,
            'database': 'dishub_pju',
            'table': 'tbl_kendaraan_srut_master'
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Error: {str(e)}'
        })

# Camera Routes
@app.route('/video_feed/<int:camera_id>')
def video_feed(camera_id):
    if camera_id < 3:
        return Response(generate_frames(camera_id), 
                       mimetype='multipart/x-mixed-replace; boundary=frame')
    return "Camera not found", 404

@app.route('/camera_status')
def camera_status():
    """Check camera availability"""
    available_cameras = detect_available_cameras()
    return jsonify({
        'available_cameras': available_cameras,
        'total_detected': len(available_cameras),
        'camera_mapping': CAMERA_MAPPING
    })

# Measurement Routes
@app.route('/start_measurement', methods=['POST'])
def start_measurement():
    global is_measuring
    vehicle_id = request.json.get('vehicle_id')
    
    try:
        vehicle = next((v for v in local_vehicles if v['id'] == vehicle_id), None)
        if vehicle:
            measurement_system.set_reference(vehicle)
            is_measuring = True
            session['selected_vehicle'] = vehicle
            return jsonify({'success': True, 'vehicle': vehicle})
        else:
            return jsonify({'success': False, 'error': 'Kendaraan tidak ditemukan'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/stop_measurement', methods=['POST'])
def stop_measurement():
    global is_measuring
    measurement_system.stop_measurement()
    is_measuring = False
    return jsonify({'success': True})

@app.route('/get_measurement_results')
def get_measurement_results():
    return jsonify(measurement_results)

@app.route('/get_selected_vehicle')
def get_selected_vehicle():
    selected_vehicle = session.get('selected_vehicle')
    if selected_vehicle:
        return jsonify(selected_vehicle)
    return jsonify({'error': 'Tidak ada kendaraan yang dipilih'})

if __name__ == '__main__':
    print("🚀 Starting Vehicle Measurement System...")
    print("📷 Camera Configuration: 3 Kamera Eksternal")
    print("💾 Local Storage: data/local_vehicles.json")
    print("🗄️ Database: dishub_pju.tbl_kendaraan_srut_master")
    
    # Test database connection
    if db_manager.test_connection():
        print("✅ Database connected successfully!")
    else:
        print("❌ Database connection failed - using local storage only")
    
    print(f"📊 Local vehicles: {len(local_vehicles)} kendaraan")
    
    app.run(debug=True, host='127.0.0.1', port=5000, threaded=True)