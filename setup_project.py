import os
import json

def create_project_structure():
    # Create folders
    folders = ['models', 'templates', 'static', 'data']
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"Created folder: {folder}")
    
    # Create requirements.txt
    requirements_content = """Flask==2.3.3
opencv-python==4.8.1.78
numpy==1.24.3
torch==2.0.1
torchvision==0.15.2
ultralytics==8.0.186
Pillow==10.0.0
"""
    with open('requirements.txt', 'w') as f:
        f.write(requirements_content)
    print("Created: requirements.txt")
    
    # Create app.py (simplified version)
    app_content = '''from flask import Flask, render_template, request, jsonify, session
import json
import os
import cv2
import numpy as np
import base64

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'

# Load data mobil
def load_mobil_data():
    try:
        with open('data/mobil_data.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        # Data default
        default_data = {
            "mobil_list": [
                {
                    "id": 1,
                    "nama": "Toyota Avanza",
                    "panjang": 4.195,
                    "lebar": 1.660,
                    "tinggi": 1.695,
                    "wheelbase": 2.655
                },
                {
                    "id": 2,
                    "nama": "Honda Civic",
                    "panjang": 4.649,
                    "lebar": 1.799,
                    "tinggi": 1.416,
                    "wheelbase": 2.735
                },
                {
                    "id": 3,
                    "nama": "Toyota Fortuner",
                    "panjang": 4.795,
                    "lebar": 1.855,
                    "tinggi": 1.835,
                    "wheelbase": 2.745
                }
            ]
        }
        save_mobil_data(default_data)
        return default_data

def save_mobil_data(data):
    os.makedirs('data', exist_ok=True)
    with open('data/mobil_data.json', 'w') as f:
        json.dump(data, f, indent=4)

# Mock YOLO detector for testing
class MockYOLOMobilDetector:
    def detect_and_measure(self, image, mobil_reference):
        # Create a simple image with bounding box for demo
        img_copy = image.copy()
        height, width = img_copy.shape[:2]
        
        # Draw a bounding box
        cv2.rectangle(img_copy, (100, 100), (width-100, height-100), (0, 255, 0), 3)
        
        # Add text
        cv2.putText(img_copy, f'Detected: {mobil_reference["nama"]}', (100, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(img_copy, f'Panjang: {mobil_reference["panjang"]}m', (100, height-50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img_copy, f'Lebar: {mobil_reference["lebar"]}m', (100, height-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Convert image to base64
        _, buffer = cv2.imencode('.jpg', img_copy)
        image_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return {
            'success': True,
            'detections': 1,
            'measurements': {
                'panjang': mobil_reference['panjang'],
                'lebar': mobil_reference['lebar'],
                'tinggi': mobil_reference['tinggi']
            },
            'reference_mobil': mobil_reference['nama'],
            'image_result': image_base64
        }

yolo_detector = MockYOLOMobilDetector()

@app.route('/')
def index():
    mobil_data = load_mobil_data()
    return render_template('index.html', mobil_list=mobil_data['mobil_list'])

@app.route('/get_mobil_details/<int:mobil_id>')
def get_mobil_details(mobil_id):
    mobil_data = load_mobil_data()
    for mobil in mobil_data['mobil_list']:
        if mobil['id'] == mobil_id:
            return jsonify(mobil)
    return jsonify({'error': 'Mobil tidak ditemukan'})

@app.route('/add_mobil', methods=['POST'])
def add_mobil():
    data = request.json
    mobil_data = load_mobil_data()
    
    # Generate new ID
    new_id = max([m['id'] for m in mobil_data['mobil_list']]) + 1 if mobil_data['mobil_list'] else 1
    
    new_mobil = {
        "id": new_id,
        "nama": data['nama'],
        "panjang": float(data['panjang']),
        "lebar": float(data['lebar']),
        "tinggi": float(data['tinggi']),
        "wheelbase": float(data['wheelbase'])
    }
    
    mobil_data['mobil_list'].append(new_mobil)
    save_mobil_data(mobil_data)
    
    return jsonify({'success': True, 'mobil': new_mobil})

@app.route('/select_mobil', methods=['POST'])
def select_mobil():
    mobil_id = request.json.get('mobil_id')
    session['selected_mobil_id'] = mobil_id
    
    mobil_data = load_mobil_data()
    selected_mobil = next((m for m in mobil_data['mobil_list'] if m['id'] == mobil_id), None)
    
    if selected_mobil:
        session['selected_mobil'] = selected_mobil
        return jsonify({'success': True, 'mobil': selected_mobil})
    else:
        return jsonify({'success': False, 'error': 'Mobil tidak ditemukan'})

@app.route('/process_image', methods=['POST'])
def process_image():
    if 'selected_mobil' not in session:
        return jsonify({'error': 'Pilih mobil terlebih dahulu'})
    
    if 'image' not in request.files:
        return jsonify({'error': 'Tidak ada file gambar'})
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Tidak ada file yang dipilih'})
    
    # Read image
    image_bytes = file.read()
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        return jsonify({'error': 'Gagal memproses gambar'})
    
    # Process with YOLO
    selected_mobil = session['selected_mobil']
    result = yolo_detector.detect_and_measure(image, selected_mobil)
    
    return jsonify(result)

@app.route('/get_selected_mobil')
def get_selected_mobil():
    selected_mobil = session.get('selected_mobil')
    if selected_mobil:
        return jsonify(selected_mobil)
    return jsonify({'error': 'Tidak ada mobil yang dipilih'})

if __name__ == '__main__':
    app.run(debug=True)
'''
    
    with open('app.py', 'w') as f:
        f.write(app_content)
    print("Created: app.py")
    
    # Create models/__init__.py
    with open('models/__init__.py', 'w') as f:
        f.write('')
    print("Created: models/__init__.py")
    
    # Create models/yolo_model.py (simplified)
    yolo_model_content = '''import cv2
import numpy as np
import base64

class YOLOMobilDetector:
    def __init__(self):
        # This is a mock implementation
        # In production, load actual YOLO model here
        pass
    
    def detect_and_measure(self, image, mobil_reference):
        # Mock implementation for testing
        img_copy = image.copy()
        height, width = img_copy.shape[:2]
        
        # Draw bounding box (mock detection)
        cv2.rectangle(img_copy, (100, 100), (width-100, height-100), (0, 255, 0), 3)
        
        # Add measurements text
        cv2.putText(img_copy, f'Detected Car - {mobil_reference["nama"]}', (100, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(img_copy, f'Length: {mobil_reference["panjang"]}m', (100, height-50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img_copy, f'Width: {mobil_reference["lebar"]}m', (100, height-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Convert to base64
        _, buffer = cv2.imencode('.jpg', img_copy)
        image_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return {
            'success': True,
            'detections': 1,
            'measurements': {
                'panjang': mobil_reference['panjang'],
                'lebar': mobil_reference['lebar'],
                'tinggi': mobil_reference['tinggi']
            },
            'reference_mobil': mobil_reference['nama'],
            'image_result': image_base64
        }
'''
    
    with open('models/yolo_model.py', 'w') as f:
        f.write(yolo_model_content)
    print("Created: models/yolo_model.py")
    
    # Create templates/index.html
    index_html_content = '''<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Sistem Pengukuran Mobil - YOLO</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body {
            background-color: #f8f9fa;
        }
        .card {
            box-shadow: 0 0.125rem 0.25rem rgba(0, 0, 0, 0.075);
            border: 1px solid rgba(0, 0, 0, 0.125);
        }
        .card-header {
            background-color: #007bff;
            color: white;
            font-weight: bold;
        }
        #imageResult img {
            max-width: 100%;
            height: auto;
            border: 2px solid #dee2e6;
            border-radius: 0.375rem;
        }
        .measurement-table {
            width: 100%;
            border-collapse: collapse;
        }
        .measurement-table td {
            padding: 0.5rem;
            border-bottom: 1px solid #dee2e6;
        }
        .measurement-table td:first-child {
            font-weight: bold;
            width: 40%;
        }
    </style>
</head>
<body>
    <div class="container mt-4">
        <h1 class="text-center mb-4">Sistem Pengukuran Mobil dengan YOLO</h1>
        
        <div class="row">
            <!-- Pilihan Mobil -->
            <div class="col-md-4">
                <div class="card">
                    <div class="card-header">
                        <h5>Pilih Mobil Referensi</h5>
                    </div>
                    <div class="card-body">
                        <div class="mb-3">
                            <label class="form-label">Pilih Mobil:</label>
                            <select class="form-select" id="mobilSelect">
                                <option value="">-- Pilih Mobil --</option>
                                {% for mobil in mobil_list %}
                                <option value="{{ mobil.id }}">{{ mobil.nama }}</option>
                                {% endfor %}
                            </select>
                        </div>
                        
                        <div id="mobilDetails" class="mt-3" style="display: none;">
                            <h6>Detail Mobil:</h6>
                            <table class="table table-sm">
                                <tr>
                                    <td>Panjang:</td>
                                    <td id="detailPanjang">-</td>
                                </tr>
                                <tr>
                                    <td>Lebar:</td>
                                    <td id="detailLebar">-</td>
                                </tr>
                                <tr>
                                    <td>Tinggi:</td>
                                    <td id="detailTinggi">-</td>
                                </tr>
                                <tr>
                                    <td>Wheelbase:</td>
                                    <td id="detailWheelbase">-</td>
                                </tr>
                            </table>
                            <button id="selectMobilBtn" class="btn btn-primary btn-sm">Gunakan Mobil Ini</button>
                        </div>
                    </div>
                </div>

                <!-- Tambah Mobil Baru -->
                <div class="card mt-3">
                    <div class="card-header">
                        <h5>Tambah Mobil Baru</h5>
                    </div>
                    <div class="card-body">
                        <form id="addMobilForm">
                            <div class="mb-2">
                                <input type="text" class="form-control form-control-sm" placeholder="Nama Mobil" id="namaMobil" required>
                            </div>
                            <div class="row">
                                <div class="col-6">
                                    <input type="number" step="0.001" class="form-control form-control-sm" placeholder="Panjang (m)" id="panjangMobil" required>
                                </div>
                                <div class="col-6">
                                    <input type="number" step="0.001" class="form-control form-control-sm" placeholder="Lebar (m)" id="lebarMobil" required>
                                </div>
                            </div>
                            <div class="row mt-2">
                                <div class="col-6">
                                    <input type="number" step="0.001" class="form-control form-control-sm" placeholder="Tinggi (m)" id="tinggiMobil" required>
                                </div>
                                <div class="col-6">
                                    <input type="number" step="0.001" class="form-control form-control-sm" placeholder="Wheelbase (m)" id="wheelbaseMobil" required>
                                </div>
                            </div>
                            <button type="submit" class="btn btn-success btn-sm mt-2 w-100">Tambah Mobil</button>
                        </form>
                    </div>
                </div>

                <!-- Mobil Terpilih -->
                <div class="card mt-3">
                    <div class="card-header">
                        <h5>Mobil Terpilih</h5>
                    </div>
                    <div class="card-body">
                        <div id="selectedMobilInfo">
                            <p class="text-muted">Belum ada mobil yang dipilih</p>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Area Pengukuran -->
            <div class="col-md-8">
                <div class="card">
                    <div class="card-header">
                        <h5>Pengukuran dengan YOLO</h5>
                    </div>
                    <div class="card-body">
                        <div id="uploadArea">
                            <input type="file" id="imageUpload" accept="image/*" class="form-control">
                            <button id="processBtn" class="btn btn-primary mt-2" disabled>Proses Pengukuran</button>
                        </div>
                        
                        <div id="results" class="mt-4" style="display: none;">
                            <h6>Hasil Pengukuran:</h6>
                            <div id="measurementResults"></div>
                            <div id="imageResult" class="mt-3"></div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/js/bootstrap.bundle.min.js"></script>
    <script>
        // Load mobil details when selected
        document.getElementById('mobilSelect').addEventListener('change', function() {
            const mobilId = this.value;
            const detailsDiv = document.getElementById('mobilDetails');
            
            if (mobilId) {
                fetch(`/get_mobil_details/${mobilId}`)
                    .then(response => response.json())
                    .then(data => {
                        document.getElementById('detailPanjang').textContent = data.panjang + ' m';
                        document.getElementById('detailLebar').textContent = data.lebar + ' m';
                        document.getElementById('detailTinggi').textContent = data.tinggi + ' m';
                        document.getElementById('detailWheelbase').textContent = data.wheelbase + ' m';
                        detailsDiv.style.display = 'block';
                    });
            } else {
                detailsDiv.style.display = 'none';
            }
        });

        // Select mobil for measurement
        document.getElementById('selectMobilBtn').addEventListener('click', function() {
            const mobilId = document.getElementById('mobilSelect').value;
            
            fetch('/select_mobil', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ mobil_id: parseInt(mobilId) })
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    updateSelectedMobilInfo(data.mobil);
                    document.getElementById('processBtn').disabled = false;
                    showAlert('Mobil berhasil dipilih!', 'success');
                } else {
                    showAlert('Gagal memilih mobil', 'error');
                }
            });
        });

        // Add new mobil
        document.getElementById('addMobilForm').addEventListener('submit', function(e) {
            e.preventDefault();
            
            const formData = {
                nama: document.getElementById('namaMobil').value,
                panjang: document.getElementById('panjangMobil').value,
                lebar: document.getElementById('lebarMobil').value,
                tinggi: document.getElementById('tinggiMobil').value,
                wheelbase: document.getElementById('wheelbaseMobil').value
            };
            
            fetch('/add_mobil', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(formData)
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    showAlert('Mobil berhasil ditambahkan!', 'success');
                    document.getElementById('addMobilForm').reset();
                    // Reload page to update select options
                    location.reload();
                } else {
                    showAlert('Gagal menambah mobil', 'error');
                }
            });
        });

        // Process image measurement
        document.getElementById('processBtn').addEventListener('click', function() {
            const fileInput = document.getElementById('imageUpload');
            const file = fileInput.files[0];
            
            if (!file) {
                showAlert('Pilih gambar terlebih dahulu', 'error');
                return;
            }
            
            const formData = new FormData();
            formData.append('image', file);
            
            fetch('/process_image', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                if (data.error) {
                    showAlert(data.error, 'error');
                } else {
                    displayResults(data);
                }
            })
            .catch(error => {
                console.error('Error:', error);
                showAlert('Terjadi kesalahan saat memproses gambar', 'error');
            });
        });

        // Enable process button when image is selected
        document.getElementById('imageUpload').addEventListener('change', function() {
            const selectedMobil = document.getElementById('selectedMobilInfo').querySelector('.text-muted');
            if (!selectedMobil && this.files.length > 0) {
                document.getElementById('processBtn').disabled = false;
            }
        });

        function updateSelectedMobilInfo(mobil) {
            const selectedDiv = document.getElementById('selectedMobilInfo');
            selectedDiv.innerHTML = `
                <h6>${mobil.nama}</h6>
                <table class="measurement-table">
                    <tr><td>Panjang:</td><td>${mobil.panjang} m</td></tr>
                    <tr><td>Lebar:</td><td>${mobil.lebar} m</td></tr>
                    <tr><td>Tinggi:</td><td>${mobil.tinggi} m</td></tr>
                    <tr><td>Wheelbase:</td><td>${mobil.wheelbase} m</td></tr>
                </table>
            `;
        }

        function displayResults(data) {
            const resultsDiv = document.getElementById('results');
            const measurementDiv = document.getElementById('measurementResults');
            const imageDiv = document.getElementById('imageResult');
            
            measurementDiv.innerHTML = `
                <table class="table table-bordered">
                    <tr>
                        <th>Parameter</th>
                        <th>Hasil Pengukuran</th>
                        <th>Referensi</th>
                    </tr>
                    <tr>
                        <td>Panjang</td>
                        <td>${data.measurements.panjang} m</td>
                        <td>${data.reference_mobil}</td>
                    </tr>
                    <tr>
                        <td>Lebar</td>
                        <td>${data.measurements.lebar} m</td>
                        <td>${data.reference_mobil}</td>
                    </tr>
                    <tr>
                        <td>Tinggi</td>
                        <td>${data.measurements.tinggi} m</td>
                        <td>${data.reference_mobil}</td>
                    </tr>
                </table>
                <p><strong>Jumlah Mobil Terdeteksi:</strong> ${data.detections}</p>
            `;
            
            if (data.image_result) {
                imageDiv.innerHTML = `<img src="data:image/jpeg;base64,${data.image_result}" alt="Hasil Deteksi">`;
            } else {
                imageDiv.innerHTML = '<p class="text-muted">Gambar hasil tidak tersedia</p>';
            }
            
            resultsDiv.style.display = 'block';
        }

        function showAlert(message, type) {
            const alertClass = type === 'success' ? 'alert-success' : 'alert-danger';
            const alertDiv = document.createElement('div');
            alertDiv.className = `alert ${alertClass} alert-dismissible fade show`;
            alertDiv.innerHTML = `
                ${message}
                <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
            `;
            
            document.querySelector('.container').insertBefore(alertDiv, document.querySelector('.container').firstChild);
            
            setTimeout(() => {
                alertDiv.remove();
            }, 5000);
        }

        // Load selected mobil on page load
        document.addEventListener('DOMContentLoaded', function() {
            fetch('/get_selected_mobil')
                .then(response => response.json())
                .then(data => {
                    if (!data.error) {
                        updateSelectedMobilInfo(data);
                        document.getElementById('processBtn').disabled = false;
                    }
                });
        });
    </script>
</body>
</html>
'''
    
    with open('templates/index.html', 'w') as f:
        f.write(index_html_content)
    print("Created: templates/index.html")
    
    # Create data/mobil_data.json
    mobil_data = {
        "mobil_list": [
            {
                "id": 1,
                "nama": "Toyota Avanza",
                "panjang": 4.195,
                "lebar": 1.660,
                "tinggi": 1.695,
                "wheelbase": 2.655
            },
            {
                "id": 2,
                "nama": "Honda Civic",
                "panjang": 4.649,
                "lebar": 1.799,
                "tinggi": 1.416,
                "wheelbase": 2.735
            },
            {
                "id": 3,
                "nama": "Toyota Fortuner",
                "panjang": 4.795,
                "lebar": 1.855,
                "tinggi": 1.835,
                "wheelbase": 2.745
            }
        ]
    }
    
    with open('data/mobil_data.json', 'w') as f:
        json.dump(mobil_data, f, indent=4)
    print("Created: data/mobil_data.json")
    
    print("\\nProject setup completed successfully!")
    print("Now run these commands:")
    print("1. pip install -r requirements.txt")
    print("2. python app.py")

if __name__ == '__main__':
    create_project_structure()