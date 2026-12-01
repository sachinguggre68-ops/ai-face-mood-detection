"""
AI-Based Face and Mood Detection System
======================================
College-Level AI/ML Project
Main Flask Application Server
"""

import os
import sys
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import time
import base64
import threading
import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify, request, send_from_directory
import json

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_results")

# Import custom detection utilities and database helper
from utils.face_detection import FaceDetector, draw_face_annotations
from utils.expression_detection import ExpressionRecognizer
from database.db_helper import init_db, add_detection, get_history, clear_history, get_statistics

app = Flask(__name__)
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

# Initialize database on startup
init_db()

# Initialize AI models
face_detector = FaceDetector()
expression_recognizer = ExpressionRecognizer()


class CameraStream:
    """
    Manages webcam capture in a dedicated background thread
    to provide smooth frame rates, multi-client streaming,
    and graceful error handling if the camera is unplugged or busy.
    """

    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.cap = None
        self.is_running = False
        self.lock = threading.Lock()
        self.current_frame = None
        self.latest_detections = {
            'face_count': 0,
            'faces': [],
            'timestamp': time.time(),
            'status': 'Camera Inactive'
        }
        self.last_db_log_time = 0
        self.auto_log_interval = 4.0  # Log detection to database every 4 seconds max

    def start(self):
        """Starts video capture stream."""
        with self.lock:
            if self.is_running:
                return True, "Camera is already running"

            try:
                # DirectShow backend on Windows is fast and reliable
                backend = cv2.CAP_DSHOW if sys.platform.startswith('win') else cv2.CAP_ANY
                self.cap = cv2.VideoCapture(self.camera_index, backend)
                if not self.cap.isOpened():
                    # Fallback to default backend
                    self.cap = cv2.VideoCapture(self.camera_index)

                if not self.cap.isOpened():
                    self.cap = None
                    return False, "Could not open camera device. Please check connection or permissions."

                # Set standard capture resolution
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.is_running = True

                # Start worker thread
                thread = threading.Thread(target=self._update_loop, daemon=True)
                thread.start()
                return True, "Camera started successfully"
            except Exception as e:
                self.is_running = False
                return False, f"Camera error: {str(e)}"

    def stop(self):
        """Stops video capture stream safely."""
        with self.lock:
            self.is_running = False
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
            self.latest_detections = {
                'face_count': 0,
                'faces': [],
                'timestamp': time.time(),
                'status': 'Camera Stopped'
            }
            expression_recognizer.reset_smoothing()
            return True, "Camera stopped"

    def _update_loop(self):
        """Worker thread loop to read frames and run AI inference."""
        while self.is_running:
            if self.cap is None or not self.cap.isOpened():
                break

            ret, frame = self.cap.read()
            if not ret or frame is None:
                time.sleep(0.05)
                continue

            # Mirror frame for natural webcam user experience
            frame = cv2.flip(frame, 1)

            # 1. Detect faces
            faces = face_detector.detect_faces(frame)
            faces_info = []

            for idx, f in enumerate(faces):
                x, y, w, h = f['box']
                # Crop face with safety margin
                pad_x = int(w * 0.05)
                pad_y = int(h * 0.05)
                y1 = max(0, y - pad_y)
                y2 = min(frame.shape[0], y + h + pad_y)
                x1 = max(0, x - pad_x)
                x2 = min(frame.shape[1], x + w + pad_x)
                face_crop = frame[y1:y2, x1:x2]

                # 2. Recognize expression with temporal smoothing
                pred = expression_recognizer.predict(face_crop, track_id=idx + 1, smooth=True)

                faces_info.append({
                    'person_id': idx + 1,
                    'box': (x, y, w, h),
                    'expression': pred['expression'],
                    'confidence': pred['confidence'],
                    'emoji': pred['emoji'],
                    'color_bgr': pred['color_bgr'],
                    'color_hex': pred['color_hex'],
                    'probabilities': pred['probabilities'],
                    'description': pred['description']
                })

            # 3. Draw annotations on frame
            annotated_frame = draw_face_annotations(frame, faces_info)

            # Store detection data and frame
            with self.lock:
                self.current_frame = annotated_frame
                self.latest_detections = {
                    'face_count': len(faces_info),
                    'faces': faces_info,
                    'timestamp': time.time(),
                    'status': 'Active'
                }

            # Periodic automatic database logging
            now = time.time()
            if len(faces_info) > 0 and (now - self.last_db_log_time) >= self.auto_log_interval:
                try:
                    primary_face = faces_info[0]
                    add_detection(
                        expression=primary_face['expression'],
                        confidence=primary_face['confidence'],
                        face_count=len(faces_info),
                        notes=f"Detected {len(faces_info)} face(s)"
                    )
                    self.last_db_log_time = now
                except Exception as log_err:
                    print(f"[AutoLog] Error logging detection: {log_err}")

            time.sleep(0.02)  # Cap loop around ~30-40 FPS

    def get_frame_bytes(self):
        """Returns the current frame compressed as JPEG bytes."""
        with self.lock:
            if not self.is_running or self.current_frame is None:
                # Return standby placeholder image
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.rectangle(placeholder, (0, 0), (640, 480), (30, 33, 40), -1)
                cv2.putText(placeholder, "CAMERA INACTIVE", (180, 220),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (180, 180, 180), 2, cv2.LINE_AA)
                cv2.putText(placeholder, "Click 'Start Camera' to begin detection", (120, 260),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1, cv2.LINE_AA)
                _, buffer = cv2.imencode('.jpg', placeholder)
                return buffer.tobytes()

            _, buffer = cv2.imencode('.jpg', self.current_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return buffer.tobytes()


camera = CameraStream()


# -------------------------------------------------------------
# Frontend Routes
# -------------------------------------------------------------

@app.route('/')
def home():
    """Renders Dashboard as primary landing page."""
    return render_template('dashboard.html')


@app.route('/detection')
def detection():
    """Renders Live Camera Detection page."""
    return render_template('detection.html')


@app.route('/dashboard')
def dashboard():
    """Renders Analytics Dashboard page."""
    return render_template('dashboard.html')


@app.route('/history')
def history():
    """Renders Detection History table page."""
    return render_template('history.html')


@app.route('/image-analysis')
def image_analysis():
    """Renders Image Analysis page."""
    return render_template('image_analysis.html')


@app.route('/settings')
def settings():
    """Renders Application Settings page."""
    return render_template('settings.html')


@app.route('/about')
def about():
    """Renders Project Documentation / About page."""
    return render_template('about.html')


# -------------------------------------------------------------
# Streaming & Camera APIs
# -------------------------------------------------------------

def generate_video_stream():
    """Generator for streaming live MJPEG frames to the browser."""
    while True:
        frame_bytes = camera.get_frame_bytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.04)


@app.route('/video_feed')
def video_feed():
    """MJPEG Video Feed route."""
    return Response(generate_video_stream(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/camera/start', methods=['POST'])
def api_camera_start():
    """Starts camera detection."""
    success, message = camera.start()
    return jsonify({'success': success, 'message': message})


@app.route('/api/camera/stop', methods=['POST'])
def api_camera_stop():
    """Stops camera detection."""
    success, message = camera.stop()
    return jsonify({'success': success, 'message': message})


@app.route('/api/camera/status', methods=['GET'])
def api_camera_status():
    """Returns current camera status."""
    return jsonify({
        'is_active': camera.is_running,
        'detections': camera.latest_detections
    })


@app.route('/api/current_detections', methods=['GET'])
def api_current_detections():
    """Returns real-time detection data for the active camera stream."""
    return jsonify(camera.latest_detections)


@app.route('/api/process_frame', methods=['POST'])
def api_process_frame():
    """
    Alternative Browser-side WebRTC pipeline:
    Accepts base64-encoded frame from client-side HTML5 canvas,
    runs face detection and expression recognition, and returns JSON.
    This guarantees camera detection works even if the server cannot
    directly lock the hardware webcam!
    """
    try:
        data = request.get_json(force=True)
        image_data = data.get('image', '')

        if not image_data or ',' not in image_data:
            return jsonify({'error': 'Invalid image format'}), 400

        header, encoded = image_data.split(',', 1)
        image_bytes = base64.b64decode(encoded)
        np_arr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({'error': 'Failed to decode image'}), 400

        h, w = frame.shape[:2]

        # Detect faces
        faces = face_detector.detect_faces(frame)
        faces_info = []

        for idx, f in enumerate(faces):
            fx, fy, fw, fh = f['box']
            face_crop = frame[fy:fy + fh, fx:fx + fw]
            pred = expression_recognizer.predict(face_crop, track_id=idx + 1, smooth=True)

            faces_info.append({
                'person_id': idx + 1,
                'box': [int(fx), int(fy), int(fw), int(fh)],
                'box_rel': [round(fx / w, 4), round(fy / h, 4), round(fw / w, 4), round(fh / h, 4)],
                'expression': pred['expression'],
                'confidence': pred['confidence'],
                'emoji': pred['emoji'],
                'color_hex': pred['color_hex'],
                'probabilities': pred['probabilities'],
                'description': pred['description']
            })

        # Check if client asked to log this snapshot
        if data.get('log_detection', False) and len(faces_info) > 0:
            top_face = faces_info[0]
            add_detection(
                expression=top_face['expression'],
                confidence=top_face['confidence'],
                face_count=len(faces_info),
                notes="Browser webcam snapshot"
            )

        return jsonify({
            'success': True,
            'face_count': len(faces_info),
            'faces': faces_info
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/analyze_image', methods=['POST'])
def api_analyze_image():
    """
    Analyzes an uploaded still image for faces and expressions.
    Supports multipart file upload or base64 JSON payload.
    Returns annotated image (base64), faces count, bounding boxes,
    predicted expressions, confidence scores, and probability distribution.
    """
    try:
        frame = None
        if 'file' in request.files or 'image' in request.files:
            uploaded_file = request.files.get('file') or request.files.get('image')
            if uploaded_file and uploaded_file.filename != '':
                file_bytes = uploaded_file.read()
                np_arr = np.frombuffer(file_bytes, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        elif request.is_json:
            data = request.get_json(silent=True) or {}
            image_data = data.get('image', '')
            if ',' in image_data:
                _, encoded = image_data.split(',', 1)
            else:
                encoded = image_data
            if encoded:
                image_bytes = base64.b64decode(encoded)
                np_arr = np.frombuffer(image_bytes, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None or frame.size == 0:
            return jsonify({'success': False, 'error': 'No valid image provided or image decoding failed.'}), 400

        h, w = frame.shape[:2]
        # Keep reasonable aspect ratio for inference if large
        max_dim = 1280
        scale = 1.0
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]

        faces = face_detector.detect_faces(frame)
        faces_info = []

        for idx, f in enumerate(faces):
            fx, fy, fw, fh = f['box']
            face_crop = frame[fy:fy + fh, fx:fx + fw]
            pred = expression_recognizer.predict(face_crop, track_id=idx + 1, smooth=False)

            faces_info.append({
                'person_id': idx + 1,
                'box': [int(fx), int(fy), int(fw), int(fh)],
                'box_rel': [round(fx / w, 4), round(fy / h, 4), round(fw / w, 4), round(fh / h, 4)],
                'expression': pred['expression'],
                'confidence': pred['confidence'],
                'is_uncertain': pred.get('is_uncertain', False),
                'emoji': pred['emoji'],
                'color_hex': pred['color_hex'],
                'probabilities': pred['probabilities'],
                'description': pred['description']
            })

        # Draw annotations on image
        annotated_frame = draw_face_annotations(frame, faces_info)
        _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        annotated_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer).decode('utf-8')

        # Optional: log to history if requested
        if request.args.get('log', 'false').lower() == 'true' and len(faces_info) > 0:
            top_face = faces_info[0]
            add_detection(
                expression=top_face['expression'],
                confidence=top_face['confidence'],
                face_count=len(faces_info),
                notes="Uploaded Image Analysis"
            )

        return jsonify({
            'success': True,
            'face_count': len(faces_info),
            'faces': faces_info,
            'annotated_image': annotated_b64,
            'dimensions': {'width': w, 'height': h}
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# -------------------------------------------------------------
# Database & Statistics APIs
# -------------------------------------------------------------

@app.route('/api/history', methods=['GET'])
def api_get_history():
    """Retrieves detection history logs."""
    limit = request.args.get('limit', 100, type=int)
    records = get_history(limit=limit)
    return jsonify({'records': records, 'count': len(records)})


@app.route('/api/history/add', methods=['POST'])
def api_add_history():
    """Manually logs a detection record."""
    data = request.get_json(force=True)
    expression = data.get('expression', 'Neutral')
    confidence = data.get('confidence', 75.0)
    face_count = data.get('face_count', 1)
    notes = data.get('notes', 'Manual save')

    record_id = add_detection(expression, confidence, face_count, notes)
    return jsonify({'success': True, 'id': record_id})


@app.route('/api/history/clear', methods=['POST'])
def api_clear_history():
    """Clears all logged history entries."""
    clear_history()
    return jsonify({'success': True, 'message': 'Detection history cleared successfully'})


@app.route('/api/stats', methods=['GET'])
def api_stats():
    """Returns analytics data for the dashboard and Chart.js charts."""
    stats = get_statistics()
    return jsonify(stats)


@app.route('/training_results/<path:filename>')
def serve_training_results(filename):
    """Serves generated training graphs and evaluation charts."""
    return send_from_directory(RESULTS_DIR, filename)


@app.route('/api/model/metrics', methods=['GET'])
def api_model_metrics():
    """Returns actual trained model evaluation and training metrics."""
    eval_json = os.path.join(RESULTS_DIR, "evaluation_metrics.json")
    train_json = os.path.join(RESULTS_DIR, "training_metrics.json")
    
    evaluation = {}
    if os.path.exists(eval_json):
        try:
            with open(eval_json, "r") as f:
                evaluation = json.load(f)
        except Exception as e:
            print(f"[API Metrics] Error reading evaluation_metrics.json: {e}")

    training = {}
    if os.path.exists(train_json):
        try:
            with open(train_json, "r") as f:
                training = json.load(f)
        except Exception as e:
            print(f"[API Metrics] Error reading training_metrics.json: {e}")

    return jsonify({
        "status": "success",
        "has_metrics": bool(evaluation or training),
        "evaluation": evaluation,
        "training": training,
        "graphs": {
            "accuracy": os.path.exists(os.path.join(RESULTS_DIR, "accuracy.png")),
            "loss": os.path.exists(os.path.join(RESULTS_DIR, "loss.png")),
            "confusion_matrix": os.path.exists(os.path.join(RESULTS_DIR, "confusion_matrix.png")),
            "class_distribution": os.path.exists(os.path.join(RESULTS_DIR, "class_distribution.png"))
        }
    })


if __name__ == '__main__':
    print("=" * 65)
    print("[SERVER] Starting AI Face & Mood Detection System Web Server")
    print("[SERVER] Live URL: http://127.0.0.1:5000")
    print("=" * 65)
    app.run(host='127.0.0.1', port=5000, debug=False, threaded=True)
