"""
Automated System Verification and Unit Test Suite
-------------------------------------------------
Comprehensive automated test suite for the AI Face & Mood Detection System.
Tests:
1. SQLite Database operations & statistics aggregation.
2. OpenCV YuNet DNN face detection & visual annotations.
3. EmotionCNN deep architecture & PyTorch forward pass.
4. Grayscale & [-1.0, 1.0] image preprocessing pipeline.
5. Prediction output schema & probability range validation.
6. Explicit class-label mapping integrity.
7. Safe handling of empty, tiny, and invalid face crops.
8. Missing model weights handling and graceful fallback.
9. Temporal moving-average smoothing and state reset.
10. Repeated inference efficiency (in-memory model reuse).
11. Flask web routes and REST API endpoints.
"""

import sys
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import os
import cv2
import json
import base64
import time
import numpy as np
import torch

print("=" * 70)
print("🧪 RUNNING COMPREHENSIVE AI FACE & MOOD DETECTION TEST SUITE")
print("=" * 70)

# -------------------------------------------------------------
# 1. Database Operations & Logging Compatibility
# -------------------------------------------------------------
print("\n[Test 1/11] Database Operations & Logging Compatibility...")
from database.db_helper import init_db, add_detection, get_history, get_statistics, clear_history

init_db()
rec_id = add_detection("Happy", 92.4, 1, "Automated unit test record")
assert rec_id > 0, "Failed to insert test detection"
history = get_history(limit=5)
assert len(history) > 0, "Failed to fetch detection history"
assert history[0]['expression'] == "Happy", "Fetched record expression mismatch"
stats = get_statistics()
assert stats['total_detections'] > 0, "Statistics total_detections calculation failed"
assert 'distribution' in stats, "Missing distribution key in statistics"
print("  [OK] Database init, insert, query, and statistics passed.")

# -------------------------------------------------------------
# 2. Face Detection Module
# -------------------------------------------------------------
print("\n[Test 2/11] Face Detection Module (OpenCV YuNet DNN)...")
from utils.face_detection import FaceDetector, draw_face_annotations

detector = FaceDetector()
# Synthetic test image
test_frame = np.full((320, 320, 3), 220, dtype=np.uint8)
cv2.circle(test_frame, (160, 160), 80, (210, 180, 150), -1)
cv2.circle(test_frame, (130, 140), 10, (50, 50, 50), -1)
cv2.circle(test_frame, (190, 140), 10, (50, 50, 50), -1)
cv2.ellipse(test_frame, (160, 180), (35, 20), 0, 0, 180, (50, 50, 50), 3)

faces = detector.detect_faces(test_frame)
print(f"  Detected {len(faces)} face(s) in synthetic frame.")
annotated = draw_face_annotations(test_frame, [{
    'box': (100, 100, 120, 120),
    'expression': 'Happy',
    'confidence': 95.0,
    'color_bgr': (0, 255, 0),
    'emoji': '😊'
}])
assert annotated.shape == test_frame.shape, "Annotated frame shape mismatch"
print("  [OK] Face detection and annotation drawing passed.")

# -------------------------------------------------------------
# 3. Model Architecture & Forward Pass
# -------------------------------------------------------------
print("\n[Test 3/11] PyTorch EmotionCNN Architecture & Forward Pass...")
from train_model import EmotionCNN

model = EmotionCNN(num_classes=7)
model.eval()
dummy_tensor = torch.randn(2, 1, 48, 48)  # Batch of 2
with torch.no_grad():
    logits = model(dummy_tensor)
assert logits.shape == (2, 7), f"Expected logits shape (2, 7), got {logits.shape}"
probs = torch.softmax(logits, dim=1)
assert probs.shape == (2, 7), "Softmax output shape mismatch"
assert torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-5), "Softmax probabilities must sum to 1.0"
print(f"  [OK] EmotionCNN forward pass: output logits shape {logits.shape} verified.")

# -------------------------------------------------------------
# 4. Image Preprocessing Pipeline
# -------------------------------------------------------------
print("\n[Test 4/11] Image Preprocessing Pipeline...")
from utils.expression_detection import ExpressionRecognizer

recognizer = ExpressionRecognizer()
color_crop = np.random.randint(0, 256, (120, 100, 3), dtype=np.uint8)
prep_tensor = recognizer.preprocess_face(color_crop)

assert prep_tensor is not None, "Preprocessing returned None for valid image"
assert prep_tensor.shape == (1, 1, 48, 48), f"Expected shape (1, 1, 48, 48), got {prep_tensor.shape}"
assert prep_tensor.dtype == np.float32, "Expected float32 normalized tensor"
assert prep_tensor.min() >= -1.05 and prep_tensor.max() <= 1.05, f"Normalization out of bounds: [{prep_tensor.min()}, {prep_tensor.max()}]"
print("  [OK] Preprocessing transforms BGR to 1x1x48x48 normalized to [-1.0, 1.0].")

# -------------------------------------------------------------
# 5. Output Schema & Probability Ranges
# -------------------------------------------------------------
print("\n[Test 5/11] Prediction Output Schema & Probability Ranges...")
face_sample = np.full((100, 100, 3), 180, dtype=np.uint8)
pred = recognizer.predict(face_sample)

required_keys = ['expression', 'confidence', 'emoji', 'color_bgr', 'color_hex', 'probabilities', 'description']
for k in required_keys:
    assert k in pred, f"Missing required prediction key: '{k}'"

assert isinstance(pred['confidence'], (float, int)), "Confidence must be numeric"
assert 0.0 <= pred['confidence'] <= 100.0, f"Confidence out of range: {pred['confidence']}"
assert isinstance(pred['probabilities'], dict), "Probabilities must be a dictionary"
prob_sum = sum(pred['probabilities'].values())
assert abs(prob_sum - 100.0) < 2.0, f"Probabilities must sum to ~100%, got {prob_sum}%"
print(f"  [OK] All 7 schema keys present. Predicted: '{pred['expression']}' ({pred['confidence']}%)")

# -------------------------------------------------------------
# 6. Explicit Class Mapping Integrity
# -------------------------------------------------------------
print("\n[Test 6/11] Explicit Class Mapping Integrity...")
models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
class_map_path = os.path.join(models_dir, "class_names.json")
assert os.path.exists(class_map_path), f"Class names file missing: {class_map_path}"

with open(class_map_path, "r") as f:
    c_map = json.load(f)

expected_classes = {"Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"}
loaded_classes = set(c_map.values())
assert expected_classes == loaded_classes, f"Class mapping mismatch: {loaded_classes} != {expected_classes}"
assert len(c_map) == 7, f"Expected 7 classes, got {len(c_map)}"
print(f"  [OK] Class names mapping verified: {c_map}")

# -------------------------------------------------------------
# 7. Safe Handling of Empty and Invalid Face Crops
# -------------------------------------------------------------
print("\n[Test 7/11] Handling of Empty & Invalid Face Crops...")
empty_crop = None
zero_crop = np.zeros((0, 0, 3), dtype=np.uint8)
tiny_crop = np.zeros((2, 2, 3), dtype=np.uint8)

res_none = recognizer.predict(empty_crop)
res_zero = recognizer.predict(zero_crop)
res_tiny = recognizer.predict(tiny_crop)

for res, label in [(res_none, "None"), (res_zero, "0x0 crop"), (res_tiny, "2x2 crop")]:
    assert res['expression'] == "Uncertain", f"Expected 'Uncertain' for {label}, got {res['expression']}"
    assert res['confidence'] == 0.0, f"Expected 0.0 confidence for {label}"
    assert res['is_uncertain'] is True, f"Expected is_uncertain=True for {label}"
    for k in required_keys:
        assert k in res, f"Missing key '{k}' in safe fallback result for {label}"
print("  [OK] Invalid crops handled gracefully with 'Uncertain' safe fallback.")

# -------------------------------------------------------------
# 8. Missing Model Weights Handling
# -------------------------------------------------------------
print("\n[Test 8/11] Missing Model Weights Graceful Fallback...")
dummy_recognizer = ExpressionRecognizer(target_size=(48, 48))
dummy_recognizer._load_model = lambda: None  # Prevent reloading from disk
dummy_recognizer.model = None
dummy_recognizer.onnx_session = None
res_missing = dummy_recognizer.predict(face_sample)
assert res_missing is not None, "Predictor crashed when models are None"
assert res_missing['expression'] in ["Uncertain", "Neutral"], "Unexpected fallback expression"
print("  [OK] Missing model weights handled gracefully without crashing.")

# -------------------------------------------------------------
# 9. Temporal Moving-Average Smoothing & State Reset
# -------------------------------------------------------------
print("\n[Test 9/11] Temporal Moving-Average Smoothing & State Reset...")
recognizer.reset_smoothing()

# Feed 5 consecutive frames for track_id 1
test_crop1 = np.full((80, 80, 3), 150, dtype=np.uint8)
r1 = recognizer.predict(test_crop1, track_id=1, smooth=True)
r2 = recognizer.predict(test_crop1, track_id=1, smooth=True)
r3 = recognizer.predict(test_crop1, track_id=1, smooth=True)

assert 1 in recognizer._history, "Track 1 history was not tracked"
assert len(recognizer._history[1]) == 3, f"Expected 3 history items, got {len(recognizer._history[1])}"

# Reset smoothing
recognizer.reset_smoothing(track_id=1)
assert 1 not in recognizer._history, "Track 1 was not removed after reset_smoothing(1)"

recognizer.predict(test_crop1, track_id=2, smooth=True)
recognizer.reset_smoothing()  # Global reset
assert len(recognizer._history) == 0, "Global reset_smoothing() failed to clear all tracks"
print("  [OK] Temporal smoothing buffer and reset_smoothing() verified.")

# -------------------------------------------------------------
# 10. Repeated Inference Efficiency (In-Memory Model Reuse)
# -------------------------------------------------------------
print("\n[Test 10/11] Repeated Inference Efficiency (50 frames)...")
t0 = time.time()
for _ in range(50):
    _ = recognizer.predict(test_crop1, track_id=1, smooth=False)
elapsed = time.time() - t0
fps = 50.0 / elapsed
print(f"  Processed 50 frames in {elapsed:.3f}s ({fps:.1f} FPS) without reloading model.")
assert fps > 10.0, f"Inference too slow ({fps:.1f} FPS), model might be reloading"
print("  [OK] Repeated inference test passed.")

# -------------------------------------------------------------
# 11. Flask Routes and REST API Endpoints
# -------------------------------------------------------------
print("\n[Test 11/11] Flask Web Server Routes and REST APIs...")
from app import app

client = app.test_client()

routes = ['/', '/detection', '/dashboard', '/history', '/about', '/image-analysis', '/settings']
for r in routes:
    res = client.get(r)
    assert res.status_code == 200, f"Route {r} returned HTTP {res.status_code}"
    print(f"  [OK] Route '{r}' returned HTTP 200 OK")

res_stats = client.get('/api/stats')
assert res_stats.status_code == 200 and 'distribution' in res_stats.get_json()
print("  [OK] API /api/stats: HTTP 200 OK")

res_hist = client.get('/api/history')
assert res_hist.status_code == 200 and 'records' in res_hist.get_json()
print("  [OK] API /api/history: HTTP 200 OK")

res_cam = client.get('/api/camera/status')
assert res_cam.status_code == 200
print("  [OK] API /api/camera/status: HTTP 200 OK")

_, encoded_img = cv2.imencode('.jpg', test_frame)
b64_str = "data:image/jpeg;base64," + base64.b64encode(encoded_img).decode('utf-8')
res_proc = client.post('/api/process_frame', json={'image': b64_str, 'log_detection': False})
assert res_proc.status_code == 200 and res_proc.get_json().get('success') is True
print("  [OK] API /api/process_frame (WebRTC pipeline): HTTP 200 OK")

res_analyze = client.post('/api/analyze_image', json={'image': b64_str})
assert res_analyze.status_code == 200 and res_analyze.get_json().get('success') is True
print("  [OK] API /api/analyze_image (Still Image Analysis): HTTP 200 OK")

res_metrics = client.get('/api/model/metrics')
assert res_metrics.status_code == 200 and res_metrics.get_json().get('status') == 'success'
print("  [OK] API /api/model/metrics: HTTP 200 OK")

print("\n" + "=" * 70)
print("🎉 ALL 11 UNIT AND SYSTEM TESTS PASSED SUCCESSFULLY! (100% PASS)")
print("=" * 70)
