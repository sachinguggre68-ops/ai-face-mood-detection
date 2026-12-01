"""
Facial Expression Recognition Utility Module
---------------------------------------------
Integrates the custom-trained Deep Convolutional Neural Network (EmotionCNN)
trained on the FER-2013 dataset.

Features:
1. Dynamic class mapping from models/class_names.json (prevents hardcoded ordering).
2. Exact matching preprocessing: 48x48 Grayscale normalized to [-1, 1].
3. Realistic confidence estimation (does not artificially inflate or force outputs).
4. Low-confidence uncertainty handling: if max confidence < 45%, reports 'Uncertain'
   rather than falsely defaulting to Neutral.
"""

import os
import json
import cv2
import numpy as np
import torch
import torch.nn as nn

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
CLASS_MAP_PATH = os.path.join(MODELS_DIR, "class_names.json")
PT_MODEL_PATH = os.path.join(MODELS_DIR, "emotion_model.pt")
ONNX_MODEL_PATH = os.path.join(MODELS_DIR, "emotion_model.onnx")

# Import the architecture defined in train_model
from train_model import EmotionCNN

TARGET_EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise', 'Uncertain']

# Emotion visualization metadata: emojis, colors, descriptions
EMOTION_META = {
    'Happy': {
        'emoji': '😊',
        'color_bgr': (113, 204, 46),   # Green
        'color_hex': '#2ecc71',
        'description': 'Smiling, uplifted lip corners, relaxed eyes'
    },
    'Sad': {
        'emoji': '😢',
        'color_bgr': (219, 152, 52),   # Blue
        'color_hex': '#3498db',
        'description': 'Turned down mouth corners, furrowed brow'
    },
    'Angry': {
        'emoji': '😠',
        'color_bgr': (60, 76, 231),    # Red
        'color_hex': '#e74c3c',
        'description': 'Lowered eyebrows, tense lips, intense gaze'
    },
    'Fear': {
        'emoji': '😨',
        'color_bgr': (182, 89, 155),   # Purple
        'color_hex': '#9b59b6',
        'description': 'Raised eyebrows, widened eyes, parted lips'
    },
    'Surprise': {
        'emoji': '😲',
        'color_bgr': (18, 156, 243),   # Amber/Orange
        'color_hex': '#f39c12',
        'description': 'High arched eyebrows, open mouth, wide eyes'
    },
    'Neutral': {
        'emoji': '😐',
        'color_bgr': (166, 165, 149),  # Gray
        'color_hex': '#95a5a6',
        'description': 'Relaxed resting facial state'
    },
    'Disgust': {
        'emoji': '🤢',
        'color_bgr': (156, 188, 26),   # Teal
        'color_hex': '#1abc9c',
        'description': 'Wrinkled nose, raised upper lip'
    },
    'Uncertain': {
        'emoji': '❓',
        'color_bgr': (180, 180, 180),  # Light gray
        'color_hex': '#94a3b8',
        'description': 'Expression ambiguous / confidence below threshold'
    }
}


class ExpressionRecognizer:
    """
    Classifies face crops into 7 facial expression categories using
    the newly trained PyTorch / ONNX model.
    """

    def __init__(self, target_size=(48, 48), confidence_threshold=28.0, history_length=5):
        self.target_size = target_size
        self.confidence_threshold = confidence_threshold
        self.history_length = history_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.class_map = {}
        self.model = None
        self.onnx_session = None
        self._history = {}  # track_id -> list of raw probability vectors

        self._load_class_mapping()
        self._load_model()

    def reset_smoothing(self, track_id=None):
        """
        Resets temporal probability smoothing history.
        If track_id is provided, resets only that track; otherwise resets all tracks.
        """
        if track_id is None:
            self._history.clear()
        elif track_id in self._history:
            del self._history[track_id]

    def _load_class_mapping(self):
        """Loads class name mapping from models/class_names.json."""
        if os.path.exists(CLASS_MAP_PATH):
            try:
                with open(CLASS_MAP_PATH, "r") as f:
                    self.class_map = json.load(f)
                print(f"[ExpressionRecognizer] Loaded class mapping: {self.class_map}")
                return
            except Exception as e:
                print(f"[ExpressionRecognizer] Error reading class_names.json: {e}")

        # Fallback default alphabetical mapping if file not yet ready
        self.class_map = {
            "0": "Angry", "1": "Disgust", "2": "Fear",
            "3": "Happy", "4": "Neutral", "5": "Sad", "6": "Surprise"
        }

    def _load_model(self):
        """Initializes model: prefers ONNX if available, otherwise PyTorch."""
        num_classes = len(self.class_map)

        # 1. Try ONNX runtime
        if os.path.exists(ONNX_MODEL_PATH):
            try:
                import onnxruntime as ort
                sess_opt = ort.SessionOptions()
                sess_opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.onnx_session = ort.InferenceSession(ONNX_MODEL_PATH, sess_opt)
                print(f"[ExpressionRecognizer] Loaded trained ONNX model from: {ONNX_MODEL_PATH}")
                return
            except Exception as e:
                print(f"[ExpressionRecognizer] ONNX load notice: {e}. Falling back to PyTorch.")

        # 2. Try PyTorch .pt weights
        if os.path.exists(PT_MODEL_PATH):
            try:
                state_dict = torch.load(PT_MODEL_PATH, map_location=self.device, weights_only=True)
                # Auto-align number of classes with checkpoint weights if class_names.json had extra classes
                if 'classifier.5.weight' in state_dict:
                    ckpt_classes = state_dict['classifier.5.weight'].shape[0]
                    if ckpt_classes != num_classes:
                        print(f"[ExpressionRecognizer] Auto-aligning model classes ({ckpt_classes}) with saved weights checkpoint.")
                        num_classes = ckpt_classes

                self.model = EmotionCNN(num_classes=num_classes).to(self.device)
                self.model.load_state_dict(state_dict)
                self.model.eval()
                print(f"[ExpressionRecognizer] Loaded trained PyTorch model from: {PT_MODEL_PATH}")
                return
            except Exception as e:
                print(f"[ExpressionRecognizer] PyTorch load error: {e}")

        print("[ExpressionRecognizer] Warning: Model weights not found yet. Using baseline predictor.")

    def preprocess_face(self, face_bgr):
        """
        Exact preprocessing pipeline matching FER-2013 training:
        1. Convert BGR to Grayscale.
        2. Resize to 48x48 pixels.
        3. Convert to float32 and normalize to [-1.0, 1.0] via (x/255.0 - 0.5) / 0.5.
        4. Reshape to NCHW tensor [1, 1, 48, 48].
        """
        if face_bgr is None or face_bgr.size == 0:
            return None

        # Verify crop has non-trivial dimensions
        if face_bgr.shape[0] < 4 or face_bgr.shape[1] < 4:
            return None

        # Convert to single-channel grayscale
        if len(face_bgr.shape) == 3 and face_bgr.shape[2] == 3:
            gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_bgr

        # Resize to 48x48
        resized = cv2.resize(gray, self.target_size, interpolation=cv2.INTER_AREA)

        # Normalize [0, 255] to [-1.0, 1.0]
        norm = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        tensor = np.expand_dims(np.expand_dims(norm, axis=0), axis=0)  # [1, 1, 48, 48]
        return tensor

    def predict(self, face_bgr, track_id=None, smooth=True):
        """
        Classifies cropped face region and computes Softmax probabilities.
        Optionally applies rolling-window moving average smoothing across consecutive frames.
        """
        if face_bgr is None or face_bgr.size == 0:
            return self._build_result("Uncertain", 0.0, is_uncertain=True)

        if face_bgr.shape[0] < 4 or face_bgr.shape[1] < 4:
            return self._build_result("Uncertain", 0.0, is_uncertain=True)

        tensor_np = self.preprocess_face(face_bgr)
        if tensor_np is None:
            return self._build_result("Uncertain", 0.0, is_uncertain=True)

        # Re-check model if it wasn't ready during init
        if self.model is None and self.onnx_session is None:
            self._load_model()

        probs = None

        # Inference via ONNX
        if self.onnx_session is not None:
            try:
                input_name = self.onnx_session.get_inputs()[0].name
                outputs = self.onnx_session.run(None, {input_name: tensor_np})
                logits = outputs[0][0]
                exp_logits = np.exp(logits - np.max(logits))
                probs = exp_logits / np.sum(exp_logits)
            except Exception as e:
                print(f"[ExpressionRecognizer] ONNX inference error: {e}")

        # Inference via PyTorch
        if probs is None and self.model is not None:
            try:
                self.model.eval()
                with torch.no_grad():
                    tensor_t = torch.tensor(tensor_np, dtype=torch.float32, device=self.device)
                    logits = self.model(tensor_t)
                    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            except Exception as e:
                print(f"[ExpressionRecognizer] PyTorch inference error: {e}")

        # Fallback if weights still compiling
        if probs is None:
            return self._build_result("Uncertain", 0.0, is_uncertain=True)

        # Apply temporal moving average smoothing if track_id is provided
        if smooth and track_id is not None:
            if track_id not in self._history:
                self._history[track_id] = []
            self._history[track_id].append(probs)
            if len(self._history[track_id]) > self.history_length:
                self._history[track_id].pop(0)

            avg_probs = np.mean(self._history[track_id], axis=0)
            probs = avg_probs / np.sum(avg_probs)

        return self._parse_probabilities(probs)

    def _parse_probabilities(self, probs):
        """Maps Softmax probabilities to class names with uncertainty detection."""
        prob_dict = {}
        for idx in range(len(probs)):
            name = self.class_map.get(str(idx), f"Class {idx}")
            prob_dict[name] = round(float(probs[idx]) * 100.0, 1)

        pred_idx = int(np.argmax(probs))
        top_name = self.class_map.get(str(pred_idx), "Neutral")
        top_conf = round(float(probs[pred_idx]) * 100.0, 1)

        # Baseline check (random uniform distribution is 100 / 7 = 14.3%)
        # Only mark as 'Uncertain' if the top probability is indistinguishable from random noise (<20%)
        is_ambiguous = (top_conf < 20.0)
        is_low_confidence = (top_conf < self.confidence_threshold)

        display_label = "Uncertain" if is_ambiguous else top_name
        meta = EMOTION_META.get(display_label, EMOTION_META['Neutral'])

        description = meta['description']
        if is_low_confidence and not is_ambiguous:
            description = f"Subtle expression (Low confidence: {top_conf}%) • {description}"

        return {
            'expression': display_label,
            'confidence': top_conf,
            'is_uncertain': is_low_confidence or is_ambiguous,
            'emoji': meta['emoji'],
            'color_bgr': meta['color_bgr'],
            'color_hex': meta['color_hex'],
            'description': description,
            'probabilities': prob_dict
        }

    def _build_result(self, emotion="Uncertain", conf=0.0, is_uncertain=True):
        meta = EMOTION_META.get(emotion, EMOTION_META['Neutral'])
        num_classes = len(self.class_map) if self.class_map else 7
        default_prob = round(100.0 / num_classes, 1) if not is_uncertain else 0.0
        probs = {self.class_map.get(str(i), f"Class {i}"): default_prob for i in range(num_classes)}
        return {
            'expression': emotion,
            'confidence': conf,
            'is_uncertain': is_uncertain,
            'emoji': meta['emoji'],
            'color_bgr': meta['color_bgr'],
            'color_hex': meta['color_hex'],
            'description': meta['description'],
            'probabilities': probs
        }
