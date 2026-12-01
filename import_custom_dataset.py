"""
Custom Dataset Preprocessor & Ingestion Tool
---------------------------------------------
Takes high-resolution portrait photos from `dataset/custom_raw/`,
runs OpenCV YuNet face detection to tightly crop each face,
resizes to 48x48 grayscale matching FER-2013 standards,
and organizes them into the appropriate `dataset/train/<emotion>/` directories.
"""

import os
import sys
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CUSTOM_RAW_DIR = os.path.join(PROJECT_ROOT, "dataset", "custom_raw")
TRAIN_DIR = os.path.join(PROJECT_ROOT, "dataset", "train")

# Standard 7 universal emotion mapping
LABEL_MAP = {
    'anger': 'angry',
    'angry': 'angry',
    'disgust': 'disgust',
    'fear': 'fear',
    'happy': 'happy',
    'happiness': 'happy',
    'neutral': 'neutral',
    'sad': 'sad',
    'sadness': 'sad',
    'surprised': 'surprise',
    'surprise': 'surprise',
    'contempt': 'disgust'  # Map contempt to closest universal expression (disgust)
}

def import_custom_dataset():
    print("=" * 65)
    print("🔄 Processing and Ingesting Custom Dataset Photos...")
    print("=" * 65)

    if not os.path.exists(CUSTOM_RAW_DIR):
        print(f"[ERROR] Directory {CUSTOM_RAW_DIR} does not exist.")
        return

    # Load face detector
    from utils.face_detection import FaceDetector
    detector = FaceDetector()

    imported_count = 0
    skipped_count = 0

    for root, dirs, files in os.walk(CUSTOM_RAW_DIR):
        for f in files:
            name, ext = os.path.splitext(f.lower())
            if ext not in ['.jpg', '.jpeg', '.png']:
                continue

            # Determine emotion category
            target_emotion = None
            for key, mapped_val in LABEL_MAP.items():
                if key in name:
                    target_emotion = mapped_val
                    break

            if not target_emotion:
                print(f"[SKIP] Unknown emotion label in filename: {f}")
                skipped_count += 1
                continue

            file_path = os.path.join(root, f)
            img = cv2.imread(file_path)
            if img is None:
                continue

            # Detect face
            faces = detector.detect_faces(img)
            target_crop = None

            if len(faces) > 0:
                # Use largest detected face
                largest_face = max(faces, key=lambda fc: fc['box'][2] * fc['box'][3])
                x, y, w, h = largest_face['box']
                pad_x = int(w * 0.05)
                pad_y = int(h * 0.05)
                y1 = max(0, y - pad_y)
                y2 = min(img.shape[0], y + h + pad_y)
                x1 = max(0, x - pad_x)
                x2 = min(img.shape[1], x + w + pad_x)
                target_crop = img[y1:y2, x1:x2]
            else:
                # Center square crop fallback if detector misses
                h, w = img.shape[:2]
                min_dim = min(h, w)
                start_x = (w - min_dim) // 2
                start_y = (h - min_dim) // 2
                target_crop = img[start_y:start_y + min_dim, start_x:start_x + min_dim]

            # Convert to 48x48 Grayscale
            gray = cv2.cvtColor(target_crop, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)

            # Save into dataset/train/<emotion>/
            dest_dir = os.path.join(TRAIN_DIR, target_emotion)
            os.makedirs(dest_dir, exist_ok=True)
            subject_id = os.path.basename(root)
            dest_filename = f"crop_{subject_id}_{f.lower()}"
            dest_path = os.path.join(dest_dir, dest_filename)

            cv2.imwrite(dest_path, resized)
            imported_count += 1

    print("\n" + "=" * 65)
    print(f"🎉 Custom Dataset Ingestion Completed!")
    print(f"   Successfully cropped & processed: {imported_count} images")
    print(f"   Skipped / Unrecognized:           {skipped_count} images")
    print(f"   Clean 48x48 face crops added to:  {TRAIN_DIR}")
    print("=" * 65)

if __name__ == '__main__':
    import_custom_dataset()
