"""
Model Downloader Utility
------------------------
Downloads required pre-trained neural network models:
1. OpenCV YuNet (Face Detection ONNX)
2. Emotion-FERPlus (Facial Expression Classification ONNX)
"""

import sys
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import os
import urllib.request

MODELS = {
    "YuNet Face Detector": {
        "url": "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        "dest": os.path.join(os.path.dirname(__file__), "models", "face_detection_yunet_2023mar.onnx")
    },
    "Emotion-FERPlus Classifier": {
        "url": "https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/resolve/main/emotion-ferplus-8.onnx",
        "dest": os.path.join(os.path.dirname(__file__), "models", "emotion_model", "emotion_model.onnx")
    }
}


def download_file(name, url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        print(f"[OK] {name} already exists ({os.path.getsize(dest)} bytes). Skipping download.")
        return True

    print(f"Downloading {name} from {url}...")
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as resp, open(dest, 'wb') as out_f:
            total_size = int(resp.headers.get('Content-Length', 0))
            downloaded = 0
            chunk_size = 1024 * 64

            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    pct = (downloaded / total_size) * 100
                    sys.stdout.write(f"\r  Progress: {pct:.1f}% ({downloaded // 1024} KB)")
                    sys.stdout.flush()

        print(f"\n[OK] {name} downloaded successfully to {dest}")
        return True
    except Exception as e:
        print(f"\n[ERROR] Error downloading {name}: {e}")
        return False


def main():
    print("=" * 60)
    print("AI-Based Face and Mood Detection - Model Setup")
    print("=" * 60)
    all_success = True
    for name, info in MODELS.items():
        success = download_file(name, info["url"], info["dest"])
        if not success:
            all_success = False

    if all_success:
        print("\nAll model weights ready for real-time inference!")
    else:
        print("\nSome models failed to download. Please verify your internet connection.")


if __name__ == "__main__":
    main()
