"""
Dataset Preparation Script for FER-2013
---------------------------------------
Automatically downloads raw FER-2013 dataset (if missing) and extracts
it into standardized training, validation, and test directories with class subfolders:
dataset/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
├── validation/
└── test/
"""

import os
import sys
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import io
import pickle
import random
import urllib.request
from PIL import Image
from collections import Counter

CLASSES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
DATASET_DIR = os.path.join(os.path.dirname(__file__), 'dataset')
RAW_DIR = os.path.join(DATASET_DIR, 'raw')

RAW_URLS = {
    'train.pt': 'https://huggingface.co/datasets/Jeneral/fer-2013/resolve/main/train.pt',
    'test.pt': 'https://huggingface.co/datasets/Jeneral/fer-2013/resolve/main/test.pt'
}


def download_file_if_missing(fname, url, dest_dir):
    dest_path = os.path.join(dest_dir, fname)
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1000000:
        print(f"[OK] {fname} already present ({os.path.getsize(dest_path) // (1024*1024)} MB)")
        return dest_path

    print(f"Downloading {fname} from Hugging Face...")
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as resp, open(dest_path, 'wb') as out_f:
        total = int(resp.headers.get('Content-Length', 0))
        done = 0
        chunk_size = 64 * 1024
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out_f.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = (done / total) * 100
                sys.stdout.write(f"\r  Progress: {pct:.1f}% ({done // (1024*1024)} MB)")
                sys.stdout.flush()
    print(f"\n[OK] Downloaded {fname} successfully.")
    return dest_path


def prepare_folders():
    os.makedirs(RAW_DIR, exist_ok=True)
    for split in ['train', 'validation', 'test']:
        for cls in CLASSES:
            os.makedirs(os.path.join(DATASET_DIR, split, cls), exist_ok=True)


def extract_split(data_list, split_name, offset=0):
    counts = Counter()
    for idx, item in enumerate(data_list):
        cls_name = item['labels'].lower().strip()
        if cls_name not in CLASSES:
            continue
        counts[cls_name] += 1
        img_id = offset + idx
        target_path = os.path.join(DATASET_DIR, split_name, cls_name, f"{cls_name}_{img_id:05d}.png")
        if not os.path.exists(target_path):
            img = Image.open(io.BytesIO(item['img_bytes'])).convert('L')
            img.save(target_path, 'PNG')
    return counts


def main():
    print("=" * 60)
    print("FER-2013 Dataset Preparation Pipeline")
    print("=" * 60)
    prepare_folders()

    # 1. Download if missing
    train_pt = download_file_if_missing('train.pt', RAW_URLS['train.pt'], RAW_DIR)
    test_pt = download_file_if_missing('test.pt', RAW_URLS['test.pt'], RAW_DIR)

    print("\nLoading raw dataset pickles...")
    train_raw = pickle.load(open(train_pt, 'rb'))
    test_raw = pickle.load(open(test_pt, 'rb'))
    print(f"Loaded {len(train_raw)} training samples and {len(test_raw)} test samples.")

    # FER-2013 test_raw contains 7178 samples (PublicTest + PrivateTest)
    # Split test_raw equally into validation (3589) and test (3589)
    random.seed(42)
    indices = list(range(len(test_raw)))
    random.shuffle(indices)
    val_indices = set(indices[:len(indices) // 2])

    val_data = [test_raw[i] for i in range(len(test_raw)) if i in val_indices]
    test_data = [test_raw[i] for i in range(len(test_raw)) if i not in val_indices]

    print("\nExtracting Train split...")
    train_counts = extract_split(train_raw, 'train', offset=0)

    print("Extracting Validation split...")
    val_counts = extract_split(val_data, 'validation', offset=0)

    print("Extracting Test split...")
    test_counts = extract_split(test_data, 'test', offset=0)

    print("\n[SUCCESS] Dataset extraction complete!")
    print("\nDistribution across classes:")
    header = f"{'Class':<12} | {'Train':<8} | {'Validation':<10} | {'Test':<8} | {'Total':<8}"
    print(header)
    print("-" * len(header))
    for c in CLASSES:
        tr = train_counts[c]
        va = val_counts[c]
        te = test_counts[c]
        tot = tr + va + te
        print(f"{c.capitalize():<12} | {tr:<8} | {va:<10} | {te:<8} | {tot:<8}")
    print("-" * len(header))
    print(f"{'Total':<12} | {sum(train_counts.values()):<8} | {sum(val_counts.values()):<10} | {sum(test_counts.values()):<8} | {len(train_raw)+len(test_raw):<8}")


if __name__ == '__main__':
    main()
