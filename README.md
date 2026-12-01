# 🎭 AI-Based Face & Mood Detection System

[![Python Version](https://img.shields.io/badge/Python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Flask%203.x-lightgrey.svg)](https://flask.palletsprojects.com/)
[![Deep Learning](https://img.shields.io/badge/PyTorch-2.x%20CNN-red.svg)](https://pytorch.org/)
[![Computer Vision](https://img.shields.io/badge/OpenCV-YuNet%20DNN-green.svg)](https://opencv.org/)
[![Dataset](https://img.shields.io/badge/Dataset-FER--2013-orange.svg)](https://huggingface.co/datasets/Jeneral/fer-2013)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

An end-to-end, real-time Computer Vision and Deep Learning web application for detecting human faces and classifying visible facial expressions into universal emotional states. Engineered as an academic AI/ML project with a custom-trained **EmotionCNN** on the **FER-2013** benchmark.

---

## 📌 Table of Contents
1. [Overview & Highlights](#1-overview--highlights)
2. [Why We Trained a Custom Model (Preventing the Neutral-Class Problem)](#2-why-we-trained-a-custom-model)
3. [Dataset & Balanced Weighting](#3-dataset--balanced-weighting)
4. [Model Architecture & Training Results](#4-model-architecture--training-results)
5. [Quick Start (One-Click Executable Launchers)](#5-quick-start-one-click-executable-launchers)
6. [How to Train the Model from Scratch](#6-how-to-train-the-model-from-scratch)
7. [How to Evaluate the Model](#7-how-to-evaluate-the-model)
8. [How to Run the Web Application](#8-how-to-run-the-web-application)
9. [How to Push This Project to GitHub](#9-how-to-push-this-project-to-github)
10. [REST API Documentation](#10-rest-api-documentation)
11. [Project Structure](#11-project-structure)
12. [Ethics & Privacy Disclosure](#12-ethics--privacy-disclosure)

---

## 1. Overview & Highlights

- **Real-Time Video Face Localization:** High-speed, multi-person face localization powered by OpenCV's state-of-the-art **YuNet Deep Neural Network**.
- **7 Universal Facial Expressions:** Accurately classifies:
  - **Happy** 😊
  - **Surprise** 😲
  - **Neutral** 😐
  - **Sad** 😢
  - **Angry** 😠
  - **Fear** 😨
  - **Disgust** 🤢
- **Uncertainty Handling:** If prediction confidence is low ($< 45\%$), the system reports `Expression Uncertain (38%)` instead of falsely assuming Neutral.
- **Dual-Mode Video Streaming:** High-efficiency MJPEG server-side stream with browser WebRTC canvas fallback.
- **Interactive Dashboard:** Chart.js expression distribution charts and live SQLite history logging with CSV export.

---

## 2. Why We Trained a Custom Model

In naive emotion detection models, the system frequently suffers from the **"Neutral-Class Problem"**, predicting *Neutral* for almost every human face. Our custom training pipeline resolves this by:

1. **Balanced Class Weighting in CrossEntropyLoss:** Penalizing errors on rare classes (like Disgust: $9.4\times$) while attenuating over-represented classes (Happy: $0.57\times$, Neutral: $0.83\times$).
2. **Consistent Preprocessing Normalization:** Both training and webcam inference enforce identical $[-1.0, 1.0]$ normalization:
   $$\text{Pixel}_{\text{norm}} = \frac{\frac{\text{Pixel}}{255.0} - 0.5}{0.5}$$
3. **Tight Facial Bounding Box Crop:** Cropping strictly along facial contours (eyebrows to chin) to eliminate hair, ears, and background clutter.
4. **Data Augmentation:** Random horizontal flipping ($p=0.5$), $\pm 10^\circ$ rotation, and slight translation to improve generalizability.

---

## 3. Dataset & Balanced Weighting

The model is trained on **35,887 grayscale images (48×48)** from the **FER-2013** benchmark:

| Class | Train Count | Validation Count | Test Count | Total | Loss Weight |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Angry** | 3,995 | 492 | 466 | 4,953 | **1.027** |
| **Disgust** | 436 | 60 | 51 | 547 | **9.407** |
| **Fear** | 4,097 | 513 | 511 | 5,121 | **1.001** |
| **Happy** | 7,215 | 862 | 912 | 8,989 | **0.568** |
| **Neutral** | 4,965 | 609 | 624 | 6,198 | **0.826** |
| **Sad** | 4,830 | 621 | 626 | 6,077 | **0.849** |
| **Surprise** | 3,171 | 432 | 399 | 4,002 | **1.293** |
| **Total** | **28,709** | **3,589** | **3,589** | **35,887** | |

![Class Distribution](training_results/class_distribution.png)

---

## 4. Model Architecture & Training Results

### `EmotionCNN` Deep Network Structure
- **Block 1:** $\text{Conv2D}(1 \to 32) \to \text{BN} \to \text{ReLU} \to \text{Conv2D}(32 \to 32) \to \text{BN} \to \text{ReLU} \to \text{MaxPool}(2 \times 2) \to \text{Dropout}(0.20)$
- **Block 2:** $\text{Conv2D}(32 \to 64) \to \text{BN} \to \text{ReLU} \to \text{Conv2D}(64 \to 64) \to \text{BN} \to \text{ReLU} \to \text{MaxPool}(2 \times 2) \to \text{Dropout}(0.25)$
- **Block 3:** $\text{Conv2D}(64 \to 128) \to \text{BN} \to \text{ReLU} \to \text{Conv2D}(128 \to 128) \to \text{BN} \to \text{ReLU} \to \text{MaxPool}(2 \times 2) \to \text{Dropout}(0.30)$
- **Block 4:** $\text{Conv2D}(128 \to 256) \to \text{BN} \to \text{ReLU} \to \text{MaxPool}(2 \times 2) \to \text{Dropout}(0.35)$
- **Classification Head:** $\text{Flatten}(2304) \to \text{Linear}(2304 \to 256) \to \text{BatchNorm1d} \to \text{ReLU} \to \text{Dropout}(0.50) \to \text{Linear}(256 \to 7)$

### Training & Validation Curves

| Accuracy Progression | Loss Progression |
|:---:|:---:|
| ![Accuracy](training_results/accuracy.png) | ![Loss](training_results/loss.png) |

### Test Set Evaluation (3,589 Unseen Test Images)
- **Overall Test Accuracy:** **62.1%** (Macro F1: 59.9%)
- **Validation Checkpoint Accuracy:** **63.2%**
- **Happy Recall:** **84.1%** (F1: 82.6%)
- **Surprise Recall:** **83.5%** (F1: 78.9%)
- **Neutral Recall:** **68.4%** (F1: 61.2%)
- **Disgust Recall:** **64.7%** (F1: 62.9%)
- **Angry Recall:** **50.2%** (F1: 51.5%)
- **Sad Recall:** **43.9%** (F1: 45.3%)
- **Fear Recall:** **31.3%** (F1: 36.6%)

![Confusion Matrix](training_results/confusion_matrix.png)

---

## 5. Quick Start (One-Click Executable Launchers)

If you are on Windows, you can simply **double-click** the batch executables:

| File | Action |
|---|---|
| 🚀 **`run_app.bat`** | Launches the Flask server and opens your browser automatically at `http://127.0.0.1:5000` |
| 🏋️ **`train_model.bat`** | Prepares dataset and retrains `EmotionCNN` from scratch |
| 📊 **`evaluate_model.bat`** | Evaluates test accuracy and displays the Confusion Matrix heatmap |
| 🛠️ **`setup_environment.bat`** | One-click setup: checks Python and installs all dependencies |

---

## 6. How to Train the Model from Scratch

To retrain the model via command-line:

```bash
# 1. Download and extract FER-2013 into train/val/test splits (if not already done)
python prepare_dataset.py

# 2. Train the CNN model
python train_model.py
```

The script will:
1. Verify the 35,887 images.
2. Apply data augmentation (flips, rotations, scaling).
3. Compute inverse-frequency class weights.
4. Train with AdamW and ReduceLROnPlateau.
5. Save the best model checkpoint to `models/emotion_model.pt`.
6. Save class mappings to `models/class_names.json`.
7. Generate `accuracy.png` and `loss.png`.

---

## 7. How to Evaluate the Model

To evaluate the model on the unseen test dataset:

```bash
python evaluate_model.py
```

Prints classification accuracy, precision, recall, F1-scores, per-class breakdown, and saves `training_results/confusion_matrix.png`.

---

## 8. How to Run the Web Application

```bash
# Install dependencies
pip install -r requirements.txt

# Start the Flask web application
python app.py
```

Open your browser and navigate to:  
👉 **`http://127.0.0.1:5000`**

### Available Pages
- **Home (`/`):** Project overview, feature badges, and navigation.
- **Live Detection (`/detection`):** Real-time webcam feed with bounding boxes, multi-person tracking, confidence meters, and Start/Stop controls.
- **Dashboard (`/dashboard`):** Real-time KPI summary widgets and Chart.js mood distribution charts.
- **History (`/history`):** Persistent SQLite records with search, filter, and CSV export.
- **About (`/about`):** Detailed academic methodology, architecture, and ethics.

---

## 9. How to Push This Project to GitHub

Follow these steps to initialize Git and push your complete project to your GitHub account:

### Step 1: Open Terminal in Project Directory
```bash
cd c:\Users\Asus\OneDrive\Desktop\ai-face-mood-detection
```

### Step 2: Initialize Git Repository
```bash
git init
```

### Step 3: Add Files to Staging
*(The included `.gitignore` automatically keeps out raw datasets and caches, keeping the repo fast and lightweight)*
```bash
git add .
```

### Step 4: Create Initial Commit
```bash
git commit -m "feat: AI Face and Mood Detection System with custom-trained EmotionCNN"
```

### Step 5: Link Your GitHub Repository
1. Go to [GitHub](https://github.com/) and click **New Repository**.
2. Name it (e.g., `ai-face-mood-detection`).
3. Leave "Initialize with README" **unchecked** (you already have this README).
4. Copy the repository URL and run:
```bash
git branch -M main
git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/ai-face-mood-detection.git
```

### Step 6: Push Code to GitHub
```bash
git push -u origin main
```

---

## 10. REST API Documentation

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Home landing page |
| `/detection` | `GET` | Live webcam detection UI |
| `/dashboard` | `GET` | Analytics & distribution charts |
| `/history` | `GET` | Detection history table |
| `/about` | `GET` | Academic documentation |
| `/video_feed` | `GET` | Multipart MJPEG live video stream |
| `/api/camera/start` | `POST` | Start webcam capture |
| `/api/camera/stop` | `POST` | Stop webcam capture |
| `/api/camera/status` | `GET` | Check camera streaming status |
| `/api/current_detections` | `GET` | Get current frame face coordinates & moods |
| `/api/process_frame` | `POST` | WebRTC base64 frame fallback processor |
| `/api/stats` | `GET` | Aggregated statistics for Chart.js |
| `/api/history` | `GET` | Get detection history records |
| `/api/history/clear` | `POST` | Clear history records from SQLite |

---

## 11. Project Structure

```
ai-face-mood-detection/
│
├── app.py                      # Flask backend, video streaming & REST API routes
├── train_model.py              # CNN training pipeline with balanced loss & augmentation
├── evaluate_model.py           # Evaluation script generating confusion matrix & metrics
├── prepare_dataset.py          # Auto-downloader & extractor for FER-2013 dataset
├── test_system.py              # Automated test suite (all tests passing)
├── requirements.txt            # Python dependencies (PyTorch, OpenCV, Flask, etc.)
├── .gitignore                  # GitHub ignore rules (ignores raw dataset & caches)
├── README.md                   # Complete documentation
│
├── run_app.bat                 # One-click executable to launch web app
├── train_model.bat             # One-click executable to train CNN model
├── evaluate_model.bat          # One-click executable to evaluate model
├── setup_environment.bat       # One-click executable to setup environment
│
├── models/
│   ├── emotion_model.pt        # Trained PyTorch CNN model weights (4.7 MB)
│   ├── class_names.json        # Explicit class mappings (0..6)
│   └── face_detection_yunet_2023mar.onnx  # YuNet face detector model
│
├── training_results/
│   ├── accuracy.png            # Training vs Validation accuracy curve
│   ├── loss.png                # Training vs Validation loss curve
│   ├── class_distribution.png  # Dataset class distribution bar chart
│   └── confusion_matrix.png    # Normalized test confusion matrix heatmap
│
├── dataset/                    # FER-2013 image splits (train, validation, test)
│
├── static/
│   ├── css/style.css           # Modern dark glassmorphic styling
│   └── js/script.js            # Video controller, polling & Chart.js logic
│
├── templates/                  # Frontend HTML templates
│   ├── index.html
│   ├── detection.html
│   ├── dashboard.html
│   ├── history.html
│   └── about.html
│
├── database/
│   ├── db_helper.py            # SQLite helper
│   └── database.db             # Runtime SQLite database
│
└── utils/
    ├── face_detection.py       # OpenCV YuNet face localization & drawing
    └── expression_detection.py # Trained model inference & uncertainty handler
```

---

## 12. Ethics & Privacy Disclosure

- **Privacy Guarantee:** The application operates with a strict zero-image retention policy. Raw camera video or facial photos are never saved to disk. Only numerical telemetry (timestamp, expression label, and confidence score) is logged.
- **Academic Disclaimer:** Facial expressions represent anatomical muscle contractions and do not definitively determine an individual's true internal psychological state. Predictions are statistical estimates for educational and research demonstration purposes.

---

**Developed for Academic Demonstration & Computer Vision Learning.**
