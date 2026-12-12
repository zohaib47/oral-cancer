# OralScan AI — Oral Cancer Image Classification

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch)](https://pytorch.org/)
[![Hugging Face Transformers](https://img.shields.io/badge/%F0%9F%A4%97-Transformers-yellow)](https://huggingface.co/docs/transformers/index)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An end-to-end deep learning web application that classifies oral cavity images into **CANCER** and **NON_CANCER** using a fine-tuned **Microsoft Swin Transformer** (`microsoft/swin-tiny-patch4-window7-224`) served via an asynchronous **FastAPI** web service.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Model Architecture & Pipeline](#model-architecture--pipeline)
- [Project Structure](#project-structure)
- [Prerequisites & Requirements](#prerequisites--requirements)
- [Installation & Setup](#installation--setup)
- [Dataset Preparation & Training](#dataset-preparation--training)
- [Running the Application](#running-the-application)
- [API Reference](#api-reference)
- [Model Evaluation & Metrics](#model-evaluation--metrics)
- [Medical & Ethical Disclaimer](#medical--ethical-disclaimer)

---

## Overview

Oral cancer is among the most prevalent cancers globally, and early detection significantly improves prognosis and treatment outcomes. **OralScan AI** is designed as a research prototype and clinical decision-support demonstration tool that enables users to submit or capture oral cavity lesion images for real-time risk classification.

The system combines:
1. **Vision Transformer Backbone**: Employs a hierarchical Shifted Window (Swin) Transformer to capture fine-grained tissue textures and morphological features.
2. **Data Integrity Pipeline**: Automatically resolves cross-dataset duplicates, conflicting labels, and class balance issues using MD5 hashing and stratified splitting.
3. **Responsive Web UI**: Built with HTML5, CSS3, and JavaScript featuring drag-and-drop file uploads, live web camera capture with alignment guides, animated scanning feedback, and confidence indicators.
4. **FastAPI Inference Server**: Provides low-latency asynchronous predictions, health checks, validation filters, and structured logging.

---

## Key Features

- **High-Accuracy Classification**: Binary classification between `CANCER` and `NON_CANCER` classes using state-of-the-art vision transformer representations.
- **Dual Capture Modes**:
  - **Upload**: Drag-and-drop or file selector for JPG and PNG images (up to 10 MB).
  - **Camera**: Live viewfinder stream with camera flipping, target centering overlay, and frame capture.
- **Confidence Scoring & Low-Confidence Alerts**:
  - Displays percentage probability for both classes.
  - Automatically flags predictions with confidence below **70%** as low-confidence, advising professional consultation.
- **Automated Dataset Cleaning**:
  - Resolves MD5 hash duplicates across Kaggle dataset versions v1 and v2.
  - Detects and drops conflicting label instances.
  - Generates reproducible 70% train / 15% validation / 15% test splits.
- **Interactive API Documentation**: Auto-generated Swagger/OpenAPI documentation provided out-of-the-box at `/docs`.
- **Performance Visualizations**: Auto-exports confusion matrices and classification report heatmaps.

---

## Model Architecture & Pipeline

- **Pretrained Backbone**: `microsoft/swin-tiny-patch4-window7-224`
- **Input Dimensions**: 224 × 224 pixels (3 color channels: RGB)
- **Patch Resolution**: 4 × 4 patches, 7 × 7 window size
- **Normalization**: Standard ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`
- **Training Parameters**:
  - **Optimizer**: Adam ($\text{lr} = 2 \times 10^{-5}$)
  - **Loss Function**: Cross-Entropy Loss
  - **Batch Size**: 8
  - **Epochs**: 5
  - **Augmentations**: Random horizontal flip, bicubic/bilinear resizing

---

## Project Structure

```text
oral-cancer-app/
├── model/                         # Fine-tuned model weights and preprocessor configs
│   ├── config.json                # Model architecture & id2label mappings
│   ├── model.safetensors          # Serialized transformer model weights
│   └── preprocessor_config.json   # Swin image processor configuration
├── oral_dataset/                  # Cleaned, stratified dataset splits (train / val / test)
│   ├── train/
│   │   ├── CANCER/
│   │   └── NON_CANCER/
│   ├── val/
│   │   ├── CANCER/
│   │   └── NON_CANCER/
│   └── test/
│       ├── CANCER/
│       └── NON_CANCER/
├── templates/
│   └── index.html                 # Responsive web frontend (UI, camera, animations)
├── app.py                         # FastAPI inference service & endpoints
├── train.py                       # Automated dataset preparation, training & evaluation
├── requirements.txt               # Project dependencies
├── app.log                        # Inference server runtime log
├── confusion_matrix.png           # Test set evaluation confusion matrix
├── classification_report.png      # Test set precision, recall, and F1 heatmap
└── README.md                      # Project documentation
```

---

## Prerequisites & Requirements

- **Python**: 3.9 or higher (tested on Python 3.10 / 3.11)
- **Hardware**:
  - **CPU**: Compatible with modern multi-core x86/x64 or ARM processors.
  - **GPU (Recommended)**: NVIDIA GPU with CUDA support for accelerated training and sub-second inference.
- **Kaggle Account**: Required if re-running [train.py](./train.py) via `kagglehub` to download the raw dataset.

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/oral-cancer-app.git
cd oral-cancer-app
```

### 2. Set Up a Virtual Environment

**On Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**On Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Dataset Preparation & Training

The training pipeline in [train.py](./train.py) automates:
1. Downloading the raw dataset (`zaidpy/oral-cancer-dataset`) using `kagglehub`.
2. Extracting and merging subsets (v1 and v2).
3. Hashing images via MD5 to eliminate cross-version duplicates and contradictory labels.
4. Creating a stratified 70% / 15% / 15% train, validation, and test split in [oral_dataset/](./oral_dataset/).
5. Fine-tuning the Swin Transformer and evaluating test performance.
6. Exporting evaluation plots and saving model weights into [model/](./model/).

To execute the training pipeline:

```bash
python train.py
```

*Note: If trained weights already exist in the [model/](./model/) directory, you can skip training and run the web app directly.*

---

## Running the Application

Start the FastAPI inference server using `uvicorn`:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Once started:
- **Web UI**: Navigate to [http://127.0.0.1:8000](http://127.0.0.1:8000) in your web browser.
- **Interactive API Documentation (Swagger)**: Visit [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).
- **Alternative API Documentation (ReDoc)**: Visit [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc).

---

## API Reference

### 1. Health Check

Checks server health, active execution hardware (CPU/CUDA), and registered output classes.

- **URL**: `/health`
- **Method**: `GET`
- **Response**:
  ```json
  {
    "status": "ok",
    "device": "cuda",
    "classes": [
      "CANCER",
      "NON_CANCER"
    ]
  }
  ```

---

### 2. Predict Oral Image

Classifies an uploaded image file into `CANCER` or `NON_CANCER`.

- **URL**: `/predict`
- **Method**: `POST`
- **Content-Type**: `multipart/form-data`
- **Form Parameters**:
  - `file`: Image file (JPEG, PNG; maximum file size 10 MB).

- **Sample Request (cURL)**:
  ```bash
  curl -X POST "http://127.0.0.1:8000/predict" \
       -H "accept: application/json" \
       -H "Content-Type: multipart/form-data" \
       -F "file=@oral_lesion.jpg"
  ```

- **Sample Success Response (`200 OK`)**:
  ```json
  {
    "prediction": "CANCER",
    "confidence": 99.99,
    "low_confidence": false,
    "probabilities": {
      "CANCER": 99.99,
      "NON_CANCER": 0.01
    }
  }
  ```

- **Error Responses**:
  - `400 Bad Request`: Empty payload or unsupported image file format.
  - `413 Payload Too Large`: Image file exceeds the 10 MB limit.
  - `500 Internal Server Error`: Processing or inference failure.

---

## Model Evaluation & Metrics

The training script automatically produces comprehensive evaluation artifacts against the held-out test split:

- **Confusion Matrix** (`confusion_matrix.png`): Shows true positive, true negative, false positive, and false negative counts.
- **Classification Report** (`classification_report.png`): Heatmap illustrating precision, recall, and F1-score across `CANCER` and `NON_CANCER` categories.

---

## Medical & Ethical Disclaimer

> **IMPORTANT DISCLAIMER**
>
> **OralScan AI is an experimental machine learning research prototype intended strictly for educational, informational, and research purposes.**
>
> - It is **NOT** a certified medical diagnostic tool or medical device.
> - It does **NOT** provide a definitive medical diagnosis and should never replace evaluation, biopsy, histopathological examination, or advice from a certified dentist, oncologist, or healthcare professional.
> - Visual representations of lesions may vary widely due to camera resolution, lighting, angles, and benign oral conditions.
> - If you suspect any abnormalities in your oral cavity, consult a licensed healthcare professional immediately.