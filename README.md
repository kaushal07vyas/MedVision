# AML_Proj
# AML_Project

# Medication Packaging Identification using Deep Learning

## Overview
This project focuses on building a deep learning system to accurately classify medications from images of drug packaging (boxes and bottles). The goal is to reduce medication errors caused by visually similar packaging (LASA – Look-Alike Sound-Alike drugs).

## My Contributions
- Implemented and evaluated multiple deep learning models:
  - ResNet-18
  - ResNet-50
  - Vision Transformer (ViT-B/16)
  - Vision Transformer (ViT-S/16)
- Performed comparative analysis across models using accuracy, precision, recall, and F1-score
- Identified the best-performing architecture (ResNet-50)
- Executed training pipelines and analyzed performance differences between CNNs and Transformers

## Dataset
- Collected using NIH DailyMed API
- Includes images of 20 commonly prescribed medications
- Custom filtering pipeline using OpenCV to remove:
  - Non-informative images (barcodes, grayscale, documents)
- Dataset includes real-world variations in lighting and packaging

## Model Architectures
- **ResNet-18**: Lightweight CNN for baseline performance
- **ResNet-50**: Deeper CNN capturing complex visual features
- **ViT-B/16**: Transformer-based model with global attention
- **ViT-S/16**: Smaller transformer for efficiency comparison

## Training Configuration
- Loss: Cross-Entropy
- Optimizer: AdamW
- Learning Rate: 1e-4
- Batch Size: 32
- Epochs: 15
- Scheduler: ReduceLROnPlateau

## Evaluation Metrics
- Accuracy (Train / Validation / Test)
- Precision, Recall, F1-score
- Confusion Matrix

## Results
- ResNet-based models outperformed Vision Transformers on this dataset
- **ResNet-50 achieved the highest accuracy (~79%)**
- CNNs performed better due to strong local feature extraction
- Transformers require larger datasets for optimal performance

## Tech Stack
- Python
- PyTorch
- OpenCV
- NumPy, Pandas
- Matplotlib

## How to Run
```bash
pip install -r requirements.txt
python train.py
