# Signify.AI: Automated Hand Gesture Recognition

<div align="center">
  
  <img src="https://github.com/user-attachments/assets/c26b2083-9a9d-4ca2-8047-bdc4da93768c" alt="Signify.AI Logo" width="200"/>
  
  **Deep Learning for Hand Gesture Recognition**
  
  [![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
  [![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

</div>

## Overview

A deep learning project comparing CNNs, Vision Transformers, and pre-trained models for 18-class hand gesture recognition using the HaGRID dataset. This project systematically evaluates how architecture choice, data scale, and transfer learning affect gesture recognition performance.

### Key Results

| Model | Type | Parameters | Test Accuracy | Training Data |
|-------|------|------------|---------------|---------------|
| **ResNet-18** | From Scratch | ~11M | **95.83%** | 18 classes, 10K/class |
| **ViT-Tiny** | From Scratch | ~5M | 89.5% | 18 classes, 10K/class |
| **ConvNeXt Tiny** | Pre-trained | ~28M | **95.19%** | 18 classes, 1K/class |
| **Swin Transformer** | Pre-trained | ~28M | 92.89% | 18 classes, 1K/class |

**Main Finding:** Pre-trained models achieve comparable accuracy with 10× less data through transfer learning.

## Getting Started

### Prerequisites

```bash
pip install -r requirements.txt
```

### Dataset

Download the adapted HaGRID dataset:
- **Kaggle Dataset:** [hagrid-sample-120k-384p](https://www.kaggle.com/datasets/innominate817/hagrid-sample-120k-384p)
- **18 gesture classes:** call, dislike, fist, four, like, mute, ok, one, palm, peace, peace_inverted, rock, stop, stop_inverted, three, three2, two_up, two_up_inverted
- Extract to `hagrid-sample-500k-384p/hagrid_500k/` (or update paths in notebooks)

### Pre-trained Model Weights

Download trained model checkpoints:
- **Google Drive:** [Model Weights](https://drive.google.com/drive/folders/17XwRDMRqAud76Vz4yUfZuhPmDLwXrAM6?usp=drive_link)

## Repository Structure

### Notebooks

Each notebook is self-contained with data loading, training, and evaluation:

| Notebook | Model | Description |
|----------|-------|-------------|
| `Final_ResNet_training_10000.ipynb` | ResNet-18 | Custom implementation with residual blocks (18 classes, 10K/class) |
| `FINAL_HaGRID_Classification_VGG_Binary.ipynb` | VGG-Lite | Binary classifier baseline (2 classes, 4K/class) |
| `FINAL_ViT_training_10000.ipynb` | ViT-Tiny | Vision Transformer from scratch (18 classes, 10K/class) |
| `Final_Run_ConvNeXt_Tiny_with_Outputs.ipynb` | ConvNeXt | Pre-trained with full fine-tuning (18 classes, 1K/class) |
| `Final_Run_Swin_Transformer_Tiny_with_Outputs.ipynb` | Swin-T | Pre-trained hierarchical ViT (18 classes, 1K/class) |

### Notebook Contents

Each notebook includes:
1. **Data pipeline:** Loading, preprocessing, augmentation (horizontal flips, rotation, color jitter, random crops)
2. **Model definition:** Architecture implementation (from scratch or pre-trained)
3. **Training loop:** Optimizer setup (Adam/AdamW), learning rate scheduling, checkpointing
4. **Evaluation:** Confusion matrices, per-class metrics, computational profiling

### Training Configuration

```python
# Common settings across notebooks
BATCH_SIZE = 16-64          # Optimized per model
LEARNING_RATE = 1e-5 to 3e-4  # Architecture-dependent
EPOCHS = 10-100             # Varies by model complexity
SPLIT = 70/15/15            # Train/Val/Test
```

**Data Augmentation:**
- Horizontal flips (0.5 probability)
- Random rotation (±15°)
- Color jitter (brightness, contrast, saturation)
- Random resized crops (224×224)
- ImageNet normalization

**Regularization:**
- Label smoothing (0.05-0.1)
- Weight decay (1e-4 to 0.05)
- Best model checkpointing on validation accuracy

## Usage

### Training from Scratch

```python
# Open any notebook in Jupyter/Colab
# Update dataset path if needed
DATA_ROOT = Path("hagrid-sample-500k-384p")
IMAGE_ROOT = DATA_ROOT / "hagrid_500k"

# Run all cells to train
# Models save to ./checkpoints/ directory
```

### Inference on Custom Images

Use the `inference.py` script to test any model on your own images:

```bash
# ResNet-18
python inference.py --model resnet18 --checkpoint checkpoints/best_model_resnet18.pt --image path/to/image.jpg

# ViT-Tiny
python inference.py --model vit --checkpoint checkpoints/best_model_vit.pt --image path/to/image.jpg

# ConvNeXt Tiny
python inference.py --model convnext --checkpoint checkpoints/best_model_convnext.pt --image path/to/image.jpg

# Swin Transformer
python inference.py --model swin --checkpoint checkpoints/best_model_swin.pt --image path/to/image.jpg
```

**Options:**
- `--model`: Choose from `resnet18`, `vit`, `convnext`, or `swin`
- `--checkpoint`: Path to model checkpoint (.pt file)
- `--image`: Path to input image
- `--device`: `cuda` or `cpu` (default: cuda)
- `--top-k`: Number of top predictions to display (default: 5)

**Example output:**
```
Predictions (Top 5):

1. peace              94.32% ██████████████████████████████████████████████
2. peace_inverted     3.21%  █
3. two_up             1.45%  
4. stop               0.67%  
5. palm               0.35%  

Top prediction: peace (94.32%)
```

## Key Findings

1. **Architecture matters:** ResNet-18 outperforms plain CNNs (VGG) with better convergence and stability
2. **Data scale is critical:** ViTs need large datasets; failed on 1K/class but achieved 89.5% on 10K/class
3. **Transfer learning wins:** ConvNeXt matches ResNet-18 accuracy with 10× less data

## Requirements

- Python 3.8+
- PyTorch 2.0+
- torchvision
- NumPy
- Pillow (PIL)
- matplotlib
- scikit-learn
- CUDA GPU (recommended)

## Acknowledgments

- [HaGRID Dataset](https://github.com/hukenovs/hagrid) by Kapitanov et al.
- [Kaggle adapted dataset](https://www.kaggle.com/datasets/innominate817/hagrid-sample-120k-384p)
- ECE1508: Deep Learning - University of Toronto
- PyTorch and TorchVision frameworks
