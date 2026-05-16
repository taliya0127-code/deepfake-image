# Phase 3 — Deepfake Detection CNN (Optimized)

## 🚀 Overview
This project implements an optimized Convolutional Neural Network (CNN) for deepfake image detection using transfer learning with EfficientNetB0.

## 📋 Phase 3 Optimizations Applied

| Step | Optimization | Implementation |
|------|--------------|-----------------|
| 1 | Learning Rate Tuning | Adam(lr=1e-4) |
| 2 | Batch Size | 32 |
| 3 | Batch Normalization | Added to Conv blocks |
| 4 | Threshold Tuning | 0.4 for better fake recall |
| 5 | Data Augmentation | Flip + Rotation(0.2) + Zoom(0.2) |
| 6 | Transfer Learning | EfficientNetB0 (ImageNet) |
| 7 | Fine-tuning | Phase 2 with lr=1e-5 |

## 🛠️ Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
- Go to: https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces
- Click "Download"
- Extract to `CNN/` folder
- Run: `python download_dataset.py`

### 3. Alternative: Use Sample Data (for testing)
```bash
python create_sample_data.py
```

### 4. Train the Model
```bash
python model_phase3.py
```

## 📁 Project Structure
```
CNN/
├── model_phase3.py          # Phase 3 optimized model
├── model.py                 # Original model
├── download_dataset.py      # Dataset download script
├── create_sample_data.py    # Sample data generator
├── requirements.txt         # Dependencies
├── best_model.keras         # Saved model weights
└── data/                    # Dataset (create manually)
    ├── train/
    │   ├── real/
    │   └── fake/
    └── val/
        ├── real/
        └── fake/
```

## 🎯 Expected Performance
- **Accuracy**: >85% (up from ~75%)
- **Fake Detection Recall**: Improved (reduced False Negatives)
- **Training Time**: Faster convergence with EfficientNet

## 🔧 Model Architecture

### Phase 1: Feature Extraction (Frozen Backbone)
```
Input (128x128x3)
    ↓
Data Augmentation (Flip, Rotation, Zoom)
    ↓
EfficientNetB0 (Frozen)
    ↓
Global Average Pooling
    ↓
Dense(128) + Dropout(0.5)
    ↓
Dense(1, sigmoid)
```

### Phase 2: Fine-tuning (Unfrozen Backbone)
- Unfreeze EfficientNetB0 layers
- Lower learning rate (1e-5)
- Fine-tune on deepfake patterns

## 📊 Training Phases

1. **Phase 1**: Train classifier head (10 epochs)
   - Backbone frozen
   - Learning rate: 1e-4

2. **Phase 2**: Fine-tune entire model (10 epochs)
   - Backbone unfrozen
   - Learning rate: 1e-5

## 🔍 Prediction
- **Threshold**: 0.4 (instead of 0.5)
- **Higher sensitivity** for fake detection
- **Reduces False Negatives**

## 📈 Results Summary
```
Optimization     | Expected Gain
-----------------|--------------
LR tuning        | +1-2%
BatchNorm        | +1-2%
Threshold tuning | Better fake recall
EfficientNet     | +5-8%
```

## 🐛 Troubleshooting

### TensorFlow Installation Issues
If you get `ModuleNotFoundError: No module named 'tensorflow'`:

1. **Try CPU version**:
   ```bash
   pip install tensorflow-cpu
   ```

2. **Or specific version**:
   ```bash
   pip install tensorflow==2.13.0
   ```

3. **Check Python version**:
   ```bash
   python --version  # Should be 3.8-3.11
   ```

### Dataset Issues
- Ensure images are in correct folders
- Check image dimensions (128x128)
- Verify binary classification (real=0, fake=1)

## 📝 Notes
- Model expects 128x128 RGB images
- Binary classification: 0=real, 1=fake
- Uses ImageNet pretrained weights
- Automatic model saving with best validation loss