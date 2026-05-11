# Chest X-Ray Pneumonia Detection

Deep learning model for automated pneumonia detection from chest X-ray images using EfficientNet-B0 transfer learning.

## Model Performance

| Metric | Value |
|--------|-------|
| Accuracy | 91.84% |
| AUC | 0.9845 |
| Precision | 99.05% |
| Recall (Sensitivity) | 89.86% |
| Specificity | 97.52% |
| F1-Score | 94.23% |
| False Alarm Rate | 2.5% |
| Missed Pneumonia Rate | 10.1% |

## Confusion Matrix

| | Predicted Normal | Predicted Pneumonia |
|--|-----------------|---------------------|
| Actual Normal | 197 | 5 |
| Actual Pneumonia | 59 | 523 |

## Dataset

- Source: Kaggle Chest X-Ray Images (Pneumonia)
- Total Images: 5,856
- Split: 70/15/15 (Train/Validation/Test)
- Classes: Normal, Pneumonia
- Imbalance Handling: Class weights (Normal=1.9456, Pneumonia=0.6729)

## Model Architecture

- Base Model: EfficientNet-B0 (ImageNet pretrained, frozen)
- Classifier: GlobalAveragePooling2D -> Dense(256) -> Dense(128) -> Sigmoid
- Input Size: 224x224x3
- Total Parameters: 4,233,873
- Trainable Parameters: ~500K
- Framework: TensorFlow/Keras

## Training Configuration

- Optimizer: Adam (Learning Rate: 1e-4)
- Loss: Binary Crossentropy
- Batch Size: 32
- Max Epochs: 25 (Best Epoch: 25)
- EarlyStopping: val_auc, patience=6
- ReduceLROnPlateau: factor=0.5, patience=3
- Data Augmentation: Rotation, Shift, Zoom, Horizontal Flip
- Preprocessing: EfficientNet preprocess_input

## Key Features

- 70/15/15 balanced split for reliable evaluation
- Class weights to handle data imbalance (2.89:1 ratio)
- Confidence threshold (70%) for non-medical images
- Automatic model checkpoint (best val_auc)
- Training history saved in JSON format
- Hugging Face Spaces deployment ready

## Clinical Safety

- False Alarm Rate: 2.5% (only 5 out of 202 normal patients incorrectly flagged)
- Missed Pneumonia Rate: 10.1% (59 out of 582 pneumonia cases missed)
- Safety Assessment: EXCELLENT - Suitable for clinical screening
- Recommended Use: AI-assisted screening tool, not final diagnosis

## Usage

### Hugging Face Demo
https://huggingface.co/ahmad5407/chest_xray

### Local Testing
```python
from tensorflow.keras.models import load_model
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.efficientnet import preprocess_input

model = load_model("final_model.keras")
img = load_img("xray.jpg", target_size=(224, 224))
img_array = img_to_array(img)
img_batch = np.expand_dims(img_array, 0)
img_processed = preprocess_input(img_batch)
pred = model.predict(img_processed, verbose=0)[0][0]

result = "PNEUMONIA" if pred >= 0.5 else "NORMAL"
print(f"{result} ({max(pred, 1-pred)*100:.1f}%)")
