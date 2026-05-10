---
title: EfficientNetB0 Binary Image Classifier
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
---


⚙️ Dependencies
PackageVersionTensorFlow2.21.0Streamlit≥1.35.0Pillow≥10.4.0NumPy≥1.26.4

📝 Notes

Update LABELS in app.py to reflect your actual class names before deploying.
The EfficientNetB0 backbone weights are frozen (non-trainable); only the custom head was fine-tuned.
Images are normalised to [0, 1] before inference — no additional preprocessing is required.

📊 Training Results
Training ran for 20 epochs with learning-rate decay scheduling (ReduceLROnPlateau):
Epoch rangeLearning Rate1–101e-411–135e-514–162.5e-517–191.25e-5206.25e-6
Final Metrics
MetricTrainValidationAccuracy88.6 %88.1 %AUC0.9610.984Loss0.2630.304
The model converges cleanly with no significant overfitting — training and validation accuracy track closely throughout all 20 epochs.

🚀 How to Use
Via the Gradio UI

Upload any image using the Upload Image panel.
Click Predict (or the result updates automatically on upload).
The confidence bar shows probabilities for both classes.

Via Python
pythonimport tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model("final_model.keras")

def predict(image_path: str) -> dict:
    img  = Image.open(image_path).convert("RGB").resize((224, 224))
    arr  = np.array(img, dtype=np.float32) / 255.0
    arr  = np.expand_dims(arr, axis=0)          # add batch dimension
    prob = float(model.predict(arr)[0][0])      # sigmoid output
    return {"Class 0 (Negative)": 1 - prob, "Class 1 (Positive)": prob}

print(predict("your_image.jpg"))

🛠️ Local Setup
bashgit clone https://huggingface.co/spaces/<your-username>/<your-space-name>
cd <your-space-name>

pip install -r requirements.txt
python app.py
Then open http://localhost:7860 in your browser.

📁 Repository Structure
.
├── app.py               # Gradio application entry point
├── final_model.keras    # Trained Keras model weights + architecture
├── requirements.txt     # Python dependencies
└── README.md            # This file

⚙️ Dependencies
PackageVersionTensorFlow2.21.0Gradio4.44.0Pillow≥10.4.0NumPy≥1.26.4

📝 Notes

Update LABELS in app.py to reflect your actual class names before deploying.
The EfficientNetB0 backbone weights are frozen (non-trainable); only the custom head was fine-tuned.
Images are normalised to [0, 1] before inference — no additional preprocessing is required.