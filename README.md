# Real-Time Facial Emotion Detection

A real-time facial emotion recognition system that classifies 7 human emotions (angry, disgust, fear, happy, neutral, sad, surprise) from a live webcam feed or a static image.

## Approach

The pipeline uses **transfer learning + classical ML**, not a CNN trained from scratch:

1. **Face detection** — OpenCV Haar Cascade locates the face in each frame/image.
2. **Feature extraction** — a pretrained **MobileNetV2** (ImageNet weights, frozen) converts each 96x96 face crop into a feature vector.
3. **Dimensionality reduction** — **PCA** (100 components) compresses the MobileNetV2 features.
4. **Classification** — a **balanced linear SVM** predicts the emotion class from the reduced features, trained on the [FER2013 dataset](https://www.kaggle.com/datasets/msambare/fer2013) (~35,000 labeled facial images across 7 classes).

This design was chosen for speed and stability on limited hardware — MobileNetV2 gives strong pretrained visual features without needing to train a deep CNN from scratch, while SVM handles the final classification efficiently once features are extracted.

## Results

- Real-time inference at ~20 FPS on live webcam video
- Validation accuracy improved from ~72% to ~88% through PCA tuning and class-balanced SVM training

## Tech Stack

Python · TensorFlow / Keras (MobileNetV2) · OpenCV · Scikit-Learn (PCA, SVM) · NumPy

## Project Structure

```
emotion-detection/
├── autoencoder_svm_train.py    # Trains the MobileNetV2 -> PCA -> SVM pipeline
├── autoencoder_svm_predict.py  # Runs predictions on an image or live webcam
├── pca.pkl                     # Trained PCA transform
├── svm_model.pkl               # Trained SVM classifier
├── class_labels.pkl            # Class index -> emotion label mapping
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Train (optional — pretrained models are included)

Requires the [FER2013 dataset](https://www.kaggle.com/datasets/msambare/fer2013) organized as `data/train/<class>/` and `data/test/<class>/`.

```bash
python autoencoder_svm_train.py
```

### Predict

```bash
python autoencoder_svm_predict.py
```

Choose mode `1` to predict from a static image, or `2` to run real-time webcam emotion detection (press `q` to quit).

## Dataset

Trained on [FER2013](https://www.kaggle.com/datasets/msambare/fer2013) — a public dataset of 48x48 grayscale facial images across 7 emotion categories. Not included in this repo due to size; download separately from Kaggle.

## Author

Vrusha R. Modi — [LinkedIn](https://linkedin.com/in/vrusha-modi)
