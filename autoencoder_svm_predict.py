# ==============================
#  Emotion Detection Prediction
#  Using MobileNetV2 + PCA + Balanced SVM (Face-Aware)
# ==============================

import os
import cv2
import numpy as np
import joblib
import warnings
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image

warnings.filterwarnings("ignore")

# ---- Settings ----
IMG_SIZE = 96
INPUT_SHAPE = (IMG_SIZE, IMG_SIZE, 3)
USE_PCA = True
PCA_PATH = "pca.pkl"
SVM_PATH = "svm_model.pkl"

# ---- Load Encoder ----
encoder = MobileNetV2(
    input_shape=INPUT_SHAPE,
    include_top=False,
    weights="imagenet",
    pooling="avg"
)

# ---- Load PCA & SVM ----
print("Loading models...")
pca = joblib.load(PCA_PATH) if USE_PCA and os.path.exists(PCA_PATH) else None
svm = joblib.load(SVM_PATH)
print("Models loaded.\n")

# ---- Class Labels ----
CLASS_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# ---- Predict from Image ----
def predict_emotion(img_path):
    img = cv2.imread(img_path)
    if img is None:
        print("❌ Error: Image not found.")
        return

    # Convert to grayscale for face detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    if len(faces) == 0:
        print("⚠️ No face detected! Using full image for prediction.")
        face = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    else:
        (x, y, w, h) = faces[0]
        face = img[y:y+h, x:x+w]
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))

    # Preprocess and extract features
    arr = np.expand_dims(face, axis=0)
    arr = preprocess_input(arr)
    features = encoder.predict(arr, verbose=0)
    if pca is not None:
        features = pca.transform(features)

    # Predict emotion
    if hasattr(svm, "predict_proba"):
        probs = svm.predict_proba(features)[0]
        label_idx = np.argmax(probs)
        confidence = probs[label_idx]
    else:
        label_idx = svm.predict(features)[0]
        confidence = 1.0  # Fallback

    emotion = CLASS_LABELS[label_idx]
    print(f"🧠 Predicted Emotion: {emotion} ({confidence:.2f})")
    return emotion

# ---- Webcam Emotion Detection ----
def webcam_emotion_detection():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not access webcam.")
        return

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    print("🎥 Webcam started... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
            arr = np.expand_dims(face, axis=0)
            arr = preprocess_input(arr)
            features = encoder.predict(arr, verbose=0)
            if pca is not None:
                features = pca.transform(features)

            if hasattr(svm, "predict_proba"):
                probs = svm.predict_proba(features)[0]
                label_idx = np.argmax(probs)
                confidence = probs[label_idx]
            else:
                label_idx = svm.predict(features)[0]
                confidence = 1.0

            emotion = CLASS_LABELS[label_idx]
            cv2.putText(frame, f"{emotion} ({confidence:.2f})", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)

        cv2.imshow("Emotion Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ---- Main ----
if __name__ == "__main__":
    print("Choose Mode:")
    print("1 - Predict from Image")
    print("2 - Predict from Webcam")
    choice = input("Enter choice (1/2): ").strip()

    if choice == "1":
        path = input("Enter image path: ").strip().strip('"')
        predict_emotion(path)
    elif choice == "2":
        webcam_emotion_detection()
    else:
        print("Invalid choice. Exiting.")