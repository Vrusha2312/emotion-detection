# autoencoder_svm_train.py
"""
Train features with MobileNetV2 -> (optional) PCA -> balanced Linear SVM (with probabilities).
Saves:
 - pca.pkl            (if USE_PCA)
 - svm_model.pkl
 - class_labels.pkl   (mapping index -> class name)
 - X_train.npy, Y_train.npy, ... optional cached features
"""

import os
import sys
import joblib
import warnings
import numpy as np
from pathlib import Path
from time import time
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# ---- Config ----
DATA_DIR = "data"              # expects data/train and data/test folders (each subfolder per class)
TRAIN_SUBDIR = "train"
TEST_SUBDIR  = "test"

IMG_SIZE = 96
INPUT_SHAPE = (IMG_SIZE, IMG_SIZE, 3)
BATCH_SIZE = 64                # reduce if you run out of memory
USE_PCA = True
PCA_COMPONENTS = 100
SVM_PATH = "svm_model.pkl"
PCA_PATH = "pca.pkl"
CLASS_LABELS_PATH = "class_labels.pkl"
CACHE_DIR = "cache_features"   # optional cache dir for extracted features
RANDOM_STATE = 42

# ---- Silence noisy warnings ----
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---- Checks ----
train_dir = Path(DATA_DIR) / TRAIN_SUBDIR
test_dir  = Path(DATA_DIR) / TEST_SUBDIR

if not train_dir.exists():
    print(f"ERROR: training directory not found: {train_dir.resolve()}")
    sys.exit(1)
if not test_dir.exists():
    print(f"ERROR: test directory not found: {test_dir.resolve()}")
    sys.exit(1)

os.makedirs(CACHE_DIR, exist_ok=True)

# ---- Encoder (feature extractor) ----
print("Loading MobileNetV2 encoder (imagenet weights) — this may take a moment...")
encoder = MobileNetV2(input_shape=INPUT_SHAPE, include_top=False, weights="imagenet", pooling="avg")
print("Encoder loaded.\n")

# ---- Data generators ----
datagen = ImageDataGenerator(preprocessing_function=preprocess_input, validation_split=0.0)

train_gen = datagen.flow_from_directory(
    str(train_dir),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode=None,
    shuffle=False
)

test_gen = datagen.flow_from_directory(
    str(test_dir),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode=None,
    shuffle=False
)

# Keep class indices and labels consistent
class_indices = train_gen.class_indices
inv_class_map = {v: k for k, v in class_indices.items()}
class_labels = [inv_class_map[i] for i in sorted(inv_class_map.keys())]
joblib.dump(class_labels, CLASS_LABELS_PATH)
print(f"Class labels saved to {CLASS_LABELS_PATH}: {class_labels}\n")

# ---- Feature extraction helper (with caching) ----
def extract_and_cache_features(generator, name_prefix):
    x_path = os.path.join(CACHE_DIR, f"{name_prefix}_X.npy")
    y_path = os.path.join(CACHE_DIR, f"{name_prefix}_y.npy")
    if os.path.exists(x_path) and os.path.exists(y_path):
        print(f"Loading cached features: {x_path}")
        X = np.load(x_path)
        y = np.load(y_path)
        return X, y
    print(f"Extracting features for {name_prefix} ...")
    # predict on generator: encoder.predict expects batches; generator yields images
    steps = int(np.ceil(generator.samples / generator.batch_size))
    X = encoder.predict(generator, steps=steps, verbose=1)
    # generator.classes is not available when class_mode=None in older TF; we reconstruct labels by folder listing:
    # we can create labels by reading filenames and inferring folder names
    filepaths = generator.filepaths
    y = np.array([class_indices[Path(fp).parent.name] for fp in filepaths], dtype=np.int32)
    np.save(x_path, X)
    np.save(y_path, y)
    print(f"Saved features to {x_path} and {y_path}")
    return X.astype(np.float32), y

X_train, y_train = extract_and_cache_features(train_gen, "train")
X_test,  y_test  = extract_and_cache_features(test_gen,  "test")

# Optionally split a validation set from train (useful for quick eval)
X_train_final, X_val, y_train_final, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=RANDOM_STATE, stratify=y_train
)

# ---- PCA ----
pca = None
if USE_PCA:
    print(f"\nFitting PCA (n_components={PCA_COMPONENTS}) on training features ...")
    pca = PCA(n_components=min(PCA_COMPONENTS, X_train_final.shape[1]), whiten=True, random_state=RANDOM_STATE)
    start = time()
    X_train_final = pca.fit_transform(X_train_final)
    X_val = pca.transform(X_val)
    X_test = pca.transform(X_test)
    joblib.dump(pca, PCA_PATH)
    print(f"PCA saved to {PCA_PATH} (fit time: {time()-start:.1f}s)\n")
else:
    print("Skipping PCA (USE_PCA=False)\n")

# ---- Train SVM (balanced linear kernel for speed + good results) ----
print("Training SVM (linear kernel) with class_weight='balanced' ...")
svm = SVC(kernel='linear', class_weight='balanced', probability=True, random_state=RANDOM_STATE)
start = time()
svm.fit(X_train_final, y_train_final)
joblib.dump(svm, SVM_PATH)
print(f"SVM trained and saved to {SVM_PATH} (train time: {time()-start:.1f}s)\n")

# ---- Evaluation ----
print("Evaluating on validation and test sets ...")
val_acc = svm.score(X_val, y_val)
test_acc = svm.score(X_test, y_test)
print(f"Validation Accuracy: {val_acc:.4f}")
print(f"Test Accuracy:       {test_acc:.4f}\n")

print("Classification report (test set):")
y_pred = svm.predict(X_test)
print(classification_report(y_test, y_pred, target_names=class_labels))

print("\nTRAINING COMPLETE. You can now run autoencoder_svm_predict.py")