import os
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
import matplotlib.pyplot as plt

# -----------------------------
# CONFIG
# -----------------------------
IMAGE_SIZE = (64, 64)
DATASET_PATH = "../data/eye_images"

# -----------------------------
# FEATURE FUNCTIONS
# -----------------------------
def extract_features(image):
    features = []

    # Basic intensity features
    features.append(np.mean(image))
    features.append(np.std(image))
    features.append(np.var(image))

    # Edge density (fatigue -> less sharp eye edges)
    edges = cv2.Canny(image, 100, 200)
    features.append(np.sum(edges) / edges.size)

    # GLCM texture features
    glcm = graycomatrix(
        image,
        distances=[1],
        angles=[0],
        levels=256,
        symmetric=True,
        normed=True
    )

    features.append(graycoprops(glcm, 'contrast')[0, 0])
    features.append(graycoprops(glcm, 'correlation')[0, 0])
    features.append(graycoprops(glcm, 'energy')[0, 0])
    features.append(graycoprops(glcm, 'homogeneity')[0, 0])

    return features

# -----------------------------
# LOAD DATASET
# -----------------------------
data = []
labels = []

for label_name, label_value in [("open", 0), ("closed", 1)]:
    folder_path = os.path.join(DATASET_PATH, label_name)

    for file in os.listdir(folder_path):
        if file.endswith(".png"):
            img_path = os.path.join(folder_path, file)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, IMAGE_SIZE)

            features = extract_features(img)

            data.append(features)
            labels.append(label_value)

# -----------------------------
# CREATE DATAFRAME
# -----------------------------
columns = [
    "mean_intensity",
    "std_intensity",
    "variance",
    "edge_density",
    "glcm_contrast",
    "glcm_correlation",
    "glcm_energy",
    "glcm_homogeneity"
]

df = pd.DataFrame(data, columns=columns)
df["label"] = labels

print("Dataset shape:", df.shape)
print(df.head())

# -----------------------------
# OPTIONAL: SAVE FEATURES
# -----------------------------
df.to_csv("../data/eye_features.csv", index=False)

print("Eye feature dataset saved successfully.")
