import os
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from sklearn.preprocessing import StandardScaler

# ==========================
# PATHS
# ==========================
DATA_PATH = r"C:\Users\palla\OneDrive - wilp.bits-pilani.ac.in\Apps\cognitive_fatigue\data\fatigueset\fatigueset\01\01"
OUTPUT_PATH = r"C:\Users\palla\OneDrive - wilp.bits-pilani.ac.in\Apps\cognitive_fatigue\data\processed"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# ==========================
# ECG → HRV FEATURES
# ==========================
def extract_hrv_features(rr_intervals):
    rr = np.array(rr_intervals)
    rr = rr[rr > 0]

    if len(rr) < 10:
        return None

    diff_rr = np.diff(rr)

    features = {
        "HR_mean": 60000 / np.mean(rr),
        "SDNN": np.std(rr),
        "RMSSD": np.sqrt(np.mean(diff_rr ** 2))
    }

    return features

# ==========================
# PPG → PULSE FEATURES
# ==========================
def extract_ppg_features(ppg_signal, fs=64):
    peaks, _ = find_peaks(ppg_signal, distance=fs//2)

    if len(peaks) < 5:
        return None

    intervals = np.diff(peaks) / fs

    features = {
        "Pulse_rate": 60 / np.mean(intervals),
        "Pulse_variability": np.std(intervals)
    }

    return features

# ==========================
# LOAD FILES
# ==========================
def load_csv(name):
    path = os.path.join(DATA_PATH, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {name}")
    return pd.read_csv(path)

# ==========================
# MAIN PIPELINE
# ==========================
def run_pipeline():
    print("Loading ECG (BB intervals)")
    bb = load_csv("chest_bb_interval.csv")

    print("Loading PPG")
    ppg_l = load_csv("ear_ppg_left.csv")
    ppg_r = load_csv("ear_ppg_right.csv")

    print("Loading fatigue labels")
    fatigue = load_csv("exp_fatigue.csv")

    # --- ECG FEATURES ---
    hrv = extract_hrv_features(bb.iloc[:, 1])

    # --- PPG FEATURES ---
    ppg_left_feat = extract_ppg_features(ppg_l.iloc[:, 1])
    ppg_right_feat = extract_ppg_features(ppg_r.iloc[:, 1])

    if hrv is None or ppg_left_feat is None:
        raise ValueError("Insufficient signal quality")

    # --- COMBINE FEATURES ---
    features = {}
    features.update(hrv)
    features.update({f"PPG_L_{k}": v for k, v in ppg_left_feat.items()})
    features.update({f"PPG_R_{k}": v for k, v in ppg_right_feat.items()})

    # --- FATIGUE LABEL ---
    fatigue_label = fatigue.iloc[-1, 1]  # last recorded fatigue value
    features["fatigue_level"] = fatigue_label

    df = pd.DataFrame([features])

    # --- NORMALIZE ---
    scaler = StandardScaler()
    X = df.drop(columns=["fatigue_level"])
    df[X.columns] = scaler.fit_transform(X)

    out_file = os.path.join(OUTPUT_PATH, "subject_01_features.csv")
    df.to_csv(out_file, index=False)

    print("\n✅ Multimodal preprocessing completed")
    print("Saved:", out_file)

# ==========================
if __name__ == "__main__":
    run_pipeline()
