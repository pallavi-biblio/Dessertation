import os
import pandas as pd
import numpy as np
from scipy.signal import welch
from sklearn.preprocessing import StandardScaler

# ================= PATHS =================
BASE_PATH = r"C:\Users\palla\OneDrive - wilp.bits-pilani.ac.in\Apps\cognitive_fatigue\data\MEFAR_raw_data\MEFAR"
OUTPUT_PATH = r"C:\Users\palla\OneDrive - wilp.bits-pilani.ac.in\Apps\cognitive_fatigue\data\processed\mefar"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# ================= EEG FEATURES =================
def eeg_bandpower(signal, fs=128):
    freqs, psd = welch(signal, fs=fs)

    bands = {
        "delta": (0.5, 4),
        "theta": (4, 8),
        "alpha": (8, 13),
        "beta": (13, 30),
        "gamma": (30, 45)
    }

    features = {}
    for band, (low, high) in bands.items():
        idx = np.logical_and(freqs >= low, freqs <= high)
        features[f"eeg_{band}"] = np.trapezoid(psd[idx], freqs[idx])

    return features

# ================= BASIC FEATURES =================
def basic_features(series, prefix):
    return {
        f"{prefix}_mean": series.mean(),
        f"{prefix}_std": series.std(),
        f"{prefix}_energy": np.sum(series.values ** 2)
    }

# ================= SAFE CSV LOADER =================
def safe_read_csv(path):
    try:
        if os.path.getsize(path) == 0:
            return None
        df = pd.read_csv(path)
        if df.empty or df.shape[1] == 0:
            return None
        return df
    except Exception:
        return None

# ================= PROCESS SESSION =================
def process_session(path, subject_id, time_of_day):
    features = {
        "subject_id": subject_id,
        "time_of_day": time_of_day
    }

    for file in os.listdir(path):
        if not file.endswith(".csv"):
            continue

        file_path = os.path.join(path, file)
        df = safe_read_csv(file_path)

        if df is None:
            continue

        signal_name = file.replace(".csv", "").lower()
        series = df.select_dtypes(include=np.number).iloc[:, 0]

        if series.empty:
            continue

        # EEG
        if signal_name == "eeg":
            features.update(eeg_bandpower(series.values))

        # Motion & physio
        elif signal_name in ["acc", "bvp", "eda", "temp"]:
            features.update(basic_features(series, signal_name))

        # Heart signals
        elif signal_name in ["hr", "ibi"]:
            features[f"{signal_name}_mean"] = series.mean()
            features[f"{signal_name}_std"] = series.std()

    return features

# ================= MAIN PIPELINE =================
def run_pipeline():
    all_rows = []

    for subject in os.listdir(BASE_PATH):
        subject_path = os.path.join(BASE_PATH, subject)
        if not os.path.isdir(subject_path):
            continue

        for session in ["1.morning", "2.evening"]:
            session_path = os.path.join(subject_path, session)
            if not os.path.exists(session_path):
                continue

            row = process_session(
                session_path,
                subject_id=subject,
                time_of_day=session.split(".")[1]
            )
            all_rows.append(row)

    df = pd.DataFrame(all_rows)
    df.fillna(0, inplace=True)

    feature_cols = df.columns.drop(["subject_id", "time_of_day"])
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    out_file = os.path.join(OUTPUT_PATH, "mefar_features.csv")
    df.to_csv(out_file, index=False)

    print(f"✅ MEFAR preprocessing completed")
    print(f"📁 Saved to: {out_file}")
    print(f"📊 Shape: {df.shape}")

# ================= RUN =================
if __name__ == "__main__":
    run_pipeline()



