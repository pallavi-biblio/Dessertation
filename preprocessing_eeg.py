import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from sklearn.preprocessing import StandardScaler

# ==============================
# CONFIG
# ==============================
DATA_PATH = r"C:\Users\palla\OneDrive - wilp.bits-pilani.ac.in\Apps\cognitive_fatigue\data\eeg_excel\26"
OUTPUT_PATH = r"C:\Users\palla\OneDrive - wilp.bits-pilani.ac.in\Apps\cognitive_fatigue\data\preprocessed"

FS = 256                 # Sampling frequency (Hz)
LOWCUT = 0.5             # Bandpass low
HIGHCUT = 40             # Bandpass high
WINDOW_SIZE = 5          # seconds
WINDOW_SAMPLES = FS * WINDOW_SIZE

os.makedirs(OUTPUT_PATH, exist_ok=True)

# ==============================
# FILTER
# ==============================
def bandpass_filter(signal, lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal)

# ==============================
# PREPROCESS ONE FILE
# ==============================
def preprocess_file(file_path):
    df = pd.read_csv(file_path)

    # Drop non-EEG columns
    drop_cols = ['TimeSecs', 'ECG']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    eeg_cols = df.columns.tolist()
    df = df[eeg_cols].fillna(method='ffill')

    # Bandpass filter
    for col in eeg_cols:
        df[col] = bandpass_filter(df[col].values, LOWCUT, HIGHCUT, FS)

    # Standardize
    scaler = StandardScaler()
    df[eeg_cols] = scaler.fit_transform(df[eeg_cols])

    # Windowing
    windows = []
    for start in range(0, len(df) - WINDOW_SAMPLES, WINDOW_SAMPLES):
        window = df.iloc[start:start + WINDOW_SAMPLES].values
        windows.append(window)

    return np.array(windows)

# ==============================
# MAIN PIPELINE
# ==============================
def run_pipeline():
    csv_files = [f for f in os.listdir(DATA_PATH) if f.lower().endswith('.csv')]

    if not csv_files:
        raise ValueError("No CSV files found in EEG folder")

    for file in csv_files:
        print(f"Processing {file}")
        file_path = os.path.join(DATA_PATH, file)
        windows = preprocess_file(file_path)

        out_file = os.path.join(
            OUTPUT_PATH,
            file.replace('.csv', '_windows.npy')
        )
        np.save(out_file, windows)

        print(f"Saved: {out_file} | Shape: {windows.shape}")

    print("\n✅ EEG preprocessing completed successfully")

# ==============================
if __name__ == "__main__":
    run_pipeline()
