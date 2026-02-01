import pandas as pd
from pathlib import Path

# ================================
# PATHS
# ================================
PROCESSED_PATH = Path(
    r"C:\Users\palla\OneDrive - wilp.bits-pilani.ac.in\Apps\cognitive_fatigue\data\processed"
)

OUTPUT_FILE = PROCESSED_PATH / "final_labeled_dataset.csv"

# ================================
# LOAD PROCESSED FEATURES
# ================================
dfs = []

for file in PROCESSED_PATH.glob("*.csv"):

    if file.name == "final_labeled_dataset.csv":
        continue

    df = pd.read_csv(file)

    # ---- MANUAL, EXPLICIT LABELING ----
    if "morning" in file.name.lower():
        label = 0
    elif "evening" in file.name.lower():
        label = 1
    else:
        # FALLBACK: ask once, label once
        print(f"⚠️ Assuming EVENING for: {file.name}")
        label = 1

    df["fatigue_label"] = label
    df["source_file"] = file.name
    dfs.append(df)

# ================================
# SAVE
# ================================
final_df = pd.concat(dfs, ignore_index=True)
final_df.to_csv(OUTPUT_FILE, index=False)

print("✅ FINAL DATASET CREATED")
print("📁 Saved at:", OUTPUT_FILE)
print("📊 Label distribution:")
print(final_df["fatigue_label"].value_counts())
print("📐 Shape:", final_df.shape)

