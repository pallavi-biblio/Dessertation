import pandas as pd

file_path = r"C:\Users\palla\Downloads\cognitive_fatigue\data\eeg_excel\26\26_CA.csv"

df = pd.read_csv(file_path)

print(df.head())
print(df.shape)

import os
import pandas as pd

base_path =  r"C:\Users\palla\Downloads\cognitive_fatigue\data\fatigueset"

all_data = []

for subject in os.listdir(base_path):
    subject_path = os.path.join(base_path, subject)
    if os.path.isdir(subject_path):
        for file in os.listdir(subject_path):
            if file.endswith(".csv"):
                df = pd.read_csv(os.path.join(subject_path, file))
                df["subject_id"] = subject
                df["source"] = "fatigueset"
                all_data.append(df)

combined_df = pd.concat(all_data, ignore_index=True)
print(combined_df.shape)
