import os
import sys
import numpy as np
import pandas as pd
from scipy.io import loadmat

# --- GET INPUT FILE PATH FROM ARGUMENT ---
if len(sys.argv) < 2:
    raise ValueError("❌ Please provide the .mat file path as an argument.")
input_file = sys.argv[1]

# --- SET OUTPUT DIRECTORY ---
output_dir = r'..\MAT_Dataset\Numerical'
os.makedirs(output_dir, exist_ok=True)

# --- CHANNEL ORDER ---
channels = ['Fz', 'Cz', 'Pz', 'C3', 'T3', 'C4', 'T4',
            'Fp1', 'Fp2', 'F3', 'F4', 'F7', 'F8',
            'P3', 'P4', 'T5', 'T6', 'O1', 'O2']

# --- LOAD THE .MAT FILE ---
mat = loadmat(input_file)

# --- Find EEG data key ---
eeg_data = None
for key in mat.keys():
    if not key.startswith("__"):
        eeg_data = mat[key]
        break

if eeg_data is None:
    raise KeyError("No valid EEG data found in the .mat file.")

# --- Ensure correct shape ---
eeg_data = np.array(eeg_data)
if eeg_data.shape[0] != len(channels):
    eeg_data = eeg_data.T

# --- Create DataFrame ---
df = pd.DataFrame(eeg_data.T, columns=channels)
df["ID"] = os.path.splitext(os.path.basename(input_file))[0]

# --- SAVE CSV ---
output_path = os.path.join(output_dir, f"{df['ID'][0]}_numerical.csv")
df.to_csv(output_path, index=False)

print(f"✅ Saved {output_path} | shape: {df.shape}")
