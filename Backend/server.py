from flask import Flask, request, jsonify
from flask_cors import CORS
import subprocess
import os
import numpy as np
import pandas as pd
from scipy import signal
from tensorflow.keras.models import load_model
import joblib
import traceback
import chardet

app = Flask(__name__)
CORS(app)

# ----------------------------
# 📁 Folder & Model Setup
# ----------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'MAT_Dataset')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

MODEL_PATH = r'..\Model\eegnet_adhd_final_model.h5'
SCALER_PATH = r'..\Model\eeg_scaler.pkl'
ENCODER_PATH = r'..\Model\label_encoder.pkl'

# ----------------------------
# 🔄 Load Model & Preprocessors
# ----------------------------
try:
    model = load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    print("✅ Model, scaler, and encoder loaded successfully.")
except Exception as e:
    print("❌ Error loading model or preprocessors:", e)
    raise e


# ----------------------------
# 📤 Upload Endpoint
# ----------------------------
@app.route('/upload', methods=['POST'])
def upload_mat():
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file part in the request"}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400

        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(file_path)

        result = subprocess.run(
            ["python", "mat_to_numerical.py", file_path],
            capture_output=True,
            text=True
        )

        return jsonify({
            "message": "File processed successfully",
            "output": result.stdout
        })

    except Exception as e:
        print("Error in /upload:", e)
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ----------------------------
# ⚙️ Preprocessing Function
# ----------------------------
def preprocess_new_data(file_path):
    try:
        # Step 1: Detect file encoding
        with open(file_path, 'rb') as f:
            rawdata = f.read(20000)
            enc = chardet.detect(rawdata)['encoding']
            print(f"🧠 Detected encoding: {enc}")

        # Step 2: Read CSV using detected encoding
        df = pd.read_csv(file_path, encoding=enc or 'utf-8')

    except Exception as e:
        raise ValueError(f"Error reading file: {str(e)}")

    # Step 3: Fix column name inconsistencies
    df.columns = df.columns.str.strip()

    if 'z' in df.columns and 'Fz' not in df.columns:
        df.rename(columns={'z': 'Fz'}, inplace=True)

    # Step 4: Map T3/T4/T5/T6 → T7/T8/P7/P8
    channel_mapping = {
        'T3': 'T7',
        'T4': 'T8',
        'T5': 'P7',
        'T6': 'P8'
    }
    df.rename(columns=channel_mapping, inplace=True)

    # Step 5: Validate expected EEG channels
    expected_columns = [
        'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4',
        'P3', 'P4', 'O1', 'O2',
        'F7', 'F8', 'T7', 'T8', 'P7', 'P8',
        'Fz', 'Cz', 'Pz'
    ]

    missing = [col for col in expected_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in uploaded file: {missing}")

    # Step 6: Extract relevant columns and clean NaNs
    X = df[expected_columns].values
    X = np.nan_to_num(X, nan=0.0)

    # Step 7: Scale data using previously fitted scaler
    X_scaled = scaler.transform(X)

    # Step 8: Create overlapping segments
    def create_segments(data, segment_length=128, overlap=0.5):
        step = int(segment_length * (1 - overlap))
        segments = []
        for i in range(0, len(data) - segment_length + 1, step):
            segments.append(data[i:i + segment_length])
        return np.array(segments)

    X_segments = create_segments(X_scaled)

    # Step 9: Apply bandpass filter
    def apply_bandpass_filter(X, lowcut=0.5, highcut=50, fs=250, order=5):
        b, a = signal.butter(order, [lowcut / (0.5 * fs), highcut / (0.5 * fs)], btype='band')
        X_filtered = np.zeros_like(X)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                if len(X[i, j]) > 27:
                    X_filtered[i, j] = signal.filtfilt(b, a, X[i, j])
                else:
                    X_filtered[i, j] = X[i, j]
        return X_filtered

    X_filtered = apply_bandpass_filter(X_segments)

    # Step 10: Reshape for model input (samples, channels, timepoints, 1)
    X_ready = X_filtered.reshape(X_filtered.shape[0], X_filtered.shape[1], X_filtered.shape[2], 1)
    print(f"✅ Preprocessing complete. Shape ready for model: {X_ready.shape}")

    return X_ready, X_filtered  # returning filtered signal for band computation


# ----------------------------
# 🧠 Band Power Computation
# ----------------------------
from flask import Flask, request, jsonify
from flask_cors import CORS
import subprocess
import os
import numpy as np
import pandas as pd
from scipy import signal
from tensorflow.keras.models import load_model
import joblib
import traceback
import chardet

app = Flask(__name__)
CORS(app)

# ----------------------------
# 📁 Folder & Model Setup
# ----------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'MAT_Dataset')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

MODEL_PATH = r'..\Model\eegnet_adhd_final_model.h5'
SCALER_PATH = r'..\Model\eeg_scaler.pkl'
ENCODER_PATH = r'..\Model\label_encoder.pkl'

# ----------------------------
# 🔄 Load Model & Preprocessors
# ----------------------------
try:
    model = load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    print("✅ Model, scaler, and encoder loaded successfully.")
except Exception as e:
    print("❌ Error loading model or preprocessors:", e)
    raise e


# ----------------------------
# 📤 Upload Endpoint
# ----------------------------
@app.route('/upload', methods=['POST'])
def upload_mat():
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file part in the request"}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400

        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(file_path)

        result = subprocess.run(
            ["python", "mat_to_numerical.py", file_path],
            capture_output=True,
            text=True
        )

        return jsonify({
            "message": "File processed successfully",
            "output": result.stdout
        })

    except Exception as e:
        print("Error in /upload:", e)
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ----------------------------
# ⚙️ Preprocessing Function
# ----------------------------
def preprocess_new_data(file_path):
    try:
        # Step 1: Detect file encoding
        with open(file_path, 'rb') as f:
            rawdata = f.read(20000)
            enc = chardet.detect(rawdata)['encoding']
            print(f"🧠 Detected encoding: {enc}")

        # Step 2: Read CSV using detected encoding
        df = pd.read_csv(file_path, encoding=enc or 'utf-8', on_bad_lines='skip')

    except Exception as e:
        raise ValueError(f"Error reading file: {str(e)}")

    # Step 3: Fix column name inconsistencies
    df.columns = df.columns.str.strip()

    if 'z' in df.columns and 'Fz' not in df.columns:
        df.rename(columns={'z': 'Fz'}, inplace=True)

    # Step 4: Map T3/T4/T5/T6 → T7/T8/P7/P8
    channel_mapping = {
        'T3': 'T7',
        'T4': 'T8',
        'T5': 'P7',
        'T6': 'P8'
    }
    df.rename(columns=channel_mapping, inplace=True)

    # Step 5: Validate expected EEG channels
    expected_columns = [
        'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4',
        'P3', 'P4', 'O1', 'O2',
        'F7', 'F8', 'T7', 'T8', 'P7', 'P8',
        'Fz', 'Cz', 'Pz'
    ]

    missing = [col for col in expected_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in uploaded file: {missing}")

    # Step 6: Extract relevant columns and clean NaNs
    X = df[expected_columns].values
    X = np.nan_to_num(X, nan=0.0)

    # Step 7: Scale data using previously fitted scaler
    X_scaled = scaler.transform(X)

    # Step 8: Create overlapping segments
    def create_segments(data, segment_length=128, overlap=0.5):
        step = int(segment_length * (1 - overlap))
        segments = []
        for i in range(0, len(data) - segment_length + 1, step):
            segments.append(data[i:i + segment_length])
        return np.array(segments)

    X_segments = create_segments(X_scaled)

    # Step 9: Apply bandpass filter
    def apply_bandpass_filter(X, lowcut=0.5, highcut=50, fs=250, order=5):
        b, a = signal.butter(order, [lowcut / (0.5 * fs), highcut / (0.5 * fs)], btype='band')
        X_filtered = np.zeros_like(X)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                if len(X[i, j]) > 27:
                    X_filtered[i, j] = signal.filtfilt(b, a, X[i, j])
                else:
                    X_filtered[i, j] = X[i, j]
        return X_filtered

    X_filtered = apply_bandpass_filter(X_segments)

    # Step 10: Reshape for model input (samples, channels, timepoints, 1)
    X_ready = X_filtered.reshape(X_filtered.shape[0], X_filtered.shape[1], X_filtered.shape[2], 1)
    print(f"✅ Preprocessing complete. Shape ready for model: {X_ready.shape}")

    return X_ready, X_filtered  # returning filtered signal for band computation


# ----------------------------
# 🧠 Band Power Computation
# ----------------------------
def compute_band_powers(X_filtered, fs=250):
    """Compute Delta, Theta, Alpha, Beta, Gamma powers from EEG data with safe padding."""
    freq_bands = {
        "delta": (0.5, 4),
        "theta": (4, 8),
        "alpha": (8, 13),
        "beta": (13, 30),
        "gamma": (30, 50)
    }

    # Average across all segments and channels
    channel_avg = np.mean(X_filtered, axis=(0, 1))

    # Ensure minimum length for filtering (pad if too short)
    min_len = 128
    if len(channel_avg) < min_len:
        pad_len = min_len - len(channel_avg)
        channel_avg = np.pad(channel_avg, (0, pad_len), mode='reflect')

    band_powers = {}
    for band, (low, high) in freq_bands.items():
        b, a = signal.butter(5, [low / (0.5 * fs), high / (0.5 * fs)], btype='band')
        filtered = signal.filtfilt(b, a, channel_avg)
        power = np.mean(filtered ** 2)
        band_powers[band] = round(float(power), 6)

    return band_powers


# ----------------------------
# 🧩 Prediction Endpoint
# ----------------------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(temp_path)

        # Preprocess the input file
        X_ready, X_filtered = preprocess_new_data(temp_path)

        # Predict using model
        preds = model.predict(X_ready)
        avg_pred = np.mean(preds, axis=0)
        predicted_class = np.argmax(avg_pred)
        confidence = float(np.max(avg_pred))
        class_label = label_encoder.inverse_transform([predicted_class])[0]

        # Compute band powers from filtered EEG
        band_powers = compute_band_powers(X_filtered)

        return jsonify({
            'prediction': class_label,
            'confidence': round(confidence, 4),
            'band_powers': band_powers
        })

    except Exception as e:
        print("Error in /predict:", e)
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# ----------------------------
# 🚀 Run Server
# ----------------------------
if __name__ == '__main__':
    app.run(port=5000, debug=True)


# ----------------------------
# 🧩 Prediction Endpoint
# ----------------------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(temp_path)

        # Preprocess the input file
        X_ready, X_filtered = preprocess_new_data(temp_path)

        # Predict using model
        preds = model.predict(X_ready)
        avg_pred = np.mean(preds, axis=0)
        predicted_class = np.argmax(avg_pred)
        confidence = float(np.max(avg_pred))
        class_label = label_encoder.inverse_transform([predicted_class])[0]

        # Compute band powers from filtered EEG
        band_powers = compute_band_powers(X_filtered)

        return jsonify({
            'prediction': class_label,
            'confidence': round(confidence, 4),
            'band_powers': band_powers
        })

    except Exception as e:
        print("Error in /predict:", e)
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# ----------------------------
# 🚀 Run Server
# ----------------------------
if __name__ == '__main__':
    app.run(port=5000, debug=True)
