# ADHD Classification Using EEG Signals

This project focuses on detecting the presence of Attention Deficit Hyperactivity Disorder (ADHD) using Electroencephalography (EEG) signals. It combines signal processing techniques with deep learning to provide accurate classification along with explainability.

## Tech Stack
### Frontned
*React.js
*TypeScript

### Backend
*Python
*Flask
*Flask-CORS

### Model & Data Processing
*CNN (EEGNet - based Architecture)
*Butterworth Bandpass Filtering
*Time-Series Segmentation
*Band Power Analysis (Delta, Theta, Alpha, Beta, Gamma)

### Explainability
*LRP

## How to Run the Project:
### Frontend Setup:
cd Frontend
npm install
npm run dev //to run the Frontend

### Backend Setup:
cd Backend
pip install flask flask-cors numpy pandas scipy chardet tensorflow joblib
python server.py    //to run the backend