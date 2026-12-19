import streamlit as st
import numpy as np
import librosa
import joblib
import tempfile
import os

# Load trained model and label encoder
model = joblib.load("model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

st.title("🎵 Music Genre Classification App")
st.write("Upload an audio file to predict its genre.")

# File uploader
uploaded_file = st.file_uploader("Upload an audio file (.wav or .mp3)", type=["wav", "mp3"])

def extract_features(file_path):
    y, sr = librosa.load(file_path, duration=30)
    
    # Extract MFCC features
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_scaled = np.mean(mfcc.T, axis=0)
    
    return mfcc_scaled.reshape(1, -1)

if uploaded_file is not None:
    
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_path = tmp_file.name
    
    st.audio(uploaded_file, format="audio/wav")
    
    if st.button("Predict Genre"):
        try:
            features = extract_features(temp_path)
            prediction = model.predict(features)
            genre = label_encoder.inverse_transform(prediction)[0]
            
            st.success(f"🎶 Predicted Genre: **{genre}**")
        
        except Exception as e:
            st.error(f"Error processing file: {e}")
        
        finally:
            os.remove(temp_path)