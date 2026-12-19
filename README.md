# Music Genre Classification

A Streamlit app that predicts the genre of an uploaded audio file using a trained machine learning model.

## Files

- `music.py` — Streamlit interface and audio feature extraction with 40 MFCC features.
- `model.pkl` — trained genre classification model.
- `label_encoder.pkl` — maps model predictions to genre names.

## Requirements

Install the Python packages used by the app:

```bash
pip install streamlit numpy librosa joblib
```

## Run

From this directory, start the app with:

```bash
streamlit run music.py
```

Upload a `.wav` or `.mp3` file and select **Predict Genre**. The app analyzes up to 30 seconds of audio.
