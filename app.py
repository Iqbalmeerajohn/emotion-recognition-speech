# app.py

from fastapi import FastAPI, File, HTTPException, UploadFile
import tensorflow as tf
import numpy as np

from utils.audio_processing import SilentAudioError, extract_mfcc
from utils.emotion_labels import EMOTION_MAP

app = FastAPI(title="Speech Emotion Detection API")

# Load model once at startup
MODEL_PATH = "model/global_federated_model_grouped.keras"
model = tf.keras.models.load_model(MODEL_PATH)

@app.get("/")
def home():
    return {"message": "Emotion Detection Backend is running"}

@app.post("/predict")
async def predict_emotion(file: UploadFile = File(...)):
    try:
        mfcc = extract_mfcc(file.file)
    except SilentAudioError:
        raise HTTPException(400, "The recording is silent. Please try again.")
    except Exception:
        raise HTTPException(400, "This file could not be read as audio.")

    predictions = model.predict(mfcc)[0]
    emotion_index = int(np.argmax(predictions))

    return {
        "predicted_emotion": EMOTION_MAP[emotion_index],
        "confidence": float(predictions[emotion_index]),
        "all_probabilities": {
            EMOTION_MAP[i]: float(predictions[i])
            for i in range(len(predictions))
        }
    }
