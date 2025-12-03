from faster_whisper import WhisperModel
import os

def load_whisper():
    MODEL_PATH = "models/whisper-tunisian-merged"
    if os.path.exists(MODEL_PATH):
        print("✔ Chargement modèle tunisien...")
        return WhisperModel(MODEL_PATH, device="cpu", compute_type="int8")
    return WhisperModel("small", device="cpu")
