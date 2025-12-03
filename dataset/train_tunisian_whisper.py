# dataset/train_tunisian_whisper.py

import os
from pathlib import Path
import pandas as pd
import numpy as np
import soundfile as sf
from datasets import Dataset
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

# =====================================================
# CONFIG
# =====================================================
DATA_DIR = Path("tunisian_dataset_edge")
OUTPUT_MODEL_DIR = Path("models/whisper_tunisian")
MODEL_NAME = "openai/whisper-small"
SR = 16000

# =====================================================
# LOAD METADATA
# =====================================================
df = pd.read_csv(DATA_DIR / "metadata.csv")
df["audio_path"] = df["audio"].apply(lambda x: str(DATA_DIR / "audio" / x))

dataset = Dataset.from_pandas(df)

# =====================================================
# PROCESSOR
# =====================================================
processor = WhisperProcessor.from_pretrained(MODEL_NAME)

# =====================================================
# PREPROCESSING
# =====================================================
def prepare_batch(batch):
    speech_array, sr = sf.read(batch["audio_path"])

    if len(speech_array.shape) > 1:
        speech_array = np.mean(speech_array, axis=1)

    batch["input_features"] = processor.feature_extractor(
        speech_array, sampling_rate=SR
    ).input_features[0]

    batch["labels"] = processor.tokenizer(batch["text"]).input_ids
    return batch

print("⏳ Préprocessing audio...")
dataset = dataset.map(prepare_batch)
print("✅ Préprocessing terminé !")

# =====================================================
# MODEL
# =====================================================
model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)

# =====================================================
# DATA COLLATOR (obligatoire avec anciennes versions)
# =====================================================
def data_collator(features):
    input_features = [f["input_features"] for f in features]
    labels = [f["labels"] for f in features]

    batch = processor.feature_extractor.pad(
        {"input_features": input_features},
        return_tensors="pt"
    )

    labels_batch = processor.tokenizer.pad(
        {"input_ids": labels},
        return_tensors="pt"
    )

    batch["labels"] = labels_batch["input_ids"]
    return batch

# =====================================================
# TRAINING ARGS
# =====================================================
training_args = Seq2SeqTrainingArguments(
    output_dir=str(OUTPUT_MODEL_DIR),
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    max_steps=2000,
    learning_rate=1e-4,
    logging_steps=100,
    save_steps=500,
    eval_steps=500,
    fp16=False,   # fp16 = False pour éviter problèmes GPU Windows
)

# =====================================================
# TRAINER SANS TOKENIZER
# =====================================================
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator,   # ✔ obligatoire
)

# =====================================================
# TRAIN
# =====================================================
print("🚀 Début de l'entraînement...")
trainer.train()
print(f"🎉 Entraînement terminé. Modèle sauvegardé dans {OUTPUT_MODEL_DIR}")
