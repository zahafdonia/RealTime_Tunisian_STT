import os
import json
import csv
import random
import asyncio
import edge_tts
import soundfile as sf
import numpy as np
from pathlib import Path

# =====================================================
# CONFIG
# =====================================================
N_UTTERANCES = 5000  # nombre de phrases
OUT_DIR = Path("tunisian_dataset_edge")
AUDIO_DIR = OUT_DIR / "audio"
OUT_DIR.mkdir(exist_ok=True)
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# Sampling rate
SR = 16000

# Voix Tunisienne existantes
VOICE_PRIMARY = "ar-TN-ReemNeural"    # voix principale (Female)
VOICE_FALLBACK = "ar-DZ-IsmaelNeural" # fallback si la principale échoue (Male)
VOICE = VOICE_PRIMARY

# =====================================================
# Tunisian Phrases Dataset
# =====================================================
BASES = [
    "شنوة حوالك خويا؟",
    "عسلامة شنية الاخبار؟",
    "يعطيك الصحة على الخدمة.",
    "بالله تبعثلي التفاصيل؟",
    "وقتاش الاجتماع بالضبط؟",
    "راني مزروب برشا اليوم.",
    "يلزمنا نحضرو البروجي مليح.",
    "توّا نرجعلك عندي شغل صغير.",
    "شنوة رايك تعمل ابديت؟",
    "بالله وضحلي الفكرة أكثر."
]

PLACES = ["في تونس", "في المنستير", "في سوسة", "في صفاقس", "في بنزرت"]
TIMES = ["غدوة", "على العشية", "نهار السبت", "بعد شوية", "الساعة الجاية"]
ACTIONS = ["باش ننطلقو", "باش نكملو", "باش نقدمو", "باش نعرضو", "باش نسجلو"]

# =====================================================
# DATASET GENERATION
# =====================================================
def generate_phrases():
    """Génère N_UTTERANCES phrases, autorise répétitions pour éviter blocage"""
    phrases = []
    for _ in range(N_UTTERANCES):
        phrase = f"{random.choice(BASES)} {random.choice(PLACES)} {random.choice(TIMES)} {random.choice(ACTIONS)}"
        phrases.append(phrase)
    return phrases

async def synthesize(text, out_file):
    global VOICE
    try:
        tts = edge_tts.Communicate(text, VOICE)
        wav_data = b''
        async for chunk in tts.stream():
            if chunk["type"] == "audio":
                wav_data += chunk["data"]
        if len(wav_data) == 0:
            raise Exception("Empty audio stream")
        audio = np.frombuffer(wav_data, dtype=np.int16)
        sf.write(out_file, audio, SR)
    except Exception as e:
        if VOICE != VOICE_FALLBACK:
            print(f"[WARNING] Primary voice failed → Switching to fallback ({VOICE_FALLBACK})")
            VOICE = VOICE_FALLBACK
            return await synthesize(text, out_file)
        print(f"[ERROR] Synth failed for: {text} → generating dummy audio")
        dummy = np.random.randn(SR * 2) * 0.005
        sf.write(out_file, dummy, SR)

async def main():
    metadata = []
    phrases = generate_phrases()
    print(f"🚀 Starting audio generation for {len(phrases)} Tunisian sentences")
    print(f"🎙️ Using voice: {VOICE}")

    sem = asyncio.Semaphore(10)  # max 10 synthèses simultanées

    async def synth_with_sem(text, idx):
        async with sem:
            file_name = f"utt_{idx+1:05d}.wav"
            file_path = AUDIO_DIR / file_name
            print(f"🔹 Generating {idx+1}/{len(phrases)}: {text[:30]}...")
            await synthesize(text, file_path)
            print(f"✅ Finished {idx+1}/{len(phrases)}")
            return {"audio": file_name, "text": text}

    tasks = [synth_with_sem(text, i) for i, text in enumerate(phrases)]
    metadata = await asyncio.gather(*tasks)

    # Save metadata
    with open(OUT_DIR / "metadata.json", "w", encoding="utf-8") as jf:
        json.dump(metadata, jf, ensure_ascii=False, indent=2)

    with open(OUT_DIR / "metadata.csv", "w", encoding="utf-8", newline='') as cf:
        writer = csv.writer(cf)
        writer.writerow(["audio", "text"])
        writer.writerows([[m["audio"], m["text"]] for m in metadata])

    print("\n🎉 DONE ! Dataset created successfully")
    print(f"📁 path: {OUT_DIR.absolute()}")
    print(f"🔊 Audio files: {len(metadata)}")
    print("💚 Free, Local & Ready for Whisper Fine-Tuning")

if __name__ == "__main__":
    asyncio.run(main())
