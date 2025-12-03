import streamlit as st
from app.audio.audio_utils import convert_to_wav, chunk_on_silence
from app.transcription.transcribe import transcribe_all
from app.analysis.summarize import summarize_meeting
from app.analysis.extract_actions import extract_actions
from app.analysis.keywords import extract_keywords

st.title("Transcription Tunisienne – MVP")

file = st.file_uploader("Importer un fichier audio/vidéo")

if file:
    with open("data_raw/input_file", "wb") as f:
        f.write(file.read())

    wav = convert_to_wav("data_raw/input_file", "data_processed/converted.wav")
    chunks = chunk_on_silence(wav, "data_processed/chunks")

    transcript = transcribe_all(chunks)
    st.text_area("Transcription", transcript)

    if st.button("Analyser"):
        st.write("Résumé :")
        st.write(summarize_meeting(transcript))

        st.write("Actions :")
        st.write(extract_actions(transcript))

        st.write("Mots clés :")
        st.write(extract_keywords(transcript))