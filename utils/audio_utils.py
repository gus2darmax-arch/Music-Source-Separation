import io
import numpy as np
import librosa
from pathlib import Path

# Menangani pembacaan audio upload dan penyesuaian format audio sebelum preprocessing

# Sample rate yang digunakan model
TARGET_SR = 44100

def load_audio(uploaded_file):
    # Membaca audio dari upload Streamlit atau file lokal
    if isinstance(uploaded_file, (str, Path)):
        audio_source = str(uploaded_file)
    else:
        audio_source = io.BytesIO(uploaded_file.getvalue())

    # Membaca audio dan menyesuaikan sample rate
    audio, sr = librosa.load(
        audio_source,
        sr=TARGET_SR,
        mono=False
    )

    # Mengubah audio mono menjadi stereo
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=0)

    elif audio.shape[0] == 1:
        audio = np.repeat(audio, 2, axis=0)

    # Mengambil dua channel pertama jika lebih dari stereo
    elif audio.shape[0] > 2:
        audio = audio[:2]

    # Mengubah format menjadi [samples, channels]
    audio = audio.T.astype(np.float32)

    return audio, TARGET_SR