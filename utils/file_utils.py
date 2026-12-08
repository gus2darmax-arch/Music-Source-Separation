from pathlib import Path
import numpy as np
import soundfile as sf
import torch

# Menentukan lokasi penyimpanan file hasil separation
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

VOCALS_DIR = OUTPUT_DIR / "vocals"
INSTRUMENTAL_DIR = OUTPUT_DIR / "instrumental"


# Membuat folder output Vocal dan Instrumental jika belum tersedia
def create_output_dirs():
    VOCALS_DIR.mkdir(parents=True, exist_ok=True)
    INSTRUMENTAL_DIR.mkdir(parents=True, exist_ok=True)


# Menyimpan audio ke file WAV dengan format PCM 16-bit
def save_audio(audio, output_path, sample_rate=44100):
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().cpu().numpy()

    audio = np.asarray(audio, dtype=np.float32)

    # Mengubah format channel menjadi [samples, channels] jika diperlukan
    if audio.ndim == 2 and audio.shape[0] == 2:
        audio = audio.T

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sf.write(
        str(output_path),
        audio,
        sample_rate,
        subtype="PCM_16"
    )

    return output_path


# Menyimpan hasil Vocal dan Instrumental ke folder masing-masing
def save_separation_results(vocals, instrumental, filename, sample_rate=44100):
    create_output_dirs()

    filename = Path(filename).stem

    vocal_path = VOCALS_DIR / f"{filename}_vocals.wav"
    instrumental_path = INSTRUMENTAL_DIR / f"{filename}_instrumental.wav"

    save_audio(vocals, vocal_path, sample_rate)
    save_audio(instrumental, instrumental_path, sample_rate)

    return {
        "vocals_path": vocal_path,
        "instrumental_path": instrumental_path
    }