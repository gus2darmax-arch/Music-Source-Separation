import streamlit as st
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import io
import wave
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from utils.audio_utils import load_audio
from utils.file_utils import save_separation_results
from core.model_loader import load_model
from core.audio_preprocessing import preprocess_audio
from core.separation import separate_audio

# Konfigurasi halaman Streamlit
st.set_page_config(
    page_title="Music Source Separation",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Menentukan halaman aplikasi yang sedang ditampilkan
if "page" not in st.session_state:
    st.session_state["page"] = "upload"

# Styling halaman dan komponen upload agar sesuai desain Figma
st.markdown(
    """
    <style>
    .stApp {
        background: #FFFFFF !important;
    }

    [data-testid="stHeader"] {
        background: #FFFFFF !important;
    }

    /* Memberi ruang di atas halaman hasil agar tombol Back tidak terpotong */
    .result-back {
        display: block;
        margin-top: 12px;
        margin-bottom: 24px;
        padding-top: 8px;
    }

    /* Mengatur lebar konten dan jarak dari tepi halaman */
    .block-container {
        max-width: 900px !important;
        padding: 40px 24px 50px !important;
        margin: 0 auto !important;
    }

    /* Mengatur posisi dan jarak elemen header */
    .app-header {
        text-align: center;
        margin: 0 auto 25px;
    }

    /* Mengatur ukuran dan posisi ikon waveform */
    .logo {
        color: #FF0000;
        width: 45px;
        height: 40px;
        margin: 0 auto 7px;
        display: flex;
        align-items: center;
        justify-content: center;
    }

    .logo svg {
        width: 45px;
        height: 39px;
        display: block;
    }

    /* Mengatur tampilan judul aplikasi */
    .app-title {
        color: #050505;
        font-family: Arial, sans-serif;
        font-size: 29px;
        font-weight: 700;
        margin-top: 7px;
    }

    .app-subtitle {
        color: #777777;
        font-family: Arial, sans-serif;
        font-size: 16px;
        margin-top: 2px;
    }

    /* Mengatur lebar dan posisi kotak upload */
    [data-testid="stFileUploader"] {
        width: 100% !important;
        max-width: 610px !important;
        margin: 0 auto !important;
    }

    /* Membentuk kotak upload dengan garis putus-putus merah */
    [data-testid="stFileUploader"] section,
    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
        position: relative !important;
        width: 100% !important;
        height: 268px !important;
        min-height: 268px !important;
        max-height: 268px !important;
        box-sizing: border-box !important;
        padding: 0 !important;
        border: 2px dashed #FF0000 !important;
        border-radius: 13px !important;
        background: #FFFFFF !important;
        box-shadow: none !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        overflow: hidden !important;
    }

    /* Efek saat kursor diarahkan ke kotak upload */
    [data-testid="stFileUploader"] section:hover,
    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #E60000 !important;
        background: #FFFCFC !important;
    }

    /* Menyembunyikan instruksi bawaan Streamlit */
    [data-testid="stFileUploaderDropzoneInstructions"] {
        display: none !important;
    }

    [data-testid="stFileUploader"] section > div {
        visibility: hidden !important;
    }

    /* Membuat seluruh area kotak dapat diklik untuk memilih file */
    [data-testid="stFileUploader"] section button,
    [data-testid="stFileUploaderDropzone"] button {
        position: absolute !important;
        inset: 0 !important;
        width: 100% !important;
        height: 100% !important;
        min-height: 100% !important;
        opacity: 0 !important;
        z-index: 10 !important;
        cursor: pointer !important;
    }

    /* Menambahkan ikon cloud upload berwarna merah */
    [data-testid="stFileUploader"] section::before,
    [data-testid="stFileUploaderDropzone"]::before {
        content: "";
        position: absolute;
        top: 79px;
        left: 50%;
        transform: translateX(-50%);
        width: 78px;
        height: 72px;
        background-repeat: no-repeat;
        background-position: center;
        background-size: contain;
        pointer-events: none;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='78' height='72' viewBox='0 0 78 72' fill='none' stroke='%23FF0000' stroke-width='4.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M23 56C13 54 8 47 8 39c0-9 7-16 16-16 2 0 4 .4 6 1.2C32 13 39 7 48 9c9 1.5 15 9 15 18v1c7 1 12 7 12 14 0 8-6 14-14 14'/%3E%3Cpath d='M39 67V38'/%3E%3Cpath d='m29 47 10-11 10 11'/%3E%3C/svg%3E");
    }

    /* Menampilkan teks Upload Audio di tengah kotak */
    [data-testid="stFileUploader"] section::after,
    [data-testid="stFileUploaderDropzone"]::after {
        content: "Upload Audio";
        position: absolute;
        top: 163px;
        left: 0;
        width: 100%;
        text-align: center;
        color: #080808;
        font-family: Arial, sans-serif;
        font-size: 16px;
        font-weight: 600;
        line-height: 24px;
        pointer-events: none;
    }

    /* Penyesuaian tampilan untuk layar ponsel */
    @media (max-width: 600px) {
        .block-container {
            padding: 30px 18px !important;
        }

        .app-title {
            font-size: 23px;
        }

        .app-subtitle {
            font-size: 13px;
        }

        [data-testid="stFileUploader"] section,
        [data-testid="stFileUploaderDropzone"] {
            height: 230px !important;
            min-height: 230px !important;
        }

        [data-testid="stFileUploader"] section::before,
        [data-testid="stFileUploaderDropzone"]::before {
            top: 61px;
        }

        [data-testid="stFileUploader"] section::after,
        [data-testid="stFileUploaderDropzone"]::after {
            top: 145px;
        }
    }

    /* Mengatur teks informasi format file di bawah kotak upload */
    .supported-formats {
        width: 100%;
        max-width: 610px;
        margin: 12px auto 0;
        text-align: center;
        color: #777777;
        font-family: Arial, sans-serif;
        font-size: 13px;
        font-weight: 400;
        line-height: 1.65;
    }
        
    /* Kartu utama halaman Uploaded Audio */
    .uploaded-panel {
        max-width: 610px;
        margin: 0 auto;
        padding: 22px 29px 32px;
        border: 1.5px solid #D9D9D9;
        border-radius: 18px;
        background: #FFFFFF;
    }

    /* Judul Uploaded Audio */
    .uploaded-heading {
        display: flex;
        align-items: center;
        gap: 10px;
        color: #080808;
        font-family: Arial, sans-serif;
        font-size: 16px;
        font-weight: 700;
        margin-bottom: 14px;
    }

    .uploaded-heading svg {
        width: 20px;
        height: 23px;
        flex-shrink: 0;
    }

    /* Kartu informasi file */
    
    .file-card {
        position: relative;
        width: 100%;
        box-sizing: border-box;
        border: 1.5px solid #D9D9D9;
        border-radius: 10px;
        padding: 14px 90px 12px 12px;
        margin: 14px 0 20px;
        background: #FFFFFF;
    }

    
    /* Tombol Remove di kanan atas kartu file */
    .file-card .remove-button {
        position: absolute;
        top: 8px;
        right: 9px;
    }

    .file-card .remove-button button {
        color: #FF0000 !important;
        background: #FCE7E7 !important;
        border: none !important;
        border-radius: 15px !important;
        padding: 4px 9px !important;
        min-height: 25px !important;
        font-size: 11px !important;
        font-weight: 600 !important;
    }

    .file-card .remove-button button:hover {
        color: #D90000 !important;
        background: #FADADA !important;
    }


    [data-testid="stButton"] button[kind="secondary"] {
        color: #FF0000 !important;
        border: 1px solid #FF0000 !important;
        background: #FFFFFF !important;
        border-radius: 7px !important;
    }

    [data-testid="stButton"] button[kind="secondary"]:hover {
        color: #D90000 !important;
        border-color: #D90000 !important;
        background: #FFF1F1 !important;
    }


    .file-name {
        color: #080808;
        font-family: Arial, sans-serif;
        font-size: 15px;
        font-weight: 700;
        overflow-wrap: anywhere;
    }

    .file-duration {
        color: #888888;
        font-family: Arial, sans-serif;
        font-size: 14px;
        margin-top: 2px;
    }

    .remove-label {
        color: #FF0000;
        background: #FCE7E7;
        border-radius: 15px;
        padding: 4px 9px;
        font-size: 11px;
        font-weight: 600;
    }

    /* Tombol Remove dan Separate Audio */
    div[data-testid="stButton"] button {
        border-radius: 7px;
    }

    div[data-testid="stButton"] button[kind="primary"] {
        background: #FF0000;
        border: 1px solid #FF0000;
        color: #FFFFFF;
        font-weight: 600;
    }

    div[data-testid="stButton"] button[kind="primary"]:hover {
        background: #D90000;
        border-color: #D90000;
        color: #FFFFFF;
    }

    /* Tata letak kartu pada layar kecil */
    @media (max-width: 600px) {
        .uploaded-panel {
            padding: 17px 14px 24px;
            border-radius: 13px;
        }

        .file-card {
            padding: 9px;
            margin-bottom: 20px;
        }
    }
    
    
    /* Kartu Uploaded Audio dan seluruh komponennya */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border: 1.5px solid #D9D9D9 !important;
        border-radius: 18px !important;
        background: #FFFFFF !important;
        padding: 22px 28px 30px !important;
    }

    /* Kartu informasi file */
    .file-card {
        width: 100%;
        box-sizing: border-box;
        border: 1.5px solid #D9D9D9;
        border-radius: 10px;
        padding: 12px;
        margin: 14px 0 20px;
        background: #FFFFFF;
    }

    /* Player audio mengikuti lebar kartu */
    [data-testid="stAudio"] {
        width: 100% !important;
        margin: 0 0 18px !important;
    }

    /* Tombol Remove berwarna merah */
    [data-testid="stButton"] button[kind="secondary"] {
        color: #FF0000 !important;
        border: 1px solid #FF0000 !important;
        background: #FFFFFF !important;
    }

    [data-testid="stButton"] button[kind="secondary"]:hover {
        color: #D90000 !important;
        border-color: #D90000 !important;
        background: #FFF1F1 !important;
    }

    /* Halaman Separation Successfully */
    .result-back {
        color: #080808;
        font-family: Arial, sans-serif;
        font-size: 15px;
        font-weight: 600;
        margin-bottom: 36px;
    }

    .result-header {
        text-align: center;
        margin: 0 auto 28px;
    }

    .result-title {
        color: #080808;
        font-family: Arial, sans-serif;
        font-size: 29px;
        font-weight: 700;
        line-height: 1.3;
    }

    .result-filename {
        color: #777777;
        font-family: Arial, sans-serif;
        font-size: 16px;
        margin-top: 2px;
        overflow-wrap: anywhere;
    }

    
    .result-original {
        width: 100%;
        max-width: 950px;
        box-sizing: border-box;
        margin: 0 auto 30px;
        padding: 12px;
        border: 1.5px solid #D9D9D9;
        border-radius: 10px;
        background: #FFFFFF;
    }


    .result-audio-title {
        display: flex;
        align-items: center;
        gap: 10px;
        color: #080808;
        font-family: Arial, sans-serif;
        font-size: 16px;
        font-weight: 700;
        margin-bottom: 14px;
    }

    .result-audio-title svg {
        width: 25px;
        height: 25px;
        flex-shrink: 0;
    }

    .result-output-card {
        padding: 12px;
        border: 1.5px solid #D9D9D9;
        border-radius: 10px;
        background: #FFFFFF;
    }

    .result-output-title {
        display: flex;
        align-items: center;
        gap: 10px;
        color: #080808;
        font-family: Arial, sans-serif;
        font-size: 16px;
        font-weight: 700;
        margin-bottom: 10px;
    }

    .result-output-title .vocal-icon {
        color: #FF0000;
        font-size: 23px;
    }

    .result-output-title .instrument-icon {
        color: #00B83F;
        font-size: 23px;
    }

    /* Tombol download pada halaman hasil */
    div[data-testid="stDownloadButton"] button {
        color: #FF0000 !important;
        background-color: #FFFFFF !important;
        border: 1px solid #FF0000 !important;
    }

    /* Hover tombol download */
    div[data-testid="stDownloadButton"] button:hover {
        color: #FFFFFF !important;
        background-color: #FF0000 !important;
        border: 1px solid #FF0000 !important;
    }

    /* Disabled */
    div[data-testid="stDownloadButton"] button:disabled {
        opacity: 0.55;
    }

    @media (max-width: 600px) {
        .result-title {
            font-size: 24px;
        }

        .result-back {
            margin-bottom: 25px;
        }
    }

    /* Sembunyikan header hanya pada halaman hasil */
    body:has(.result-header) .app-header {
        display: none !important;
    }

    /* Halaman Processing */
    .loading-page {
        text-align: center;
        width: 100%;
        padding-top: 4px;
        font-family: Arial, sans-serif;
    }

    .loading-ring {
        width: 100px;
        height: 100px;
        margin: 34px auto 30px;
        border-radius: 50%;
        background: conic-gradient(
            #FF0000 0deg,
            #FF4D4D 180deg,
            #FFE0E0 180deg,
            #FFE0E0 360deg
        );
        display: flex;
        align-items: center;
        justify-content: center;
        position: relative;
    }

    .loading-ring::before {
        content: "";
        position: absolute;
        inset: 14px;
        border-radius: 50%;
        background: #FFFFFF;
    }

    .loading-percent {
        position: relative;
        z-index: 1;
        font-size: 24px;
        color: #080808;
        font-weight: 400;
    }

    .loading-title {
        font-size: 25px;
        font-weight: 700;
        color: #080808;
        margin-bottom: 3px;
    }

    .loading-subtitle {
        font-size: 16px;
        color: #888888;
    }

    .loading-bar {
        width: 330px;
        max-width: 85%;
        height: 10px;
        border: 1px solid #AAAAAA;
        border-radius: 10px;
        overflow: hidden;
        background: #FFECEC;
        margin: 25px auto 15px;
        box-sizing: border-box;
    }

    .loading-bar-fill {
        width: 50%;
        height: 100%;
        border-radius: 10px;
        background: linear-gradient(
            90deg,
            #FF4D4D 0%,
            #FF4D4D 95%,
            #FFFFFF 100%
        );
    }

    .loading-message {
        font-size: 13px;
        color: #111111;
        margin-top: 0;
    }

    .loading-grid {
        position: absolute;
        inset: 0;
        border-radius: 50%;
        opacity: 0.25;
        background-image:
            linear-gradient(#FF0000 1px, transparent 1px),
            linear-gradient(90deg, #FF0000 1px, transparent 1px);
        background-size: 20px 20px;
        pointer-events: none;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# Tampilkan header hanya pada halaman upload dan preview
if st.session_state.get("page") not in ("result", "loading"):
    st.markdown(
        """
        <div class="app-header">
            <div class="logo">
                <svg viewBox="0 0 48 43" fill="none"
                     xmlns="http://www.w3.org/2000/svg">
                    <g stroke="#FF0000" stroke-width="3.8"
                       stroke-linecap="round">
                        <path d="M5 16V27"/>
                        <path d="M14 9V34"/>
                        <path d="M23 3V40"/>
                        <path d="M32 9V34"/>
                        <path d="M41 16V27"/>
                    </g>
                </svg>
            </div>
            <div class="app-title">Music Source Separation</div>
            <div class="app-subtitle">
                Separate vocal and audio from the music
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# Membaca durasi file WAV secara langsung
def get_audio_duration(file_bytes, filename):
    if filename.lower().endswith(".wav"):
        try:
            with wave.open(io.BytesIO(file_bytes), "rb") as audio:
                return audio.getnframes() / audio.getframerate()
        except Exception:
            pass

    try:
        from mutagen import File as MutagenFile

        audio = MutagenFile(io.BytesIO(file_bytes))
        if audio is not None and audio.info:
            return audio.info.length
    except Exception:
        pass

    return None


def format_duration(seconds):
    if seconds is None:
        return "--:--"

    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"


# Mengambil file yang sudah tersimpan agar tidak hilang saat rerun
if "uploaded_audio_bytes" not in st.session_state:
    st.session_state["uploaded_audio_bytes"] = None

if "uploaded_audio_name" not in st.session_state:
    st.session_state["uploaded_audio_name"] = None

if "uploaded_audio_type" not in st.session_state:
    st.session_state["uploaded_audio_type"] = "audio/mpeg"

if "separation_results" not in st.session_state:
    st.session_state["separation_results"] = None

if "separation_paths" not in st.session_state:
    st.session_state["separation_paths"] = None

# Halaman Processing / Loading
if st.session_state.get("page") == "loading":

    loading_placeholder = st.empty()

    def render_loading_progress(progress):
        percent = int(progress * 100)
        angle = progress * 360

        loading_html = (
            f'<div class="app-header">'
            f'<div class="logo">'
            f'<svg viewBox="0 0 48 43" fill="none" '
            f'xmlns="http://www.w3.org/2000/svg">'
            f'<g stroke="#FF0000" stroke-width="3.8" stroke-linecap="round">'
            f'<path d="M5 16V27"/>'
            f'<path d="M14 9V34"/>'
            f'<path d="M23 3V40"/>'
            f'<path d="M32 9V34"/>'
            f'<path d="M41 16V27"/>'
            f'</g></svg></div>'
            f'<div class="app-title">Music Source Separation</div>'
            f'<div class="app-subtitle">Separate vocal and audio from the music</div>'
            f'</div>'
            f'<div class="loading-page">'
            f'<div class="loading-ring" style="background:conic-gradient('
            f'#FF0000 0deg,#FF4D4D {angle}deg,'
            f'#FFE0E0 {angle}deg,#FFE0E0 360deg);">'
            f'<span class="loading-percent">{percent}%</span>'
            f'</div>'
            f'<div class="loading-title">Processing</div>'
            f'<div class="loading-subtitle">Your audio is being separated</div>'
            f'<div class="loading-bar">'
            f'<div class="loading-bar-fill" style="width:{percent}%;"></div>'
            f'</div>'
            f'<div class="loading-message">'
            f'Please wait while we separate the vocal and instrumental'
            f'</div></div>'
        )

        loading_placeholder.markdown(
            loading_html,
            unsafe_allow_html=True
        )

    # Progress awal
    render_loading_progress(0)

    if not st.session_state.get("separation_started", False):
        st.session_state["separation_started"] = True

        try:
            # Membaca audio
            uploaded_audio = io.BytesIO(
                st.session_state["uploaded_audio_bytes"]
            )
            uploaded_audio.name = st.session_state["uploaded_audio_name"]

            audio, sample_rate = load_audio(uploaded_audio)
            render_loading_progress(0.05)

            # Memuat model
            model, device, checkpoint = load_model()
            render_loading_progress(0.12)

            # Preprocessing audio
            preprocessed_data = preprocess_audio(audio)
            render_loading_progress(0.20)

            # Progress separation
            def update_separation_progress(progress):
                overall_progress = 0.20 + (
                    (progress - 0.10) / 0.90
                ) * 0.75

                render_loading_progress(
                    min(max(overall_progress, 0.20), 0.95)
                )

            # Menjalankan separation
            results = separate_audio(
                model,
                preprocessed_data,
                progress_callback=update_separation_progress
            )

            render_loading_progress(0.97)

            # Menyimpan hasil audio
            saved_paths = save_separation_results(
                vocals=results["vocals"],
                instrumental=results["instrumental"],
                filename=st.session_state["uploaded_audio_name"],
                sample_rate=results["sample_rate"],
            )

            render_loading_progress(1.0)

            # Menyimpan hasil ke session state
            st.session_state["separation_results"] = results
            st.session_state["separation_paths"] = saved_paths

            st.session_state["page"] = "result"
            st.rerun()

        except Exception as error:
            st.session_state["separation_started"] = False

            st.error(
                f"Separation gagal: {type(error).__name__}: {error}"
            )

            if st.button("Try Again", key="retry_separation"):
                st.rerun()

    st.stop()

# Halaman ketiga: Separation Successfully
if (
    st.session_state.get("page") == "result"
    and st.session_state.get("uploaded_audio_bytes") is not None
):
    result_name = st.session_state["uploaded_audio_name"]
    original_bytes = st.session_state["uploaded_audio_bytes"]
    original_type = st.session_state.get(
        "uploaded_audio_type", "audio/mpeg"
    )

    separation_paths = st.session_state.get("separation_paths")

    vocal_path = separation_paths["vocals_path"]
    instrumental_path = separation_paths["instrumental_path"]

    vocal_bytes = Path(vocal_path).read_bytes()
    instrumental_bytes = Path(instrumental_path).read_bytes()

    # Tombol kembali ke halaman upload
    st.markdown("<div style='height: 12px'></div>", unsafe_allow_html=True)
    if st.button("←  Back to upload", key="back_to_upload"):
        st.session_state["uploaded_audio_bytes"] = None
        st.session_state["uploaded_audio_name"] = None
        st.session_state.pop("uploaded_audio_type", None)
        st.session_state["page"] = "upload"
        st.rerun()

    # Judul halaman hasil
    st.markdown(
        f"""
        <div class="result-header">
            <div class="result-title">
                Separation Successfully
            </div>
            <div class="result-filename">{result_name}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    
    
    # Kartu Original Audio yang berisi judul dan pemutar audio
    with st.container(border=True):
        st.markdown(
            """
            <div class="result-audio-title">
                <svg viewBox="0 0 28 28" fill="none"
                    xmlns="http://www.w3.org/2000/svg">
                    <path d="M3 17V11L10 9V20
                            C10 22 8 24 5.5 24
                            C3.5 24 2 22.5 2 21
                            C2 19 3.5 18 6 18"
                        stroke="#FF0000" stroke-width="1.8"
                        stroke-linecap="round"
                        stroke-linejoin="round"/>
                    <path d="M10 9L23 5V17
                            C23 19 21 21 18.5 21
                            C16.5 21 15 19.5 15 18
                            C15 16 16.5 15 19 15"
                        stroke="#FF0000" stroke-width="1.8"
                        stroke-linecap="round"
                        stroke-linejoin="round"/>
                    <path d="M10 14L23 10"
                        stroke="#FF0000" stroke-width="1.8"/>
                </svg>
                <span>Original Audio</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Player Original Audio
        st.audio(original_bytes, format=original_type)

        # Spectrogram Mixture (langsung ditampilkan)
        try:
            audio_data, sr = librosa.load(
                io.BytesIO(original_bytes),
                sr=None,
                mono=True,
            )

            D = librosa.stft(
                audio_data,
                n_fft=2048,
                hop_length=512,
            )

            S_db = librosa.amplitude_to_db(
                np.abs(D),
                ref=np.max,
            )

            fig, ax = plt.subplots(figsize=(12, 4))

            img = librosa.display.specshow(
                S_db,
                sr=sr,
                hop_length=512,
                x_axis="time",
                y_axis="hz",
                ax=ax,
                cmap="magma",
            )

            ax.set_title("Mixture Spectrogram")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Frequency (Hz)")

            fig.colorbar(img, ax=ax, format="%+2.0f dB")
            fig.tight_layout()

            st.pyplot(fig, width="stretch")

            # Download Spectrogram PNG
            spectrogram_buffer = io.BytesIO()

            fig.savefig(
                spectrogram_buffer,
                format="png",
                dpi=300,
                bbox_inches="tight",
            )

            spectrogram_buffer.seek(0)

            st.download_button(
                label="Download Spectrogram PNG",
                data=spectrogram_buffer.getvalue(),
                file_name=f"{Path(result_name).stem}_mixture_spectrogram.png",
                mime="image/png",
                key="download_mixture_spectrogram",
                width="stretch",
            )

            plt.close(fig)

        except Exception as error:
            st.error(
                f"Gagal menampilkan spectrogram: "
                f"{type(error).__name__}: {error}"
            )


    # Dua kartu hasil pemisahan
    vocal_col, instrument_col = st.columns(2, gap="small")

    with vocal_col:
        st.markdown(
            """
            <div class="result-output-card">
                <div class="result-output-title">
                    <span class="vocal-icon">♩</span>
                    <span>Vocal</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Pemutar audio Vocal
        st.audio(vocal_bytes, format="audio/wav")

        # Spectrogram Vocal
        try:
            vocal_audio, vocal_sr = librosa.load(
                io.BytesIO(vocal_bytes),
                sr=None,
                mono=True,
            )

            vocal_D = librosa.stft(
                vocal_audio,
                n_fft=2048,
                hop_length=512,
            )

            vocal_S_db = librosa.amplitude_to_db(
                np.abs(vocal_D),
                ref=np.max,
            )

            vocal_fig, vocal_ax = plt.subplots(figsize=(12, 4))

            vocal_img = librosa.display.specshow(
                vocal_S_db,
                sr=vocal_sr,
                hop_length=512,
                x_axis="time",
                y_axis="hz",
                ax=vocal_ax,
                cmap="magma",
            )

            vocal_ax.set_title("Vocal Spectrogram")
            vocal_ax.set_xlabel("Time (s)")
            vocal_ax.set_ylabel("Frequency (Hz)")

            vocal_fig.colorbar(
                vocal_img,
                ax=vocal_ax,
                format="%+2.0f dB",
            )

            vocal_fig.tight_layout()

            st.pyplot(vocal_fig, width="stretch")

            # Simpan Spectrogram Vocal
            vocal_spectrogram_buffer = io.BytesIO()

            vocal_fig.savefig(
                vocal_spectrogram_buffer,
                format="png",
                dpi=300,
                bbox_inches="tight",
            )

            vocal_spectrogram_buffer.seek(0)
            plt.close(vocal_fig)

        except Exception as error:
            st.error(
                f"Gagal menampilkan Vocal Spectrogram: "
                f"{type(error).__name__}: {error}"
            )
            vocal_spectrogram_buffer = None

        # Tombol Download Vocal dan Spectrogram
        download_vocal_col, download_vocal_spec_col = st.columns(
            [1, 1], gap="small"
        )

        with download_vocal_col:
            st.download_button(
                label="Download Vocal",
                data=vocal_bytes,
                file_name=f"{Path(result_name).stem}_vocals.wav",
                mime="audio/wav",
                key="download_vocal",
                width="stretch",
            )

        with download_vocal_spec_col:
            st.download_button(
                label="Download Spectrogram",
                data=vocal_spectrogram_buffer.getvalue(),
                file_name=f"{Path(result_name).stem}_vocals_spectrogram.png",
                mime="image/png",
                key="download_vocal_spectrogram",
                width="stretch",
            )


    with instrument_col:
        st.markdown(
            """
            <div class="result-output-card">
                <div class="result-output-title">
                    <span class="instrument-icon">♫</span>
                    <span>Instrumental</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Pemutar audio Instrumental
        st.audio(instrumental_bytes, format="audio/wav")

        # Spectrogram Instrumental
        try:
            instrumental_audio, instrumental_sr = librosa.load(
                io.BytesIO(instrumental_bytes),
                sr=None,
                mono=True,
            )

            instrumental_D = librosa.stft(
                instrumental_audio,
                n_fft=2048,
                hop_length=512,
            )

            instrumental_S_db = librosa.amplitude_to_db(
                np.abs(instrumental_D),
                ref=np.max,
            )

            instrumental_fig, instrumental_ax = plt.subplots(figsize=(12, 4))

            instrumental_img = librosa.display.specshow(
                instrumental_S_db,
                sr=instrumental_sr,
                hop_length=512,
                x_axis="time",
                y_axis="hz",
                ax=instrumental_ax,
                cmap="magma",
            )

            instrumental_ax.set_title("Instrumental Spectrogram")
            instrumental_ax.set_xlabel("Time (s)")
            instrumental_ax.set_ylabel("Frequency (Hz)")

            instrumental_fig.colorbar(
                instrumental_img,
                ax=instrumental_ax,
                format="%+2.0f dB",
            )

            instrumental_fig.tight_layout()

            st.pyplot(instrumental_fig, width="stretch")

            # Simpan Spectrogram Instrumental
            instrumental_spectrogram_buffer = io.BytesIO()

            instrumental_fig.savefig(
                instrumental_spectrogram_buffer,
                format="png",
                dpi=300,
                bbox_inches="tight",
            )

            instrumental_spectrogram_buffer.seek(0)
            plt.close(instrumental_fig)

        except Exception as error:
            st.error(
                f"Gagal menampilkan Instrumental Spectrogram: "
                f"{type(error).__name__}: {error}"
            )
            instrumental_spectrogram_buffer = None

        # Tombol Download Instrumental dan Spectrogram
        download_instrument_col, download_instrument_spec_col = st.columns(
            [1, 1], gap="small"
        )

        with download_instrument_col:
            st.download_button(
                label="Download Instrumental",
                data=instrumental_bytes,
                file_name=f"{Path(result_name).stem}_instrumental.wav",
                mime="audio/wav",
                key="download_instrumental",
                width="stretch",
            )

        with download_instrument_spec_col:
            st.download_button(
                label="Download Spectrogram",
                data=instrumental_spectrogram_buffer.getvalue(),
                file_name=f"{Path(result_name).stem}_instrumental_spectrogram.png",
                mime="image/png",
                key="download_instrumental_spectrogram",
                width="stretch",
            )

    st.stop()

# Halaman pertama: Upload Audio
elif (
    st.session_state.get("page") != "loading"
    and st.session_state["uploaded_audio_bytes"] is None
):
    uploaded_file = st.file_uploader(
        "Upload Audio",
        type=["wav", "mp3", "flac", "m4a"],
        key="audio_upload",
        label_visibility="collapsed",
    )

    st.markdown(
        """
        <div class="supported-formats">
            Supported format: WAV, MP3, FLAC, M4A<br>
            (Max size: 100 MB)
        </div>
        """,
        unsafe_allow_html=True,
    )

    if uploaded_file is not None:
        st.session_state["uploaded_audio_name"] = uploaded_file.name
        st.session_state["uploaded_audio_bytes"] = uploaded_file.getvalue()
        st.session_state["uploaded_audio_type"] = (
            uploaded_file.type or "audio/mpeg"
        )
        st.session_state["page"] = "preview"
        st.rerun()

# Halaman kedua: Uploaded Audio
elif st.session_state.get("page") != "loading":
    audio_bytes = st.session_state["uploaded_audio_bytes"]
    audio_name = st.session_state["uploaded_audio_name"]
    audio_type = st.session_state.get(
        "uploaded_audio_type", "audio/mpeg"
    )

    duration = get_audio_duration(audio_bytes, audio_name)

    # Kartu utama Uploaded Audio
    with st.container(border=True):
        st.markdown(
            """
            <div class="uploaded-heading">
                <svg viewBox="0 0 24 26" fill="none"
                     xmlns="http://www.w3.org/2000/svg">
                    <path d="M5 2.5H14L21 9.5V22
                             C21 23.1 20.1 24 19 24H5
                             C3.9 24 3 23.1 3 22V4.5
                             C3 3.4 3.9 2.5 5 2.5Z"
                          stroke="#FF0000" stroke-width="1.8"
                          stroke-linejoin="round"/>
                    <path d="M14 2.5V9.5H21"
                          stroke="#FF0000" stroke-width="1.8"
                          stroke-linejoin="round"/>
                    <path d="M7 14H17M7 18H14"
                          stroke="#FF0000" stroke-width="1.6"
                          stroke-linecap="round"/>
                </svg>
                <span>Uploaded Audio</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Kartu file dengan tombol Remove di kanan atas
        file_col, remove_col = st.columns([5, 1])

        with file_col:
            st.markdown(
                f"""
                <div class="file-name">{audio_name}</div>
                <div class="file-duration">
                    {format_duration(duration)}
                </div>
                """,
                unsafe_allow_html=True,
            )

        with remove_col:
            st.markdown(
                '<div class="remove-button">',
                unsafe_allow_html=True,
            )
            remove_clicked = st.button(
                "✕ Remove",
                key="remove_audio",
                type="secondary",
            )
            st.markdown("</div>", unsafe_allow_html=True)

        if remove_clicked:
            st.session_state["uploaded_audio_bytes"] = None
            st.session_state["uploaded_audio_name"] = None
            st.session_state.pop("uploaded_audio_type", None)
            st.session_state["page"] = "upload"
            st.rerun()

        # Pemutar audio
        st.audio(audio_bytes, format=audio_type)

        # Tombol pemisahan audio
        if st.button(
            "Separate Audio",
            type="primary",
            use_container_width=True,
            key="separate_audio",
        ):
            st.session_state["page"] = "loading"
            st.rerun()
