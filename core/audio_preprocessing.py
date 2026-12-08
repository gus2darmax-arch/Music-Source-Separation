import torch
import torch.nn.functional as F

# Audio diubah menjadi chunk, STFT, magnitude, phase, dan format input model
SR = 44100
N_FFT = 2048
HOP_LENGTH = 441

CHUNK_DURATION = 3
CHUNK_SIZE = SR * CHUNK_DURATION

MODEL_FREQ_BINS = 1024
MODEL_TIME_FRAMES = 304


# Mengubah audio setiap chunk menjadi representasi STFT untuk masing-masing channel
def compute_stft(chunks, n_fft=N_FFT, hop_length=HOP_LENGTH):
    window = torch.hann_window(n_fft)
    stft_chunks = []

    for chunk in chunks:
        channel_stft = []

        for channel in chunk:
            stft = torch.stft(
                channel,
                n_fft=n_fft,
                hop_length=hop_length,
                window=window,
                return_complex=True
            )
            channel_stft.append(stft)

        channel_stft = torch.stack(channel_stft)
        stft_chunks.append(channel_stft)

    return torch.stack(stft_chunks)


# Memotong frekuensi menjadi 1024 bin dan menyesuaikan frame waktu menjadi 304
# agar sesuai dengan dimensi input StripeUNet
def to_model_input(magnitude):
    magnitude = magnitude[..., :MODEL_FREQ_BINS, :]

    pad_frames = MODEL_TIME_FRAMES - magnitude.shape[-1]

    if pad_frames < 0:
        magnitude = magnitude[..., :MODEL_TIME_FRAMES]

    elif pad_frames > 0:
        magnitude = F.pad(magnitude, (0, pad_frames))

    return magnitude


# Menyiapkan audio mixture agar memiliki format dan dimensi yang sesuai
# dengan proses training model StripeUNet
def preprocess_audio(audio):
    """
    Input audio berbentuk NumPy/Tensor:
    [samples, 2] dengan sample rate 44100 Hz.
    """

    audio = torch.as_tensor(audio, dtype=torch.float32)

    if audio.ndim != 2:
        raise ValueError(
            f"Audio harus memiliki 2 dimensi. Shape ditemukan: {audio.shape}"
        )

    if audio.shape[1] != 2:
        raise ValueError(
            "Audio harus stereo dengan format [samples, 2]. "
            "Konversi mono/stereo akan dilakukan pada tahap audio utility."
        )

    # Mengubah format menjadi [channel, samples]
    audio = audio.T.contiguous()

    if audio.shape[-1] < CHUNK_SIZE:
        raise ValueError("Audio lebih pendek dari 3 detik.")

    # Membagi audio menjadi chunk berdurasi 3 detik
    # Sisa audio yang tidak mencapai 3 detik tidak digunakan
    num_chunks = audio.shape[-1] // CHUNK_SIZE
    usable_length = num_chunks * CHUNK_SIZE

    audio = audio[:, :usable_length]

    # Menyimpan audio mixture sebelum diproses sebagai referensi rekonstruksi
    mix_reference = audio.clone()

    # Mengubah audio menjadi format [chunks, channels, samples]
    mix_chunks = (
        audio.reshape(2, num_chunks, CHUNK_SIZE)
        .permute(1, 0, 2)
        .contiguous()
    )

    # Menghitung STFT pada setiap chunk audio mixture
    mix_stft = compute_stft(mix_chunks)

    # Mengambil magnitude dan phase dari hasil STFT
    mix_magnitude = torch.abs(mix_stft)
    mix_phase = torch.angle(mix_stft)

    # Menyesuaikan magnitude agar sesuai dengan dimensi input StripeUNet
    mix_model_input = to_model_input(mix_magnitude)

    # Memastikan dimensi input sesuai dengan kebutuhan model
    assert mix_model_input.shape[1] == 2
    assert mix_model_input.shape[2] == MODEL_FREQ_BINS
    assert mix_model_input.shape[3] == MODEL_TIME_FRAMES

    return {
        "mix_model_input": mix_model_input,
        "mix_magnitude": mix_magnitude,
        "mix_phase": mix_phase,
        "mix_reference": mix_reference,
        "mix_chunks": mix_chunks,
        "num_chunks": num_chunks,
        "usable_length": usable_length
    }