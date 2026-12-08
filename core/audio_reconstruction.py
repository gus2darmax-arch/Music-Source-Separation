import torch

from core.audio_preprocessing import N_FFT, HOP_LENGTH, CHUNK_SIZE


# Mengubah magnitude dan phase STFT menjadi waveform audio menggunakan inverse STFT
def reconstruct_audio(
    magnitude,
    phase,
    length=CHUNK_SIZE,
    progress_callback=None
):

    # Memastikan dimensi magnitude dan phase sama sebelum rekonstruksi
    if magnitude.shape != phase.shape:
        raise ValueError(
            f"Dimensi magnitude {magnitude.shape} dan "
            f"phase {phase.shape} harus sama."
        )

    # Membuat Hann window yang digunakan pada proses inverse STFT
    window = torch.hann_window(N_FFT)
    reconstructed_chunks = []

    total_chunks = magnitude.shape[0]

    # Melakukan rekonstruksi pada setiap chunk audio
    for i in range(total_chunks):
        reconstructed_channels = []

        # Melakukan rekonstruksi pada masing-masing channel audio
        for ch in range(magnitude.shape[1]):
            # Menggabungkan magnitude dan phase menjadi representasi kompleks
            complex_stft = torch.polar(
                magnitude[i, ch].cpu(),
                phase[i, ch].cpu()
            )

            # Mengubah representasi STFT menjadi waveform audio
            waveform = torch.istft(
                complex_stft,
                n_fft=N_FFT,
                hop_length=HOP_LENGTH,
                win_length=N_FFT,
                window=window,
                center=True,
                length=length
            )

            reconstructed_channels.append(waveform)

        # Menggabungkan channel stereo pada setiap chunk
        chunk_audio = torch.stack(reconstructed_channels, dim=0)
        reconstructed_chunks.append(chunk_audio)

        # Memperbarui progress setiap chunk selesai direkonstruksi
        if progress_callback is not None:
            progress_callback((i + 1) / total_chunks)

    # Menggabungkan seluruh chunk menjadi satu waveform audio
    reconstructed_audio = torch.cat(
        reconstructed_chunks,
        dim=-1
    )

    # Memastikan hasil rekonstruksi tidak mengandung NaN atau Inf
    if not torch.isfinite(reconstructed_audio).all():
        raise ValueError("Hasil rekonstruksi mengandung NaN atau Inf.")

    return reconstructed_audio
