import torch

from core.inference import run_inference
from core.audio_reconstruction import reconstruct_audio


# Menjalankan pipeline separation dari hasil preprocessing hingga waveform vocal dan instrumental
def separate_audio(model, preprocessed_data, progress_callback=None):

    mix_model_input = preprocessed_data["mix_model_input"]
    mix_magnitude = preprocessed_data["mix_magnitude"]
    mix_phase = preprocessed_data["mix_phase"]
    mix_reference = preprocessed_data["mix_reference"]

    # Mengirim progress awal separation
    if progress_callback is not None:
        progress_callback(0.10)

    # Menjalankan model untuk mendapatkan predicted mask
    predicted_mask = run_inference(
        model=model,
        mix_model_input=mix_model_input,
        mix_magnitude=mix_magnitude,
        progress_callback=(
            lambda progress: progress_callback(0.10 + progress * 0.65)
            if progress_callback is not None
            else None
        )
    )

    # Mengestimasi magnitude vocal
    predicted_voc_magnitude = predicted_mask * mix_magnitude

    # Mengestimasi magnitude instrumental dari residual mixture
    predicted_inst_magnitude = torch.clamp(
        mix_magnitude - predicted_voc_magnitude,
        min=0.0
    )

    if progress_callback is not None:
        progress_callback(0.85)

    # Merekonstruksi vocal menjadi waveform
    predicted_voc_audio = reconstruct_audio(
        predicted_voc_magnitude,
        mix_phase,
        progress_callback=(
            lambda progress: progress_callback(0.85 + progress * 0.07)
            if progress_callback is not None
            else None
        )
    )

    # Merekonstruksi instrumental menjadi waveform
    predicted_inst_audio = reconstruct_audio(
        predicted_inst_magnitude,
        mix_phase,
        progress_callback=(
            lambda progress: progress_callback(0.92 + progress * 0.07)
            if progress_callback is not None
            else None
        )
    )

    if progress_callback is not None:
        progress_callback(0.99)

    # Memastikan panjang output konsisten
    min_length = min(
        predicted_voc_audio.shape[-1],
        predicted_inst_audio.shape[-1],
        mix_reference.shape[-1]
    )

    predicted_voc_audio = predicted_voc_audio[:, :min_length]
    predicted_inst_audio = predicted_inst_audio[:, :min_length]
    mix_reference = mix_reference[:, :min_length]

    # Memastikan output tidak mengandung nilai invalid
    if not torch.isfinite(predicted_voc_audio).all():
        raise ValueError("Audio vocal mengandung NaN atau Inf.")

    if not torch.isfinite(predicted_inst_audio).all():
        raise ValueError("Audio instrumental mengandung NaN atau Inf.")

    if progress_callback is not None:
        progress_callback(1.0)

    return {
        "vocals": predicted_voc_audio,
        "instrumental": predicted_inst_audio,
        "original": mix_reference,
        "sample_rate": 44100,
        "num_chunks": preprocessed_data["num_chunks"],
        "usable_length": min_length
    }