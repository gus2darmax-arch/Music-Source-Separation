
import torch
import torch.nn.functional as F


# Model memprediksi mask vocal dari input mixture secara bertahap berdasarkan batch
BATCH_SIZE = 4


# Menjalankan prediksi mask pada audio mixture yang telah melalui preprocessing
def run_inference(
    model,
    mix_model_input,
    mix_magnitude,
    batch_size=BATCH_SIZE,
    progress_callback=None
):

    # Memastikan model berada pada mode evaluasi
    model.eval()

    # Mengambil device yang digunakan model
    model_device = next(model.parameters()).device

    predicted_masks = []

    # Menghitung total batch inference
    total_chunks = mix_model_input.shape[0]
    total_batches = (total_chunks + batch_size - 1) // batch_size

    # Menonaktifkan gradient calculation karena model hanya digunakan untuk prediksi
    with torch.inference_mode():
        # Memproses input berdasarkan batch agar penggunaan memori lebih efisien
        for batch_idx, start_idx in enumerate(
            range(0, total_chunks, batch_size), start=1
        ):
            end_idx = min(start_idx + batch_size, total_chunks)

            # Mengambil batch input dan memindahkannya ke device model
            batch_input = mix_model_input[start_idx:end_idx].to(model_device)

            # Menghasilkan predicted mask dari model
            predicted_mask = model(batch_input)

            # Menyimpan hasil prediksi ke CPU
            predicted_masks.append(predicted_mask.detach().cpu())

            # Mengirim progress inference setelah batch selesai
            if progress_callback is not None:
                progress_callback(batch_idx / total_batches)

    # Menggabungkan seluruh hasil prediksi batch menjadi satu tensor
    predicted_mask = torch.cat(predicted_masks, dim=0)

    # Memastikan jumlah chunk dan channel sesuai dengan mixture
    if predicted_mask.shape[0] != mix_magnitude.shape[0]:
        raise ValueError(
            "Jumlah chunk predicted mask dan mixture tidak sama."
 
        )

    if predicted_mask.shape[1] != mix_magnitude.shape[1]:
        raise ValueError(
            "Jumlah channel predicted mask dan mixture tidak sama."
        )

    # Menyesuaikan dimensi mask dengan mixture magnitude
    predicted_mask = predicted_mask[
        ...,
        :mix_magnitude.shape[-2],
        :mix_magnitude.shape[-1]
    ]

    # Menambahkan padding frekuensi jika output model lebih kecil
    if predicted_mask.shape[-2] < mix_magnitude.shape[-2]:
        predicted_mask = F.pad(
            predicted_mask,
            (
                0, 0,
                0, mix_magnitude.shape[-2] - predicted_mask.shape[-2]
            )
        )

    # Memastikan dimensi predicted mask sama dengan mixture magnitude
    if predicted_mask.shape != mix_magnitude.shape:
        raise ValueError(
            f"Dimensi tidak sesuai: "
            f"mask {predicted_mask.shape}, "
            f"mixture {mix_magnitude.shape}"
        )

    # Membatasi nilai mask pada rentang 0 sampai 1
    predicted_mask = torch.clamp(
        predicted_mask,
        min=0.0,
        max=1.0
    )

    # Memastikan hasil prediksi tidak mengandung NaN atau Inf
    if not torch.isfinite(predicted_mask).all():
        raise ValueError("Predicted mask mengandung NaN atau Inf.")

    return predicted_mask
