import sys
import time
from pathlib import Path

# File ini untuk mengetes semua file backend secara bersamaan
# Menambahkan root project agar folder model, core, dan utils dapat diakses
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from utils.audio_utils import load_audio
from utils.file_utils import save_separation_results
from core.model_loader import load_model
from core.audio_preprocessing import preprocess_audio
from core.separation import separate_audio


def main():
    print("\nBACKEND TEST")

    # Mengambil lokasi file audio dari argumen terminal
    if len(sys.argv) < 2:
        print("Gunakan: python test_backend.py <lokasi_file_audio>")
        return

    audio_path = Path(sys.argv[1])

    if not audio_path.exists():
        print(f"File audio tidak ditemukan: {audio_path}")
        return

    try:
        start_time = time.time()

        # 1. Membaca audio
        print("\n[1/5] Membaca audio...")
        audio, sample_rate = load_audio(audio_path)

        print(f"Sample rate : {sample_rate}")
        print(f"Audio shape : {audio.shape}")
        print("Audio berhasil dibaca")

        # 2. Memuat model dan checkpoint
        print("\n[2/5] Memuat model...")
        model, device, checkpoint = load_model()

        print(f"Device      : {device}")
        print(f"Epoch       : {checkpoint.get('epoch', 'Tidak tersedia')}")
        print("Model berhasil dimuat")

        # 3. Preprocessing audio
        print("\n[3/5] Preprocessing audio...")
        preprocessed_data = preprocess_audio(audio)

        print(f"Jumlah chunk : {preprocessed_data['num_chunks']}")
        print(
            f"Model input  : "
            f"{preprocessed_data['mix_model_input'].shape}"
        )
        print("Preprocessing berhasil")

        # 4. Menjalankan separation dan reconstruction
        print("\n[4/5] Menjalankan separation...")
        results = separate_audio(model, preprocessed_data)

        print(f"Original shape    : {results['original'].shape}")
        print(f"Vocal shape       : {results['vocals'].shape}")
        print(f"Instrumental shape: {results['instrumental'].shape}")
        print("Separation berhasil")

        # 5. Menyimpan hasil separation
        print("\n[5/5] Menyimpan hasil audio...")
        saved_files = save_separation_results(
            vocals=results["vocals"],
            instrumental=results["instrumental"],
            filename=audio_path.name,
            sample_rate=results["sample_rate"]
        )

        print(f"Vocal       : {saved_files['vocals_path']}")
        print(f"Instrumental: {saved_files['instrumental_path']}")

        elapsed_time = time.time() - start_time

        print("\nBACKEND TEST BERHASIL")
        print(f"Waktu proses: {elapsed_time:.2f} detik")

    except Exception as error:
        print("\nBACKEND TEST GAGAL")
        print(f"Error: {type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
