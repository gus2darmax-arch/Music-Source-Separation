import torch
from pathlib import Path
from model.architecture import StripeUNet

# Model dimuat ke device yang tersedia dan diatur ke mode evaluasi
BASE_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = BASE_DIR / "model" / "best.pt"


# Memuat arsitektur, checkpoint, dan menentukan device untuk inference
def load_model():
    # Memilih GPU jika tersedia, jika tidak menggunakan CPU
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Memastikan file checkpoint tersedia sebelum model dimuat
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan: {CHECKPOINT_PATH}"
        )

    # Inisialisasi arsitektur yang sama dengan model training
    model = StripeUNet().to(device)

    # Memuat checkpoint dan menyesuaikan lokasi penyimpanan dengan device
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    # Mengambil bobot model dari checkpoint dan memasukkannya ke arsitektur
    model.load_state_dict(
        checkpoint["model"],
        strict=True
    )

    # Mengatur model ke mode evaluasi untuk proses inference
    model.eval()

    return model, device, checkpoint