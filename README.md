# Music Separation

Aplikasi pemisahan audio yang digunakan untuk memisahkan suara vokal (*vocal*) dan suara instrumen (*instrumental*) dari sebuah file audio. Aplikasi ini menggunakan model deep learning yang telah dilatih sebelumnya dan diimplementasikan melalui antarmuka web menggunakan Streamlit.

## Deskripsi

Music Separation merupakan aplikasi yang dirancang untuk memudahkan pengguna dalam memisahkan komponen vokal dan instrumental dari sebuah lagu. Pengguna dapat mengunggah file audio, kemudian sistem akan melakukan proses pemisahan menggunakan model yang telah dilatih. Hasil pemisahan dapat didengarkan dan diunduh secara langsung melalui aplikasi.

## Fitur

- Upload file audio.
- Pemisahan audio menjadi vocal dan instrumental.
- Pemutar audio untuk hasil pemisahan.
- Visualisasi spektrogram audio.
- Download hasil vocal.
- Download hasil instrumental.
- Download spektrogram dalam format PNG.

## Teknologi yang Digunakan

- Python
- PyTorch
- Streamlit
- Librosa
- NumPy
- SciPy
- SoundFile
- Matplotlib

## Persyaratan

Sebelum menjalankan aplikasi, pastikan perangkat sudah memiliki:

- Python (disarankan Python 3.11 atau 3.12)
- Visual Studio Code
- Git (opsional, jika menggunakan repository)
- Koneksi internet untuk instalasi dependencies pertama kali

## Instalasi dan Menjalankan Aplikasi

### 1. Download Project

Download atau clone repository ini, kemudian ekstrak folder project jika menggunakan file ZIP.

### 2. Buka Project di Visual Studio Code

Buka Visual Studio Code, kemudian pilih:

`File → Open Folder`

Pilih folder utama `music-separation`.

### 3. Buka Terminal

Pada VS Code, buka terminal melalui menu:

`Terminal → New Terminal`

Kemudian masuk ke folder interface:

```bash
cd interface
```

### 4. Buat Virtual Environment

Buat lingkungan Python virtual agar dependencies project terisolasi dari Python lainnya.

```bash
python -m venv .venv
```

### 5. Aktifkan Virtual Environment

Untuk Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Jika PowerShell menolak menjalankan script, jalankan perintah berikut terlebih dahulu:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Kemudian aktifkan kembali virtual environment:

```powershell
.venv\Scripts\Activate.ps1
```

### 6. Install Dependencies

Pastikan virtual environment sudah aktif, kemudian jalankan:

```bash
python -m pip install --upgrade pip
```

Install seluruh library yang dibutuhkan:

```bash
pip install -r requirements.txt
```

Tunggu sampai proses instalasi selesai.

### 7. Jalankan Aplikasi

Jalankan aplikasi menggunakan Streamlit:

```bash
python -m streamlit run app.py
```

### 8. Buka Aplikasi

Setelah aplikasi berhasil dijalankan, buka browser dan akses alamat berikut:

http://localhost:8501

Aplikasi Music Separation siap digunakan.

## Cara Menggunakan Aplikasi

1. Buka aplikasi melalui browser.
2. Upload file audio yang ingin diproses.
3. Tunggu sistem menyelesaikan proses pemisahan audio.
4. Dengarkan hasil audio original, vocal, dan instrumental.
5. Amati visualisasi spektrogram dari masing-masing audio.
6. Download hasil vocal atau instrumental sesuai kebutuhan.
7. Download spektrogram apabila diperlukan.

## Struktur Project

```text
music-separation/
│
├── interface/
│   ├── app.py
│   └── requirements.txt
│
├── core/
│   ├── model_loader.py
│   ├── audio_preprocessing.py
│   ├── inference.py
│   ├── audio_reconstruction.py
│   └── separation.py
│
├── model/
│   ├── architecture.py
│   └── best.pt
│
├── utils/
│   ├── audio_utils.py
│   └── file_utils.py
│
├── outputs/
│   ├── vocals/
│   ├── instrumental/
│   └── spectrograms/
│
├── .gitignore
└── README.md
```

### Penjelasan Folder

| Folder/File | Fungsi |
|---|---|
| `interface/` | Berisi antarmuka aplikasi Streamlit dan dependencies. |
| `core/` | Berisi proses utama pemisahan audio, preprocessing, inference, dan rekonstruksi audio. |
| `model/` | Berisi arsitektur model dan checkpoint model yang telah dilatih. |
| `utils/` | Berisi fungsi pendukung untuk pemrosesan audio dan file. |
| `outputs/` | Tempat penyimpanan hasil pemisahan dan visualisasi. |
| `app.py` | File utama untuk menjalankan aplikasi. |
| `requirements.txt` | Daftar library Python yang dibutuhkan. |
| `best.pt` | Checkpoint bobot model yang digunakan untuk proses pemisahan audio. |

## Menghentikan Aplikasi

Untuk menghentikan aplikasi yang sedang berjalan, kembali ke terminal VS Code dan tekan:

`Ctrl + C`

## Menjalankan Aplikasi Kembali

Jika aplikasi ingin dijalankan kembali, buka terminal VS Code, masuk ke folder `interface`, aktifkan virtual environment, kemudian jalankan:

```powershell
cd interface
.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

## Catatan

- Model yang digunakan telah dilatih sebelumnya, sehingga pengguna tidak perlu melakukan training ulang.
- File `best.pt` harus tersedia di folder `model/`.
- Dataset training tidak diperlukan untuk menjalankan aplikasi.
- Instalasi dependencies hanya perlu dilakukan pada setup awal atau ketika environment dibuat ulang.
- Waktu pemrosesan audio dapat berbeda tergantung durasi file audio dan spesifikasi perangkat yang digunakan.

