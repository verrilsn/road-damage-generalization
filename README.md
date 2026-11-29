# Evaluasi Performa dan Generalisasi RF-DETR dan YOLO untuk Deteksi Kerusakan Jalan Lintas Negara

Proyek Final Deep Learning (UAS) — **Group C**

Anggota: Christian Lim, Kent Juan Santoso, Verril Savero Nathannael

---

## 1. Ringkasan Proyek

Proyek ini membandingkan dua model object detection untuk mendeteksi kerusakan jalan pada dataset **RDD2022**:

| Model | Jenis | Peran |
|---|---|---|
| **RF-DETR Small** | Transformer | Model utama |
| **YOLO11s** | CNN | Model pembanding |

Kedua model menggunakan *pretrained weights* COCO, lalu diadaptasi dengan *transfer learning* dan *fine-tuning*, menggunakan data pelatihan yang sama.

> **Varian model:** RF-DETR Small dan YOLO11s (berubah dari Nano/n pada proposal awal). Kecukupan VRAM 16 GB dan waktu pelatihan untuk kedua varian masih perlu diuji pada sesi pertama di PC pinjaman. Kedua varian memiliki jumlah parameter yang berbeda (menurut tabel resmi, RF-DETR Small 32,1 juta dan YOLO11s 9,4 juta), dan resolusi bawaan yang berbeda (RF-DETR Small 512x512, YOLO11s 640x640). Karena itu, kesimpulan ditulis sebagai perbandingan "RF-DETR Small vs YOLO11s", bukan "Transformer vs CNN" secara umum, dan jumlah parameter selalu dilaporkan di samping akurasi.

**Pertanyaan utama:** apakah model yang baik pada data dari suatu negara tetap baik pada negara yang tidak dilibatkan dalam pelatihan?

Kedua model dievaluasi pada:
- **In-domain:** data uji dari negara yang dipakai saat pelatihan.
- **Out-of-domain (OOD):** data uji dari negara yang tidak dipakai saat pelatihan.

## 2. Dataset

**RDD2022** (Road Damage Dataset 2022), berisi 47.420 citra jalan dari enam negara (Jepang, India, Tiongkok, Norwegia, Amerika Serikat, Republik Ceko), dengan anotasi *bounding box* pada data berlabel.

Sumber: https://doi.org/10.6084/m9.figshare.21431547

Empat kelas yang digunakan:

| Kelas | Deskripsi | `class_id` |
|---|---|---|
| D00 | Longitudinal crack | 0 |
| D10 | Transverse crack | 1 |
| D20 | Alligator crack | 2 |
| D40 | Pothole | 3 |

> **Catatan:** file XML mentah (format Pascal VOC) juga memuat label `Repair`, yang tidak termasuk dalam empat kelas di atas. Dugaan tim: label ini menandai ruas jalan yang sudah diperbaiki (belum dikonfirmasi dari dokumentasi dataset). Perlakuan terhadap label ini: **TBD** (diputuskan setelah menghitung frekuensinya per negara dan tumpang tindihnya dengan kotak kerusakan di Notebook 01).

## 3. Metrik Evaluasi

- **Metrik utama:** mAP50-95
- **Metrik lain:** mAP50, AP per kelas, precision, recall, F1-score
- **Generalisasi:** penurunan performa absolut dan relatif dari in-domain ke OOD
- **Efisiensi:** jumlah parameter dan latensi inferensi

## 4. Struktur Folder

```
Road-Damage-Detection/
├── notebooks/
│   ├── 01_Dataset_Preparation.ipynb
│   ├── 02_RF_DETR_Training.ipynb
│   ├── 03_YOLO_Training.ipynb
│   ├── 04_Model_Evaluation.ipynb
│   └── Final_Project.ipynb
├── data/
│   ├── raw/
│   └── processed/
│       ├── master/
│       ├── yolo/
│       └── coco/
├── checkpoints/
│   ├── rf_detr/
│   └── yolo/
├── results/
│   ├── figures/
│   ├── metrics/
│   └── predictions/
├── config.yaml
├── requirements.txt
├── .gitignore
└── README.md
```

> **Catatan:** struktur di atas adalah struktur akhir setelah semua notebook dijalankan. Git tidak melacak folder kosong, jadi setelah `git clone` hanya folder yang berisi file ter-commit (mis. `notebooks/` dan `data/raw/`) yang langsung ada. Folder lain dibuat otomatis oleh notebook yang menulis ke dalamnya.

### `notebooks/`

Notebook diberi nomor sesuai urutan eksekusi.

| Notebook | Isi |
|---|---|
| `01_Dataset_Preparation` | Inspeksi data mentah, statistik per negara dan per kelas, pembagian data (split), pembuatan `manifest.csv` dan `boxes.csv`, konversi ke format YOLO dan COCO |
| `02_RF_DETR_Training` | Pelatihan RF-DETR Small, penyimpanan checkpoint, prediksi pada data uji |
| `03_YOLO_Training` | Pelatihan YOLO11s, penyimpanan checkpoint, prediksi pada data uji |
| `04_Model_Evaluation` | Evaluasi kedua model dengan kode metrik yang sama, analisis generalisasi, perbandingan efisiensi |
| `Final_Project` | Laporan akhir yang merangkum seluruh hasil |

### `data/`

Dataset dan data hasil konversi **tidak di-commit** ke GitHub karena ukurannya besar. `data/raw/` berisi file `.gitkeep` agar folder tersedia setelah clone. File `master/` boleh di-commit jika ukurannya kecil (periksa dulu), agar seluruh anggota memakai split yang sama.

| Folder | Isi |
|---|---|
| `data/raw/` | Dataset RDD2022 asli hasil unduhan. **Tidak diedit.** |
| `data/processed/master/` | `manifest.csv` (satu baris per citra, termasuk kolom `split`) dan `boxes.csv` (satu baris per bounding box). Menjadi **satu-satunya sumber kebenaran** untuk pembagian data. |
| `data/processed/yolo/` | Data dalam format YOLO (label `.txt`). Dibuat ulang dari `master/`, **tidak diedit manual.** |
| `data/processed/coco/` | Data dalam format COCO (JSON). Dibuat ulang dari `master/`, **tidak diedit manual.** |

### `checkpoints/`

Bobot model hasil pelatihan (**tidak di-commit**). `rf_detr/` dan `yolo/` terpisah agar setiap anggota hanya menulis ke folder modelnya sendiri.

### `results/`

| Folder | Isi |
|---|---|
| `results/predictions/` | Prediksi masing-masing model pada data uji, dibaca oleh Notebook 04 |
| `results/metrics/` | Hasil metrik (mAP, precision, recall, F1, gap generalisasi) dan hasil latensi |
| `results/figures/` | Grafik dan contoh visual untuk laporan |

### File di root

| File | Fungsi |
|---|---|
| `config.yaml` | Pengaturan bersama untuk semua notebook: `seed`, `classes`, `paths`, pengaturan `split`, dan aturan label `Repair`. Hyperparameter pelatihan tiap model tetap di notebook masing-masing sampai diputuskan. Nilai yang belum diputuskan diisi `null`. |
| `requirements.txt` | Daftar package yang di-install ke dalam virtual environment |
| `.gitignore` | Mengecualikan `venv/`, dataset di `data/raw/` (kecuali `.gitkeep`), `data/processed/yolo/` dan `coco/`, `checkpoints/`, file bobot (`*.pt`, `*.pth`), `runs/`, serta file cache |
| `README.md` | Dokumen ini |

## 5. Setup

### 5.1 Virtual environment

Jalankan dari root project.

**1. Buat venv**
```bash
python -m venv venv
```

**2. Aktifkan**
```bash
# Windows (PowerShell)
venv\Scripts\Activate.ps1

# Windows (cmd)
venv\Scripts\activate.bat

# macOS / Linux
source venv/bin/activate
```

**3. Install package**
```bash
pip install -r requirements.txt
```

**4. Daftarkan sebagai kernel Jupyter**
```bash
python -m ipykernel install --user --name road-damage --display-name "Python (road-damage)"
```

Lalu pilih kernel **Python (road-damage)** saat membuka notebook. Untuk memeriksa, jalankan di sebuah sel:
```python
import sys, torch
print(sys.executable)   # harus berada di dalam venv
print(torch.__version__, torch.cuda.is_available())
```

> **Catatan:**
> - Versi Python yang digunakan: **TBD** (cek versi yang didukung oleh Ultralytics dan RF-DETR, lalu samakan satu versi untuk seluruh anggota).
> - `pip install torch` bisa memasang versi CPU-only tergantung sistem operasi. Untuk GPU NVIDIA, gunakan perintah instalasi PyTorch yang sesuai dengan versi CUDA di website resmi PyTorch.
> - Versi package di `requirements.txt`: **TBD** (di-pin setelah Notebook 01 dan uji pelatihan awal berhasil).

### 5.2 Mengunduh dataset

Dataset tidak disimpan di repository ini karena ukurannya besar.

1. Buka https://doi.org/10.6084/m9.figshare.21431547
2. Unduh file dataset RDD2022 dari halaman tersebut.
3. Ekstrak ke folder `data/raw/`.
4. Struktur folder setelah ekstraksi: **TBD** (diisi setelah dicek secara langsung).
5. Jalankan `notebooks/01_Dataset_Preparation.ipynb`.

### 5.3 Hardware dan penggunaan GPU

- **GPU:** NVIDIA RTX 5060 Ti 16 GB VRAM, milik senior (dipinjam). Seluruh pelatihan dan pengukuran latensi dilakukan di mesin yang sama, sehingga perbandingan latensi valid.
- **Pengembangan notebook** dilakukan di laptop masing-masing menggunakan dataset kecil (sekitar 50 sampai 100 citra), lalu pelatihan penuh dijalankan di PC pinjaman.
- **Sesi pertama di PC pinjaman (wajib):**
  1. Buat venv dan install package.
  2. Jalankan pemeriksaan GPU di bawah.
  3. Ukur waktu satu epoch untuk masing-masing model pada subset kecil, lalu perkirakan waktu pelatihan penuh.
- **Pelatihan RF-DETR dan YOLO dijalankan bergantian**, tidak bersamaan, agar tidak berebut memori GPU dan tidak mengganggu pengukuran waktu.
- **Checkpoint disimpan secara berkala** agar pelatihan bisa dilanjutkan jika terhenti. Salin checkpoint dan hasil ke komputer masing-masing setelah setiap sesi.

Pemeriksaan GPU (GPU generasi baru membutuhkan build PyTorch yang sesuai; versi yang tepat harus dicek di website resmi PyTorch):

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
print(torch.cuda.get_device_capability(0))
x = torch.randn(1000, 1000, device="cuda")
print((x @ x).sum().item())   # harus berjalan tanpa error CUDA
```

Perintah instalasi PyTorch yang berhasil di PC pinjaman: **TBD** (diisi setelah sesi pertama).

## 6. Konvensi Data (draf, perlu disepakati tim)

**`manifest.csv`** — satu baris per citra:

| Kolom | Arti |
|---|---|
| `image_id` | ID unik citra |
| `file_name` | Path relatif terhadap `data/raw` |
| `country` | Negara asal citra |
| `subset` | Sub-domain yang lebih rinci (mis. China_MotorBike) |
| `split` | `train`, `val`, `test_in`, atau `test_ood` |
| `width`, `height` | Ukuran citra asli (piksel) |
| `n_boxes` | Jumlah anotasi |

**`boxes.csv`** — satu baris per bounding box:

`image_id, class_id, xmin, ymin, xmax, ymax` (piksel, pada koordinat citra asli).

**Format prediksi** (`results/predictions/{model}_{split}.csv`):

`image_id, class_id, score, xmin, ymin, xmax, ymax` (koordinat citra asli, tanpa threshold skor; threshold untuk precision, recall, dan F1 dipilih pada data validasi di Notebook 04).

**Aturan:**
- Kolom `split` di `manifest.csv` adalah satu-satunya sumber kebenaran. Tidak ada yang melakukan split ulang.
- `yolo/` dan `coco/` selalu dibuat ulang dari `master/`, tidak diedit manual.
- Setiap anggota hanya menulis ke folder miliknya sendiri.

## 7. Alur Kerja

1. Data mentah diletakkan di `data/raw/`.
2. Notebook 01 membuat `master/`, lalu `yolo/` dan `coco/`.
3. Notebook 02 dan 03 melatih model, menyimpan checkpoint, dan mengekspor prediksi.
4. Notebook 04 membaca `master/` dan `results/predictions/`, lalu menulis ke `results/metrics/` dan `results/figures/`.
5. `Final_Project.ipynb` merangkum hasil.

## 8. Pembagian Tugas

| Anggota | Tanggung jawab |
|---|---|
| TBD | Notebook 01 (data) |
| TBD | Notebook 02 (RF-DETR) |
| TBD | Notebook 03 (YOLO11s) |
| Semua | Notebook 04 dan `Final_Project` |

## 9. Keputusan yang Masih Terbuka

- Kebijakan resolusi input (resolusi bawaan masing-masing model atau resolusi yang sama)
- Negara sumber (pelatihan) dan negara OOD
- Rasio split
- Perlakuan terhadap label `Repair`
- Hyperparameter (epoch, batch size, learning rate)
- Versi Python dan versi package (termasuk perintah instalasi PyTorch untuk RTX 5060 Ti)
- Durasi peminjaman PC senior
- Protokol pengukuran latensi (GPU, batch size, dengan atau tanpa NMS)

## 10. Referensi

- RDD2022: https://github.com/sekilab/RoadDamageDetector
- RF-DETR: https://github.com/roboflow/RF-DETR
- YOLO11: https://docs.ultralytics.com/models/yolo11/
