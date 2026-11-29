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
│       └── yolo/
│           ├── data.yaml
│           ├── train/
│           ├── val/
│           ├── test_in/
│           └── test_ood/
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
| `01_Dataset_Preparation` | Inspeksi data mentah, statistik per negara dan per kelas, pembagian data (split), pembuatan `manifest.csv` dan `boxes.csv`, konversi XML ke satu dataset YOLO yang dipakai kedua model, validasi koordinat dan anotasi |
| `02_RF_DETR_Training` | Pelatihan RF-DETR Small memakai dataset YOLO bersama; resizing, transformasi bounding box dan normalisasi piksel dilakukan otomatis oleh pipeline model; simpan checkpoint dan prediksi |
| `03_YOLO_Training` | Pelatihan YOLO11s memakai dataset YOLO yang sama; resizing/letterboxing, transformasi bounding box dan normalisasi piksel dilakukan otomatis oleh pipeline model; simpan checkpoint dan prediksi |
| `04_Model_Evaluation` | Evaluasi kedua model dengan kode metrik yang sama, analisis generalisasi, perbandingan efisiensi |
| `Final_Project` | Laporan akhir yang merangkum seluruh hasil |

### `data/`

Dataset dan data hasil konversi **tidak di-commit** ke GitHub karena ukurannya besar. `data/raw/` berisi file `.gitkeep` agar folder tersedia setelah clone. File `master/` boleh di-commit jika ukurannya kecil (periksa dulu), agar seluruh anggota memakai split yang sama.

| Folder | Isi |
|---|---|
| `data/raw/` | Dataset RDD2022 asli hasil unduhan. **Tidak diedit.** |
| `data/processed/master/` | `manifest.csv` (satu baris per citra, termasuk kolom `split`) dan `boxes.csv` (satu baris per bounding box). Menjadi **satu-satunya sumber kebenaran** untuk pembagian data. |
| `data/processed/yolo/` | **Dataset bersama RF-DETR Small dan YOLO11s**, berisi citra asli (salinan, hardlink, atau symlink sesuai dukungan sistem), label YOLO `.txt` ternormalisasi, `data.yaml`, serta split `train`, `val`, `test_in`, dan `test_ood`. Dibangkitkan dari `master/`, **tidak diedit manual**. |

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
| `.gitignore` | Mengecualikan `venv/`, dataset di `data/raw/` (kecuali `.gitkeep`), `data/processed/yolo/`, `checkpoints/`, file bobot (`*.pt`, `*.pth`), `runs/`, serta file cache |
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

- **GPU:** NVIDIA RTX 5060 Ti 16 GB VRAM, milik senior (dipinjam). Seluruh pelatihan dan pengukuran latensi direncanakan pada mesin yang sama; perbandingan latensi tetap harus mengontrol batch size, warm-up, presisi, resolusi, sinkronisasi GPU, serta cakupan preprocessing/post-processing.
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
- `yolo/` selalu dibuat ulang dari `master/`, tidak diedit manual.
- Setiap anggota hanya menulis ke folder miliknya sendiri.

## 7. Kebijakan Preprocessing dan Koordinat Bounding Box

Bagian ini membedakan **konversi anotasi** (Notebook 01) dari **transformasi gambar saat pelatihan** (Notebook 02/03). RF-DETR versi terbaru mendukung dataset format YOLO; dukungan dan cara pemanggilannya harus divalidasi pada versi `rfdetr` yang benar-benar terpasang sebelum training penuh.

### 7.1 Notebook 01 — Konversi format, tanpa resizing

1. Baca gambar asli dan anotasi Pascal VOC XML dari `data/raw/`. **Jangan mengubah file asli.**
2. Validasi ukuran gambar, relasi image–XML, kelas, dan bounding box (`0 <= xmin < xmax <= width`, `0 <= ymin < ymax <= height`). Catat temuan dan kebijakan penanganannya, termasuk label `Repair` yang masih TBD.
3. Lakukan EDA per negara/per kelas; tentukan dan simpan split `train`, `val`, `test_in`, `test_ood` untuk mencegah data leakage. Negara OOD tidak boleh masuk pelatihan, validasi, atau pemilihan hyperparameter.
4. Simpan `manifest.csv` (metadata dan split) serta `boxes.csv` (koordinat **piksel asli**, format `xmin,ymin,xmax,ymax`). Keduanya menjadi **sumber kebenaran tunggal**.
5. Ekspor **satu dataset YOLO** dari master untuk kedua model, dengan label per citra dalam format `class_id x_center y_center width height`. Normalisasi memakai ukuran **gambar asli**, bukan ukuran input model:

   ```text
   x_center = ((xmin + xmax) / 2) / original_width
   y_center = ((ymin + ymax) / 2) / original_height
   box_width = (xmax - xmin) / original_width
   box_height = (ymax - ymin) / original_height
   ```

6. Buat `data.yaml` yang menunjuk ke split yang benar. Pastikan `test_in` dan `test_ood` dapat dibaca sebagai dataset pengujian terpisah; jangan bergantung pada fallback `test` ke `val`.
7. Validasi rentang koordinat YOLO (0–1), round-trip YOLO → koordinat asli, pemetaan kelas, keselarasan gambar-label, dan kesamaan image IDs untuk kedua model. Visualisasikan sampel hasil konversi.

**Contoh:** untuk gambar asli `1920×1080`, box Pascal VOC `(600,300,1000,700)` dari kelas D40 (`class_id=3`) menghasilkan label YOLO `3 0.416667 0.462963 0.208333 0.370370`. File gambar tetap `1920×1080`.

### 7.2 Notebook 02 dan 03 — Transformasi otomatis saat training

| Tahapan | RF-DETR Small (`02`) | YOLO11s (`03`) |
|---|---|---|
| Dataset input | Dataset YOLO bersama | Dataset YOLO bersama |
| Resolusi awal | 512×512 (bawaan) | 640×640 (target) |
| Resizing gambar | Pipeline resmi model | Pipeline resmi model, dengan letterboxing/padding sesuai konfigurasi |
| Penyesuaian bounding box terhadap resizing/padding/augmentasi | **Otomatis**, bersamaan dengan transformasi gambar | **Otomatis**, bersamaan dengan transformasi gambar |
| Normalisasi intensitas piksel | Pipeline resmi model | Pipeline resmi model |
| Mengubah gambar atau label YOLO secara manual sebelum training | **Tidak** | **Tidak** |

**Tiga proses berbeda:**

- **Normalisasi bounding box untuk YOLO** (Notebook 01): mengubah koordinat piksel asli menjadi `xywh` relatif 0–1; **tidak mengubah ukuran gambar**.
- **Resizing/letterboxing dan penyesuaian bounding box** (Notebook 02/03): dilakukan oleh *data loader* dan *transform* masing-masing model. Jangan melakukan scaling koordinat dua kali.
- **Normalisasi nilai piksel** (Notebook 02/03): mengubah skala/distribusi intensitas piksel untuk input model; berbeda dari normalisasi koordinat box.

Untuk evaluasi bersama di Notebook 04, prediksi dari kedua model diekspor sebagai `xmin,ymin,xmax,ymax` dalam **piksel gambar asli**, sesuai `boxes.csv`. Pastikan API prediksi sudah mengembalikan koordinat asli sebelum mencoba transformasi balik secara manual.

### 7.3 Pemeriksaan wajib sebelum full training

- Lakukan uji pada sejumlah kecil gambar, tampilkan bounding box di citra asli **dan** setelah preprocessing model jika memungkinkan.
- Verifikasi kelas dan ID dalam label YOLO sama untuk RF-DETR dan YOLO11s.
- Pastikan jumlah gambar dan anotasi pada setiap split sama ketika dibaca oleh kedua framework.
- Cek bahwa setiap prediksi ekspor menggunakan `image_id` yang benar dan koordinat asli yang valid.
- Jangan melakukan augmentasi offline yang mengganti citra/koordinat master tanpa keputusan eksperimen yang terdokumentasi.

## 8. Alur Kerja

1. Data mentah diletakkan di `data/raw/`.
2. Notebook 01 memeriksa XML dan gambar, menetapkan label dan split, membuat `master/`, lalu mengekspor **satu dataset YOLO bersama**. **Tidak ada resizing gambar** pada tahap ini; bounding box dinormalisasi hanya untuk representasi label YOLO.
3. Notebook 02 dan 03 memuat **dataset YOLO yang sama**, menjalankan resizing/normalisasi piksel dan transformasi bounding box secara otomatis melalui pipeline masing-masing model, melatih model, menyimpan checkpoint, dan mengekspor prediksi pada **koordinat gambar asli**.
4. Notebook 04 membaca `master/` dan `results/predictions/`, lalu menulis ke `results/metrics/` dan `results/figures/`.
5. `Final_Project.ipynb` merangkum hasil.

## 9. Pembagian Tugas

| Anggota | Tanggung jawab |
|---|---|
| TBD | Notebook 01 (data) |
| TBD | Notebook 02 (RF-DETR) |
| TBD | Notebook 03 (YOLO11s) |
| Semua | Notebook 04 dan `Final_Project` |

## 10. Keputusan yang Masih Terbuka

- Kebijakan resolusi input: **awal memakai resolusi bawaan RF-DETR Small 512×512 dan YOLO11s 640×640**; eksperimen resolusi sama bersifat opsional. Validasi sesuai versi library dan catat dalam hasil.
- Negara sumber (pelatihan) dan negara OOD
- Rasio split
- Perlakuan terhadap label `Repair`
- Hyperparameter (epoch, batch size, learning rate)
- Versi Python dan versi package (termasuk perintah instalasi PyTorch untuk RTX 5060 Ti)
- Durasi peminjaman PC senior
- Protokol pengukuran latensi (GPU, batch size, dengan atau tanpa NMS)

## 11. Referensi

- RDD2022: https://github.com/sekilab/RoadDamageDetector
- RF-DETR: https://github.com/roboflow/RF-DETR
- RF-DETR dokumentasi: https://rfdetr.roboflow.com/
- YOLO11: https://docs.ultralytics.com/models/yolo11/
