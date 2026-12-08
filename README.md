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

Kedua model direncanakan menggunakan *pretrained weights* COCO, lalu diadaptasi dengan *transfer learning* dan *full fine-tuning*, menggunakan data pelatihan yang sama.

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

### 2.1 Hasil data preparation

Berdasarkan output Notebook 01, dari 47.420 citra asli hanya 38.385 citra berlabel yang digunakan sebagai kandidat eksperimen. Sebanyak 9.035 citra test resmi RDD2022 tidak berlabel sehingga tidak digunakan untuk training maupun evaluasi.

| Statistik | Sebelum cleaning | Setelah cleaning |
|---|---:|---:|
| Citra berlabel | 38.385 | 35.488 |
| Bounding box yang berhasil diparsing | 65.712 | 54.994 |
| Citra dengan anotasi asli kosong | 11.724 | 11.724 |

Dataset hasil cleaning terdiri atas 23.764 citra positif dan 11.724 citra negatif. Sebanyak 2.897 citra dan 10.718 bounding box dikeluarkan. Distribusi bounding box akhir: D00 = 26.007, D10 = 11.827, D20 = 10.616, D40 = 6.544.

Label `Repair` (1.046 anotasi awal) dan label non-target lainnya dikeluarkan tanpa relabeling. Citra yang hanya memiliki anotasi non-target atau tidak memiliki box target valid setelah filtering dikeluarkan; XML yang sejak awal kosong dipertahankan sebagai negative sample. Empty annotation tidak menjamin citra benar-benar bebas kerusakan.

### 2.2 Cross-country dataset splitting

- **Source domain:** China (China_Drone dan China_MotorBike), Czech, India, Japan, United_States.
- **Held-out domain:** seluruh Norway.
- **Seed:** 42.
- **Rasio awal source domain:** 80% train, 10% validation, 10% test in-domain, dikelompokkan berdasarkan negara, subset, dan status positif/negatif.

Audit ringan near-duplicate dengan dHash menemukan tujuh kandidat lintas split. Setelah inspeksi visual, enam citra dipindahkan ke train (satu dari val dan lima dari test_in). Hasil assignment terbaru:

| Split | Citra | Bounding box | Positif | Negatif |
|---|---:|---:|---:|---:|
| `train` | 21.864 | 34.940 | 16.683 | 5.181 |
| `val` | 2.728 | 4.361 | 2.082 | 646 |
| `test_in` | 2.735 | 4.464 | 2.085 | 650 |
| `test_ood` | 8.161 | 11.229 | 2.914 | 5.247 |
| **Total** | **35.488** | **54.994** | **23.764** | **11.724** |

Norway tidak digunakan untuk fine-tuning, pemilihan checkpoint, atau tuning hyperparameter. Seluruh citra Norway dipertahankan, termasuk negative samples. Resolusi aslinya yang tinggi (umumnya 4040×2035, 3643×2041, atau 3650×2044), aspect ratio, cara pengambilan gambar, serta distribusi kelas yang berbeda merupakan bagian dari domain shift. Generalization gap tidak ditafsirkan sebagai pengaruh geografis semata.

**Status:** cleaning, split assignment, dan master CSV export terbaru telah tercatat pada output notebook. Export YOLO dan final verification setelah pemindahan enam citra, audit ulang kandidat lintas split, serta pengujian loader kedua model masih perlu dikonfirmasi sebelum full fine-tuning.

## 3. Metrik Evaluasi

- **Metrik utama:** mAP50-95
- **Metrik lain:** mAP50, AP per kelas, precision, recall, F1-score
- **Generalisasi:** gap absolut = mAP in-domain − mAP OOD; gap relatif = gap absolut / mAP in-domain × 100% (jika mAP in-domain > 0). Laporkan AP per kelas untuk membantu interpretasi perbedaan domain.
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
│   │   └── RDD2022/
│   └── processed/
│       ├── master/
│       │   ├── manifest.csv
│       │   └── boxes.csv
│       └── yolo/
│           ├── data.yaml
│           ├── train/
│           │   ├── images/
│           │   └── labels/
│           ├── valid/
│           │   ├── images/
│           │   └── labels/
│           ├── test/
│           │   ├── images/
│           │   └── labels/
│           └── test_ood/
│               ├── images/
│               └── labels/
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
| `01_Dataset_Preparation` | Inventory, validasi gambar/XML, cleaning, EDA, cross-country splitting, audit duplikat, export master CSV dan dataset YOLO bersama, final verification |
| `02_RF_DETR_Training` | Rencana fine-tuning RF-DETR Small memakai dataset YOLO bersama; preprocessing bawaan model; simpan checkpoint dan prediksi |
| `03_YOLO_Training` | Rencana fine-tuning YOLO11s memakai dataset YOLO yang sama; preprocessing bawaan model; simpan checkpoint dan prediksi |
| `04_Model_Evaluation` | Evaluasi kedua model dengan kode metrik yang sama, analisis generalisasi, perbandingan efisiensi |
| `Final_Project` | Laporan akhir yang merangkum seluruh hasil |

### `data/`

Dataset dan data hasil konversi **tidak di-commit** ke GitHub karena ukurannya besar. `data/raw/` berisi file `.gitkeep` agar folder tersedia setelah clone. File `master/` boleh di-commit jika ukurannya kecil (periksa dulu), agar seluruh anggota memakai split yang sama.

| Folder | Isi |
|---|---|
| `data/raw/` | Dataset RDD2022 asli hasil unduhan. **Tidak diedit.** |
| `data/processed/master/` | `manifest.csv` (satu baris per citra, termasuk kolom `split`) dan `boxes.csv` (satu baris per bounding box). Menjadi **satu-satunya sumber kebenaran** untuk pembagian data. |
| `data/processed/yolo/` | **Dataset bersama RF-DETR Small dan YOLO11s**, berisi salinan citra asli (`shutil.copy2`), label YOLO `.txt` ternormalisasi, dan `data.yaml`. Folder fisik: `train`, `valid`, `test`, `test_ood`. Dibangkitkan dari `master/`, **tidak diedit manual**. |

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
| `config.yaml` | Rencana konfigurasi bersama. Notebook 01 saat ini menetapkan path, kelas, seed, dan split langsung di dalam notebook, bukan membaca file ini. Jika digunakan pada notebook training, nilainya harus konsisten dengan master CSV. Hyperparameter tiap model ditetapkan setelah pilot training. |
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
> - Notebook 01 tercatat berjalan dengan Python **3.13.9**. Versi Python untuk training masih perlu disepakati setelah menguji kompatibilitas PyTorch, Ultralytics, dan RF-DETR.
> - `pip install torch` bisa memasang versi CPU-only tergantung sistem operasi. Untuk GPU NVIDIA, gunakan perintah instalasi PyTorch yang sesuai dengan versi CUDA di website resmi PyTorch.
> - Versi package di `requirements.txt`: **TBD** (di-pin setelah Notebook 01 dan uji pelatihan awal berhasil).

### 5.2 Mengunduh dataset

Dataset tidak disimpan di repository ini karena ukurannya besar.

1. Buka https://doi.org/10.6084/m9.figshare.21431547
2. Unduh file dataset RDD2022 dari halaman tersebut.
3. Ekstrak ke folder `data/raw/`.
4. Pastikan struktur hasil ekstraksi sesuai dengan yang dibaca Notebook 01:

   ```text
   data/raw/RDD2022/
   ├── China_Drone/
   ├── China_MotorBike/
   ├── Czech/
   ├── India/
   ├── Japan/
   ├── Norway/
   └── United_States/
   ```

   Setiap subset memiliki `train/images/` dan
   `train/annotations/xmls/`. Folder `test/images/`
   tersedia pada seluruh subset kecuali `China_Drone`.

   Citra test resmi RDD2022 tidak memiliki anotasi
   ground truth sehingga tidak digunakan dalam
   training maupun evaluasi eksperimen ini.

5. Jalankan `notebooks/01_Dataset_Preparation.ipynb` dari root project atau folder `notebooks/`.
6. Jika melakukan export ulang, pindahkan atau hapus **folder hasil export** `data/processed/yolo/` terlebih dahulu; notebook sengaja menolak folder output yang sudah ada agar file dari split lama tidak tercampur. Jangan menghapus `data/raw/`. Siapkan ruang penyimpanan untuk salinan citra asli.
7. Pastikan final verification menampilkan `Verification errors: 0` pada export terbaru.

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

## 6. Konvensi Data

**`manifest.csv`** — satu baris per citra:

| Kolom | Arti |
|---|---|
| `image_id` | SHA-256 isi file citra, digunakan juga sebagai nama dasar file hasil export |
| `file_name` | Path relatif terhadap `data/raw` |
| `country` | Negara asal citra |
| `subset` | Sub-domain yang lebih rinci (mis. China_MotorBike) |
| `split` | `train`, `val`, `test_in`, atau `test_ood` |
| `width`, `height` | Ukuran citra asli (piksel) |
| `n_boxes` | Jumlah anotasi |

**`boxes.csv`** — satu baris per bounding box:

`image_id, class_id, xmin, ymin, xmax, ymax` (piksel, pada koordinat citra asli).

**Format prediksi (rencana)** (`results/predictions/{model}_{split}.csv`):

`image_id, class_id, score, xmin, ymin, xmax, ymax` (koordinat citra asli; simpan prediksi dengan ambang skor awal yang rendah dan konsisten untuk evaluasi AP, serta catat pengaturan post-processing dan batas deteksi. Threshold untuk precision, recall, dan F1 dipilih pada data validasi di Notebook 04).

**Aturan:**
- Kolom `split` di `manifest.csv` adalah satu-satunya sumber kebenaran. Tidak ada yang melakukan split ulang.
- `yolo/` selalu dibuat ulang dari `master/`, tidak diedit manual. Nama split logis tidak berubah meskipun nama folder fisiknya berbeda.
- Setiap anggota hanya menulis ke folder miliknya sendiri.

## 7. Kebijakan Preprocessing dan Koordinat Bounding Box

Bagian ini membedakan **konversi anotasi** (Notebook 01) dari **transformasi gambar saat pelatihan** (Notebook 02/03). RF-DETR versi terbaru mendukung dataset format YOLO; dukungan dan cara pemanggilannya harus divalidasi pada versi `rfdetr` yang benar-benar terpasang sebelum training penuh.

### 7.1 Notebook 01 — Konversi format, tanpa resizing

1. Baca gambar asli dan anotasi Pascal VOC XML dari `data/raw/`. **Jangan mengubah file asli.**
2. Validasi gambar, relasi image–XML, metadata XML, kelas, dan bounding box (`0 <= xmin < xmax <= width`, `0 <= ymin < ymax <= height`). Buang box invalid, anotasi non-target (termasuk `Repair`), serta citra dengan anotasi tidak dapat dipercaya. Pertahankan citra dengan target valid dan XML asli kosong; keluarkan citra dengan XML non-kosong tanpa target valid.
3. Periksa exact duplicate menggunakan SHA-256. Pada hasil cleaning, dua citra berlabel dengan anotasi duplikat yang konflik dan satu citra berlabel yang identik dengan test resmi dikeluarkan. Lakukan EDA distribusi negara/kelas, resolusi, ukuran relatif dan aspect ratio box, serta visualisasi sampel.
4. Bagi source domain dengan seed 42 berdasarkan negara, subset, dan status negatif; tahan seluruh Norway sebagai OOD. Audit dHash membandingkan maksimal lima filename berikutnya dalam subset yang sama (Hamming distance ≤ 5) dan memeriksa kandidat secara visual. Metode ini terbatas dan tidak membuktikan bahwa seluruh near-duplicate atau ruas jalan yang sama telah terdeteksi. Pindahkan pasangan terpilih ke split yang sama sebelum menetapkan master CSV.
5. Simpan `manifest.csv` (metadata dan split) serta `boxes.csv` (koordinat **piksel asli**, format `xmin,ymin,xmax,ymax`). Keduanya menjadi **sumber kebenaran tunggal**.
6. Ekspor **satu dataset YOLO** dari master untuk kedua model, dengan label per citra dalam format `class_id x_center y_center width height`. Normalisasi memakai ukuran **gambar asli**, bukan ukuran input model:

   ```text
   x_center = ((xmin + xmax) / 2) / original_width
   y_center = ((ymin + ymax) / 2) / original_height
   box_width = (xmax - xmin) / original_width
   box_height = (ymax - ymin) / original_height
   ```

7. Buat label `.txt` kosong untuk negative samples. Buat `data.yaml` dengan `train: train/images`, `val: valid/images`, `test: test/images`, `nc: 4`, dan mapping `names` sesuai empat kelas target. Folder `test_ood/` tidak dicantumkan dalam YAML training dan dibaca secara eksplisit saat evaluasi. Verifikasi resolusi path relatif pada versi library yang digunakan; bila perlu, gunakan konfigurasi runtime lokal dengan path absolut.
8. Jalankan final verification terhadap file hasil export: kecocokan nama file gambar-label, jumlah anotasi, class ID, dan round-trip koordinat YOLO ke koordinat piksel (toleransi 0,001 piksel). Tidak ada cleaning logs atau experiment configuration JSON terpisah; kebijakan dan ringkasan dicatat dalam notebook.

| Split di master CSV | Folder fisik YOLO |
|---|---|
| `train` | `train/` |
| `val` | `valid/` |
| `test_in` | `test/` |
| `test_ood` | `test_ood/` |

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

- Pastikan export terbaru cocok dengan split pada master CSV, audit ulang near-duplicate setelah pemindahan, dan lakukan uji loader pada sejumlah kecil gambar. Tampilkan bounding box di citra asli dan setelah preprocessing model jika memungkinkan.
- Verifikasi kelas dan ID dalam label YOLO sama untuk RF-DETR dan YOLO11s.
- Pastikan jumlah gambar dan anotasi serta image ID pada setiap split sama ketika dibaca oleh kedua framework; cek juga bahwa negative samples tidak diabaikan secara tidak sengaja.
- Jalankan pilot training dengan data source domain saja untuk menguji VRAM, waktu, dan konfigurasi; gunakan validation set untuk model selection.
- Cek bahwa setiap prediksi ekspor menggunakan `image_id` yang benar dan koordinat asli yang valid.
- Jangan melakukan augmentasi offline yang mengganti citra/koordinat master tanpa keputusan eksperimen yang terdokumentasi.

## 8. Alur Kerja

1. Data mentah diletakkan di `data/raw/`.
2. Notebook 01 memeriksa XML dan gambar, cleaning, EDA, splitting, membuat `master/`, lalu mengekspor **satu dataset YOLO bersama**. **Tidak ada resizing gambar** pada tahap ini; bounding box dinormalisasi hanya untuk representasi label YOLO. Konfirmasi hasil export dan tetapkan master CSV sebagai dataset final sebelum training.
3. Notebook 02 dan 03 memuat **dataset YOLO yang sama**, menguji loader dan pilot training, lalu fine-tuning. Pilih checkpoint berdasarkan validation set; ekspor prediksi validation dan kedua test set pada **koordinat gambar asli** setelah konfigurasi model ditetapkan. Jangan tuning menggunakan test_in atau test_ood.
4. Notebook 04 membaca `master/` dan `results/predictions/`, lalu menulis ke `results/metrics/` dan `results/figures/`.
5. `Final_Project.ipynb` merangkum hasil.

## 9. Pembagian Tugas

| Anggota | Tanggung jawab |
|---|---|
| Kent Juan Santoso | Notebook 01 (Dataset Preparation) |
| Verril Savero Nathannael | Notebook 02 (RF-DETR) |
| Christian Lim | Notebook 03 (YOLO11s) |
| Semua | Notebook 04 dan `Final_Project` |

## 10. Keputusan yang Masih Terbuka

- Kebijakan resolusi input: **awal memakai resolusi bawaan RF-DETR Small 512×512 dan YOLO11s 640×640**; eksperimen resolusi sama bersifat opsional. Validasi sesuai versi library dan catat dalam hasil.
- Hyperparameter (epoch, batch size, learning rate)
- Versi Python dan versi package (termasuk perintah instalasi PyTorch untuk RTX 5060 Ti)
- Durasi peminjaman PC senior
- Protokol pengukuran latensi (batch size, warm-up, presisi, sinkronisasi, cakupan preprocessing/post-processing)
- Versi library yang berhasil membaca dataset bersama dan konfigurasi path YAML pada kedua framework.

## 11. Referensi

- RDD2022: https://github.com/sekilab/RoadDamageDetector
- RF-DETR: https://github.com/roboflow/RF-DETR
- RF-DETR dokumentasi: https://rfdetr.roboflow.com/
- YOLO11: https://docs.ultralytics.com/models/yolo11/
