# Project 3 Data Sains · Klasifikasi Status PB/U–TB/U Balita dengan BPNN

Klasifikasi 4 kategori (sangat pendek, pendek, normal menurut umur, tinggi menurut umur) dari **umur (bulan), jenis kelamin, dan panjang/tinggi badan (cm)** memakai Backpropagation Neural Network (`MLPClassifier` scikit-learn).

**Data:** Stunting Toddler (Balita) Detection (121K rows), Rendi Putra Pradana, Kaggle: https://www.kaggle.com/datasets/rendiputra/stunting-balita-detection-121k-rows
**Rujukan fitur dan label:** WHO Child Growth Standards; Permenkes RI No. 2 Tahun 2020 tentang Standar Antropometri Anak.

## Menyiapkan lingkungan (Windows, VS Code)

```powershell
git clone <url-repo> ; cd project3-bpnn-stunting
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
nbstripout --install        # output notebook tidak ikut ter-commit
```

Di VS Code: `Ctrl+Shift+P` → *Python: Select Interpreter* → pilih `.venv`. Saat membuka notebook, pilih kernel `.venv` yang sama.

Setelah semua berjalan, simpan versi persis library (agar model bisa dimuat di laptop anggota lain dan saat deploy):

```powershell
pip freeze > requirements-lock.txt
```

## Urutan menjalankan

| No | Notebook | Hasil | Penanggung jawab |
|---|---|---|---|
| 00 | `00_setup_eda` | grafik EDA, distribusi kelas | B |
| 01 | `01_preprocessing_split` | `data/processed/*.csv`, `models/scaler.joblib` | B |
| 02 | `02_training` | `models/model1-3.joblib`, kurva loss, log pelatihan | D |
| 03 | `03_evaluasi` | metrik, confusion matrix, `model_final.joblib`, `model_info.json` | E |
| 04 | `04_uji_aplikasi` | uji fungsi prediksi | E |
| 05 | `05_dokumentasi` | kumpulan tabel dan gambar untuk laporan | A |

Jalankan **berurutan**, dari folder `notebooks/` atau dari folder utama. Konfigurasi bersama (seed, nama kolom, arsitektur, hyperparameter) ada di `src/config.py`; ubah di sana, jangan di tiap notebook.

## Menjalankan aplikasi

```powershell
streamlit run app/app.py
```

Aplikasi butuh `models/model_final.joblib`, `models/scaler.joblib`, dan `models/model_info.json` (hasil notebook 01–03). Folder `models/` dan `data/processed/` dikosongkan di repositori awal; commit hasilnya setelah notebook dijalankan agar aplikasi bisa langsung dipakai (ukurannya kecil).

## Aturan kerja tim

- Satu orang satu branch (`feat/preprocessing`, `feat/training`, `feat/app`, `docs`), digabung ke `main` lewat pull request yang direview ketua.
- Satu notebook satu penanggung jawab. Mau bereksperimen? Salin ke file baru.
- **Split dibuat sekali** di notebook 01. Semua memakai `train/val/test.csv` yang sama, `SEED = 42`.
- Scaler hanya dihitung dari data latih. Data uji tidak disentuh sebelum model dipilih (pemilihan: macro F1 validasi).
- Pesan commit singkat berawalan tahap, misalnya `prep: split 70/15/15`.
- Jangan commit token atau file `.env`.

## Catatan untuk laporan

- Pada `max_iter=100` model bisa belum konvergen; kolom `belum_konvergen` di `results/log_pelatihan.csv` mencatatnya. Boleh dinaikkan di `src/config.py` untuk ketiga model sekaligus.
- Model 2 dan 3 bisa sangat mirip dan urutannya bisa berubah antar seed. Aktifkan `RUN_MULTI_SEED` di notebook 02 untuk melaporkan rata-rata dan simpangan baku.
- Semua duplikat pada data berada di baris dengan tinggi 1 desimal; sebagian data kemungkinan hasil simulasi atau augmentasi. Tulis sebagai keterbatasan.
- Label berasal dari ambang z-score WHO (fungsi umur, jenis kelamin, tinggi), sehingga skor tinggi wajar. Aplikasi bukan alat diagnosis.

## Pengumpulan

Folder pengumpulan dosen berupa Google Drive. Di akhir, unduh repositori sebagai ZIP (atau salin hasilnya) bersama laporan, slide, dan dokumentasi pengujian, lalu unggah ke folder tersebut.
