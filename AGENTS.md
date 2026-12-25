# AGENTS.md: Home Credit Default Risk

Baca file ini sampai habis sebelum mengerjakan apa pun.

## Tujuan proyek

Membangun model credit scoring sebagai proof of concept untuk calon klien bank. Dataset: Kaggle Home Credit Default Risk.

Targetnya bukan skor Kaggle setinggi mungkin. Model harus akurat, bisa dijelaskan, dan hasilnya bisa diulang.

`TARGET = 1` berarti peminjam kesulitan bayar (telat melewati batas hari tertentu di cicilan awal). `TARGET = 0` berarti lainnya.

## Tahapan proyek

Kerjakan hanya tahap yang disebut di prompt. Tahap berikutnya baru boleh mulai setelah pemilik proyek setuju.

| Tahap | Isi | Hasil | Cara jalan |
|---|---|---|---|
| 0. Setup | Siapkan data, konversi Parquet, folds, struktur repo, symlink | `data/` siap, `scripts/link_data.sh` | Satu agent |
| 1. EDA | Pahami tabel, target, nilai kosong, nilai aneh, bad rate per kelompok. Tanpa training model | `reports/eda.md` | Satu agent |
| 2. Baseline | Scorecard logistik (WoE) dan LightGBM default, hanya dari tabel `application` | Dua folder di `outputs/`, `reports/baseline.md` | Satu agent |
| 3. Feature engineering | Tambah fitur per kelompok, model tetap LightGBM dengan parameter baseline | Satu folder di `outputs/` per kelompok, `reports/features.md` | Paralel, lalu digabung |
| 4. Model lain | XGBoost, CatBoost, EBM di set fitur terbaik, tuning secukupnya | Satu folder di `outputs/` per model, `reports/models.md` | Paralel |
| 5. Ensemble | Gabungkan model terbaik memakai `oof.parquet`, bobot dicari lewat CV | `reports/ensemble.md` | Satu agent |
| 6. Evaluasi industri | Gini, KS, kalibrasi, tabel cutoff, SHAP dan reason codes, cek fairness | `reports/evaluation.md` | Satu agent |

Kelompok fitur di Tahap 3:

1. Rasio dari `application`
2. `bureau` dan `bureau_balance`
3. `previous_application`
4. `installments_payments`
5. `POS_CASH_balance` dan `credit_card_balance`

Tiap kelompok dibandingkan dengan baseline LightGBM. Setelah semuanya selesai, gabungkan kelompok yang lolos lalu uji ulang bersama, karena kenaikan AUC masing-masing tidak bisa langsung dijumlahkan.

## Struktur repo

```
data/              # dataset, TIDAK di-commit
  raw/             # CSV asli dari Kaggle
  parquet/         # hasil konversi, dipakai semua eksperimen
  folds.csv        # SK_ID_CURR, fold
src/               # kode yang dipakai ulang (load data, fitur, CV, metrik)
experiments/       # satu script per eksperimen
outputs/<nama>/    # hasil per eksperimen
reports/           # laporan untuk dibaca manusia
scripts/           # utilitas, termasuk link_data.sh
```

Di `.gitignore`, tulis `/data` tanpa garis miring di belakang. Pola `data/` hanya cocok dengan folder, sehingga symlink `data` di worktree bisa ikut ter-commit.

## Aturan data

1. Kalau `data` tidak ada di worktree, jalankan `scripts/link_data.sh`. Jangan download ulang.
2. Setelah Tahap 0 selesai, `data/` bersifat read-only. Folder ini dipakai bersama oleh semua worktree.
3. Jangan pernah commit isi `data/`, file `.env`, atau token Kaggle. Jangan menampilkan isi token.
4. Jangan submit ke Kaggle. Submit hanya dilakukan oleh pemilik proyek.

## Aturan validasi

1. Selalu pakai `data/folds.csv`. Jangan membuat split sendiri dan jangan mengubah file itu.
2. Semua yang belajar dari data (imputasi, scaling, binning/WoE, target encoding, seleksi fitur berbasis target) di-fit hanya di bagian latih tiap fold.
3. Data test hanya untuk prediksi, bukan untuk mengambil keputusan.
4. `SK_ID_CURR` dan ID lain tidak boleh jadi fitur.
5. Seed default: 42.

## Aturan fitur

1. Satu eksperimen = satu perubahan. Jangan ganti fitur dan parameter sekaligus.
2. Tabel riwayat harus diringkas jadi satu baris per `SK_ID_CURR` sebelum digabung. Setelah join, pastikan jumlah baris tidak berubah.
3. Nama fitur diawali asal tabelnya, misal `bureau_`, `prev_`, `inst_`, `pos_`, `cc_`.
4. Nilai `365243` di kolom `DAYS_*` adalah kode "tidak ada". Ubah jadi kosong, dan buat kolom penanda kalau relevan.
5. Tiap fitur baru disertai satu kalimat alasan bisnis: kenapa ini masuk akal memengaruhi risiko gagal bayar.
6. `CODE_GENDER`, umur (`DAYS_BIRTH`), `NAME_FAMILY_STATUS`, dan kolom wilayah (`REGION_*`) adalah kolom sensitif. Kalau dipakai, sebutkan di laporan.
7. Asal-usul `EXT_SOURCE_1/2/3` tidak dijelaskan. Untuk model final, laporkan hasil dengan dan tanpa kolom ini.

## Output wajib tiap eksperimen

Simpan di `outputs/<nama-eksperimen>/`:

- `result.json`: nama, deskripsi perubahan, eksperimen pembanding, jumlah fitur, parameter, seed, AUC tiap fold, rata-rata dan standar deviasi AUC, AUC out-of-fold, Gini (2 x AUC - 1), durasi training.
- `oof.parquet`: `SK_ID_CURR`, `fold`, `pred`. Dipakai nanti untuk ensemble dan kalibrasi.
- `features.csv`: daftar fitur beserta importance-nya, kalau ada.
- `notes.md`: maksimal satu halaman. Isi: apa yang diubah, hasilnya, dan dugaan kenapa AUC naik atau turun.

Jangan menulis ke satu file log bersama, karena akan konflik antar worktree. Tabel perbandingan dibuat dari kumpulan `result.json`.

## Berhenti dan lapor kalau

- AUC satu model di atas 0,82, atau satu fitur menaikkan AUC lebih dari 0,03. Curigai kebocoran dulu.
- Jumlah baris berubah setelah join.
- AUC antar fold berbeda jauh.
- Perlu mengubah `folds.csv`, isi `data/`, atau aturan di file ini.

## Cara melapor

- Bahasa Indonesia, ringkas, angka dulu baru penjelasan.
- Bedakan fakta (hasil hitungan) dan dugaan.
- Jangan mengklaim sesuatu berhasil tanpa menjalankannya.
- Jangan lanjut ke tahap berikutnya sebelum pemilik proyek setuju.
