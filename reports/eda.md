# Laporan EDA — Home Credit Default Risk (Tahap 1)

Semua angka di bawah adalah **fakta** hasil hitung `experiments/eda.py` (reproducible). Teks yang merupakan tafsiran ditandai **Dugaan**.

---

## 1. Peta tabel

| Tabel | Jumlah baris | 1 baris = | Key unik | Link | % pemohon train punya ≥1 baris | % pemohon test punya ≥1 baris |
|---|---|---|---|---|---|---|
| application_train | 307.511 | satu aplikasi kredit | `SK_ID_CURR` (307.511 unik) | — | 100% | — |
| application_test | 48.744 | satu aplikasi kredit | `SK_ID_CURR` (48.744 unik) | — | — | 100% |
| bureau | 1.716.428 | satu catatan kredit lama di biro kredit | `SK_ID_BUREAU` (1.716.428 unik), `SK_ID_CURR` (305.811 unik) | `SK_ID_CURR` | 85,69% | 86,82% |
| bureau_balance | 27.299.925 | status bulanan satu catatan bureau | `SK_ID_BUREAU` (817.395 unik) | `SK_ID_BUREAU` → bureau | 29,99% | 86,80% |
| previous_application | 1.670.214 | satu aplikasi kredit sebelumnya | `SK_ID_PREV` (1.670.214 unik), `SK_ID_CURR` (338.857 unik) | `SK_ID_CURR` | 94,65% | 98,06% |
| POS_CASH_balance | 10.001.358 | saldo bulanan satu kredit POS/tunai | `SK_ID_PREV` (936.325 unik), `SK_ID_CURR` (337.252 unik) | `SK_ID_PREV` → previous_application | 94,12% | 98,08% |
| installments_payments | 13.605.401 | satu baris pembayaran cicilan | `SK_ID_PREV` (997.752 unik), `SK_ID_CURR` (339.587 unik) | `SK_ID_PREV` → previous_application | 94,84% | 98,36% |
| credit_card_balance | 3.840.312 | saldo bulanan satu kartu kredit | `SK_ID_PREV` (104.307 unik), `SK_ID_CURR` (103.558 unik) | `SK_ID_PREV` → previous_application | 28,26% | 34,16% |

Diagram join:

```
application_train/test (SK_ID_CURR)
  |-- bureau (SK_ID_CURR, 1..n; key SK_ID_BUREAU)
  |      `-- bureau_balance (SK_ID_BUREAU, 1..n)
  `-- previous_application (SK_ID_CURR, 1..n; key SK_ID_PREV)
         |-- POS_CASH_balance      (SK_ID_PREV, 1..n)
         |-- installments_payments (SK_ID_PREV, 1..n)
         `-- credit_card_balance   (SK_ID_PREV, 1..n)
```

**Fakta penting (lihat juga §7):** `bureau_balance` hanya mencakup 29,99% pemohon train tetapi 86,80% pemohon test. Ini anomali distribusi train/test, bukan efek kebetulan.

---

## 2. Proporsi target (application_train)

- `TARGET = 0`: 282.686 (91,93%)
- `TARGET = 1`: 24.825 (8,07%)

Imbalanced sedang, tipikal credit scoring. `TARGET=1` = peminjam kesulitan bayar.

---

## 3. Missing values

**application_train** (122 kolom):
- 67 kolom punya missing, **41 kolom >50% missing**.
- 20 kolom terbesar adalah blok properti/geografi (`*_AVG/_MODE/_MEDI`, `YEARS_BUILD_*`, `FLOORSMIN_*`, `COMMONAREA_*`, `LANDAREA_*`) di kisaran 59–70%, plus `OWN_CAR_AGE` 66%.

![](figures/eda_missing_application.png)


| Kolom | % missing |
|---|---|
| COMMONAREA_MEDI / _AVG / _MODE | 69,87% |
| NONLIVINGAPARTMENTS_MODE / _AVG / _MEDI | 69,43% |
| FONDKAPREMONT_MODE | 68,39% |
| LIVINGAPARTMENTS_MODE / _AVG / _MEDI | 68,35% |
| FLOORSMIN_AVG / _MODE / _MEDI | 67,85% |
| YEARS_BUILD_MEDI / _MODE / _AVG | 66,50% |
| OWN_CAR_AGE | 65,99% |
| LANDAREA_MEDI / _MODE / _AVG | 59,38% |

**Tabel riwayat (catatan singkat):**
- `bureau`: `AMT_ANNUITY` 71,5% null, `AMT_CREDIT_SUM_LIMIT` 34,5%, `DAYS_ENDDATE_FACT` 36,9% (kredit masih aktif → belum ada enddate), `DAYS_CREDIT_ENDDATE` 6,1%.
- `bureau_balance`: tidak ada null pada `SK_ID_BUREAU`, `MONTHS_BALANCE`, `STATUS`.
- `previous_application`: `RATE_INTEREST_PRIMARY` 99,6% null, `AMT_ANNUITY` 22,3%, `CNT_PAYMENT` 22,3%, `AMT_GOODS_PRICE` 23,1%.
- `installments_payments`: `AMT_PAYMENT`/`DAYS_ENTRY_PAYMENT` 0,02% null (2905 baris).
- `credit_card_balance`: `AMT_DRAWINGS_ATM_CURRENT` 19,5%, `AMT_PAYMENT_CURRENT` 20,0%, `CNT_INSTALMENT_MATURE_CUM` 7,9% null.
- `POS_CASH_balance`: hampir bebas null (hanya `CNT_INSTALMENT_FUTURE` 0,26%).

---

## 4. Nilai aneh

### 4a. `DAYS_EMPLOYED == 365243`

![](figures/eda_days_employed.png)

- Count **55.374 (18,01%)** dari train.
- Bad rate 365243 = **5,40%** vs lainnya **8,66%**.
- `NAME_INCOME_TYPE` mereka: **Pensioner 55.352**, Unemployed 22.
- **Dugaan:** 365243 bukan berarti "menganggur"; di dataset ini hampir semua adalah **pensiunan** yang memang tidak punya riwayat kerja. Fitur flag + binning `NAME_INCOME_TYPE` lebih bermakna daripada mengisi 365243 jadi NaN.

### 4b. Kode 365243 di kolom `DAYS_*` lain (previous_application)
| Kolom | count 365243 | % baris |
|---|---|---|
| DAYS_FIRST_DRAWING | 934.444 | 55,95% |
| DAYS_TERMINATION | 225.913 | 13,53% |
| DAYS_LAST_DUE | 211.221 | 12,65% |
| DAYS_LAST_DUE_1ST_VERSION | 93.864 | 5,62% |
| DAYS_FIRST_DUE | 40.645 | 2,43% |

Perlu diubah jadi NaN + flag (aturan AGENTS.md #4). `DAYS_FIRST_DRAWING` mayoritas adalah "belum pernah dicairkan".

### 4c. `CODE_GENDER == 'XNA'`
- 4 baris saja (train). Bisa dibiarkan/diisi modus. Kolom sensitif (aturan #6).

### 4d. `AMT_INCOME_TOTAL` outlier
- max **117.000.000**, p99 = 472.500, p99,9 = 900.000.
- **250 baris** bernilai > 1 juta (sampai 117 juta). Perlu winsorize/cap sebelum dipakai.

### 4e. Nilai aneh di bureau
- `DAYS_CREDIT_ENDDATE` > 10.000 hari (≈27+ tahun di masa depan): **52.015 baris**; maksimum 31.199 hari (~85 tahun). Nilai enddate yang tidak wajar.
- `AMT_CREDIT_SUM_DEBT` negatif: **8.418 baris**; `AMT_CREDIT_SUM_LIMIT` negatif: 351 baris.
- `CREDIT_ACTIVE`: Closed 1.079.273, Active 630.607, Sold 6.527, **Bad debt 21**.

### 4f. Kode kategori 'XNA' / 'XAP'
- application_train: `CODE_GENDER` 'XNA' = 4; `ORGANIZATION_TYPE` 'XNA' = 55.374 (konsisten dengan 4a).
- previous_application banyak kolom bertipe kategori yang memakai 'XNA'/'XAP' sebagai "tidak ada"/"tidak terisi" (mis. `CODE_REJECT_REASON` 'XAP' = 1.353.093, `NAME_GOODS_CATEGORY` 'XNA' = 950.809, `NAME_PRODUCT_TYPE` 'XNA' = 1.063.666). Perlu diperlakukan sebagai kategori "missing" sendiri.

---

## 5. Bad rate per kelompok (n, n_bad, bad_rate)

### 5a. AMT_INCOME_TOTAL (desil)

![](figures/eda_bad_rate_income.png)
| bin | n | n_bad | bad_rate |
|---|---|---|---|
| 25.650–81.000 | 33.391 | 2.735 | 8,19% |
| 81.000–99.000 | 30.280 | 2.490 | 8,22% |
| 99.000–112.500 | 36.907 | 3.218 | 8,72% |
| 112.500–135.000 | 48.849 | 4.147 | 8,49% |
| 135.000–147.150 | 4.333 | 390 | 9,00% |
| 147.150–162.000 | 31.120 | 2.689 | 8,64% |
| 162.000–180.000 | 30.704 | 2.586 | 8,42% |
| 180.000–225.000 | 44.809 | 3.498 | 7,81% |
| 225.000–270.000 | 19.957 | 1.405 | 7,04% |
| 270.000–117.000.000 | 27.161 | 1.667 | 6,14% |

Pola lemah: pendapatan sangat tinggi → bad rate sedikit lebih rendah.

### 5b. OCCUPATION_TYPE (missing jadi grup sendiri)

![](figures/eda_bad_rate_occupation.png)
| OCCUPATION_TYPE | n | n_bad | bad_rate |
|---|---|---|---|
| Low-skill Laborers | 2.093 | 359 | 17,15% |
| Drivers | 18.603 | 2.107 | 11,33% |
| Waiters/barmen staff | 1.348 | 152 | 11,28% |
| Security staff | 6.721 | 722 | 10,74% |
| Laborers | 55.186 | 5.838 | 10,58% |
| Cooking staff | 5.946 | 621 | 10,44% |
| Sales staff | 32.102 | 3.092 | 9,63% |
| Cleaning staff | 4.653 | 447 | 9,61% |
| Accountants | 9.813 | 474 | 4,83% |
| (missing) | 96.391 | 6.278 | 6,51% |

Missing occupation (31% data) adalah grup valid, bukan sekadar kosong. Dipecah lagi berdasarkan pensiun/tidak:

| missing occupation | n | n_bad | bad_rate |
|---|---|---|---|
| missing - Pensioner | 55.357 | 2.982 | 5,39% |
| missing - bukan pensiunan | 41.034 | 3.296 | 8,03% |

**Fakta:** dari 96.391 baris missing occupation, 55.357 (57%) adalah pensiunan (konsisten dengan §4a) dengan bad rate 5,39% yang rendah; sisanya 41.034 bukan pensiunan dengan bad rate 8,03% (mendekati rata-rata 8,07%).

### 5c. NAME_EDUCATION_TYPE

![](figures/eda_bad_rate_education.png)
| NAME_EDUCATION_TYPE | n | n_bad | bad_rate |
|---|---|---|---|
| Lower secondary | 3.816 | 417 | 10,93% |
| Secondary / secondary special | 218.391 | 19.524 | 8,94% |
| Incomplete higher | 10.277 | 872 | 8,49% |
| Higher education | 74.863 | 4.009 | 5,36% |
| Academic degree | 164 | 3 | 1,83% |

Monoton turun — sinyal kuat.

### 5d. Umur dari DAYS_BIRTH — kolom SENSITIF (aturan #6)

![](figures/eda_bad_rate_age.png)
| umur | n | n_bad | bad_rate |
|---|---|---|---|
| 20–25 | 12.233 | 1.504 | 12,29% |
| 25–30 | 32.953 | 3.667 | 11,13% |
| 30–35 | 39.476 | 4.054 | 10,27% |
| 35–40 | 42.855 | 3.843 | 8,97% |
| 40–45 | 41.406 | 3.242 | 7,83% |
| 45–50 | 35.193 | 2.611 | 7,42% |
| 50–55 | 34.997 | 2.335 | 6,67% |
| 55–60 | 33.097 | 1.833 | 5,54% |
| 60–65 | 27.425 | 1.448 | 5,28% |
| 65–70 | 7.876 | 288 | 3,66% |

Monoton turun tajam. Usia muda = risiko tinggi.

### 5e. EXT_SOURCE_1/2/3 (desil + missing) — asal-usul tidak dijelaskan (aturan #7)

![](figures/eda_bad_rate_ext_source.png)

| desil | EXT_SOURCE_1 | EXT_SOURCE_2 | EXT_SOURCE_3 |
|---|---|---|---|
| D1 (terendah) | 17,56% | 18,35% | 20,00% |
| D5 | 6,69% | 7,42% | 6,18% |
| D10 (tertinggi) | 2,57% | 2,97% | 3,23% |
| missing | 8,52% | 7,88% | 9,31% |

- EXT_SOURCE_1: 56,38% missing; EXT_SOURCE_2: 0,21% missing; EXT_SOURCE_3: 19,83% missing.
- Ketiganya monoton dan **paling diskriminatif** di antara semua fitur. EXT_SOURCE_2 hampir tanpa missing dan sangat kuat.

Statistik (3 desimal):

| kolom | mean | median | min | max | desil edges (D0..D10) |
|---|---|---|---|---|---|
| EXT_SOURCE_1 | 0,502 | 0,506 | 0,015 | 0,963 | 0,015 · 0,213 · 0,296 · 0,369 · 0,438 · 0,506 · 0,573 · 0,640 · 0,710 · 0,787 · 0,963 |
| EXT_SOURCE_2 | 0,514 | 0,566 | 0,000 | 0,855 | 0,000 · 0,216 · 0,340 · 0,440 · 0,512 · 0,566 · 0,608 · 0,646 · 0,682 · 0,722 · 0,855 |
| EXT_SOURCE_3 | 0,511 | 0,535 | 0,001 | 0,896 | 0,001 · 0,228 · 0,330 · 0,408 · 0,476 · 0,535 · 0,592 · 0,643 · 0,694 · 0,749 · 0,896 |

- **Dugaan:** kemungkinan skor dari biro kredit eksternal, tapi asalnya memang tidak dijelaskan.

---

## 6. Bad rate dengan vs tanpa catatan bureau

![](figures/eda_bad_rate_bureau.png)

| has bureau | n | n_bad | bad_rate |
|---|---|---|---|
| Tidak punya | 44.020 | 4.457 | **10,12%** |
| Punya | 263.491 | 20.368 | 7,73% |

Per jumlah catatan bureau:

| bin #bureau | n | n_bad | bad_rate |
|---|---|---|---|
| 0 | 44.020 | 4.457 | 10,12% |
| 1 | 36.072 | 3.098 | 8,59% |
| 2–3 | 68.560 | 5.289 | 7,71% |
| 4–5 | 53.958 | 3.925 | 7,27% |
| 6–10 | 72.624 | 5.415 | 7,46% |
| 11–20 | 29.808 | 2.365 | 7,93% |
| 21–50 | 2.454 | 275 | 11,21% |
| 51+ | 15 | 1 | ~6,7% |

**Dugaan:** "thin file" (tanpa catatan bureau) berisiko; tetapi banyak catatan (21–50) juga berisiko — mungkin nasabah yang sudah sering/troubled.

### Bad rate tanpa vs punya bureau per kelompok umur (umur = kolom sensitif, aturan #6)

| umur | n tidak-punya | n_bad | bad rate tidak | n punya | n_bad | bad rate punya | selisih (pp) |
|---|---|---|---|---|---|---|---|
| 20–25 | 3.373 | 424 | 12,57% | 8.860 | 1.080 | 12,19% | +0,38 |
| 25–30 | 5.679 | 746 | 13,14% | 27.274 | 2.921 | 10,71% | +2,43 |
| 30–35 | 5.361 | 740 | 13,80% | 34.115 | 3.314 | 9,71% | +4,09 |
| 35–40 | 5.382 | 588 | 10,93% | 37.473 | 3.255 | 8,69% | +2,24 |
| 40–45 | 4.860 | 501 | 10,31% | 36.546 | 2.741 | 7,50% | +2,81 |
| 45–50 | 4.872 | 413 | 8,48% | 30.321 | 2.198 | 7,25% | +1,23 |
| 50–55 | 4.892 | 404 | 8,26% | 30.105 | 1.931 | 6,41% | +1,84 |
| 55–60 | 4.383 | 318 | 7,26% | 28.714 | 1.515 | 5,28% | +1,98 |
| 60–65 | 3.928 | 262 | 6,67% | 23.497 | 1.186 | 5,05% | +1,62 |
| 65–70 | 1.290 | 61 | 4,73% | 6.586 | 227 | 3,45% | +1,28 |

**Fakta:** efek "thin file" (tanpa bureau → bad rate lebih tinggi) **bertahan di hampir semua kelompok umur** (selisih +1,2 hingga +4,1 pp), kecuali kelompok termuda 20–25 yang selisihnya mendekati nol (+0,38 pp). Jadi efeknya bukan sekadar artefak usia.

---

## 7. Beda distribusi train vs test

Metode PSI: bin **didefinisikan dari train** (numerik: 10 bin kuantil; kategorik: tiap level), ditambah **1 bin "missing"**. Bin kosong diberi epsilon `1e-4`. Untuk `DAYS_EMPLOYED`, nilai 365243 diganti NaN dulu sebelum statistik/PSI; proporsi 365243 dilaporkan terpisah.

**Fakta:** share `DAYS_EMPLOYED == 365243` = train **18,01%** vs test **19,03%**.

### Numerik (mean/median, PSI 10 bin + missing)

![](figures/eda_psi_numeric.png)

| kolom | mean train | mean test | median train | median test | miss train | miss test | PSI |
|---|---|---|---|---|---|---|---|
| AMT_CREDIT | 599.026 | 516.740 | 513.531 | 450.000 | 0% | 0% | 0,0798 |
| AMT_INCOME_TOTAL | 168.798 | 178.432 | 147.150 | 157.500 | 0% | 0% | 0,0203 |
| AMT_ANNUITY | 27.109 | 29.426 | 24.903 | 26.199 | 0% | 0,05% | 0,0347 |
| DAYS_BIRTH | -16.037 | -16.068 | -15.750 | -15.785 | 0% | 0% | 0,0009 |
| DAYS_EMPLOYED (365243→NaN) | -2.384 | -2.477 | -1.648 | -1.765 | 18,01% | 19,03% | 0,0078 |
| EXT_SOURCE_1 | 0,502 | 0,501 | 0,506 | 0,507 | 56,38% | 42,12% | 0,0846 |
| EXT_SOURCE_2 | 0,514 | 0,518 | 0,566 | 0,559 | 0,21% | 0,02% | 0,0151 |
| EXT_SOURCE_3 | 0,511 | 0,500 | 0,535 | 0,519 | 19,83% | 17,78% | 0,0078 |

**Tidak ada kolom numerik dengan PSI > 0,1.** Perbedaan terbesar: missing-rate `EXT_SOURCE_1` (56% vs 42%) dan `AMT_CREDIT` (mean -14%).

### Kategorik (PSI per kolom, tiap level + missing, level <1% di train → OTHER)

![](figures/eda_psi_categorical.png)

| kolom | PSI | miss train | miss test |
|---|---|---|---|
| NAME_CONTRACT_TYPE | **0,2111** | 0% | 0% |
| NAME_TYPE_SUITE | 0,0250 | 0,42% | 1,87% |
| WEEKDAY_APPR_PROCESS_START | 0,0126 | 0% | 0% |
| NAME_FAMILY_STATUS | 0,0034 | 0% | 0% |
| ORGANIZATION_TYPE | 0,0022 | 0% | 0% |
| WALLSMATERIAL_MODE | 0,0020 | 50,84% | 49,02% |
| NAME_EDUCATION_TYPE | 0,0018 | 0% | 0% |
| OCCUPATION_TYPE | 0,0014 | 31,35% | 32,01% |
| EMERGENCYSTATE_MODE | 0,0014 | 47,40% | 45,56% |
| HOUSETYPE_MODE | 0,0012 | 50,18% | 48,46% |
| NAME_INCOME_TYPE | 0,0010 | 0% | 0% |
| CODE_GENDER | 0,0008 | 0% | 0% |
| NAME_HOUSING_TYPE | 0,0007 | 0% | 0% |
| FONDKAPREMONT_MODE | 0,0006 | 68,39% | 67,28% |
| FLAG_OWN_REALTY | 0,0000 | 0% | 0% |
| FLAG_OWN_CAR | 0,0000 | 0% | 0% |

**`NAME_CONTRACT_TYPE` adalah satu-satunya kolom dengan PSI > 0,1 (0,2111), dan tidak ada yang > 0,25.** Penyebabnya: level 'Revolving loans' jauh lebih langka di test.

Proporsi level utama `NAME_CONTRACT_TYPE`:

| level | train | test |
|---|---|---|
| Cash loans | 90,48% | 99,10% |
| Revolving loans | 9,52% | 0,90% |

### Kategorik (selisih proporsi train − test, top level)

| kolom | level | train | test | diff |
|---|---|---|---|---|
| NAME_CONTRACT_TYPE | Revolving loans | 9,52% | 0,90% | +8,62% |
| NAME_CONTRACT_TYPE | Cash loans | 90,48% | 99,10% | -8,62% |
| NAME_FAMILY_STATUS | Married | 63,88% | 66,23% | -2,35% |
| NAME_EDUCATION_TYPE | Higher education | 24,34% | 25,68% | -1,33% |
| NAME_INCOME_TYPE | Working | 51,63% | 50,33% | +1,30% |
| CODE_GENDER | F | 65,83% | 67,04% | -1,21% |

Missing-rate kategorik praktis sama (kecuali OCCUPATION_TYPE 31,35% vs 32,01%, dan kolom blok properti ~50–68% yang selisihnya 1–2 pp).

---

## 8. Sepuluh temuan terpenting

1. **Target 8,07% default** (24.825 dari 307.511). — *Dugaan:* standar untuk kredit konsumer; perlu metrik Gini/AUC bukan akurasi. — *Fitur:* kalibrasi baseline dengan `app_`-fitur dasar (tidak perlu fitur baru).
2. **`DAYS_EMPLOYED==365243` = pensiunan, bukan pengangguran** (55.374 baris = 18,01% train; 19,03% di test; 99,96% Pensioner, bad rate 5,40% < rata-rata). — *Dugaan:* kode "tidak bekerja" dipakai untuk pensiunan. — *Fitur:* `app_days_employed_365243` flag + `app_income_type_pensioner`.
3. **EXT_SOURCE_2/3/1 adalah fitur paling kuat**, monoton dari ~18–20% (D1) ke ~2,5–3% (D10); EXT_SOURCE_2 hampir tanpa missing (0,21%) sedangkan EXT_SOURCE_1 missing 56%. — *Dugaan:* skor biro kredit eksternal. — *Fitur:* `app_ext_source_*` langsung + interaksi, tapi laporkan hasil dengan dan tanpa (aturan #7).
4. **Umur (DAYS_BIRTH) monoton kuat**: 12,29% (20–25) → 3,66% (65–70). — *Dugaan:* usia muda = riwayat kredit pendek. — *Fitur:* `app_age` (sensitif, sebut di laporan).
5. **Pendidikan monoton**: Lower secondary 10,93% → Academic degree 1,83%. — *Fitur:* `app_education_*` ordinal.
6. **Pekerjaan sangat diskriminatif**: Low-skill Laborers 17,15% vs Accountants 4,83%. Missing occupation (31%) = 6,51%, tapi itu campuran: **pensiunan 5,39%** vs **bukan pensiunan 8,03%**. — *Fitur:* `app_occupation_*` + flag pensiunan `app_income_type_pensioner` (missing occupation jangan diisi, tapi bedakan pensiun/tidak).
7. **"Thin file" berisiko**: tanpa catatan bureau 10,12% vs punya 7,73%; tapi 21–50 catatan malah 11,21%. Efek ini **bertahan di hampir semua kelompok umur** (selisih +1,2 hingga +4,1 pp), kecuali 20–25 (+0,38 pp) — jadi bukan artefak usia. — *Dugaan:* tanpa riwayat = informasi kurang; banyak catatan = nasabah bermasalah. — *Fitur:* `bureau_cnt`, `bureau_credit_active_cnt`, `bureau_days_credit_*`.
8. **`NAME_CONTRACT_TYPE` bergeser tajam train vs test**, PSI = 0,2111 (satu-satunya kolom > 0,1; tak ada yang > 0,25): Cash loans 90,5% vs 99,1%, Revolving 9,5% vs 0,9%. — *Dugaan:* sampling test beda produk. — *Perhatian:* fitur ini bisa overfit ke pola train; cek PSI/kehati-hatian.
9. **`bureau_balance` hanya mencakup 29,99% train tapi 86,80% test** — pergeseran distribusi (distribution shift) besar. — *Dugaan:* tabel dipotong di rilis publik dengan cara yang timpang terhadap train. — *Waspada:* fitur "punya catatan bureau_balance" akan berperilaku beda antara test dan train (lihat §9), jadi jangan dipakai sebagai fitur cakupan.
10. **Banyak kode sentinel**: `DAYS_*` = 365243 (previous_application, mis. `DAYS_FIRST_DRAWING` 56%), 'XNA'/'XAP' di banyak kolom kategori, `AMT_INCOME_TOTAL` outlier sampai 117 juta. — *Fitur:* konversi 365243 → NaN + flag `prev_*_365243`; winsorize `app_income_total`.

---

## 9. Catatan untuk tahap berikutnya

**Risiko kebocoran (leakage):**
- Semua fitur berbasis target (WoE, target encoding, seleksi fitur) harus di-fit **hanya pada bagian latih tiap fold**.

**Pergeseran distribusi train vs test (distribution shift):**
- Anomali cakupan `bureau_balance` (train 29,99% vs test 86,80%) — fitur "keberadaan baris bureau_balance" akan berperilaku sangat beda di test dibanding train, jadi jangan dipakai sebagai fitur cakupan.
- `NAME_CONTRACT_TYPE` PSI = 0,2111 (Revolving loans 9,52% train vs 0,90% test; Cash loans 90,48% vs 99,10%). Perlu diwaspadai saat dipakai sebagai fitur.
- Missing-rate `EXT_SOURCE_1` 56,38% (train) vs 42,12% (test).

**Kolom sensitif yang ada (aturan #6):**
- `CODE_GENDER`, `DAYS_BIRTH` (umur), `NAME_FAMILY_STATUS`, dan kolom wilayah `REGION_*` (`REGION_RATING_CLIENT`, `REGION_RATING_CLIENT_W_CITY`, `REGION_POPULATION_RELATIVE`, `REG_REGION_*`, `REG_CITY_*`, `LIVE_*`).

**Lain-lain:**
- `EXT_SOURCE_1/2/3` asalnya tak dijelaskan → untuk model final laporkan hasil dengan dan tanpa kolom ini (aturan #7).
- `SK_ID_CURR` / `SK_ID_BUREAU` / `SK_ID_PREV` tidak boleh jadi fitur.
- Winsorize `AMT_INCOME_TOTAL` dan `DAYS_CREDIT_ENDDATE` yang tak wajar.
- Perlakuan missing occupation sebagai kategori valid, bukan diisi.
