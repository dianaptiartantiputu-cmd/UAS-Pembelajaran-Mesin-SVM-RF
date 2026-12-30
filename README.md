# Klasifikasi Jenis Buah Menggunakan SVM dan Random Forest

## Deskripsi Proyek

Proyek ini merupakan tugas Ujian Akhir Semester (UAS) mata kuliah Pembelajaran Mesin. Tujuannya adalah mengklasifikasikan jenis buah berdasarkan karakteristik berat, volume, dan warna RGB menggunakan algoritma Support Vector Machine (SVM) dan Random Forest.

SVM digunakan sebagai algoritma utama, sedangkan Random Forest digunakan sebagai algoritma pembanding dari metode Ensemble Learning.

## Tujuan

1. Melakukan preprocessing pada dataset buah.
2. Menggunakan lima fitur untuk mengklasifikasikan jenis buah.
3. Membangun model klasifikasi menggunakan SVM dan Random Forest.
4. Melakukan tuning parameter menggunakan GridSearchCV.
5. Membandingkan performa kedua algoritma berdasarkan hasil evaluasi.

## Dataset

- **Sumber:** [Fruit Dataset – GitHub](https://github.com/gtrunz/fruit_dataset)
- **File:** `data.csv`
- **Jumlah data:** 400 baris.
- **Jumlah kelas:** 10 jenis buah.

Jenis buah yang diklasifikasikan:
Apple, Avocado, Banana, Grapefruit, Kiwi, Lemon, Lime, Orange, Passionfruit, dan Pear.

## Fitur dan Target

Penelitian ini menggunakan lima fitur:

| Fitur | Keterangan |
|---|---|
| `wt_g` | Berat buah dalam gram |
| `vol_ml` | Volume buah dalam mililiter |
| `r_mean` | Rata-rata warna merah |
| `g_mean` | Rata-rata warna hijau |
| `b_mean` | Rata-rata warna biru |

**Target klasifikasi:** `type` (jenis buah).

## Tahapan Preprocessing

Preprocessing dilakukan menggunakan `preprocessing.py` dengan tahapan:

1. Membaca dataset asli.
2. Mengambil seluruh kolom warna RGB.
3. Menghitung rata-rata nilai merah, hijau, dan biru.
4. Memilih lima fitur dan satu target.
5. Memeriksa dan menghapus data kosong.
6. Membagi data menggunakan Train-Test Split dengan perbandingan 80:20.
7. Menyimpan hasil preprocessing, data training, dan data testing.

Pembagian dataset:
- Data training: 320 data.
- Data testing: 80 data.
- Random state: 42.
- Stratifikasi: berdasarkan kelas jenis buah.

## Algoritma yang Digunakan

### 1. Support Vector Machine (SVM)

SVM digunakan sebagai algoritma utama untuk mengklasifikasikan jenis buah. Model menggunakan kernel RBF dan StandardScaler untuk melakukan standardisasi fitur.

Parameter terbaik setelah tuning:
- C: 10
- Gamma: scale
- Kernel: RBF

### 2. Random Forest

Random Forest digunakan sebagai algoritma pembanding. Algoritma ini termasuk Ensemble Learning dengan metode Bagging yang menggabungkan beberapa pohon keputusan.

Parameter terbaik setelah tuning:
- n_estimators: 100
- max_depth: 10
- min_samples_split: 5

## Proses Tuning

Tuning dilakukan menggunakan GridSearchCV dengan Stratified 5-Fold Cross-Validation dan metrik F1 Macro.

Hasil tuning:

| Model | F1 Macro Cross-Validation |
|---|---:|
| SVM | 93,45% |
| Random Forest | 87,79% |

## Hasil Evaluasi Model

Pengujian dilakukan menggunakan 80 data testing.

| Metrik | SVM | Random Forest |
|---|---:|---:|
| Accuracy | 88,75% | 88,75% |
| Macro Precision | 0,89 | 0,88 |
| Macro Recall | 0,88 | 0,87 |
| Macro F1-Score | 0,88 | 0,87 |

Berdasarkan hasil pengujian, kedua model memperoleh accuracy sebesar 88,75%. SVM memiliki nilai Macro F1-Score sedikit lebih tinggi dibandingkan Random Forest.

## Struktur File Proyek

```text
UAS-Pembelajaran-Mesin-SVM-RF/
│
├── README.md
├── requirements.txt
├── PowerPoint_UAS_PM_DIAN.pptx
│
├── data.csv
├── data_preprocessed.csv
├── data_train.csv
├── data_test.csv
│
├── preprocessing.py
├── svm_model.py
├── rf_model.py
├── tuning_svm.py
├── tuning_rf.py
├── prediksi_tuned.py
├── confusion_svm_tuned.py
├── confusion_rf_tuned.py
│
├── model_svm.joblib
├── model_random_forest.joblib
├── model_svm_tuned.joblib
├── model_random_forest_tuned.joblib
│
├── confusion_matrix_svm.png
├── confusion_matrix_random_forest.png
├── confusion_matrix_svm_tuned.png
└── confusion_matrix_random_forest_tuned.png
```

## Instalasi dan Cara Menjalankan

### 1. Persiapan

Pastikan Python sudah terinstal. Proyek ini dikembangkan menggunakan Python 3.13.0.

Clone repository:

```bash
git clone https://github.com/dianaptiartantiputu-cmd/UAS-Pembelajaran-Mesin-SVM-RF.git
```

Masuk ke folder proyek:

```bash
cd UAS-Pembelajaran-Mesin-SVM-RF
```

### 2. Instalasi Library

```bash
pip install -r requirements.txt
```

### 3. Menjalankan Preprocessing

```bash
python preprocessing.py
```

### 4. Menjalankan Model Awal

```bash
python svm_model.py
python rf_model.py
```

### 5. Menjalankan Tuning

```bash
python tuning_svm.py
python tuning_rf.py
```

### 6. Menjalankan Prediksi

```bash
python prediksi_tuned.py
```

### 7. Menampilkan Confusion Matrix

```bash
python confusion_svm_tuned.py
python confusion_rf_tuned.py
```

**Catatan:** Jalankan preprocessing terlebih dahulu. Jalankan tuning sebelum prediksi atau evaluasi model hasil tuning apabila file model belum tersedia.

## Dependensi

Library yang digunakan dalam proyek ini:

- pandas 3.0.6
- scikit-learn 1.9.1
- matplotlib 3.11.2
- joblib 1.6.0

Konfigurasi random state yang digunakan adalah 42.

## Penyusun

**Nama:** Putu Dian Apti Artanti  
**NIM:** 2413231009  
**Program Studi:** Informatika  
**Mata Kuliah:** Pembelajaran Mesin

---

Proyek ini dibuat untuk memenuhi tugas Ujian Akhir Semester mata kuliah Pembelajaran Mesin.