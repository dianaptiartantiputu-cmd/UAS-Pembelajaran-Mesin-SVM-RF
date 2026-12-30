
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Membaca dataset asli
data = pd.read_csv("data.csv", low_memory=False)

print("=== PEMERIKSAAN DATASET ===")
print("Jumlah baris:", data.shape[0])
print("Jumlah kolom:", data.shape[1])

# 2. Mengambil kolom warna RGB
kolom_merah = [c for c in data.columns if c.startswith("r_")]
kolom_hijau = [c for c in data.columns if c.startswith("g_")]
kolom_biru = [c for c in data.columns if c.startswith("b_")]

# 3. Menghitung rata-rata warna
warna = pd.DataFrame({
    "r_mean": data[kolom_merah].mean(axis=1),
    "g_mean": data[kolom_hijau].mean(axis=1),
    "b_mean": data[kolom_biru].mean(axis=1)
})

data = pd.concat([data, warna], axis=1)

# 4. Memilih lima fitur dan satu target
fitur = [
    "wt_g",
    "vol_ml",
    "r_mean",
    "g_mean",
    "b_mean"
]

data_bersih = data[fitur + ["type"]].copy()

# 5. Memeriksa data kosong
print("\n=== PEMERIKSAAN MISSING VALUE ===")
print(data_bersih.isnull().sum())

# 6. Menghapus data kosong jika ditemukan
data_bersih = data_bersih.dropna()

# 7. Menyimpan hasil preprocessing
data_bersih.to_csv("data_preprocessed.csv", index=False)

# 8. Memisahkan fitur dan target
X = data_bersih[fitur]
y = data_bersih["type"]

# 9. Membagi data menjadi training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 10. Menyimpan data training
data_train = X_train.copy()
data_train["type"] = y_train
data_train.to_csv("data_train.csv", index=False)

# 11. Menyimpan data testing
data_test = X_test.copy()
data_test["type"] = y_test
data_test.to_csv("data_test.csv", index=False)

# 12. Menampilkan hasil
print("\n=== HASIL PREPROCESSING ===")
print("Jumlah data bersih:", len(data_bersih))
print("Jumlah data training:", len(data_train))
print("Jumlah data testing:", len(data_test))
print("Jumlah fitur:", len(fitur))

print("\nPreprocessing selesai!")