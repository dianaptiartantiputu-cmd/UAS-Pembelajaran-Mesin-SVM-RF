
import pandas as pd
import joblib

# 1. Membaca data testing
data_test = pd.read_csv("data_test.csv")

fitur = ["wt_g", "vol_ml", "r_mean", "g_mean", "b_mean"]

X_test = data_test[fitur]
y_test = data_test["type"]

# 2. Memuat kedua model setelah tuning
model_svm = joblib.load("model_svm_tuned.joblib")
model_rf = joblib.load("model_random_forest_tuned.joblib")

# 3. Mengambil tiga data testing pertama
X_contoh = X_test.head(3)
y_aktual = y_test.head(3)

# 4. Melakukan prediksi
prediksi_svm = model_svm.predict(X_contoh)
prediksi_rf = model_rf.predict(X_contoh)

# 5. Menampilkan hasil prediksi
print("=== HASIL TIGA CONTOH PREDIKSI ===")

for i in range(3):
    print(f"\nData ke-{i + 1}")
    print("Jenis buah sebenarnya :", y_aktual.iloc[i])
    print("Prediksi SVM          :", prediksi_svm[i])
    print("Prediksi Random Forest:", prediksi_rf[i])
