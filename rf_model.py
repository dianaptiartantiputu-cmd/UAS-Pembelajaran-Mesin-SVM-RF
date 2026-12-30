import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import joblib

# 1. Membaca data training dan testing
data_train = pd.read_csv("data_train.csv")
data_test = pd.read_csv("data_test.csv")

# 2. Memisahkan fitur dan target
fitur = ["wt_g", "vol_ml", "r_mean", "g_mean", "b_mean"]

X_train = data_train[fitur]
y_train = data_train["type"]

X_test = data_test[fitur]
y_test = data_test["type"]

# 3. Membuat model Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# 4. Melatih model
model.fit(X_train, y_train)
# Menyimpan model SVM
joblib.dump(model, "model_svm.joblib")
print("Model SVM berhasil disimpan!")

# 5. Melakukan prediksi
prediksi = model.predict(X_test)

# 6. Evaluasi model
print("=== HASIL EVALUASI RANDOM FOREST ===")
print("Accuracy:", accuracy_score(y_test, prediksi))

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, prediksi))

# 7. Membuat Confusion Matrix
cm = confusion_matrix(y_test, prediksi, labels=model.classes_)

tampilan_cm = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

tampilan_cm.plot(cmap="Greens", xticks_rotation=45)
plt.title("Confusion Matrix - Random Forest")
plt.tight_layout()

# Menyimpan grafik
plt.savefig("confusion_matrix_random_forest.png", dpi=300, bbox_inches="tight")

plt.show()

# 8. Menampilkan 3 contoh prediksi
print("\n=== 3 CONTOH PREDIKSI RANDOM FOREST ===")

contoh_data = X_test.head(3)
hasil_prediksi = model.predict(contoh_data)

for i in range(3):
    jenis_asli = y_test.iloc[i]
    jenis_prediksi = hasil_prediksi[i]

    print(f"\nData ke-{i+1}")
    print("Jenis sebenarnya :", jenis_asli)
    print("Hasil prediksi   :", jenis_prediksi)

    if jenis_asli == jenis_prediksi:
        print("Status           : Benar")
    else:
        print("Status           : Salah")