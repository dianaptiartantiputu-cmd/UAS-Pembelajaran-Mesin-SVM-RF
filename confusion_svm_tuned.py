
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Membaca data testing
data_test = pd.read_csv("data_test.csv")

fitur = ["wt_g", "vol_ml", "r_mean", "g_mean", "b_mean"]

X_test = data_test[fitur]
y_test = data_test["type"]

# Memuat model SVM setelah tuning
model = joblib.load("model_svm_tuned.joblib")

# Melakukan prediksi
y_pred = model.predict(X_test)

# Membuat confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

tampilan = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

tampilan.plot(cmap="Blues", xticks_rotation=45)
plt.title("Confusion Matrix SVM Setelah Tuning")
plt.tight_layout()

# Menyimpan gambar
plt.savefig("confusion_matrix_svm_tuned.png", dpi=300, bbox_inches="tight")

plt.show()

print("\n=== ANGKA CONFUSION MATRIX SVM ===")
print(cm)