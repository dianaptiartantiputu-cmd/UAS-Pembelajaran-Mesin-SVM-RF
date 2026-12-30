
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Membaca data testing
data_test = pd.read_csv("data_test.csv")

fitur = ["wt_g", "vol_ml", "r_mean", "g_mean", "b_mean"]

X_test = data_test[fitur]
y_test = data_test["type"]

# Memuat model Random Forest setelah tuning
model = joblib.load("model_random_forest_tuned.joblib")

# Melakukan prediksi
y_pred = model.predict(X_test)

# Membuat confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

tampilan = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

tampilan.plot(cmap="Greens", xticks_rotation=45)
plt.title("Confusion Matrix Random Forest Setelah Tuning")
plt.tight_layout()

plt.savefig(
    "confusion_matrix_random_forest_tuned.png",
    dpi=300,
    bbox_inches="tight"
)

print("\n=== ANGKA CONFUSION MATRIX RANDOM FOREST ===")
print(cm)

plt.show()
