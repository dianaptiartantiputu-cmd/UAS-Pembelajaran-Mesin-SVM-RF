import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# 1. Membaca data training
data_train = pd.read_csv("data_train.csv")

# 2. Memisahkan fitur dan target
fitur = ["wt_g", "vol_ml", "r_mean", "g_mean", "b_mean"]

X_train = data_train[fitur]
y_train = data_train["type"]

# 3. Membuat pipeline SVM
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf"))
])

# 4. Menentukan kombinasi parameter
parameter = {
    "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": ["scale", 0.01, 0.1, 1]
}

# 5. Membuat cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 6. Melakukan pencarian parameter terbaik
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

# 7. Menampilkan hasil tuning
print("=== HASIL TUNING SVM ===")
print("Parameter terbaik:", grid_search.best_params_)
print("F1-score terbaik:", grid_search.best_score_)

# 8. Menguji model terbaik menggunakan data testing
data_test = pd.read_csv("data_test.csv")

X_test = data_test[fitur]
y_test = data_test["type"]

model_terbaik = grid_search.best_estimator_

y_pred = model_terbaik.predict(X_test)

from sklearn.metrics import accuracy_score, classification_report

print("\n=== HASIL PENGUJIAN SVM SETELAH TUNING ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 9. Menyimpan model terbaik
import joblib

joblib.dump(model_terbaik, "model_svm_tuned.joblib")

print("Model SVM setelah tuning berhasil disimpan!")