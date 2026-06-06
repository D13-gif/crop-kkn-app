import pandas as pd
import numpy as np
import pickle
import os
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# --- LOAD DATA ---
df = pd.read_csv('Crop_recommendation.csv')

# --- FEATURES & TARGET ---
X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
y = df['label']

# --- SPLIT DATA: 3-way split (60% train / 20% val / 20% test) ---
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

# --- PREPROCESSING: Normalisasi dengan MinMaxScaler (fit HANYA pada data training) ---
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# --- PARAMETER TUNING: Elbow Method menggunakan Validation Set (WAJIB sesuai modul 9.4) ---
print("=== Elbow Method: Mencari K Optimal ===")
k_range = range(1, 21)
k_scores = []
for k in k_range:
    knn_temp = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    knn_temp.fit(X_train_scaled, y_train)
    y_val_pred = knn_temp.predict(X_val_scaled)
    val_acc = accuracy_score(y_val, y_val_pred)
    k_scores.append(val_acc)
    print(f"  K={k:2d} | Val Accuracy = {val_acc:.4f}")

best_k = list(k_range)[k_scores.index(max(k_scores))]
print(f"\n>>> K Terbaik: {best_k} | Val Accuracy Terbaik: {max(k_scores):.4f}")

# --- TRAINING MODEL FINAL ---
knn_model = KNeighborsClassifier(n_neighbors=best_k, metric='euclidean', weights='distance')
knn_model.fit(X_train_scaled, y_train)

# --- EVALUASI ---
y_pred = knn_model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nAkurasi pada data test: {accuracy:.4f} ({accuracy*100:.2f}%)")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\n=== RINGKASAN SPLIT ===")
print(f"Train size : {len(y_train)} samples ({len(y_train)/len(y)*100:.1f}%)")
print(f"Val size   : {len(y_val)} samples ({len(y_val)/len(y)*100:.1f}%)")
print(f"Test size  : {len(y_test)} samples ({len(y_test)/len(y)*100:.1f}%)")
print(f"Best K     : {best_k}")
print(f"Val Acc    : {max(k_scores):.4f} ({max(k_scores)*100:.2f}%)")
print(f"Test Acc   : {accuracy:.4f} ({accuracy*100:.2f}%)")

# --- SIMPAN MODEL & SCALER ---
with open('knn_model.pkl', 'wb') as f:
    pickle.dump(knn_model, f)
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

model_info = {
    'best_k': best_k,
    'accuracy': accuracy,
    'val_accuracy': max(k_scores),
    'k_scores': list(k_scores),
    'features': ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'],
    'classes': list(knn_model.classes_)
}
with open('model_info.pkl', 'wb') as f:
    pickle.dump(model_info, f)

print("\nModel berhasil disimpan: knn_model.pkl, scaler.pkl, model_info.pkl")
print("Sekarang jalankan: python app.py")