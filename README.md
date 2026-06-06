# 🌱 Sistem Rekomendasi Tanaman dengan KNN + Flask

Aplikasi web berbasis Flask yang menerapkan algoritma **K-Nearest Neighbors (KNN)** untuk merekomendasikan jenis tanaman berdasarkan kondisi tanah dan iklim.

## Struktur Prediksi
**Input → Normalisasi (MinMaxScaler) → KNN (k optimal) → Output label tanaman**

## Persyaratan
- Python 3.8+
- pip

## Instalasi & Menjalankan

### Langkah 1: Install dependensi
```bash
pip install -r requirements.txt
```

### Langkah 2: Pastikan file CSV ada
Letakkan file `Crop_recommendation.csv` di folder yang sama dengan `app.py`

### Langkah 3: Training model (WAJIB dilakukan sekali)
```bash
python train_model.py
```
File `knn_model.pkl`, `scaler.pkl`, dan `model_info.pkl` akan terbuat otomatis.

### Langkah 4: Jalankan aplikasi
```bash
python app.py
```

### Langkah 5: Buka browser
Buka [http://localhost:5000](http://localhost:5000)

## Dataset
Crop Recommendation Dataset dari Kaggle (2.200 baris, 22 kelas tanaman)
