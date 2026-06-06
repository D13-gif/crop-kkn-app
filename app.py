from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os

app = Flask(__name__)

base_dir = os.path.dirname(os.path.abspath(__file__))

try:
    with open(os.path.join(base_dir, 'knn_model.pkl'), 'rb') as f:
        model = pickle.load(f)
    with open(os.path.join(base_dir, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    with open(os.path.join(base_dir, 'model_info.pkl'), 'rb') as f:
        model_info = pickle.load(f)
except FileNotFoundError as e:
    print(f"ERROR: File model tidak ditemukan: {e}")
    print("Jalankan 'python train_model.py' terlebih dahulu untuk membuat model.")
    exit(1)

CROP_INFO = {
    'rice':        {'emoji': '🌾', 'name_id': 'Padi',         'desc': 'Tanaman pangan utama Asia, butuh banyak air dan lahan basah'},
    'maize':       {'emoji': '🌽', 'name_id': 'Jagung',        'desc': 'Serealia serbaguna untuk pangan, pakan, dan industri'},
    'chickpea':    {'emoji': '🫘', 'name_id': 'Kacang Arab',   'desc': 'Kaya protein nabati, cocok di tanah kering dan ringan'},
    'kidneybeans': {'emoji': '🫘', 'name_id': 'Kacang Merah',  'desc': 'Sumber protein dan serat tinggi, butuh drainase baik'},
    'pigeonpeas':  {'emoji': '🫛', 'name_id': 'Kacang Gude',   'desc': 'Tahan kekeringan dan menyuburkan tanah secara alami'},
    'mothbeans':   {'emoji': '🌿', 'name_id': 'Kacang Moth',   'desc': 'Tahan panas ekstrem dan kondisi kering'},
    'mungbean':    {'emoji': '🫘', 'name_id': 'Kacang Hijau',  'desc': 'Tumbuh cepat, ideal untuk rotasi tanaman'},
    'blackgram':   {'emoji': '⚫', 'name_id': 'Kacang Hitam',  'desc': 'Kaya protein dan mineral, populer di Asia Selatan'},
    'lentil':      {'emoji': '🫘', 'name_id': 'Lentil',        'desc': 'Bergizi tinggi, tumbuh baik di iklim dingin dan kering'},
    'pomegranate': {'emoji': '🍎', 'name_id': 'Delima',        'desc': 'Buah tropis kaya antioksidan, tahan kekeringan'},
    'banana':      {'emoji': '🍌', 'name_id': 'Pisang',        'desc': 'Buah tropis penghasil energi, butuh kelembaban tinggi'},
    'mango':       {'emoji': '🥭', 'name_id': 'Mangga',        'desc': 'Raja buah tropis, butuh musim kering untuk berbuah'},
    'grapes':      {'emoji': '🍇', 'name_id': 'Anggur',        'desc': 'Buah subtropis untuk konsumsi segar dan produksi wine'},
    'watermelon':  {'emoji': '🍉', 'name_id': 'Semangka',      'desc': 'Buah menyegarkan dengan 92% kandungan air'},
    'muskmelon':   {'emoji': '🍈', 'name_id': 'Melon',         'desc': 'Buah manis beraroma harum, butuh sinar matahari penuh'},
    'apple':       {'emoji': '🍎', 'name_id': 'Apel',          'desc': 'Butuh iklim sejuk, kaya vitamin dan serat alami'},
    'orange':      {'emoji': '🍊', 'name_id': 'Jeruk',         'desc': 'Kaya vitamin C, tumbuh baik di iklim hangat dan lembab'},
    'papaya':      {'emoji': '🫐', 'name_id': 'Pepaya',        'desc': 'Tumbuh cepat, berbuah sepanjang tahun di iklim tropis'},
    'coconut':     {'emoji': '🥥', 'name_id': 'Kelapa',        'desc': 'Tanaman serbaguna pesisir, toleran terhadap tanah berpasir'},
    'cotton':      {'emoji': '🌿', 'name_id': 'Kapas',         'desc': 'Bahan baku industri tekstil utama dunia'},
    'jute':        {'emoji': '🌱', 'name_id': 'Jute/Goni',     'desc': 'Serat alami ramah lingkungan untuk karung dan tekstil'},
    'coffee':      {'emoji': '☕', 'name_id': 'Kopi',          'desc': 'Perkebunan bernilai tinggi, butuh iklim sejuk dan lembab'},
}

@app.route('/')
def index():
    return render_template('index.html', model_info=model_info)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json()
        features = np.array([[
            data['N'], data['P'], data['K'],
            data['temperature'], data['humidity'],
            data['ph'], data['rainfall']
        ]])
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]
        classes = model.classes_
        top3_idx = np.argsort(probabilities)[::-1][:3]
        top3 = {classes[i]: round(float(probabilities[i]), 4) for i in top3_idx}
        return jsonify({'success': True, 'prediction': prediction, 'top3': top3})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    result = None
    error = None
    input_data = {}

    if request.method == 'POST':
        try:
            N = float(request.form['N'])
            P = float(request.form['P'])
            K = float(request.form['K'])
            temperature = float(request.form['temperature'])
            humidity = float(request.form['humidity'])
            ph = float(request.form['ph'])
            rainfall = float(request.form['rainfall'])

            input_data = {
                'N': N, 'P': P, 'K': K,
                'temperature': temperature,
                'humidity': humidity,
                'ph': ph, 'rainfall': rainfall
            }

            if not (0 <= N <= 200): raise ValueError("Nitrogen (N) harus antara 0-200")
            if not (0 <= P <= 200): raise ValueError("Fosfor (P) harus antara 0-200")
            if not (0 <= K <= 250): raise ValueError("Kalium (K) harus antara 0-250")
            if not (0 <= temperature <= 60): raise ValueError("Suhu harus antara 0-60°C")
            if not (0 <= humidity <= 100): raise ValueError("Kelembaban harus antara 0-100%")
            if not (0 <= ph <= 14): raise ValueError("pH harus antara 0-14")
            if not (0 <= rainfall <= 500): raise ValueError("Curah hujan harus antara 0-500 mm")

            features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
            features_scaled = scaler.transform(features)

            prediction = model.predict(features_scaled)[0]
            probabilities = model.predict_proba(features_scaled)[0]

            classes = model.classes_
            top3_idx = np.argsort(probabilities)[::-1][:3]
            top3 = [
                {
                    'crop': classes[i],
                    'probability': round(probabilities[i] * 100, 1),
                    'info': CROP_INFO.get(classes[i], {'emoji': '🌿', 'name_id': classes[i].title(), 'desc': ''})
                }
                for i in top3_idx if probabilities[i] > 0
            ]

            result = {
                'crop': prediction,
                'info': CROP_INFO.get(prediction, {'emoji': '🌿', 'name_id': prediction.title(), 'desc': ''}),
                'top3': top3
            }

        except ValueError as e:
            error = str(e)
        except Exception as e:
            error = f"Terjadi kesalahan: {str(e)}"

    return render_template('predict.html', result=result, error=error,
                           input_data=input_data, model_info=model_info)

@app.route('/about')
def about():
    return render_template('about.html', model_info=model_info)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
