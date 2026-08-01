from flask import Flask, request, jsonify
from sklearn.ensemble import IsolationForest
import numpy as np

app = Flask(__name__)

# Generate 200 realistic "normal" training samples with natural variation
np.random.seed(42)
n_samples = 200

heart_rates = np.random.normal(75, 8, n_samples)
oxygen_levels = np.random.normal(97.5, 1.2, n_samples)
temperatures = np.random.normal(36.8, 0.4, n_samples)
blood_pressures = np.random.normal(115, 10, n_samples)

training_data = np.column_stack([heart_rates, oxygen_levels, temperatures, blood_pressures])

model = IsolationForest(contamination=0.05, random_state=42)
model.fit(training_data)
print(f"SmartCare AI Model trained successfully on {n_samples} samples!")

@app.route('/', methods=['GET'])
def home():
    return jsonify({'message': 'SmartCare AI API is running!', 'status': 'active'})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        heart_rate = float(data['heartRate'])
        oxygen_level = float(data['oxygenLevel'])
        temperature = float(data['temperature'])
        blood_pressure = float(data['bloodPressure'])
        input_data = [[heart_rate, oxygen_level, temperature, blood_pressure]]
        prediction = model.predict(input_data)
        score = model.score_samples(input_data)[0]
        status = 'Normal' if prediction[0] == 1 else 'Abnormal'

        # Risk level is now tied to status so they never contradict
        if status == 'Normal':
            risk = 'Low'
        else:
            risk = 'Medium' if score > -0.35 else 'High'

        return jsonify({'status': status, 'risk': risk, 'score': float(score),
            'message': 'All vitals normal!' if status == 'Normal' else 'Abnormal vitals! Consult doctor!'})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 5000))
    print("Starting SmartCare AI API...")
    app.run(host='0.0.0.0', port=port, debug=False)