from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pickle
import numpy as np
import os

app = Flask(__name__, static_folder='.')
CORS(app)  # Allow all origins (needed for local HTML file access)

# ── Load Model ──────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.pkl')
try:
    model = pickle.load(open(MODEL_PATH, 'rb'))
    print(f"✅  Model loaded successfully from {MODEL_PATH}")
except FileNotFoundError:
    print(f"❌  model.pkl not found at {MODEL_PATH}. Please train and save the model first.")
    model = None


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def home():
    """Serve the frontend HTML file."""
    return send_from_directory('.', 'index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Accept JSON with 8 clinical features and return diabetes risk probability."""

    if model is None:
        return jsonify({'error': 'Model not loaded. Ensure model.pkl exists.'}), 500

    data = request.get_json(force=True)

    # Validate required fields
    required_fields = [
        'Pregnancies', 'Glucose', 'BloodPressure',
        'SkinThickness', 'Insulin', 'BMI',
        'DiabetesPedigreeFunction', 'Age'
    ]
    missing = [f for f in required_fields if f not in data]
    if missing:
        return jsonify({'error': f'Missing fields: {missing}'}), 400

    try:
        features = np.array([[
            float(data['Pregnancies']),
            float(data['Glucose']),
            float(data['BloodPressure']),
            float(data['SkinThickness']),
            float(data['Insulin']),
            float(data['BMI']),
            float(data['DiabetesPedigreeFunction']),
            float(data['Age'])
        ]])
    except (ValueError, TypeError) as e:
        return jsonify({'error': f'Invalid input value: {str(e)}'}), 400

    # Predict
    probability = model.predict_proba(features)[0][1]
    prediction  = int(model.predict(features)[0])

    return jsonify({
        'risk_probability': float(probability),
        'prediction': prediction,           # 0 = no diabetes, 1 = diabetes
        'risk_percent': round(float(probability) * 100, 2)
    })


@app.route('/health', methods=['GET'])
def health():
    """Simple health-check endpoint."""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None
    })


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("🚀  DiabetesScan API starting on http://127.0.0.1:5000")
    print("   Open http://127.0.0.1:5000 in your browser.")
    app.run(debug=True, port=5000)