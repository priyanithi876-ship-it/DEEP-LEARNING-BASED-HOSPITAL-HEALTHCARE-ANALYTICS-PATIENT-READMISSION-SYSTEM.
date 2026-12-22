
from flask import Flask, request, jsonify
import os
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

# Load saved model files
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR,"MAIN PROJECT", "models")

model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "best_readmission_ann.keras")
)

preprocessor = joblib.load(
    os.path.join(MODEL_DIR, "preprocessor.pkl")
)

label_encoder = joblib.load(
    os.path.join(MODEL_DIR, "label_encoder.pkl")
)

EXPECTED_FEATURES = list(preprocessor.feature_names_in_)

# Create Flask application
app = Flask(__name__)

# Home route
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Hospital Patient Readmission Prediction API",
        "project": "Deep Learning-Based Hospital Healthcare Analytics and Patient Readmission Prediction System",
        "status": "Application is running"
    })

# Health route
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "API is running"
    })

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        if not data or not isinstance(data.get("features"), dict):
            return jsonify({
                "error": "Provide patient features as a JSON object."
            }), 400

        patient_data = data["features"]

        missing = [
            col for col in EXPECTED_FEATURES
            if col not in patient_data
        ]

        extra = [
            col for col in patient_data
            if col not in EXPECTED_FEATURES
        ]

        if missing:
            return jsonify({
                "error": "Missing input features",
                "missing_features": missing
            }), 400

        if extra:
            return jsonify({
                "error": "Unexpected input features",
                "extra_features": extra
            }), 400

        input_df = pd.DataFrame(
            [[patient_data[col] for col in EXPECTED_FEATURES]],
            columns=EXPECTED_FEATURES
        )

        processed_data = preprocessor.transform(input_df)

        if hasattr(processed_data, "toarray"):
            processed_data = processed_data.toarray()

        processed_data = np.asarray(
            processed_data, dtype=np.float32
        )

        probabilities = model.predict(
            processed_data, verbose=0
        )[0]

        predicted_class = int(np.argmax(probabilities))

        predicted_label = label_encoder.inverse_transform(
            np.array([predicted_class])
        )[0]

        return jsonify({
            "predicted_readmission_category": str(predicted_label),
            "class_probabilities": {
                str(label_encoder.classes_[i]): float(probabilities[i])
                for i in range(len(probabilities))
            },
            "notice": "Academic prediction only; not a medical diagnosis."
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
