"""
app.py
------
A small Flask API that serves the trained spam classifier.

Endpoints:
- GET  /            -> health check
- POST /predict      -> takes JSON {"text": "some message"} and returns
                         {"text": ..., "prediction": "spam"/"ham", "confidence": 0.93}

Run locally with: python app.py
Then test with:
    curl -X POST http://localhost:5000/predict \
         -H "Content-Type: application/json" \
         -d '{"text": "You won a free prize, click now!"}'
"""

import pickle
from flask import Flask, request, jsonify

app = Flask(__name__)

# Load the trained model once at startup (not on every request -- keeps it fast)
with open("model.pkl", "rb") as f:
    model = pickle.load(f)


@app.route("/", methods=["GET"])
def health_check():
    return jsonify({"status": "ok", "message": "Spam classifier API is running"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)

    if not data or "text" not in data:
        return jsonify({"error": "Please provide a 'text' field in JSON body"}), 400

    text = data["text"]

    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "'text' must be a non-empty string"}), 400

    # Predict class (spam/ham)
    prediction = model.predict([text])[0]

    # Predict probability/confidence for the predicted class
    probabilities = model.predict_proba([text])[0]
    classes = model.classes_
    confidence = max(probabilities)

    return jsonify({
        "text": text,
        "prediction": prediction,
        "confidence": round(float(confidence), 3)
    })


if __name__ == "__main__":
    # host=0.0.0.0 so it's reachable from outside the Docker container
    app.run(host="0.0.0.0", port=5000, debug=True)
