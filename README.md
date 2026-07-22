# Spam Message Classifier API

A small end-to-end machine learning project: a text classifier that detects
spam vs. legitimate ("ham") messages, served through a REST API, and
containerized with Docker.

Built as a learning project to demonstrate the full pipeline from
**model training → API deployment → containerization** — the kind of
workflow used to integrate ML models into larger business systems (e.g. an ERP
flagging suspicious messages, or a support system auto-triaging tickets).

## How it works

1. **`train_model.py`** — trains a text classification model using:
   - **TF-IDF Vectorizer**: converts raw text into numerical features based on word importance
   - **Multinomial Naive Bayes**: a fast, well-suited algorithm for text classification problems
   - The trained pipeline (vectorizer + model) is saved to `model.pkl`

2. **`app.py`** — a Flask REST API that loads `model.pkl` and exposes:
   - `GET /` — health check
   - `POST /predict` — accepts a message, returns whether it's spam or ham + confidence score

3. **`Dockerfile`** — containerizes the whole app so it can run identically on any machine,
   which is how you'd typically deploy a model into a production or staging environment.

## Project structure

```
text-classifier-project/
├── train_model.py      # Trains and saves the ML model
├── app.py               # Flask API that serves predictions
├── requirements.txt     # Python dependencies
├── Dockerfile           # Container definition
└── README.md
```

## Running locally (without Docker)

```bash
pip install -r requirements.txt
python train_model.py      # trains the model, creates model.pkl
python app.py               # starts the API on http://localhost:5000
```

Test it:
```bash
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "Congratulations! You have won a free prize, click now!"}'
```

Expected response:
```json
{
  "text": "Congratulations! You have won a free prize, click now!",
  "prediction": "spam",
  "confidence": 0.785
}
```

## Running with Docker

Build the image:
```bash
docker build -t spam-classifier .
```

Run the container:
```bash
docker run -p 5000:5000 spam-classifier
```

The API is now available at `http://localhost:5000`, running inside an isolated container —
same behavior on any machine that has Docker installed, no need to manually install Python
dependencies on the host.

## What this project demonstrates

- Building a basic supervised ML pipeline with Scikit-learn (TF-IDF + Naive Bayes)
- Wrapping a trained model in a REST API so other systems/services can consume it
- Containerizing an ML application with Docker for consistent, portable deployment
- Basic input validation and error handling in an API

## Possible next steps (not yet implemented)

- Train on a larger, real-world dataset (e.g. the public SMS Spam Collection dataset)
- Add a CI/CD pipeline (GitHub Actions) to auto-run tests and rebuild the Docker image on every push
- Deploy the container to a cloud service (AWS/Azure/GCP) behind a public endpoint
- Add model versioning and logging for monitoring predictions in production
