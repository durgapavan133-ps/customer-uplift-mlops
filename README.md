# Customer Uplift Modeling & ML API

Estimates the incremental effect of randomized treatment with S-, T- and X-learners. This is a fresh educational implementation, **not** the original Criteo project from the resume. Default results use seeded synthetic data.

## Architecture

```mermaid
flowchart LR
    Client --> API[FastAPI]
    API --> Logic[Domain logic]
    Logic --> Data[Model or persistent storage]
```

## Features and examples

- Train and compare S/T/X learners on a held-out sample.
- Compute normalized Qini area and uplift at 20%.
- Predict estimated treatment effect through a typed REST API.
- Re-run with a locally obtained Criteo-style dataset via `python app.py --csv path/to/data.csv` (numeric f0..fN, treatment, conversion).
- Optional MLflow logging: `pip install mlflow`, then `python track.py`.

```bash
python app.py
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"features":[0,1,0,1,0],"learner":"T"}'
```

`GET /metrics` returns held-out synthetic metrics. Assumes randomized treatment, no interference and overlap; this cannot establish causal validity on observational data. MLflow is optional, not a hosted tracking server. The API serves the five-feature synthetic demo, not the optional Criteo model.

## Setup

Python 3.11 or 3.12 recommended.

```bash
python -m venv .venv
# Activate the environment (Windows: .venv\Scripts\activate; macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for interactive API requests.

## Automated tests

```bash
python -m unittest discover -v
```

## Docker

```bash
docker build -t customer-uplift-mlops .
docker run --rm -p 127.0.0.1:8000:8000 customer-uplift-mlops
```

Local educational project; do not deploy publicly without authentication, access controls and security review. The code was AI-assisted; review, modify and understand it before representing it as your own work.
