# ChurnLens — Customer Churn Analytics, Q&A & ML Prediction

An interactive web application built with **FastAPI**, **scikit-learn**, **pandas**, and vanilla **HTML/CSS/JS** for analyzing the customer churn datasets in [`dataset/`](dataset/), asking natural-language analytical questions, and predicting customer churn risk in real time.

---

## Features

- **Overview & Analytics**: KPI cards, churn-rate breakdowns by Contract Length, Support Calls, Payment Delay, ML feature importances, and numeric summary statistics (Churned vs. Retained).
- **Ask Data (Natural-Language Q&A)**: Ask business questions (e.g., *"What is the churn rate for Monthly contracts with more than 5 support calls?"*) and receive structured answers, benchmarked **Analytical Reasoning**, charts, and data tables.
- **Predict Churn**: Enter a customer profile (or use High/Medium/Loyal presets) to get churn probability, risk level (`Low` / `Medium` / `High`), cohort-benchmarked risk drivers, and retention recommendations powered by a `HistGradientBoostingClassifier` (**93.59% accuracy**, **0.9535 ROC-AUC**).
- **Data Explorer**: Filter, search, sort, and paginate through all **505,206** combined customer records.

---

## Project Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── data_store.py      # CSV loading, caching, segment analytics & explorer queries
│   ├── main.py            # FastAPI app, API routes & static file serving
│   ├── ml_engine.py       # HistGradientBoostingClassifier training, metrics & predictions
│   └── qa_engine.py       # Natural-language Q&A parser & benchmarked reasoning engine
├── dataset/
│   ├── customer_churn_dataset-training-master.csv
│   └── customer_churn_dataset-testing-master.csv
├── model/
│   └── churn_model.joblib # Cached trained ML model & evaluation metrics
├── static/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── requirements.txt
└── vercel.json
```

---

## Run Locally

### Prerequisites

- **Python 3.10+** (tested on Python 3.12)

### 1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows (PowerShell/CMD)
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Start the FastAPI server

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 4. Open in your browser

Visit **[http://127.0.0.1:8000](http://127.0.0.1:8000)**.

> On first startup, if `model/churn_model.joblib` does not exist, the app trains the `HistGradientBoostingClassifier` on a stratified 80/20 split of the dataset and caches it in `model/churn_model.joblib` for fast subsequent startups.

---

## Deploy Live on Vercel

This repository includes a [`vercel.json`](vercel.json) configuration that routes all requests to the FastAPI ASGI entrypoint (`app/main.py`).

### Option A: Deploy via Vercel CLI

1. **Install the Vercel CLI** (requires Node.js):
   ```bash
   npm install -g vercel
   ```

2. **Log in to Vercel**:
   ```bash
   vercel login
   ```

3. **Deploy to preview / production**:
   ```bash
   vercel          # Preview deployment
   vercel --prod   # Production deployment
   ```

### Option B: Deploy via GitHub + Vercel Dashboard

1. Push this project to a GitHub repository.
2. Go to [vercel.com/new](https://vercel.com/new) and import your repository.
3. Leave the framework preset as **Other** (Vercel automatically detects `requirements.txt` and `vercel.json`).
4. Click **Deploy**.

### Important Notes for Vercel Serverless

- **250 MB Serverless Function Limit:** Vercel's Python serverless functions have an unzipped bundle size limit (250 MB). Because `scikit-learn`, `scipy`, `pandas`, `numpy`, and the ~26.7 MB CSV files in `dataset/` are large, a standard serverless deployment may exceed this limit depending on your Vercel plan/runtime.
- **If you hit the bundle size limit on Vercel:**
  1. Pre-train `model/churn_model.joblib` locally and exclude `customer_churn_dataset-training-master.csv` (23.4 MB) via `.vercelignore` if you only need inference + the smaller test dataset, **or**
  2. Host the FastAPI backend on a container/VM platform with no 250 MB bundle cap (such as **Render**, **Railway**, or **Google Cloud Run**) and point your Vercel frontend or domain to it.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/overview` | Dataset KPIs, segment breakdowns, model metrics & suggested questions |
| `GET` | `/api/explore` | Filterable, sortable, paginated dataset rows |
| `POST` | `/api/ask` | Natural-language Q&A with analytical reasoning, charts & tables |
| `POST` | `/api/predict` | Single-customer churn probability, risk drivers & recommendations |

