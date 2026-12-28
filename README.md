# NextWord — Search-Style Next Word Predictor

A search-engine inspired next word prediction web app powered by a hybrid **Tied-LSTM + Tied-GRU + Interpolated Kneser-Ney 4-gram** language model.

## Features
- **Search-Engine Omnibox UI** — centered wordmark, rounded search bar attached seamlessly to a live autocomplete dropdown, and light/dark mode.
- **Instant Predictions + Ghost Text** — debounced live suggestions as you type; press `Tab` or `→` to accept the inline ghost word and keep composing.
- **Top-5 Ranked Suggestions** — shows probability bars and confidence scores for each candidate word.
- **Auto-Extend (+3)** — chains sequential predictions to extend sentences automatically.
- **History, Undo & Copy** — stores your last 8 predictions in `localStorage`.
- **Upgraded v2 Hybrid ML Engine** — ~26× faster inference (`8.1 ms` avg locally) with clean text normalization, `<BOS>/<OOV>` tokens, weight-tied embeddings, and Kneser-Ney 4-gram interpolation.

## Architecture
- **`frontend/`** — React 19, Vite, Tailwind CSS v4, Lucide icons.
- **`backend/`** — Express proxy for local development (`:3000` → `:5000`).
- **`mlservices/`** — Flask API serving the v2 hybrid ensemble (`model_v2/`), with `model_utils.py` and `train_model.py`.
- **`vercel.json`** — Multi-service Vercel deployment (Vercel Services Beta) routing `/api/*` to the Flask ML service and `/*` to the Vite SPA.

## Model Evaluation (90/10 unseen quotes split)

| Model | Perplexity (↓) | Top-1 (all) | Top-5 (all) | Top-1 (in-vocab) | Top-5 (in-vocab) |
|---|---:|---:|---:|---:|---:|
| Mini-GPT (`d=128, L=2, H=4`) | `213.49` | `11.83%` | `26.51%` | `12.92%` | `28.97%` |
| Tied-LSTM (`d=128, u=192`) | `193.05` | `11.78%` | `27.51%` | `12.88%` | `30.06%` |
| Tied-GRU (`d=128, u=192`) | `191.76` | `12.26%` | `28.18%` | `13.40%` | `30.79%` |
| Kneser-Ney 4-gram | `224.57` | `12.84%` | `28.15%` | `14.03%` | `30.76%` |
| **Hybrid Ensemble (`0.35 / 0.35 / 0.30`)** | **`154.98`** | **`13.95%`** | **`30.73%`** | **`15.24%`** | **`33.59%`** |

## Local Development

```bash
# Terminal 1 — Flask ML service (:5000)
cd mlservices
pip install -r requirements.txt
python app.py

# Terminal 2 — Express backend (:3000)
cd backend
npm install
npm start

# Terminal 3 — Vite frontend (:5173)
cd frontend
npm install
npm run dev
```

## Retraining

```bash
cd mlservices
python train_model.py
```

This runs the 90/10 held-out validation pass, retrains the final ensemble on 100% of cleaned quotes, and writes updated artifacts to `mlservices/model_v2/`.
