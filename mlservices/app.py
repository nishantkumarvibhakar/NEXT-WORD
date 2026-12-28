"""Ultra-fast pure-NumPy Flask inference API for NextWord v2 Hybrid Ensemble."""

import json
import os
import pickle

import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS

from numpy_engine import BOS_ID, OOV_ID, InterpolatedKN, NumPyTiedRNN, clean_text

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
V2_DIR = os.path.join(BASE_DIR, "model_v2")


def _softmax_valid(row: np.ndarray) -> np.ndarray:
    r = row.astype(np.float32, copy=True)
    r[:3] = -1e9  # suppress <PAD>, <OOV>, <BOS>
    r -= r.max()
    e = np.exp(r)
    return e / e.sum()


def _load_v2_numpy():
    meta_path = os.path.join(V2_DIR, "model_meta.json")
    vocab_path = os.path.join(V2_DIR, "vocab.json")
    kn_path = os.path.join(V2_DIR, "kn_ngram.pkl")
    npz_path = os.path.join(V2_DIR, "weights_numpy.npz")

    if not all(os.path.exists(p) for p in [meta_path, vocab_path, kn_path, npz_path]):
        raise RuntimeError(
            "NextWord v2 NumPy artifacts not found in mlservices/model_v2/. "
            "Run `python train_model.py && python export_numpy.py`."
        )

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(vocab_path, "r", encoding="utf-8") as f:
        word_to_id = json.load(f)["word_to_id"]
    with open(kn_path, "rb") as f:
        kn_model = InterpolatedKN.from_dict(pickle.load(f))

    npz = np.load(npz_path)
    lstm_model = NumPyTiedRNN.from_npz(npz, "lstm", "lstm")
    gru_model = NumPyTiedRNN.from_npz(npz, "gru", "gru")

    id_to_word = {int(i): w for w, i in word_to_id.items()}
    return {
        "mode": "v2-numpy",
        "meta": meta,
        "word_to_id": word_to_id,
        "id_to_word": id_to_word,
        "vocab_size": meta["vocab_size"],
        "seq_len": meta["seq_len"],
        "weights": meta["weights"],
        "kn_model": kn_model,
        "lstm": lstm_model,
        "gru": gru_model,
    }


ENGINE = _load_v2_numpy()
print(f"Loaded NextWord engine: {ENGINE['mode']} (vocab={ENGINE['vocab_size']})", flush=True)


def predict_top_k(text: str, top_k: int = 5):
    cleaned = clean_text(text)
    w2i = ENGINE["word_to_id"]
    id2w = ENGINE["id_to_word"]
    seq_len = ENGINE["seq_len"]
    vocab_size = ENGINE["vocab_size"]
    weights = ENGINE["weights"]

    words = cleaned.split()
    toks = [BOS_ID] + [w2i.get(w, OOV_ID) for w in words]
    ctx = toks[-seq_len:]

    p_lstm = _softmax_valid(ENGINE["lstm"].predict_last_logits(ctx))
    p_gru = _softmax_valid(ENGINE["gru"].predict_last_logits(ctx))
    p_kn = ENGINE["kn_model"].prob_vec(toks, vocab_size)

    probs = (
        weights["lstm"] * p_lstm
        + weights["gru"] * p_gru
        + weights["kn4"] * p_kn
    )
    probs[:3] = 0.0

    top_indices = np.argsort(probs)[::-1][:top_k]
    return [
        {"word": id2w[int(idx)], "confidence": round(float(probs[idx]), 4)}
        for idx in top_indices
        if int(idx) >= 3 and id2w.get(int(idx))
    ]


@app.route("/health", methods=["GET"])
@app.route("/api/health", methods=["GET"])
def health():
    meta = ENGINE["meta"]
    return jsonify({
        "status": "ok",
        "mode": ENGINE["mode"],
        "model_name": meta["model_name"],
        "vocab_size": meta["vocab_size"],
        "seq_len": meta["seq_len"],
        "validation_metrics": meta["validation_metrics_90_10"]["hybrid_ensemble"],
    })


@app.route("/predict", methods=["POST"])
@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "Text is required"}), 400

    top_predictions = predict_top_k(text, top_k=5)
    predicted_word = top_predictions[0]["word"] if top_predictions else ""

    return jsonify({
        "input": text,
        "predicted_word": predicted_word,
        "top_predictions": top_predictions,
    })


if __name__ == "__main__":
    app.run(port=5000, debug=False)
