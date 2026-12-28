import json
import os
import pickle

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_HOME", "/tmp/.keras")

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request
from flask_cors import CORS

from model_utils import (
    BOS_ID,
    OOV_ID,
    PAD_ID,
    InterpolatedKN,
    build_tied_rnn,
    clean_text,
)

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


def _load_v2():
    meta_path = os.path.join(V2_DIR, "model_meta.json")
    vocab_path = os.path.join(V2_DIR, "vocab.json")
    kn_path = os.path.join(V2_DIR, "kn_ngram.pkl")
    lstm_w = os.path.join(V2_DIR, "tied_lstm.weights.h5")
    gru_w = os.path.join(V2_DIR, "tied_gru.weights.h5")

    required = [meta_path, vocab_path, kn_path, lstm_w, gru_w]
    if not all(os.path.exists(p) for p in required):
        return None

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(vocab_path, "r", encoding="utf-8") as f:
        word_to_id = json.load(f)["word_to_id"]
    with open(kn_path, "rb") as f:
        kn_model = InterpolatedKN.from_dict(pickle.load(f))

    seq_len = meta["seq_len"]
    vocab_size = meta["vocab_size"]
    embed_dim = meta["embed_dim"]
    rnn_units = meta["rnn_units"]

    lstm_model = build_tied_rnn("lstm", vocab_size, seq_len, embed_dim, rnn_units)
    lstm_model.load_weights(lstm_w)

    gru_model = build_tied_rnn("gru", vocab_size, seq_len, embed_dim, rnn_units)
    gru_model.load_weights(gru_w)

    # Compile fast single-query inference graphs and warm them up once at startup
    @tf.function(reduce_retracing=True)
    def lstm_step(x):
        return lstm_model(x, training=False)

    @tf.function(reduce_retracing=True)
    def gru_step(x):
        return gru_model(x, training=False)

    dummy = tf.zeros((1, seq_len), dtype=tf.int32)
    _ = lstm_step(dummy)
    _ = gru_step(dummy)

    id_to_word = {int(i): w for w, i in word_to_id.items()}
    return {
        "mode": "v2",
        "meta": meta,
        "word_to_id": word_to_id,
        "id_to_word": id_to_word,
        "vocab_size": vocab_size,
        "seq_len": seq_len,
        "weights": meta["weights"],
        "kn_model": kn_model,
        "lstm_step": lstm_step,
        "gru_step": gru_step,
    }


def _load_legacy():
    from tensorflow.keras.models import load_model

    model = load_model(os.path.join(BASE_DIR, "lstm_model.h5"))
    with open(os.path.join(BASE_DIR, "tokenizer.pkl"), "rb") as f:
        tokenizer = pickle.load(f)
    with open(os.path.join(BASE_DIR, "max_len.pkl"), "rb") as f:
        max_len = pickle.load(f)

    index_to_word = {index: word for word, index in tokenizer.word_index.items()}
    return {
        "mode": "legacy",
        "model": model,
        "tokenizer": tokenizer,
        "index_to_word": index_to_word,
        "max_len": max_len,
    }


ENGINE = _load_v2() or _load_legacy()
print(f"Loaded NextWord engine mode: {ENGINE['mode']}", flush=True)


def predict_top_k(text: str, top_k: int = 5):
    if ENGINE["mode"] == "v2":
        cleaned = clean_text(text)
        w2i = ENGINE["word_to_id"]
        id2w = ENGINE["id_to_word"]
        seq_len = ENGINE["seq_len"]
        vocab_size = ENGINE["vocab_size"]
        weights = ENGINE["weights"]

        words = cleaned.split()
        toks = [BOS_ID] + [w2i.get(w, OOV_ID) for w in words]
        ctx = toks[-seq_len:]
        pos = len(ctx) - 1

        padded = np.zeros((1, seq_len), dtype=np.int32)
        padded[0, : len(ctx)] = ctx
        inp = tf.constant(padded, dtype=tf.int32)

        p_lstm = _softmax_valid(ENGINE["lstm_step"](inp).numpy()[0, pos])
        p_gru = _softmax_valid(ENGINE["gru_step"](inp).numpy()[0, pos])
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

    # Legacy fallback
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    sequence = ENGINE["tokenizer"].texts_to_sequences([text])[0]
    sequence = pad_sequences([sequence], maxlen=ENGINE["max_len"] - 1, padding="pre")
    probs = ENGINE["model"].predict(sequence, verbose=0)[0]
    top_indices = np.argsort(probs)[::-1][: top_k + 5]

    results = []
    for idx in top_indices:
        idx_int = int(idx)
        if idx_int == 0:
            continue
        word = ENGINE["index_to_word"].get(idx_int, "")
        if not word:
            continue
        results.append({"word": word, "confidence": round(float(probs[idx_int]), 4)})
        if len(results) >= top_k:
            break
    return results


@app.route("/health", methods=["GET"])
@app.route("/api/health", methods=["GET"])
def health():
    if ENGINE["mode"] == "v2":
        meta = ENGINE["meta"]
        return jsonify({
            "status": "ok",
            "mode": "v2",
            "model_name": meta["model_name"],
            "vocab_size": meta["vocab_size"],
            "seq_len": meta["seq_len"],
            "validation_metrics": meta["validation_metrics_90_10"]["hybrid_ensemble"],
        })
    return jsonify({"status": "ok", "mode": "legacy"})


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
