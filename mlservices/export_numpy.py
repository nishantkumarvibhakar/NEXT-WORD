"""Export trained NextWord v2 TF/Keras weights to a pure-NumPy .npz bundle and verify exact parity."""

import json
import os
import pickle
import numpy as np
import tensorflow as tf

from model_utils import BOS_ID, OOV_ID, InterpolatedKN, build_tied_rnn, clean_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
V2_DIR = os.path.join(BASE_DIR, "model_v2")


def export_and_verify():
    with open(os.path.join(V2_DIR, "model_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(V2_DIR, "vocab.json"), "r", encoding="utf-8") as f:
        word_to_id = json.load(f)["word_to_id"]
    with open(os.path.join(V2_DIR, "kn_ngram.pkl"), "rb") as f:
        kn_model = InterpolatedKN.from_dict(pickle.load(f))

    seq_len = meta["seq_len"]
    vocab_size = meta["vocab_size"]
    embed_dim = meta["embed_dim"]
    rnn_units = meta["rnn_units"]

    lstm_model = build_tied_rnn("lstm", vocab_size, seq_len, embed_dim, rnn_units)
    lstm_model.load_weights(os.path.join(V2_DIR, "tied_lstm.weights.h5"))

    gru_model = build_tied_rnn("gru", vocab_size, seq_len, embed_dim, rnn_units)
    gru_model.load_weights(os.path.join(V2_DIR, "tied_gru.weights.h5"))

    def extract(model, prefix):
        out = {}
        out[f"{prefix}_emb"] = model.get_layer("tok_emb").get_weights()[0].astype(np.float32)
        rnn_w = model.get_layer("rnn").get_weights()
        out[f"{prefix}_rnn_k"] = rnn_w[0].astype(np.float32)
        out[f"{prefix}_rnn_rk"] = rnn_w[1].astype(np.float32)
        out[f"{prefix}_rnn_b"] = rnn_w[2].astype(np.float32)
        ln1 = model.get_layer("ln_rnn")
        out[f"{prefix}_ln1_g"] = ln1.get_weights()[0].astype(np.float32)
        out[f"{prefix}_ln1_b"] = ln1.get_weights()[1].astype(np.float32)
        out[f"{prefix}_ln1_eps"] = np.array([ln1.epsilon], dtype=np.float32)
        proj = model.get_layer("proj").get_weights()
        out[f"{prefix}_proj_k"] = proj[0].astype(np.float32)
        out[f"{prefix}_proj_b"] = proj[1].astype(np.float32)
        ln2 = model.get_layer("ln_proj")
        out[f"{prefix}_ln2_g"] = ln2.get_weights()[0].astype(np.float32)
        out[f"{prefix}_ln2_b"] = ln2.get_weights()[1].astype(np.float32)
        out[f"{prefix}_ln2_eps"] = np.array([ln2.epsilon], dtype=np.float32)
        out[f"{prefix}_out_b"] = model.get_layer("tied_logits").get_weights()[0].astype(np.float32)
        return out

    arrays = {}
    arrays.update(extract(lstm_model, "lstm"))
    arrays.update(extract(gru_model, "gru"))

    out_path = os.path.join(V2_DIR, "weights_numpy.npz")
    np.savez_compressed(out_path, **arrays)
    print(f"Saved {out_path} ({os.path.getsize(out_path) / (1024*1024):.2f} MB)")

    # Verify exact parity against TensorFlow using pure numpy_engine
    from numpy_engine import NumPyTiedRNN

    np_lstm = NumPyTiedRNN.from_npz(arrays, "lstm", "lstm")
    np_gru = NumPyTiedRNN.from_npz(arrays, "gru", "gru")

    prompts = [
        "the world as we have created",
        "it is our choices",
        "life is what happens",
        "try not to become a man",
        "imperfection is beauty",
        "i have not failed",
        "you can not",
        "love is a",
    ]
    max_diff_lstm = 0.0
    max_diff_gru = 0.0
    for p in prompts:
        toks = [BOS_ID] + [word_to_id.get(w, OOV_ID) for w in clean_text(p).split()]
        ctx = toks[-seq_len:]
        pos = len(ctx) - 1
        padded = np.zeros((1, seq_len), dtype=np.int32)
        padded[0, : len(ctx)] = ctx

        tf_l = lstm_model(padded, training=False).numpy()[0, pos]
        tf_g = gru_model(padded, training=False).numpy()[0, pos]
        my_l = np_lstm.predict_last_logits(ctx)
        my_g = np_gru.predict_last_logits(ctx)

        max_diff_lstm = max(max_diff_lstm, float(np.max(np.abs(tf_l - my_l))))
        max_diff_gru = max(max_diff_gru, float(np.max(np.abs(tf_g - my_g))))

    print(f"Max abs logit diff vs TF — LSTM: {max_diff_lstm:.6e}, GRU: {max_diff_gru:.6e}")
    assert max_diff_lstm < 1e-3, f"LSTM mismatch: {max_diff_lstm}"
    assert max_diff_gru < 1e-3, f"GRU mismatch: {max_diff_gru}"
    print("PARITY CHECK PASSED!")


if __name__ == "__main__":
    export_and_verify()
