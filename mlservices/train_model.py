"""Train and evaluate the upgraded NextWord v2 hybrid ensemble (Tied-LSTM + Tied-GRU + KN-4)."""

import collections
import json
import math
import os
import pickle
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from model_utils import (
    BOS_ID,
    DEFAULT_SEQ_LEN,
    OOV_ID,
    PAD_ID,
    InterpolatedKN,
    build_tied_rnn,
    clean_text,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "qoute_dataset.csv")
OUT_DIR = os.path.join(BASE_DIR, "model_v2")

SEQ_LEN = DEFAULT_SEQ_LEN
BATCH_SIZE = 128
EMBED_DIM = 128
RNN_UNITS = 192
MIN_FREQ = 2
ENSEMBLE_WEIGHTS = {"lstm": 0.35, "gru": 0.35, "kn4": 0.30}


def load_clean_quotes(path: str):
    df = pd.read_csv(path)
    quotes, seen = [], set()
    for raw in df["quote"].dropna().tolist():
        q = clean_text(raw)
        if len(q.split()) < 3 or q in seen:
            continue
        seen.add(q)
        quotes.append(q)
    return quotes


def build_vocab(quote_list, min_freq: int = MIN_FREQ):
    counts = collections.Counter(w for q in quote_list for w in q.split())
    words = [w for w, c in counts.most_common() if c >= min_freq]
    word_to_id = {"<PAD>": PAD_ID, "<OOV>": OOV_ID, "<BOS>": BOS_ID}
    for i, w in enumerate(words, start=3):
        word_to_id[w] = i
    return word_to_id


def make_chunks(quote_list, word_to_id, seq_len=SEQ_LEN, stride=12):
    xs, ys = [], []
    for q in quote_list:
        ids = [BOS_ID] + [word_to_id.get(w, OOV_ID) for w in q.split()]
        if len(ids) <= seq_len + 1:
            pad = seq_len - (len(ids) - 1)
            xs.append(ids[:-1] + [PAD_ID] * pad)
            ys.append(ids[1:] + [PAD_ID] * pad)
        else:
            for start in range(0, len(ids) - 1, stride):
                end = min(len(ids), start + seq_len + 1)
                sub = ids[start:end]
                if len(sub) < 2:
                    break
                pad = seq_len - (len(sub) - 1)
                xs.append(sub[:-1] + [PAD_ID] * pad)
                ys.append(sub[1:] + [PAD_ID] * pad)
                if end == len(ids):
                    break
    return np.array(xs, dtype=np.int32), np.array(ys, dtype=np.int32)


def build_eval_windows(seqs, seq_len=SEQ_LEN):
    xs, ys, ms, kn_ctxs = [], [], [], []
    for q_ids in seqs:
        ids = [BOS_ID] + q_ids
        for start in range(0, len(ids) - 1, seq_len):
            end = min(len(ids), start + seq_len + 1)
            if start == 0:
                ctx = ids[0 : end - 1]
                tgt = ids[1:end]
                msk = [0] + [1] * (len(tgt) - 1)
                abs_pos = list(range(0, len(ctx)))
            else:
                ov = min(12, start)
                ctx = ids[start - ov : end - 1]
                tgt = ids[start - ov + 1 : end]
                msk = [0] * (ov - 1) + [1] * (end - start)
                abs_pos = list(range(start - ov, end - 1))
                if len(ctx) > seq_len:
                    trim = len(ctx) - seq_len
                    ctx, tgt, msk, abs_pos = ctx[trim:], tgt[trim:], msk[trim:], abs_pos[trim:]
            pad = seq_len - len(ctx)
            xs.append(ctx + [PAD_ID] * pad)
            ys.append(tgt + [PAD_ID] * pad)
            ms.append(msk + [0] * pad)
            for pos_i, flag in zip(abs_pos, msk):
                if flag:
                    kn_ctxs.append(ids[: pos_i + 1])
    return (
        np.array(xs, dtype=np.int32),
        np.array(ys, dtype=np.int32),
        np.array(ms, dtype=np.bool_),
        kn_ctxs,
    )


def score_probs(probs, y_true):
    in_vocab = y_true >= 3
    total = len(y_true)
    top5 = np.argpartition(probs, -5, axis=1)[:, -5:]
    t5v = np.take_along_axis(probs, top5, axis=1)
    top1 = top5[np.arange(total), np.argmax(t5v, axis=1)]
    c1 = int(np.sum((top1 == y_true) & in_vocab))
    c5 = int(np.sum(np.any(top5 == y_true[:, None], axis=1) & in_vocab))
    pt = np.clip(probs[in_vocab, y_true[in_vocab]], 1e-12, 1.0)
    ppl = math.exp(float(-np.mean(np.log(pt))))
    return {
        "ppl_invocab": round(ppl, 2),
        "top1_all": round(c1 / total, 4),
        "top5_all": round(c5 / total, 4),
        "top1_invocab": round(c1 / int(in_vocab.sum()), 4),
        "top5_invocab": round(c5 / int(in_vocab.sum()), 4),
        "total_tokens": int(total),
        "invocab_tokens": int(in_vocab.sum()),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    quotes = load_clean_quotes(DATA_PATH)
    print(f"Loaded {len(quotes)} unique cleaned quotes.", flush=True)

    # ---- Stage 1: Honest 90/10 held-out quote evaluation ----
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(quotes))
    split_idx = int(len(quotes) * 0.90)
    train_quotes = [quotes[i] for i in perm[:split_idx]]
    val_quotes = [quotes[i] for i in perm[split_idx:]]

    val_w2i = build_vocab(train_quotes, min_freq=MIN_FREQ)
    val_vocab_size = len(val_w2i)
    X_tr, y_tr = make_chunks(train_quotes, val_w2i, stride=12)
    X_va, y_va = make_chunks(val_quotes, val_w2i, stride=SEQ_LEN)
    w_tr = (y_tr >= 3).astype(np.float32)
    w_va = (y_va >= 3).astype(np.float32)

    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    def fit_val(kind, seed):
        tf.keras.utils.set_random_seed(seed)
        m = build_tied_rnn(kind, val_vocab_size, SEQ_LEN, EMBED_DIM, RNN_UNITS)
        opt = keras.optimizers.AdamW(learning_rate=3e-3, weight_decay=3e-2, clipnorm=1.0)
        m.compile(optimizer=opt, loss=loss_fn)
        cbs = [
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=2e-4, verbose=0),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=0),
        ]
        t0 = time.perf_counter()
        hist = m.fit(
            X_tr, y_tr,
            sample_weight=w_tr,
            validation_data=(X_va, y_va, w_va),
            epochs=25,
            batch_size=BATCH_SIZE,
            callbacks=cbs,
            verbose=0,
        )
        best_ep = int(np.argmin(hist.history["val_loss"])) + 1
        print(f"  [Val] {kind.upper()} best_ep={best_ep}/{len(hist.history['val_loss'])} ({time.perf_counter() - t0:.1f}s)", flush=True)
        return m, best_ep

    print("\nStage 1: Evaluating architecture on 90/10 held-out quotes...", flush=True)
    val_lstm, lstm_best_ep = fit_val("lstm", seed=42)
    val_gru, gru_best_ep = fit_val("gru", seed=123)

    val_train_seqs = [[val_w2i.get(w, OOV_ID) for w in q.split()] for q in train_quotes]
    val_seqs = [[val_w2i.get(w, OOV_ID) for w in q.split()] for q in val_quotes]
    val_kn = InterpolatedKN(order=4, discount=0.75)
    val_kn.fit(val_train_seqs)

    Xe, ye, me, kn_ctxs = build_eval_windows(val_seqs, SEQ_LEN)

    def flat_softmax(model):
        lg = model.predict(Xe, batch_size=128, verbose=0)
        lg[:, :, :3] = -1e9
        flat = lg[me]
        mx = flat.max(axis=1, keepdims=True)
        e = np.exp(flat - mx)
        return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)

    p_lstm = flat_softmax(val_lstm)
    p_gru = flat_softmax(val_gru)
    p_kn = np.stack([val_kn.prob_vec(c, val_vocab_size) for c in kn_ctxs], axis=0)
    y_true = ye[me]

    w_l, w_g, w_k = ENSEMBLE_WEIGHTS["lstm"], ENSEMBLE_WEIGHTS["gru"], ENSEMBLE_WEIGHTS["kn4"]
    metrics_lstm = score_probs(p_lstm, y_true)
    metrics_gru = score_probs(p_gru, y_true)
    metrics_kn = score_probs(p_kn, y_true)
    metrics_hyb = score_probs(w_l * p_lstm + w_g * p_gru + w_k * p_kn, y_true)

    print("\nHonest Held-Out Validation Metrics:")
    for label, m in [
        ("Tied-LSTM", metrics_lstm),
        ("Tied-GRU", metrics_gru),
        ("Kneser-Ney 4-gram", metrics_kn),
        ("Hybrid Ensemble", metrics_hyb),
    ]:
        print(
            f"  {label:20s} | PPL={m['ppl_invocab']:6.2f} | "
            f"Top1={m['top1_all']*100:5.2f}% | Top5={m['top5_all']*100:5.2f}% | "
            f"Top1(inv)={m['top1_invocab']*100:5.2f}% | Top5(inv)={m['top5_invocab']*100:5.2f}%",
            flush=True,
        )

    # ---- Stage 2: Final production models on 100% of cleaned quotes ----
    print("\nStage 2: Training final production ensemble on 100% of cleaned quotes...", flush=True)
    full_w2i = build_vocab(quotes, min_freq=MIN_FREQ)
    full_id2w = {i: w for w, i in full_w2i.items()}
    full_vocab_size = len(full_w2i)
    X_full, y_full = make_chunks(quotes, full_w2i, stride=10)
    w_full = (y_full >= 3).astype(np.float32)

    def fit_full(kind, seed, target_epochs):
        tf.keras.utils.set_random_seed(seed)
        m = build_tied_rnn(kind, full_vocab_size, SEQ_LEN, EMBED_DIM, RNN_UNITS)
        # Cosine decay matching optimal epoch count from held-out validation
        epochs = max(6, target_epochs + 2)
        steps_per_epoch = math.ceil(len(X_full) / BATCH_SIZE)
        lr_schedule = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=3e-3,
            decay_steps=epochs * steps_per_epoch,
            alpha=0.1,
        )
        opt = keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=3e-2, clipnorm=1.0)
        m.compile(optimizer=opt, loss=loss_fn)
        t0 = time.perf_counter()
        m.fit(
            X_full, y_full,
            sample_weight=w_full,
            epochs=epochs,
            batch_size=BATCH_SIZE,
            verbose=0,
        )
        print(f"  [Full] {kind.upper()} trained {epochs} epochs on {len(X_full)} chunks ({time.perf_counter() - t0:.1f}s)", flush=True)
        return m, epochs

    full_lstm, lstm_epochs = fit_full("lstm", seed=42, target_epochs=lstm_best_ep)
    full_gru, gru_epochs = fit_full("gru", seed=123, target_epochs=gru_best_ep)

    full_seqs = [[full_w2i.get(w, OOV_ID) for w in q.split()] for q in quotes]
    full_kn = InterpolatedKN(order=4, discount=0.75)
    full_kn.fit(full_seqs)

    # Save weights & artifacts
    full_lstm.save_weights(os.path.join(OUT_DIR, "tied_lstm.weights.h5"))
    full_gru.save_weights(os.path.join(OUT_DIR, "tied_gru.weights.h5"))
    with open(os.path.join(OUT_DIR, "kn_ngram.pkl"), "wb") as f:
        pickle.dump(full_kn.to_dict(), f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(os.path.join(OUT_DIR, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({"word_to_id": full_w2i}, f, ensure_ascii=False)

    meta = {
        "model_name": "NextWord v2 Hybrid (Tied-LSTM + Tied-GRU + Kneser-Ney 4-gram)",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "quotes_count": len(quotes),
        "vocab_size": full_vocab_size,
        "min_freq": MIN_FREQ,
        "seq_len": SEQ_LEN,
        "embed_dim": EMBED_DIM,
        "rnn_units": RNN_UNITS,
        "epochs": {"lstm": lstm_epochs, "gru": gru_epochs},
        "weights": ENSEMBLE_WEIGHTS,
        "validation_metrics_90_10": {
            "tied_lstm": metrics_lstm,
            "tied_gru": metrics_gru,
            "kneser_ney_4gram": metrics_kn,
            "hybrid_ensemble": metrics_hyb,
        },
    }
    with open(os.path.join(OUT_DIR, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved all v2 artifacts to: {OUT_DIR}", flush=True)

    # Smoke-test predictions on the final production ensemble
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
    print("\nFinal Ensemble Sample Predictions:")
    for p in prompts:
        toks = [BOS_ID] + [full_w2i.get(w, OOV_ID) for w in clean_text(p).split()]
        ctx = toks[-SEQ_LEN:]
        pos = len(ctx) - 1
        inp = np.array([ctx + [PAD_ID] * (SEQ_LEN - len(ctx))], dtype=np.int32)

        def prob_one(m):
            r = m(inp, training=False).numpy()[0, pos]
            r[:3] = -1e9
            r -= r.max()
            e = np.exp(r)
            return e / e.sum()

        pr = (
            w_l * prob_one(full_lstm)
            + w_g * prob_one(full_gru)
            + w_k * full_kn.prob_vec(toks, full_vocab_size)
        )
        top3 = np.argsort(pr)[::-1][:3]
        print(f"  {p!r} -> {[(full_id2w[int(i)], round(float(pr[i]), 3)) for i in top3]}")


if __name__ == "__main__":
    main()
