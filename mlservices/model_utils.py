"""Shared preprocessing, architecture, and Kneser-Ney helpers for NextWord v2."""

import collections
import re
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

PAD_ID = 0
OOV_ID = 1
BOS_ID = 2
DEFAULT_SEQ_LEN = 24


def clean_text(text: str) -> str:
    """Normalize smart quotes, dashes, and non-ASCII noise while keeping contractions."""
    s = str(text).lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = s.replace("\u201c", " ").replace("\u201d", " ")
    s = s.replace("\u2014", " ").replace("\u2013", " ").replace("\u2026", " ")
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    s = re.sub(r"(?<!\w)'|'(?!\w)", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


class TiedOutput(layers.Layer):
    """Output projection tied directly to the token Embedding matrix."""

    def __init__(self, embedding_layer, **kwargs):
        super().__init__(**kwargs)
        self.embedding_layer = embedding_layer

    def build(self, input_shape):
        self.bias = self.add_weight(
            name="bias",
            shape=(self.embedding_layer.input_dim,),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        return tf.matmul(x, self.embedding_layer.embeddings, transpose_b=True) + self.bias


def build_tied_rnn(
    kind: str,
    vocab_size: int,
    seq_len: int = DEFAULT_SEQ_LEN,
    embed_dim: int = 128,
    units: int = 192,
    emb_drop: float = 0.35,
    rnn_drop: float = 0.20,
    out_drop: float = 0.35,
) -> keras.Model:
    """Build a weight-tied causal LSTM or GRU language model."""
    if kind not in ("lstm", "gru"):
        raise ValueError(f"Unsupported RNN kind: {kind}")

    inp = layers.Input(shape=(seq_len,), dtype=tf.int32, name="token_ids")
    emb = layers.Embedding(vocab_size, embed_dim, name="tok_emb")
    x = emb(inp)
    x = layers.SpatialDropout1D(emb_drop)(x)

    if kind == "lstm":
        x = layers.LSTM(units, return_sequences=True, dropout=rnn_drop, name="rnn")(x)
    else:
        x = layers.GRU(units, return_sequences=True, dropout=rnn_drop, name="rnn")(x)

    x = layers.LayerNormalization(name="ln_rnn")(x)
    x = layers.Dropout(out_drop)(x)
    x = layers.Dense(embed_dim, activation="gelu", name="proj")(x)
    x = layers.LayerNormalization(name="ln_proj")(x)
    logits = TiedOutput(emb, name="tied_logits")(x)
    return keras.Model(inp, logits, name=f"tied_{kind}")


class InterpolatedKN:
    """Interpolated Kneser-Ney n-gram language model with absolute discounting."""

    def __init__(self, order: int = 4, discount: float = 0.75):
        self.order = order
        self.d = discount
        self.counts = [collections.defaultdict(collections.Counter) for _ in range(order)]
        self.totals = [{} for _ in range(order)]
        self.cont_counts = collections.Counter()
        self.total_bigram_types = 0

    def fit(self, sentences):
        for sent in sentences:
            toks = [BOS_ID] + list(sent)
            for i in range(1, len(toks)):
                w = toks[i]
                if w < 3:
                    continue
                for n in range(1, self.order + 1):
                    if i - (n - 1) >= 0:
                        ctx = tuple(toks[i - (n - 1) : i])
                        self.counts[n - 1][ctx][w] += 1

        for _, ctr in self.counts[1].items():
            for w in ctr:
                self.cont_counts[w] += 1
                self.total_bigram_types += 1

        for n in range(self.order):
            self.totals[n] = {ctx: sum(ctr.values()) for ctx, ctr in self.counts[n].items()}

    def prob_vec(self, context, vocab_size: int) -> np.ndarray:
        p = np.full(vocab_size, 1e-6, dtype=np.float32)
        p[:3] = 0.0
        if self.total_bigram_types > 0:
            for w, c in self.cont_counts.items():
                p[w] = c / self.total_bigram_types
        p[3:] = 0.98 * p[3:] + 0.02 / max(1, vocab_size - 3)
        p /= p.sum()

        for n in range(2, self.order + 1):
            if len(context) < n - 1:
                break
            ctx = tuple(context[-(n - 1) :])
            ctr = self.counts[n - 1].get(ctx)
            if not ctr:
                continue
            total = self.totals[n - 1][ctx]
            lam = (self.d * len(ctr)) / total
            p *= lam
            for w, c in ctr.items():
                p[w] += max(c - self.d, 0.0) / total
        return p

    def to_dict(self):
        return {
            "order": self.order,
            "discount": self.d,
            "counts": [{k: dict(v) for k, v in lvl.items()} for lvl in self.counts],
            "totals": self.totals,
            "cont_counts": dict(self.cont_counts),
            "total_bigram_types": self.total_bigram_types,
        }

    @classmethod
    def from_dict(cls, data):
        obj = cls(order=data["order"], discount=data["discount"])
        obj.counts = data["counts"]
        obj.totals = data["totals"]
        obj.cont_counts = data["cont_counts"]
        obj.total_bigram_types = data["total_bigram_types"]
        return obj
