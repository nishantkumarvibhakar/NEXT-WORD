"""Pure-NumPy runtime engine for NextWord v2 (zero TensorFlow needed at inference!)."""

import collections
import math
import re
import numpy as np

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


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def _layernorm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


_VEC_ERF = np.vectorize(math.erf, otypes=[np.float32])
_INV_SQRT2 = np.float32(1.0 / math.sqrt(2.0))


def _gelu(x: np.ndarray) -> np.ndarray:
    return np.float32(0.5) * x * (np.float32(1.0) + _VEC_ERF(x * _INV_SQRT2))


class NumPyTiedRNN:
    """Exact pure-NumPy forward pass matching Keras weight-tied LSTM/GRU LM."""

    def __init__(self, kind: str, emb, k, rk, b, ln1_g, ln1_b, ln1_eps, proj_k, proj_b, ln2_g, ln2_b, ln2_eps, out_b):
        self.kind = kind
        self.emb = emb
        self.k = k
        self.rk = rk
        self.b = b
        self.ln1_g = ln1_g
        self.ln1_b = ln1_b
        self.ln1_eps = float(ln1_eps)
        self.proj_k = proj_k
        self.proj_b = proj_b
        self.ln2_g = ln2_g
        self.ln2_b = ln2_b
        self.ln2_eps = float(ln2_eps)
        self.out_b = out_b
        self.units = rk.shape[0]

    @classmethod
    def from_npz(cls, npz, prefix: str, kind: str):
        return cls(
            kind=kind,
            emb=npz[f"{prefix}_emb"],
            k=npz[f"{prefix}_rnn_k"],
            rk=npz[f"{prefix}_rnn_rk"],
            b=npz[f"{prefix}_rnn_b"],
            ln1_g=npz[f"{prefix}_ln1_g"],
            ln1_b=npz[f"{prefix}_ln1_b"],
            ln1_eps=npz[f"{prefix}_ln1_eps"][0],
            proj_k=npz[f"{prefix}_proj_k"],
            proj_b=npz[f"{prefix}_proj_b"],
            ln2_g=npz[f"{prefix}_ln2_g"],
            ln2_b=npz[f"{prefix}_ln2_b"],
            ln2_eps=npz[f"{prefix}_ln2_eps"][0],
            out_b=npz[f"{prefix}_out_b"],
        )

    def predict_last_logits(self, token_ids) -> np.ndarray:
        u = self.units
        x_seq = self.emb[token_ids]  # (T, D)
        h = np.zeros(u, dtype=np.float32)

        if self.kind == "lstm":
            c = np.zeros(u, dtype=np.float32)
            x_proj = x_seq @ self.k + self.b  # (T, 4U)
            for t in range(x_proj.shape[0]):
                z = x_proj[t] + h @ self.rk
                i = _sigmoid(z[:u])
                f = _sigmoid(z[u : 2 * u])
                c_tilde = np.tanh(z[2 * u : 3 * u])
                o = _sigmoid(z[3 * u :])
                c = f * c + i * c_tilde
                h = o * np.tanh(c)
        else:
            # Keras GRU with reset_after=True (default)
            b_in, b_rec = self.b[0], self.b[1]
            x_proj = x_seq @ self.k + b_in  # (T, 3U)
            for t in range(x_proj.shape[0]):
                r_proj = h @ self.rk + b_rec
                z = _sigmoid(x_proj[t, :u] + r_proj[:u])
                r = _sigmoid(x_proj[t, u : 2 * u] + r_proj[u : 2 * u])
                hh = np.tanh(x_proj[t, 2 * u :] + r * r_proj[2 * u :])
                h = z * h + (np.float32(1.0) - z) * hh

        h = _layernorm(h, self.ln1_g, self.ln1_b, self.ln1_eps)
        h = _gelu(h @ self.proj_k + self.proj_b)
        h = _layernorm(h, self.ln2_g, self.ln2_b, self.ln2_eps)
        return (h @ self.emb.T + self.out_b).astype(np.float32)


class InterpolatedKN:
    """Interpolated Kneser-Ney n-gram language model with absolute discounting."""

    def __init__(self, order: int = 4, discount: float = 0.75):
        self.order = order
        self.d = discount
        self.counts = [collections.defaultdict(collections.Counter) for _ in range(order)]
        self.totals = [{} for _ in range(order)]
        self.cont_counts = collections.Counter()
        self.total_bigram_types = 0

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

    @classmethod
    def from_dict(cls, data):
        obj = cls(order=data["order"], discount=data["discount"])
        obj.counts = data["counts"]
        obj.totals = data["totals"]
        obj.cont_counts = data["cont_counts"]
        obj.total_bigram_types = data["total_bigram_types"]
        return obj
