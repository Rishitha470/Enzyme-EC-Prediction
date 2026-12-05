"""CPU inference for the fine-tuned rxnfp reaction BERT (kaggle/bert_ec.py).

The encoder runs in ONNX Runtime when weights/bert_encoder.onnx exists
(export_bert_onnx.py); otherwise in the numpy code below, which is exact but
several times slower.

BERT: 12 layers, hidden 256, 4 heads, GELU, post-LayerNorm (rxnfp config).
Head: [CLS] -> ReLU(Linear 768) -> L4/L3/L2/L1 heads. kNN uses the [CLS]
vector of the training reactions (key "E").
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

from features import normalize_rxn
from model import chunked_sim

REGEX = re.compile(r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|"
                   r"#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])")
MAXLEN = 512


def _erf(x):
    # Abramowitz & Stegun 7.1.26, max abs error 1.5e-7
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return s * y


def _gelu(x):
    # tanh form of GELU: one transcendental per value instead of erf's exp
    # and polynomial; differs from exact GELU by < 1e-3
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def _ln(x, g, b, eps):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


class BertNP:
    def __init__(self, wdir):
        wdir = Path(wdir)
        self.cfg = json.loads((wdir / "config.json").read_text())
        bc = json.loads((wdir / "bert_config.json").read_text())
        self.L, self.H = bc["num_hidden_layers"], bc["num_attention_heads"]
        self.eps = bc["layer_norm_eps"]
        z = np.load(wdir / "bert_full.npz")
        self.classes = [str(c) for c in z["classes"]]
        self.E = z["E"]  # float16 kNN index, see chunked_sim
        self.w = {k: z[k].astype(np.float32) for k in z.files
                  if k not in ("E", "classes")}
        self.session = None
        if (wdir / "bert_encoder.onnx").exists():
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = int(os.environ.get("OMP_NUM_THREADS", 2))
            so.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(wdir / "bert_encoder.onnx"), so,
                providers=["CPUExecutionProvider"])
        else:
            self._prepare()
        self.vocab = {t: i for i, t in enumerate(
            (wdir / "vocab.txt").read_text().split("\n")) if t}
        lab = np.load(wdir / "labels.npz")
        flat, off = lab["flat"], lab["off"]
        self.ref_ecs = [flat[off[i]:off[i + 1]] for i in range(len(off) - 1)]
        assert [str(c) for c in lab["classes"]] == self.classes

    def _prepare(self):
        """Pre-transpose weights to (in, out) and fuse Q/K/V per layer."""
        w = self.w
        self.layers = []
        for l in range(self.L):
            p = f"bert.encoder.layer.{l}."
            g = lambda k: np.ascontiguousarray(w[p + k + ".weight"].T)
            b = lambda k: w[p + k + ".bias"]
            att = [f"attention.self.{m}" for m in ("query", "key", "value")]
            self.layers.append(dict(
                qkv_W=np.hstack([g(k) for k in att]),
                qkv_b=np.concatenate([b(k) for k in att]),
                o_W=g("attention.output.dense"), o_b=b("attention.output.dense"),
                ln1_g=w[p + "attention.output.LayerNorm.weight"],
                ln1_b=w[p + "attention.output.LayerNorm.bias"],
                i_W=g("intermediate.dense"), i_b=b("intermediate.dense"),
                f_W=g("output.dense"), f_b=b("output.dense"),
                ln2_g=w[p + "output.LayerNorm.weight"],
                ln2_b=w[p + "output.LayerNorm.bias"]))

    def tokenize(self, rxn):
        v = self.vocab
        ids = [v.get(t, v["[UNK]"]) for t in REGEX.findall(rxn)][:MAXLEN - 2]
        return [v["[CLS]"]] + ids + [v["[SEP]"]]

    def _encode(self, toks):
        """[CLS] vectors for a batch of token lists (padded to the longest)."""
        w, n = self.w, max(map(len, toks))
        pad = self.vocab["[PAD]"]
        ids = np.full((len(toks), n), pad, np.int64)
        for i, t in enumerate(toks):
            ids[i, :len(t)] = t
        keep = ids != pad
        if self.session is not None:
            return self.session.run(["cls"], {"ids": ids,
                                              "mask": keep.astype(np.int64)})[0]
        p = "bert.embeddings."
        x = (w[p + "word_embeddings.weight"][ids]
             + w[p + "position_embeddings.weight"][:n]
             + w[p + "token_type_embeddings.weight"][0])
        x = _ln(x, w[p + "LayerNorm.weight"], w[p + "LayerNorm.bias"], self.eps)
        bias = np.where(keep, 0.0, -1e9).astype(np.float32)[:, None, None, :]
        B, D = x.shape[0], x.shape[2]
        hd = D // self.H
        scale = np.float32(1.0 / np.sqrt(hd))  # a float64 scalar would upcast
        x = x.reshape(B * n, D)
        for ly in self.layers:
            qkv = (x @ ly["qkv_W"] + ly["qkv_b"]).reshape(B, n, 3, self.H, hd)
            q = qkv[:, :, 0].transpose(0, 2, 1, 3)
            k = qkv[:, :, 1].transpose(0, 2, 3, 1)
            v = qkv[:, :, 2].transpose(0, 2, 1, 3)
            a = (q @ k) * scale + bias
            a -= a.max(-1, keepdims=True)
            np.exp(a, out=a)
            a /= a.sum(-1, keepdims=True)
            ctx = (a @ v).transpose(0, 2, 1, 3).reshape(B * n, D)
            x = _ln(x + ctx @ ly["o_W"] + ly["o_b"],
                    ly["ln1_g"], ly["ln1_b"], self.eps)
            h = _gelu(x @ ly["i_W"] + ly["i_b"])
            x = _ln(x + h @ ly["f_W"] + ly["f_b"],
                    ly["ln2_g"], ly["ln2_b"], self.eps)
        x = x.reshape(B, n, D)
        return x[:, 0]

    def cls_and_probs(self, normalised_rxns, batch=64):
        toks = [self.tokenize(r) for r in normalised_rxns]
        order = np.argsort([len(t) for t in toks])  # batch similar lengths
        cls = np.zeros((len(toks), self.w["proj.weight"].shape[1]), np.float32)
        for s in range(0, len(order), batch):
            sel = order[s:s + batch]
            cls[sel] = self._encode([toks[i] for i in sel])
        e = np.maximum(cls @ self.w["proj.weight"].T + self.w["proj.bias"], 0)
        probs = {}
        for lv in (4, 3):
            z = e @ self.w[f"heads.{lv}.weight"].T + self.w[f"heads.{lv}.bias"]
            z -= z.max(1, keepdims=True)
            np.exp(z, out=z)
            probs[lv] = z / z.sum(1, keepdims=True)
        return cls, probs

    def _knn(self, q, k, tau):
        out = np.zeros((len(q), len(self.classes)), np.float32)
        sim = chunked_sim(q, self.E)
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        ts = np.take_along_axis(sim, top, 1)
        wt = np.exp((ts - ts.max(1, keepdims=True)) / tau)
        wt /= wt.sum(1, keepdims=True)
        for r in range(len(top)):
            for j, v in zip(top[r], wt[r]):
                out[r, self.ref_ecs[j]] += v / len(self.ref_ecs[j])
        return out

    def parts(self, rxns):
        """Blended L4 probabilities and L3 head probabilities (raw rxns)."""
        cls, p = self.cls_and_probs([normalize_rxn(r) for r in rxns])
        topk = self.cfg.get("p4_topk")
        if topk:  # keep the top-k ECs only, as in the holdout used for tuning
            cut = np.partition(p[4], -topk, axis=1)[:, -topk][:, None]
            p[4] = np.where(p[4] >= cut, p[4], 0.0)
        q = cls / np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-9)
        knn = self._knn(q, self.cfg["knn_k"], self.cfg["knn_tau"])
        wk = self.cfg["knn_w"]
        return (1 - wk) * p[4] + wk * knn, p[3]
