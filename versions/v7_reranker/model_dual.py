"""Numpy inference for the dual-encoder ensemble trained by train_dual.py."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import features
from drfp_feats import encode_drfp
from features import featurize
from model import chunked_sim

ROOT = Path(__file__).parent
TOPN = 5


class DualModel:
    def __init__(self, wdir=ROOT / "weights"):
        wdir = Path(wdir)
        self.cfg = json.loads((wdir / "config.json").read_text())
        features.NORMALIZE = bool(self.cfg.get("normalize", True))
        lab = np.load(wdir / "labels.npz")
        self.classes = [str(c) for c in lab["classes"]]
        self.parent = {lv: lab[f"parent{lv}"] for lv in (3, 2)}
        flat, off = lab["flat"], lab["off"]
        self.ref_ecs = [flat[off[i]:off[i + 1]] for i in range(len(off) - 1)]
        self.members = []
        for path in sorted(wdir.glob("member*.npz")):
            z = np.load(path)
            self.members.append({k: z[k] if k == "R" else
                                 z[k].astype(np.float32) for k in z.files})
        if not self.members:
            raise FileNotFoundError(f"no member*.npz in {wdir}")
        counts = np.bincount(flat, minlength=len(self.classes))
        self.fallback = self.classes[int(counts.argmax())]

    def _knn(self, q, ref):
        k, tau = self.cfg["knn_k"], self.cfg["knn_tau"]
        out = np.zeros((len(q), len(self.classes)), np.float32)
        sim = chunked_sim(q, ref)
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        ts = np.take_along_axis(sim, top, 1)
        w = np.exp((ts - ts.max(1, keepdims=True)) / tau)
        w /= w.sum(1, keepdims=True)
        for r in range(len(top)):
            for j, wt in zip(top[r], w[r]):
                ecs = self.ref_ecs[j]
                out[r, ecs] += wt / len(ecs)
        return out

    def _score(self, X):
        s = self.parts(X)
        score = np.log(s + 1e-9)
        for lv in (3, 2):
            a = self.cfg[f"a{lv}"]
            if a:
                par = self.parent[lv]
                S = np.zeros((len(s), int(par.max()) + 1), np.float32)
                np.add.at(S.T, par, s.T)
                score += a * np.log(S[:, par] + 1e-9)
        return score

    def parts(self, X):
        """Blend of the network's and kNN's EC probabilities."""
        cfg, n = self.cfg, len(self.members)
        P, K = 0.0, 0.0
        for w in self.members:
            r = np.maximum(X @ w["W1"] + w["b1"], 0) @ w["W2"] + w["b2"]
            r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-9)
            z = w["scale"][0] * (r @ w["EC"].T)
            z -= z.max(1, keepdims=True)
            np.exp(z, out=z)
            P = P + z / z.sum(1, keepdims=True) / n
            if cfg["knn_w"] > 0:
                K = K + self._knn(r, w["R"]) / n
        return (1 - cfg["knn_w"]) * P + cfg["knn_w"] * K

    def predict(self, rxns, block=500):
        """List of reaction SMILES -> list of ranked EC lists."""
        if isinstance(rxns, str):
            rxns = [rxns]
        rxns = list(rxns)
        drfp = encode_drfp(rxns, n_jobs=min(2, os.cpu_count() or 1))
        results = []
        for s in range(0, len(rxns), block):
            X = np.hstack([featurize(rxns[s:s + block]),
                           drfp[s:s + block].astype(np.float32)])
            score = self._score(X)
            top = np.argpartition(-score, TOPN - 1, axis=1)[:, :TOPN]
            for r in range(len(top)):
                if not X[r].any():
                    results.append([self.fallback])
                    continue
                cand = top[r][np.argsort(-score[r, top[r]])]
                results.append([self.classes[i] for i in cand])
        return results
