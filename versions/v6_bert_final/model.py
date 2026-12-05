"""Numpy inference for the MLP ensemble trained by train.py.

Score for each EC = log s4 + a3 log p3 + a2 log p2 + a1 log p1, where
s4 blends the ensemble's L4 probabilities with kNN votes in each member's
embedding space, and p3/p2/p1 are the auxiliary heads' probabilities of the
EC's parent subclass, class and main class.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import features
from features import featurize

ROOT = Path(__file__).parent
TOPN = 5


def chunked_sim(q, ref, chunk=8192):
    """q @ ref.T with a float16 reference, converted a chunk at a time."""
    sim = np.empty((len(q), len(ref)), np.float32)
    for s in range(0, len(ref), chunk):
        sim[:, s:s + chunk] = q @ ref[s:s + chunk].astype(np.float32).T
    return sim


class Model:
    def __init__(self, wdir=ROOT / "weights"):
        wdir = Path(wdir)
        self.cfg = json.loads((wdir / "config.json").read_text())
        features.NORMALIZE = bool(self.cfg.get("normalize", False))
        lab = np.load(wdir / "labels.npz")
        self.classes = [str(c) for c in lab["classes"]]
        self.parent = {lv: lab[f"parent{lv}"] for lv in (3, 2, 1)}
        flat, off = lab["flat"], lab["off"]
        self.ref_ecs = [flat[off[i]:off[i + 1]] for i in range(len(off) - 1)]
        self.members = []
        for path in sorted(wdir.glob("member*.npz")):
            z = np.load(path)
            # the kNN index stays float16 in memory; see chunked_sim
            self.members.append({k: z[k] if k == "E" else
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
        s4, P = self.parts(X)
        score = np.log(s4 + 1e-9)
        for lv in (3, 2, 1):
            a = self.cfg[f"a{lv}"]
            if a:
                score += a * np.log(P[lv][:, self.parent[lv]] + 1e-9)
        return score

    def parts(self, X):
        """Blended L4 probabilities s4 and head probabilities P per level."""
        cfg, n = self.cfg, len(self.members)
        P = {lv: 0.0 for lv in (4, 3, 2, 1)}
        knn = 0.0
        for w in self.members:
            h = np.maximum(X @ w["W1"] + w["b1"], 0)
            e = np.maximum(h @ w["W2"] + w["b2"], 0)
            for lv in P:
                z = e @ w[f"H{lv}"] + w[f"c{lv}"]
                z -= z.max(1, keepdims=True)
                np.exp(z, out=z)
                P[lv] = P[lv] + z / z.sum(1, keepdims=True) / n
            if cfg["knn_w"] > 0:
                q = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True),
                                   1e-9)
                knn = knn + self._knn(q, w["E"]) / n
        s4 = (1 - cfg["knn_w"]) * P[4] + cfg["knn_w"] * knn
        return s4, P

    def predict(self, rxns, block=500):
        """List of reaction SMILES -> list of ranked EC lists."""
        if isinstance(rxns, str):
            rxns = [rxns]
        results = []
        for s in range(0, len(rxns), block):
            X = featurize(rxns[s:s + block])
            score = self._score(X)
            top = np.argpartition(-score, TOPN - 1, axis=1)[:, :TOPN]
            for r in range(len(top)):
                if not X[r].any():
                    results.append([self.fallback])
                    continue
                cand = top[r][np.argsort(-score[r, top[r]])]
                results.append([self.classes[i] for i in cand])
        return results


if __name__ == "__main__":
    import sys
    samples = sys.argv[1:] or ["BrCCBr.O>>OCCBr.[Br-]"]
    for rxn, pred in zip(samples, Model().predict(samples)):
        print(json.dumps({"rxn_smiles": rxn, "prediction": pred}))
