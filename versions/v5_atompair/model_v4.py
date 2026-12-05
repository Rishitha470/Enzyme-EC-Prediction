"""v4/v5: blend of classifier groups (Morgan, Morgan+DRFP, atom-pair) and dual encoders.

  s_mlp  = mean of the classifier groups' blended L4 probabilities
  s      = (1 - dual_weight) * s_mlp + dual_weight * s_dual
  score  = log s + a3 * log p_L3(parent subclass), p_L3 from the classifiers

This is the combination that scored best on the val-like holdout
(eval_combos.py).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from drfp_feats import encode_drfp
from features import featurize, featurize_ap
from model import Model
from model_dual import DualModel

ROOT = Path(__file__).parent
TOPN = 5


class V4Model:
    def __init__(self, wdir=ROOT / "weights"):
        wdir = Path(wdir)
        self.cfg = json.loads((wdir / "config.json").read_text())
        self.mlps = {}
        self.dual = None
        for name, kind in self.cfg["groups"].items():
            if kind == "mlp":
                self.mlps[name] = Model(wdir / name)
            else:
                self.dual = DualModel(wdir / name)
        ref = next(iter(self.mlps.values()))
        for m in [*self.mlps.values(), self.dual]:
            assert m.classes == ref.classes, "EC class order differs"
        self.classes = ref.classes
        self.parent3 = ref.parent[3]
        self.fallback = ref.fallback

    def _score(self, morgan, drfp, rxns):
        full = np.hstack([morgan, drfp])
        ap = None
        s_mlp, p3 = 0.0, 0.0
        for m in self.mlps.values():
            if m.cfg.get("features") == "atompair":
                if ap is None:
                    ap = featurize_ap(rxns)
                X = ap
            else:
                X = full if m.cfg.get("drfp") else morgan
            s4, P = m.parts(X)
            s_mlp = s_mlp + s4 / len(self.mlps)
            p3 = p3 + P[3] / len(self.mlps)
        wd = self.cfg["dual_weight"]
        s = (1 - wd) * s_mlp + wd * self.dual.parts(full)
        return (np.log(s + 1e-9)
                + self.cfg["a3"] * np.log(p3[:, self.parent3] + 1e-9))

    def predict(self, rxns, block=500):
        """List of reaction SMILES -> list of ranked EC lists."""
        if isinstance(rxns, str):
            rxns = [rxns]
        rxns = list(rxns)
        drfp = encode_drfp(rxns, n_jobs=min(2, os.cpu_count() or 1))
        results = []
        for s in range(0, len(rxns), block):
            morgan = featurize(rxns[s:s + block])
            score = self._score(morgan, drfp[s:s + block].astype(np.float32),
                                rxns[s:s + block])
            top = np.argpartition(-score, TOPN - 1, axis=1)[:, :TOPN]
            for r in range(len(top)):
                if not morgan[r].any():
                    results.append([self.fallback])
                    continue
                cand = top[r][np.argsort(-score[r, top[r]])]
                results.append([self.classes[i] for i in cand])
        return results
