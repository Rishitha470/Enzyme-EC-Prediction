"""v4-v6: blend of classifier groups (Morgan, Morgan+DRFP, atom-pair), dual
encoders and (v6) the fine-tuned reaction BERT.

  s_mlp  = mean of the classifier groups' blended L4 probabilities
  s      = (1 - dual_weight) * s_mlp + dual_weight * s_dual
  score  = log s + a3 * log p_L3(parent subclass), p_L3 from the classifiers

This is the combination that scored best on the val-like holdout
(eval_combos.py).
"""
from __future__ import annotations

import json
import os
import time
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
        self.dual = self.bert = None
        for name, kind in self.cfg["groups"].items():
            if kind == "mlp":
                self.mlps[name] = Model(wdir / name)
            elif kind == "bert":
                from bert_np import BertNP
                self.bert = BertNP(wdir / name)
            else:
                self.dual = DualModel(wdir / name)
        ref = next(iter(self.mlps.values()))
        for m in [*self.mlps.values(), self.dual] + ([self.bert] if self.bert else []):
            assert m.classes == ref.classes, "EC class order differs"
        self.classes = ref.classes
        self.parent3 = ref.parent[3]
        self.fallback = ref.fallback

    def _parts(self, morgan, drfp, rxns):
        """v5 blend: probabilities s and classifier L3 probabilities."""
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
        return (1 - wd) * s_mlp + wd * self.dual.parts(full), p3

    def _add_bert(self, rxns, S, P3, deadline):
        """Blend BERT into S/P3 in place, shortest reactions first, until the
        deadline; reactions it does not reach keep the BERT-free blend."""
        wb, k = self.cfg["bert_weight"], len(self.mlps)
        order = np.argsort([len(r) for r in rxns], kind="stable")
        done = 0
        for c in range(0, len(order), 128):
            if time.time() > deadline:
                break
            rows = order[c:c + 128]
            s_b, p3_b = self.bert.parts([rxns[i] for i in rows])
            S[rows] = (1 - wb) * S[rows] + wb * s_b
            P3[rows] = (k * P3[rows] + p3_b) / (k + 1)
            done += len(rows)
        print(f"BERT applied to {done}/{len(rxns)} reactions", flush=True)

    def predict(self, rxns, block=500, deadline=None):
        """List of reaction SMILES -> list of ranked EC lists."""
        if isinstance(rxns, str):
            rxns = [rxns]
        rxns = list(rxns)
        drfp = encode_drfp(rxns, n_jobs=min(2, os.cpu_count() or 1))
        S, P3, empty = [], [], []
        for s in range(0, len(rxns), block):
            morgan = featurize(rxns[s:s + block])
            s4, p3 = self._parts(morgan, drfp[s:s + block].astype(np.float32),
                                 rxns[s:s + block])
            S.append(s4)
            P3.append(p3)
            empty.append(~morgan.any(1))
        S, P3, empty = np.vstack(S), np.vstack(P3), np.concatenate(empty)
        if self.bert is not None:
            self._add_bert(rxns, S, P3, deadline or float("inf"))
        results = []
        for s in range(0, len(rxns), block):
            score = (np.log(S[s:s + block] + 1e-9) + self.cfg["a3"]
                     * np.log(P3[s:s + block][:, self.parent3] + 1e-9))
            top = np.argpartition(-score, TOPN - 1, axis=1)[:, :TOPN]
            for r in range(len(top)):
                if empty[s + r]:
                    results.append([self.fallback])
                    continue
                cand = top[r][np.argsort(-score[r, top[r]])]
                results.append([self.classes[i] for i in cand])
        return results
