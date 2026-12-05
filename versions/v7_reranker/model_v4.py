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
        self.parent2 = ref.parent[2]
        self.fallback = ref.fallback
        self.rr = None  # optional tree re-ranker (rerank.py)
        if self.cfg.get("rerank"):
            z = np.load(wdir / self.cfg["rerank"])
            self.rr = {k: z[k] for k in z.files}

    def _parts(self, morgan, drfp, rxns):
        """v5 blend s, classifier L3 probabilities, and per-group parts."""
        full = np.hstack([morgan, drfp])
        ap = None
        s_mlp, p3, groups = 0.0, 0.0, {}
        for name, m in self.mlps.items():
            if m.cfg.get("features") == "atompair":
                if ap is None:
                    ap = featurize_ap(rxns)
                X = ap
            else:
                X = full if m.cfg.get("drfp") else morgan
            s4, P = m.parts(X)
            groups[name] = s4
            s_mlp = s_mlp + s4 / len(self.mlps)
            p3 = p3 + P[3] / len(self.mlps)
        wd = self.cfg["dual_weight"]
        groups["dual"] = self.dual.parts(full)
        return (1 - wd) * s_mlp + wd * groups["dual"], p3, groups

    def _bert_parts(self, rxns, deadline):
        """BERT probabilities for as many reactions as fit before the deadline,
        shortest first. Returns the rows done and their (s, p3)."""
        order = np.argsort([len(r) for r in rxns], kind="stable")
        rows, sb, p3b = [], [], []
        for c in range(0, len(order), 128):
            if time.time() > deadline:
                break
            part = order[c:c + 128]
            s_b, p3_b = self.bert.parts([rxns[i] for i in part])
            rows.append(part)
            sb.append(s_b)
            p3b.append(p3_b)
        print(f"BERT applied to {sum(map(len, rows))}/{len(rxns)} reactions",
              flush=True)
        if not rows:
            return np.zeros(0, np.int64), None, None
        return np.concatenate(rows), np.vstack(sb), np.vstack(p3b)

    def _rerank(self, rows, S6, P3c, P3b, groups, Sb):
        """Tree re-ranker over the blend's top-K candidates (rerank.py)."""
        import rerank
        out = {}
        for c in range(0, len(rows), 500):
            r = rows[c:c + 500]
            comp = {"morgan": groups["mlp_morgan"][r],
                    "drfp": groups["mlp_drfp"][r],
                    "atompair": groups["mlp_atompair"][r],
                    "dual": groups["dual"][r], "bert": Sb[c:c + 500],
                    "blend": S6[r]}
            p3m = (len(self.mlps) * P3c[r] + P3b[c:c + 500]) / (len(self.mlps) + 1)
            score = (np.log(S6[r] + 1e-9)
                     + self.cfg["a3"] * np.log(p3m[:, self.parent3] + 1e-9))
            cand, X = rerank.candidate_features(
                comp, P3c[r], P3b[c:c + 500], score, self.parent3,
                self.parent2, self.rr["log_freq"])
            n, K, F = X.shape
            t = rerank.predict_trees(self.rr, X.reshape(-1, F)).reshape(n, K)
            ranked = np.take_along_axis(cand, np.argsort(-t, 1), 1)
            for i, row in enumerate(r):
                out[int(row)] = ranked[i, :TOPN]
        return out

    def predict(self, rxns, block=500, deadline=None):
        """List of reaction SMILES -> list of ranked EC lists."""
        if isinstance(rxns, str):
            rxns = [rxns]
        rxns = list(rxns)
        drfp = encode_drfp(rxns, n_jobs=min(2, os.cpu_count() or 1))
        S, P3, empty, parts = [], [], [], []
        for s in range(0, len(rxns), block):
            morgan = featurize(rxns[s:s + block])
            s5, p3, groups = self._parts(
                morgan, drfp[s:s + block].astype(np.float32), rxns[s:s + block])
            S.append(s5)
            P3.append(p3)
            empty.append(~morgan.any(1))
            if self.rr is not None:
                parts.append(groups)
        S, P3, empty = np.vstack(S), np.vstack(P3), np.concatenate(empty)
        reranked = {}
        if self.bert is not None:
            rows, Sb, P3b = self._bert_parts(rxns, deadline or float("inf"))
            P3c = P3.copy()
            wb, k = self.cfg["bert_weight"], len(self.mlps)
            if len(rows):
                S[rows] = (1 - wb) * S[rows] + wb * Sb
                P3[rows] = (k * P3[rows] + P3b) / (k + 1)
                if self.rr is not None:
                    groups = {g: np.vstack([p[g] for p in parts])
                              for g in parts[0]}
                    reranked = self._rerank(rows, S, P3c, P3b, groups, Sb)
                    print(f"re-ranked {len(reranked)} reactions", flush=True)
        results = []
        for s in range(0, len(rxns), block):
            score = (np.log(S[s:s + block] + 1e-9) + self.cfg["a3"]
                     * np.log(P3[s:s + block][:, self.parent3] + 1e-9))
            top = np.argpartition(-score, TOPN - 1, axis=1)[:, :TOPN]
            for r in range(len(top)):
                if empty[s + r]:
                    results.append([self.fallback])
                    continue
                if s + r in reranked:
                    cand = reranked[s + r]
                else:
                    cand = top[r][np.argsort(-score[r, top[r]])]
                results.append([self.classes[i] for i in cand])
        return results
