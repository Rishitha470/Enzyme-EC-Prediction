"""Stage-2 re-ranker: re-score the top-K candidate ECs of the blend with
gradient-boosted trees over per-component evidence.

Training uses scikit-learn's HistGradientBoostingClassifier on the val-like
holdout (eval_rerank.py); inference walks the exported trees in numpy.
"""
from __future__ import annotations

import numpy as np

K = 20
COMPONENTS = ("morgan", "drfp", "atompair", "dual", "bert")


def reaction_features(rxns, max_sim):
    """Per-reaction context: similarity to training, length, molecule counts."""
    out = np.zeros((len(rxns), 4), np.float32)
    for i, r in enumerate(rxns):
        left, _, right = r.partition(">>")
        out[i] = (max_sim[i], np.log1p(len(r)),
                  left.count(".") + 1, right.count(".") + 1)
    return out


def candidate_features(comp, p3c, p3b, score, parent3, parent2, log_freq,
                       row_feats=None):
    """Features for the top-K candidates of each reaction.

    comp     dict name -> (n, C) probabilities, one per COMPONENTS entry
    p3c/p3b  (n, n_L3) L3 probabilities of the classifiers / BERT
    score    (n, C) blended score used to pick candidates (higher is better)
    Returns candidate indices (n, K) and features (n, K, F).
    """
    n = score.shape[0]
    cand = np.argpartition(-score, K - 1, axis=1)[:, :K]
    sc = np.take_along_axis(score, cand, 1)
    order = np.argsort(-sc, 1)
    cand = np.take_along_axis(cand, order, 1)
    sc = np.take_along_axis(sc, order, 1)
    feats = [sc, sc - sc[:, :1], np.broadcast_to(np.arange(K), (n, K))]
    top1 = []
    for name in COMPONENTS:
        p = comp[name]
        pc = np.take_along_axis(p, cand, 1)
        pmax = p.max(1, keepdims=True)
        t1 = p.argmax(1)
        top1.append(t1)
        rank = (-pc).argsort(1).argsort(1)
        feats += [np.log(pc + 1e-9), np.log(pc + 1e-9) - np.log(pmax + 1e-9),
                  rank, (cand == t1[:, None])]
    agree = sum((cand == t[:, None]).astype(np.float32) for t in top1)
    feats.append(agree)
    p3 = parent3[cand]
    feats += [np.log(np.take_along_axis(p3c, p3, 1) + 1e-9),
              np.log(np.take_along_axis(p3b, p3, 1) + 1e-9)]
    blend = comp["blend"]
    for par in (parent3, parent2):
        S = np.zeros((n, int(par.max()) + 1), np.float32)
        for j in range(blend.shape[1] // 4096 + 1):  # sum blend per group
            sl = slice(j * 4096, (j + 1) * 4096)
            np.add.at(S.T, par[sl], blend[:, sl].T)
        feats.append(np.log(np.take_along_axis(S, par[cand], 1) + 1e-9))
    feats.append(log_freq[cand])
    gap = np.broadcast_to((sc[:, :1] - sc[:, 1:2]), (n, K))
    distinct = np.broadcast_to(
        np.array([len(set(r)) for r in np.stack(top1, 1)])[:, None], (n, K))
    feats += [gap, distinct]
    if row_feats is not None:
        feats += [np.broadcast_to(row_feats[:, j:j + 1], (n, K))
                  for j in range(row_feats.shape[1])]
    X = np.stack([np.asarray(f, np.float32) for f in feats], 2)
    return cand, X


# -- tree export / numpy inference ------------------------------------------
def export_hgb(model):
    """Flatten a fitted binary HistGradientBoostingClassifier."""
    trees = []
    for it in model._predictors:
        nodes = it[0].nodes
        trees.append(np.stack([nodes["feature_idx"].astype(np.float64),
                               nodes["num_threshold"],
                               nodes["left"].astype(np.float64),
                               nodes["right"].astype(np.float64),
                               nodes["is_leaf"].astype(np.float64),
                               nodes["value"],
                               nodes["missing_go_to_left"].astype(np.float64)],
                              1))
    sizes = np.array([len(t) for t in trees])
    return {"nodes": np.vstack(trees), "sizes": sizes,
            "baseline": np.array([float(model._baseline_prediction.ravel()[0])])}


def predict_trees(ex, X):
    """Raw scores (log-odds) of the exported trees for rows of X (m, F)."""
    nodes, sizes = ex["nodes"], ex["sizes"]
    out = np.full(len(X), ex["baseline"][0])
    start = 0
    rows = np.arange(len(X))
    for size in sizes:
        t = nodes[start:start + size]
        idx = np.zeros(len(X), np.int64)
        while True:
            leaf = t[idx, 4] > 0
            if leaf.all():
                break
            f = t[idx, 0].astype(np.int64)
            x = X[rows, f]
            go_left = np.where(np.isnan(x), t[idx, 6] > 0, x <= t[idx, 1])
            nxt = np.where(go_left, t[idx, 2], t[idx, 3]).astype(np.int64)
            idx = np.where(leaf, idx, nxt)
        out += t[idx, 5]
        start += size
    return out
