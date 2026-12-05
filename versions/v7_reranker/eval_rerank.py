"""Val-like holdout: learned re-ranker over the v6 blend's top-K candidates,
scored with 5-fold cross-fitting (each fold re-ranked by trees that never saw it).

  python eval_rerank.py            # cross-fitted evaluation
  python eval_rerank.py --export   # also fit on the whole pool, save trees
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import features
import rerank
import train
import train_dual as td

ROOT = Path(__file__).parent
CACHE = ROOT.parent / "cache"
HOLD = CACHE / "holdout"
KOUT = ROOT.parent / "kaggle/output"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()
    features.NORMALIZE = True
    rxns, ec_lists = train.load(ROOT.parent / "data/train.parquet")
    classes, parents, ec_ids = td.label_tables(ec_lists)
    levels = train.build_labels(ec_lists, classes)
    rest, pool = train.side_split(rxns, 0.15, seed=11)
    drfp_tr = td.load_drfp(CACHE / "drfp_train.npz", rxns)
    val = pd.read_parquet(ROOT.parent / "data/val_inputs.parquet") \
        .rxn_smiles.drop_duplicates().tolist()
    drfp_va = td.load_drfp(CACHE / "drfp_val.npz", val)
    pool_sim = td.tanimoto_max(drfp_tr[pool], drfp_tr[rest])
    w = td.val_like_weights(np.array([len(rxns[i]) for i in pool]),
                            pool_sim,
                            np.array([len(r) for r in val]),
                            td.tanimoto_max(drfp_va, drfp_tr))
    gold = [ec_lists[i] for i in pool]
    par3, par2 = levels[3]["parent"], levels[2]["parent"]
    counts = np.bincount(np.concatenate([ec_ids[i] for i in rest]),
                         minlength=len(classes))
    log_freq = np.log1p(counts).astype(np.float32)

    load = lambda n: {k: v.astype(np.float32)
                      for k, v in np.load(HOLD / f"{n}.npz").items()}
    cls = {n: load(f"mlp_{n}") for n in ("morgan", "drfp", "atompair")}
    s_dual = sum(load(f"dual{m}")["s"] for m in range(4)) / 4
    z = np.load(KOUT / "holdout_bert.npz")
    p4b = np.zeros((len(pool), len(classes)), np.float32)
    np.put_along_axis(p4b, z["top_idx"].astype(np.int64),
                      z["top_p"].astype(np.float32), 1)
    knn_b = train.knn_probs(train.normalise(z["cls_pool"].astype(np.float32)),
                            train.normalise(z["cls_rest"].astype(np.float32)),
                            [ec_ids[i] for i in rest], len(classes),
                            k=10, tau=0.03)
    s_bert = 0.6 * p4b + 0.4 * knn_b
    p3b = z["p3"].astype(np.float32)
    p3c = sum(c["p3"] for c in cls.values()) / 3
    s5 = 0.6 * sum(c["s"] for c in cls.values()) / 3 + 0.4 * s_dual
    s6 = 0.65 * s5 + 0.35 * s_bert
    p3m = (3 * p3c + p3b) / 4
    score = np.log(s6 + 1e-9) + 0.25 * np.log(p3m[:, par3] + 1e-9)

    comp = {"morgan": cls["morgan"]["s"], "drfp": cls["drfp"]["s"],
            "atompair": cls["atompair"]["s"], "dual": s_dual,
            "bert": s_bert, "blend": s6}
    # reaction-context features (rerank.reaction_features) were tried and did
    # not help on this holdout, so they are left out
    cand, X = rerank.candidate_features(comp, p3c, p3b, score, par3, par2,
                                        log_freq)
    n, K, F = X.shape
    credit = np.array([[sum(e == classes[c] for e in g) / len(g) for c in row]
                       for row, g in zip(cand, gold)], np.float32)
    recall = (credit.sum(1) > 0)
    print(f"{n} reactions, {K} candidates, {F} features; "
          f"weighted recall@{K}: {float((recall * w).sum() / w.sum()):.4f}",
          flush=True)

    def report(name, pick):
        top = cand[np.arange(n), pick]
        hit = td.credit(top, gold, classes)
        print(f"{name:40s}", {f"L{lv}": round(float((hit[lv] * w).sum()
                                                    / w.sum()), 4)
                              for lv in (4, 3, 2, 1)}, flush=True)

    report("v6 blend (no re-ranker)", np.zeros(n, np.int64))
    Xf, yf = X.reshape(-1, F), (credit.reshape(-1) > 0).astype(np.int32)
    wf = np.repeat(w, K)
    base = float((credit[:, 0] * w).sum() / w.sum())
    for lr, iters, leaves in ((0.05, 300, 15), (0.03, 600, 15), (0.05, 150, 7)):
        gains = []
        for rep in range(3):
            folds = np.random.default_rng(rep).integers(0, 5, n)
            pred = np.zeros(n * K)
            for f in range(5):
                tr = np.repeat(folds != f, K)
                m = HistGradientBoostingClassifier(
                    learning_rate=lr, max_iter=iters, max_leaf_nodes=leaves,
                    min_samples_leaf=40, l2_regularization=1.0, random_state=rep)
                m.fit(Xf[tr], yf[tr], sample_weight=wf[tr])
                pred[~tr] = m.decision_function(Xf[~tr])
            pick = pred.reshape(n, K).argmax(1)
            gains.append(float((credit[np.arange(n), pick] * w).sum() / w.sum()) - base)
        print(f"re-ranker lr={lr} iters={iters} leaves={leaves}: L4 gain over v6 "
              f"mean {np.mean(gains):+.4f}, runs {[round(g, 4) for g in gains]}",
              flush=True)
    if args.export:
        m = HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=600, max_leaf_nodes=15,
            min_samples_leaf=40, l2_regularization=1.0, random_state=0)
        m.fit(Xf, yf, sample_weight=wf)
        ex = rerank.export_hgb(m)
        assert np.allclose(rerank.predict_trees(ex, Xf[:5000]),
                           m.decision_function(Xf[:5000]), atol=1e-6)
        # at inference the frequency feature uses all training reactions,
        # scaled to the size of the holdout's training part it was fitted on
        all_counts = np.bincount(np.concatenate(ec_ids), minlength=len(classes))
        lf = np.log1p(all_counts * len(rest) / len(rxns)).astype(np.float32)
        np.savez(ROOT / "weights_rerank.npz", **ex, log_freq=lf)
        print("exported trees to weights_rerank.npz (numpy check passed)")


if __name__ == "__main__":
    main()
