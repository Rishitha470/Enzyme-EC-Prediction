"""Score the v3 recipe (train.py MLP, normalised Morgan) on the val-like holdout
used by train_dual.py, so v3 and the dual encoder are compared on equal terms.

  python eval_v3_valike.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import features
from features import featurize
from train import (build_labels, export, forward_np, knn_probs, load,
                   normalise, side_split, train_member)
from train_dual import (label_tables, load_drfp, parent_log, tanimoto_max,
                        val_like_weights, credit)

ROOT = Path(__file__).parent
CACHE = ROOT.parent / "cache"


def main():
    features.NORMALIZE = True
    rxns, ec_lists = load(ROOT.parent / "data/train.parquet")
    classes, parents, ec_ids = label_tables(ec_lists)
    levels = build_labels(ec_lists, classes)
    rest, pool = side_split(rxns, 0.15, seed=11)  # same split as train_dual
    drfp_tr = load_drfp(CACHE / "drfp_train.npz", rxns)
    val = pd.read_parquet(ROOT.parent / "data/val_inputs.parquet") \
        .rxn_smiles.drop_duplicates().tolist()
    drfp_va = load_drfp(CACHE / "drfp_val.npz", val)
    w = val_like_weights(np.array([len(rxns[i]) for i in pool]),
                         tanimoto_max(drfp_tr[pool], drfp_tr[rest]),
                         np.array([len(r) for r in val]),
                         tanimoto_max(drfp_va, drfp_tr))
    X = np.zeros((len(rxns), features.NFEAT), np.float16)
    for s in range(0, len(rxns), 4000):
        X[s:s + 4000] = featurize(rxns[s:s + 4000])
    mw = export(train_member(X, levels, rest, 0, 20, 0.3))
    e_ref, _ = forward_np(mw, X[rest], heads=False)
    e_q, p = forward_np(mw, X[pool])
    knn = knn_probs(normalise(e_q), normalise(e_ref),
                    [ec_ids[i] for i in rest], len(classes), k=10, tau=0.03)
    gold = [ec_lists[i] for i in pool]

    def report(name, top):
        hit = credit(top, gold, classes)
        print(name, {f"L{lv}": round(float((hit[lv] * w).sum() / w.sum()), 4)
                     for lv in (4, 3, 2, 1)}, flush=True)

    report("v3 MLP only:", p[4].argmax(1))
    report("v3 kNN only:", knn.argmax(1))
    s = 0.6 * p[4] + 0.4 * knn
    report("v3 as submitted (0.6/0.4, no L3 term):", s.argmax(1))
    report("v3 + 0.25 L3 head term (v2 decoding):",
           (np.log(s + 1e-9)
            + 0.25 * np.log(p[3][:, levels[3]["parent"]] + 1e-9)).argmax(1))
    report("v3 + subclass/class sums (dual decoding 0.5/0.5):",
           (np.log(s + 1e-9) + 0.5 * parent_log(s, parents[3])
            + 0.5 * parent_log(s, parents[2])).argmax(1))


if __name__ == "__main__":
    main()
