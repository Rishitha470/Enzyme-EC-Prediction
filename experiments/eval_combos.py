"""Val-like holdout: v3 MLP with and without DRFP, and ensembles with the dual
encoder's holdout members (weights_dual/holdout_member*.npz).

  python eval_combos.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import features
import train
import train_dual as td

ROOT = Path(__file__).parent
CACHE = ROOT.parent / "cache"


def main():
    features.NORMALIZE = True
    rxns, ec_lists = train.load(ROOT.parent / "data/train.parquet")
    classes, parents, ec_ids = td.label_tables(ec_lists)
    levels = train.build_labels(ec_lists, classes)
    rest, pool = train.side_split(rxns, 0.15, seed=11)
    drfp_tr = td.load_drfp(CACHE / "drfp_train.npz", rxns)
    val = pd.read_parquet(ROOT.parent / "data/val_inputs.parquet") \
        .rxn_smiles.drop_duplicates().tolist()
    drfp_va = td.load_drfp(CACHE / "drfp_val.npz", val)
    w = td.val_like_weights(np.array([len(rxns[i]) for i in pool]),
                            td.tanimoto_max(drfp_tr[pool], drfp_tr[rest]),
                            np.array([len(r) for r in val]),
                            td.tanimoto_max(drfp_va, drfp_tr))
    X = td.build_matrix(rxns, drfp_tr)
    gold = [ec_lists[i] for i in pool]
    rest_ecs = [ec_ids[i] for i in rest]
    par3 = levels[3]["parent"]

    def report(name, score):
        hit = td.credit(score.argmax(1), gold, classes)
        print(f"{name:55s}", {f"L{lv}": round(float((hit[lv] * w).sum()
                                                    / w.sum()), 4)
                              for lv in (4, 3, 2, 1)}, flush=True)

    # v3-style classifiers: Morgan only, and Morgan + DRFP
    mlp = {}
    for name, cols in (("morgan", slice(0, features.NFEAT)),
                       ("morgan+drfp", slice(None))):
        Xc = X[:, cols]
        mw = train.export(train.train_member(Xc, levels, rest, 0, 20, 0.3))
        e_ref, _ = train.forward_np(mw, Xc[rest], heads=False)
        e_q, p = train.forward_np(mw, Xc[pool])
        knn = train.knn_probs(train.normalise(e_q), train.normalise(e_ref),
                              rest_ecs, len(classes), k=10, tau=0.03)
        s = 0.6 * p[4] + 0.4 * knn
        mlp[name] = (s, p[3])
        report(f"MLP {name}", np.log(s + 1e-9))
        report(f"MLP {name} + 0.25 L3 head",
               np.log(s + 1e-9) + 0.25 * np.log(p[3][:, par3] + 1e-9))
        del e_ref, e_q, p, knn

    # dual encoder holdout members
    sd = 0
    paths = sorted((ROOT / "weights_dual").glob("holdout_member*.npz"))
    for path in paths:
        mw = dict(np.load(path))
        r_ref, r_q = td.embed_np(mw, X[rest]), td.embed_np(mw, X[pool])
        sd = sd + (0.85 * td.net_probs(mw, r_q)
                   + 0.15 * td.knn_probs(r_q, r_ref, rest_ecs,
                                         len(classes))) / len(paths)
    report(f"dual ({len(paths)} members)", np.log(sd + 1e-9))

    a, b = mlp["morgan"], mlp["morgan+drfp"]
    l3 = np.log((a[1] + b[1])[:, par3] / 2 + 1e-9)
    s_ab = (a[0] + b[0]) / 2
    report("MLP morgan + MLP morgan+drfp", np.log(s_ab + 1e-9))
    report("MLP morgan + MLP morgan+drfp, + L3", np.log(s_ab + 1e-9) + 0.25 * l3)
    for wd in (0.2, 0.33, 0.5):
        s = (1 - wd) * s_ab + wd * sd
        report(f"both MLPs + dual (dual weight {wd}), + L3",
               np.log(s + 1e-9) + 0.25 * l3)
    s = 0.5 * a[0] + 0.5 * sd
    report("MLP morgan + dual (0.5), + L3",
           np.log(s + 1e-9) + 0.25 * np.log(a[1][:, par3] + 1e-9))


if __name__ == "__main__":
    main()
