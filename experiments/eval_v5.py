"""Val-like holdout for v5 candidates: v4's groups plus more dual members and
an atom-pair classifier group.

Each component's holdout probabilities are cached in ../cache/holdout/, so
later experiments only train what is new.

  python eval_v5.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import features
import train
import train_dual as td

ROOT = Path(__file__).parent
CACHE = ROOT.parent / "cache"
HOLD = CACHE / "holdout"


def main():
    HOLD.mkdir(parents=True, exist_ok=True)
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
    gold = [ec_lists[i] for i in pool]
    rest_ecs = [ec_ids[i] for i in rest]
    par3 = levels[3]["parent"]
    X = td.build_matrix(rxns, drfp_tr)

    def classifier(name, Xc):
        path = HOLD / f"{name}.npz"
        if not path.exists():
            mw = train.export(train.train_member(Xc, levels, rest, 0, 20, 0.3))
            e_ref, _ = train.forward_np(mw, Xc[rest], heads=False)
            e_q, p = train.forward_np(mw, Xc[pool])
            knn = train.knn_probs(train.normalise(e_q), train.normalise(e_ref),
                                  rest_ecs, len(classes), k=10, tau=0.03)
            np.savez(path, s=(0.6 * p[4] + 0.4 * knn).astype(np.float16),
                     p3=p[3].astype(np.float16))
            print(f"cached {name}", flush=True)
        z = np.load(path)
        return z["s"].astype(np.float32), z["p3"].astype(np.float32)

    def dual(m):
        path = HOLD / f"dual{m}.npz"
        if not path.exists():
            saved = ROOT / "weights_dual" / f"holdout_member{m}.npz"
            if saved.exists():
                mw = dict(np.load(saved))
            else:
                hidden, epochs = td.MEMBERS[m % 2]
                mw = td.export(td.train_member(X, ec_ids, rest, parents,
                                               len(classes), hidden, epochs,
                                               m, 1e-3))
            r_ref, r_q = td.embed_np(mw, X[rest]), td.embed_np(mw, X[pool])
            s = (0.85 * td.net_probs(mw, r_q)
                 + 0.15 * td.knn_probs(r_q, r_ref, rest_ecs, len(classes)))
            np.savez(path, s=s.astype(np.float16))
            print(f"cached dual{m}", flush=True)
        return np.load(path)["s"].astype(np.float32)

    def report(name, s, p3):
        score = np.log(s + 1e-9) + 0.25 * np.log(p3[:, par3] + 1e-9)
        hit = td.credit(score.argmax(1), gold, classes)
        print(f"{name:52s}", {f"L{lv}": round(float((hit[lv] * w).sum()
                                                    / w.sum()), 4)
                              for lv in (4, 3, 2, 1)}, flush=True)

    cls = {"morgan": classifier("mlp_morgan", X[:, :features.NFEAT]),
           "drfp": classifier("mlp_drfp", X)}
    duals = [dual(m) for m in range(4)]
    del X
    ap = np.zeros((len(rxns), features.NFEAT_AP), np.float16)
    for s in range(0, len(rxns), 4000):
        ap[s:s + 4000] = features.featurize_ap(rxns[s:s + 4000])
    cls["atompair"] = classifier("mlp_atompair", ap)
    del ap

    def blend(names, n_dual, wd):
        s_c = sum(cls[n][0] for n in names) / len(names)
        p3 = sum(cls[n][1] for n in names) / len(names)
        s_d = sum(duals[:n_dual]) / n_dual
        return (1 - wd) * s_c + wd * s_d, p3

    report("atom-pair classifier alone", *cls["atompair"])
    report("v4 recipe: morgan+drfp classifiers, 2 duals, 0.5",
           *blend(["morgan", "drfp"], 2, 0.5))
    for wd in (0.4, 0.5, 0.6):
        report(f"morgan+drfp classifiers, 4 duals, {wd}",
               *blend(["morgan", "drfp"], 4, wd))
    for wd in (0.4, 0.5, 0.6):
        report(f"morgan+drfp+atompair classifiers, 4 duals, {wd}",
               *blend(["morgan", "drfp", "atompair"], 4, wd))
    report("morgan+drfp+atompair classifiers, 2 duals, 0.5",
           *blend(["morgan", "drfp", "atompair"], 2, 0.5))


if __name__ == "__main__":
    main()
