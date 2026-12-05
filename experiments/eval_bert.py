"""Val-like holdout: fine-tuned rxnfp BERT (Kaggle run 1) alone and blended
with the cached v5 components.

  python eval_bert.py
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
KOUT = ROOT.parent / "kaggle/output"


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
    gold = [ec_lists[i] for i in pool]
    par3 = levels[3]["parent"]

    z = np.load(KOUT / "holdout_bert.npz")
    assert (z["pool_idx"] == pool).all() and (z["rest_idx"] == rest).all()
    p4 = np.zeros((len(pool), len(classes)), np.float32)
    np.put_along_axis(p4, z["top_idx"].astype(np.int64),
                      z["top_p"].astype(np.float32), 1)
    p3b = z["p3"].astype(np.float32)
    knn = {}
    for k, tau in ((10, 0.03), (10, 0.05), (5, 0.02)):
        knn[(k, tau)] = train.knn_probs(
            train.normalise(z["cls_pool"].astype(np.float32)),
            train.normalise(z["cls_rest"].astype(np.float32)),
            [ec_ids[i] for i in rest], len(classes), k=k, tau=tau)

    def report(name, s, p3):
        score = np.log(s + 1e-9) + 0.25 * np.log(p3[:, par3] + 1e-9)
        hit = td.credit(score.argmax(1), gold, classes)
        print(f"{name:60s}", {f"L{lv}": round(float((hit[lv] * w).sum()
                                                    / w.sum()), 4)
                              for lv in (4, 3, 2, 1)}, flush=True)

    report("BERT network only", p4, p3b)
    for key, kp in knn.items():
        report(f"BERT kNN only k={key[0]} tau={key[1]}", kp, p3b)
        report(f"BERT 0.6 net + 0.4 kNN k={key[0]} tau={key[1]}",
               0.6 * p4 + 0.4 * kp, p3b)

    load = lambda n: {k: v.astype(np.float32) for k, v in np.load(HOLD / f"{n}.npz").items()}
    cls = {n: load(f"mlp_{n}") for n in ("morgan", "drfp", "atompair")}
    s_d = sum(load(f"dual{m}")["s"] for m in range(4)) / 4
    s_c = sum(c["s"] for c in cls.values()) / 3
    p3c = sum(c["p3"] for c in cls.values()) / 3
    v5 = 0.6 * s_c + 0.4 * s_d
    report("v5 recipe (no BERT)", v5, p3c)
    s_b = 0.6 * p4 + 0.4 * knn[(10, 0.03)]
    for wb in (0.15, 0.25, 0.35, 0.5):
        report(f"v5 + BERT share {wb}", (1 - wb) * v5 + wb * s_b, p3c)
        report(f"v5 + BERT share {wb}, L3 from classifiers+BERT",
               (1 - wb) * v5 + wb * s_b, (3 * p3c + p3b) / 4)
    # BERT as a fourth classifier group
    s_c4 = (3 * s_c + s_b) / 4
    report("BERT as 4th classifier group, duals 0.4",
           0.6 * s_c4 + 0.4 * s_d, (3 * p3c + p3b) / 4)


if __name__ == "__main__":
    main()
