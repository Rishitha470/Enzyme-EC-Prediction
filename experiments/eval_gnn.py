"""Val-like holdout: GNN classifier alone and blended with the cached v4/v5
components from eval_v5.py.

  python eval_gnn.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import features
import gnn
import train
import train_dual as td

ROOT = Path(__file__).parent
CACHE = ROOT.parent / "cache"
HOLD = CACHE / "holdout"
EPOCHS = 15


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

    path = HOLD / "gnn0.npz"
    if not path.exists():
        graphs, sides = gnn.reaction_molecules(rxns)
        print(f"{len(graphs)} molecule graphs", flush=True)
        mw = gnn.train_gnn(graphs, sides, levels, rest, 0, EPOCHS)
        np.savez(HOLD / "gnn0_weights.npz", **mw)
        e_ref, _ = gnn.embed_all(mw, graphs, sides, rest, heads=False)
        e_q, p = gnn.embed_all(mw, graphs, sides, pool)
        knn = train.knn_probs(train.normalise(e_q), train.normalise(e_ref),
                              [ec_ids[i] for i in rest], len(classes),
                              k=10, tau=0.03)
        np.savez(path, s=(0.6 * p[4] + 0.4 * knn).astype(np.float16),
                 p3=p[3].astype(np.float16),
                 net=p[4].astype(np.float16))
        print("cached gnn0", flush=True)

    def load(name):
        z = np.load(HOLD / f"{name}.npz")
        return {k: z[k].astype(np.float32) for k in z.files}

    def report(name, s, p3):
        score = np.log(s + 1e-9) + 0.25 * np.log(p3[:, par3] + 1e-9)
        hit = td.credit(score.argmax(1), gold, classes)
        print(f"{name:58s}", {f"L{lv}": round(float((hit[lv] * w).sum()
                                                    / w.sum()), 4)
                              for lv in (4, 3, 2, 1)}, flush=True)

    g = load("gnn0")
    cls = {n: load(f"mlp_{n}") for n in ("morgan", "drfp", "atompair")}
    duals = [load(f"dual{m}")["s"] for m in range(4)]
    s_d = sum(duals) / 4

    report("GNN alone (network only)", g["net"], g["p3"])
    report("GNN alone (network + kNN)", g["s"], g["p3"])
    for names in (["morgan", "drfp"], ["morgan", "drfp", "atompair"]):
        tag = "+".join(names)
        s_c = sum(cls[n]["s"] for n in names) / len(names)
        p3 = sum(cls[n]["p3"] for n in names) / len(names)
        report(f"{tag}, 4 duals 0.5 (no GNN)", 0.5 * s_c + 0.5 * s_d, p3)
        # GNN as one more classifier group
        s_cg = (s_c * len(names) + g["s"]) / (len(names) + 1)
        p3g = (p3 * len(names) + g["p3"]) / (len(names) + 1)
        report(f"{tag}+gnn, 4 duals 0.5", 0.5 * s_cg + 0.5 * s_d, p3g)
        # GNN as its own third part of the blend
        for wg in (0.15, 0.25, 0.33):
            s = (1 - wg) * (0.5 * s_c + 0.5 * s_d) + wg * g["s"]
            report(f"{tag}, 4 duals 0.5, GNN share {wg}", s, p3)


if __name__ == "__main__":
    main()
