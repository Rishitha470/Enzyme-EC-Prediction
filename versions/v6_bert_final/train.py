"""Train the MLP ensemble on the public training split.

  python train.py --train ../data/train.parquet --mode holdout --members 1
      trains on ~90% of reactions, scores a leak-curbed 10% holdout (no
      reactant or product side shared with training), tunes decoding and
      kNN blend, writes the chosen settings to weights/config.json.

  python train.py --train ../data/train.parquet --mode full --members 5
      retrains on all reactions with the tuned settings and exports
      numpy weights to weights/.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import features
from features import NFEAT, featurize, reverse

ROOT = Path(__file__).parent
LEVEL_W = {4: 1.0, 3: 0.5, 2: 0.3, 1: 0.2}


# -- data -------------------------------------------------------------------
def load(path):
    df = pd.read_parquet(path)
    groups = df.groupby("rxn_smiles", sort=False).ec_number.agg(
        lambda s: list(dict.fromkeys(s)))
    return groups.index.tolist(), groups.tolist()


def prefix(ec, level):
    return ".".join(ec.split(".")[:level])


def build_labels(ec_lists, classes):
    """Per level: class names, map L4 class -> level class, soft targets."""
    levels = {}
    for lv in (4, 3, 2, 1):
        names = sorted({prefix(c, lv) for c in classes})
        idx = {n: i for i, n in enumerate(names)}
        parent = np.array([idx[prefix(c, lv)] for c in classes])
        rows, cols, vals = [], [], []
        for r, ecs in enumerate(ec_lists):
            for ec in ecs:
                rows.append(r)
                cols.append(idx[prefix(ec, lv)])
                vals.append(1.0 / len(ecs))
        levels[lv] = dict(names=names, parent=parent,
                          rows=np.array(rows), cols=np.array(cols),
                          vals=np.array(vals, np.float32))
    return levels


def soft_target(lv, sel, n_class):
    """Sparse soft-target rows for the selected reactions."""
    from scipy import sparse
    n = int(lv["rows"].max()) + 1
    y = sparse.csr_matrix((lv["vals"], (lv["rows"], lv["cols"])),
                          shape=(n, n_class))
    return y[sel]


def side_split(rxns, frac, seed):
    """Hold out whole groups of reactions linked by a shared side string."""
    parent = list(range(len(rxns)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    first = {}
    for i, rxn in enumerate(rxns):
        left, _, right = rxn.partition(">>")
        for key in ("L" + left, "R" + right):
            if key in first:
                parent[find(i)] = find(first[key])
            else:
                first[key] = i
    comps = {}
    for i in range(len(rxns)):
        comps.setdefault(find(i), []).append(i)
    comps = [c for c in comps.values() if len(c) <= 50]
    rng = np.random.default_rng(seed)
    rng.shuffle(comps)
    hold, target = [], int(frac * len(rxns))
    for c in comps:
        if len(hold) >= target:
            break
        hold.extend(c)
    hold = np.array(sorted(hold))
    train = np.setdiff1d(np.arange(len(rxns)), hold)
    return train, hold


def to_t(a):
    """numpy -> torch without the numpy bridge (local torch/numpy ABI mismatch)."""
    a = np.ascontiguousarray(a, np.float32)
    return torch.frombuffer(bytearray(a.tobytes()),
                            dtype=torch.float32).reshape(a.shape)


# -- model ------------------------------------------------------------------
class Net(nn.Module):
    def __init__(self, n_out, hidden=1536, emb=768, drop=0.3, in_drop=0.1,
                 n_in=NFEAT):
        super().__init__()
        self.in_drop = nn.Dropout(in_drop)
        self.fc1 = nn.Linear(n_in, hidden)
        self.fc2 = nn.Linear(hidden, emb)
        self.drop = nn.Dropout(drop)
        self.heads = nn.ModuleDict({str(lv): nn.Linear(emb, n)
                                    for lv, n in n_out.items()})

    def embed(self, x):
        h = self.drop(F.relu(self.fc1(self.in_drop(x))))
        return F.relu(self.fc2(h))

    def forward(self, x):
        e = self.drop(self.embed(x))
        return {int(k): head(e) for k, head in self.heads.items()}


def train_member(X, levels, sel, seed, epochs, rev_p, lr=1e-3, batch=256):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_out = {lv: len(levels[lv]["names"]) for lv in levels}
    Y = {lv: soft_target(levels[lv], sel, n_out[lv]) for lv in levels}
    net = Net(n_out, n_in=X.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(sel) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                                                total_steps=steps,
                                                pct_start=0.1)
    for ep in range(epochs):
        net.train()
        order = rng.permutation(len(sel))
        t0, tot = time.time(), 0.0
        for s in range(0, len(order), batch):
            b = order[s:s + batch]
            xb = X[sel[b]].astype(np.float32)
            flip = rng.random(len(b)) < rev_p
            if flip.any():
                xb[flip] = reverse(xb[flip])
            out = net(to_t(xb))
            loss = sum(LEVEL_W[lv] * -(to_t(Y[lv][b].toarray())
                                       * F.log_softmax(out[lv], 1)).sum(1).mean()
                       for lv in out)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        print(f"  member {seed} epoch {ep + 1}/{epochs} "
              f"loss {tot / len(sel):.3f} ({time.time() - t0:.0f}s)",
              flush=True)
    net.eval()
    return net


def export(net):
    sd = {k: np.array(v.detach().tolist(), np.float32)
          for k, v in net.state_dict().items()}
    out = {"W1": sd["fc1.weight"].T, "b1": sd["fc1.bias"],
           "W2": sd["fc2.weight"].T, "b2": sd["fc2.bias"]}
    for lv in (4, 3, 2, 1):
        out[f"H{lv}"] = sd[f"heads.{lv}.weight"].T
        out[f"c{lv}"] = sd[f"heads.{lv}.bias"]
    return {k: v.astype(np.float16) if k[0] in "WH" else v.astype(np.float32)
            for k, v in out.items()}


# -- inference (mirrors model.py) --------------------------------------------
def forward_np(w, X, block=2048, heads=True):
    embs, probs = [], {lv: [] for lv in (4, 3, 2, 1)}
    for s in range(0, len(X), block):
        x = X[s:s + block].astype(np.float32)
        h = np.maximum(x @ w["W1"].astype(np.float32) + w["b1"], 0)
        e = np.maximum(h @ w["W2"].astype(np.float32) + w["b2"], 0)
        embs.append(e)
        for lv in (probs if heads else ()):
            z = e @ w[f"H{lv}"].astype(np.float32) + w[f"c{lv}"]
            z -= z.max(1, keepdims=True)
            np.exp(z, out=z)
            probs[lv].append(z / z.sum(1, keepdims=True))
    return np.vstack(embs), ({lv: np.vstack(p) for lv, p in probs.items()}
                             if heads else None)


def normalise(e):
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)


def knn_probs(q, ref, ref_ecs, n_class, k, tau, block=1024):
    out = np.zeros((len(q), n_class), np.float32)
    for s in range(0, len(q), block):
        sim = q[s:s + block] @ ref.T
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        ts = np.take_along_axis(sim, top, 1)
        w = np.exp((ts - ts.max(1, keepdims=True)) / tau)
        w /= w.sum(1, keepdims=True)
        for r in range(len(top)):
            for j, wt in zip(top[r], w[r]):
                ecs = ref_ecs[j]
                out[s + r, ecs] += wt / len(ecs)
    return out


def decode(p4, p3, p2, p1, levels, a3, a2, a1):
    score = np.log(p4 + 1e-9)
    for p, lv, a in ((p3, 3, a3), (p2, 2, a2), (p1, 1, a1)):
        if a:
            score += a * np.log(p[:, levels[lv]["parent"]] + 1e-9)
    return score


def accuracy(top1, ec_lists, classes):
    res = {}
    for lv in (4, 3, 2, 1):
        tot = 0.0
        for c, ecs in zip(top1, ec_lists):
            pred = prefix(classes[c], lv)
            tot += sum(prefix(e, lv) == pred for e in ecs) / len(ecs)
        res[f"L{lv}"] = round(tot / len(ec_lists), 4)
    return res


# -- main -------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--mode", choices=["holdout", "full"], required=True)
    ap.add_argument("--members", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--rev-p", type=float, default=0.3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", default="weights", help="weights folder")
    ap.add_argument("--normalize", type=int, default=1,
                    help="holdout mode: neutralise molecules (1) or not (0)")
    args = ap.parse_args()
    wdir = ROOT / args.out
    wdir.mkdir(exist_ok=True)
    cfg = {}
    if args.mode == "full":
        cfg = json.loads((wdir / "config.json").read_text())
        features.NORMALIZE = bool(cfg.get("normalize", False))
    else:
        features.NORMALIZE = bool(args.normalize)
    print(f"weights -> {wdir}, normalize={features.NORMALIZE}", flush=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    rxns, ec_lists = load(args.train)
    classes = sorted({e for ecs in ec_lists for e in ecs})
    cidx = {c: i for i, c in enumerate(classes)}
    ec_ids = [np.array([cidx[e] for e in ecs]) for ecs in ec_lists]
    levels = build_labels(ec_lists, classes)
    t0 = time.time()
    if cfg.get("features") == "atompair":
        X = features.featurize_ap(rxns).astype(np.float16)
    else:
        X = featurize(rxns).astype(np.float16)
    if args.mode == "full" and cfg.get("drfp"):
        from train_dual import load_drfp
        drfp = load_drfp(ROOT.parent / "cache/drfp_train.npz", rxns)
        X = np.hstack([X, drfp.astype(np.float16)])
    print(f"{len(rxns)} reactions, {len(classes)} ECs, "
          f"features in {time.time() - t0:.0f}s", flush=True)

    if args.mode == "holdout":
        tr, ho = side_split(rxns, 0.1, seed=7)
        print(f"train {len(tr)}  holdout {len(ho)}", flush=True)  # noqa
        members = [export(train_member(X, levels, tr, args.seed0 + m,
                                       args.epochs, args.rev_p))
                   for m in range(args.members)]
        P = {lv: 0 for lv in (4, 3, 2, 1)}
        knn = 0
        for w in members:
            e_ref, _ = forward_np(w, X[tr], heads=False)
            e_q, p = forward_np(w, X[ho])
            for lv in P:
                P[lv] = P[lv] + p[lv] / len(members)
            knn = knn + knn_probs(normalise(e_q), normalise(e_ref),
                                  [ec_ids[i] for i in tr], len(classes),
                                  k=10, tau=0.03) / len(members)
        gold = [ec_lists[i] for i in ho]
        print("MLP only:", accuracy(P[4].argmax(1), gold, classes))
        print("kNN only:", accuracy(knn.argmax(1), gold, classes))
        best = None
        for wk in (0.0, 0.15, 0.25, 0.4, 0.6):
            s4 = (1 - wk) * P[4] + wk * knn
            for a3 in (0, 0.25, 0.5, 1.0):
                for a2 in (0, 0.25, 0.5):
                    for a1 in (0, 0.25):
                        top = decode(s4, P[3], P[2], P[1], levels,
                                     a3, a2, a1).argmax(1)
                        acc = accuracy(top, gold, classes)
                        if best is None or acc["L4"] > best[0]["L4"]:
                            best = (acc, dict(knn_w=wk, a3=a3, a2=a2, a1=a1))
        print("best:", best)
        cfg = dict(best[1], knn_k=10, knn_tau=0.03, epochs=args.epochs,
                   normalize=features.NORMALIZE,
                   rev_p=args.rev_p, holdout=best[0])
        (wdir / "config.json").write_text(json.dumps(cfg, indent=2))
        return

    allr = np.arange(len(rxns))
    for m in range(args.members):
        w = export(train_member(X, levels, allr, args.seed0 + m,
                                cfg["epochs"], cfg["rev_p"]))
        if cfg["knn_w"] > 0:
            e, _ = forward_np(w, X, heads=False)
            w["E"] = normalise(e).astype(np.float16)
        np.savez(wdir / f"member{args.seed0 + m}.npz", **w)
        print(f"saved member{args.seed0 + m}", flush=True)
    flat = np.concatenate(ec_ids)
    off = np.concatenate([[0], np.cumsum([len(e) for e in ec_ids])])
    np.savez(wdir / "labels.npz", flat=flat, off=off,
             classes=np.array(classes),
             **{f"parent{lv}": levels[lv]["parent"] for lv in (3, 2, 1)})
    print("done", flush=True)


if __name__ == "__main__":
    main()
