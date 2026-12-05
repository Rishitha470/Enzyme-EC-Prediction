"""Dual-encoder ensemble: reaction tower x hierarchical EC tower.

Reaction features: directional Morgan blocks (features.py, normalised) plus
DRFP bits of the normalised reaction (drfp_feats.py), 10,240 values.

  reaction tower  x -> Linear(H) -> ReLU -> Dropout -> Linear(256)
  EC tower        e(c) = E1[L1(c)] + E2[L2(c)] + E3[L3(c)] + E4[c]
                  (E4 term dropped at random in training, so rare ECs lean
                  on their subclass and class)
  logits          exp(t) * cos(r, e(c)),  t learned

Loss: soft cross-entropy, 1/n mass per recorded EC, label smoothing 0.1.
Decoding: s = (1 - wk) p_net + wk p_knn, score = log s + a3 log S3 + a2 log S2,
where S3/S2 sum s over the EC's subclass/class.

  python train_dual.py --mode holdout   # val-like holdout; tunes decoding
  python train_dual.py --mode full      # all data; exports weights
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
from features import featurize, reverse
from train import accuracy, load, prefix, side_split, to_t

ROOT = Path(__file__).parent
EMB = 256
MEMBERS = [(1024, 14), (2048, 17)]  # (hidden width, epochs), alternated


# -- data -------------------------------------------------------------------
def load_drfp(path, rxns):
    z = np.load(path, allow_pickle=True)
    pos = {r: i for i, r in enumerate(z["rxns"])}
    bits = np.unpackbits(z["bits"], axis=1)[:, :2048]
    return bits[[pos[r] for r in rxns]]


def build_matrix(rxns, drfp_bits, block=4000):
    X = np.zeros((len(rxns), features.NFEAT + drfp_bits.shape[1]), np.float16)
    for s in range(0, len(rxns), block):
        X[s:s + block, :features.NFEAT] = featurize(rxns[s:s + block])
        X[s:s + block, features.NFEAT:] = drfp_bits[s:s + block]
    return X


def tanimoto_max(q_bits, ref_bits, block=1024):
    """Best Tanimoto similarity of each query row against the reference."""
    ref = ref_bits.astype(np.float32)
    rn = ref.sum(1)
    out = np.zeros(len(q_bits), np.float32)
    for s in range(0, len(q_bits), block):
        q = q_bits[s:s + block].astype(np.float32)
        inter = q @ ref.T
        den = q.sum(1)[:, None] + rn[None] - inter
        out[s:s + block] = (inter / np.maximum(den, 1)).max(1)
    return out


def val_like_weights(pool_len, pool_sim, val_len, val_sim):
    """Importance weights making the pool's (length, similarity) mix match val."""
    lq = np.quantile(val_len, [0.2, 0.4, 0.6, 0.8])
    sb = np.array([0.3, 0.4, 0.5, 0.6, 0.8])

    def cell(length, sim):
        return np.digitize(length, lq) * 10 + np.digitize(sim, sb)

    pc, vc = cell(pool_len, pool_sim), cell(val_len, val_sim)
    p_val = pd.Series(vc).value_counts(normalize=True)
    p_pool = pd.Series(pc).value_counts(normalize=True)
    w = np.array([p_val.get(c, 0.0) / p_pool[c] for c in pc])
    return w / w.mean()


# -- labels -----------------------------------------------------------------
def label_tables(ec_lists):
    classes = sorted({e for ecs in ec_lists for e in ecs})
    cidx = {c: i for i, c in enumerate(classes)}
    parents = {}
    for lv in (1, 2, 3):
        names = sorted({prefix(c, lv) for c in classes})
        idx = {n: i for i, n in enumerate(names)}
        parents[lv] = np.array([idx[prefix(c, lv)] for c in classes])
    ec_ids = [np.array([cidx[e] for e in ecs]) for ecs in ec_lists]
    return classes, parents, ec_ids


def soft_targets(ec_ids, sel, n_class):
    from scipy import sparse
    rows, cols, vals = [], [], []
    for r, i in enumerate(sel):
        for c in ec_ids[i]:
            rows.append(r)
            cols.append(c)
            vals.append(1.0 / len(ec_ids[i]))
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(sel), n_class))


# -- model ------------------------------------------------------------------
class Dual(nn.Module):
    def __init__(self, n_in, hidden, parents, n_class, drop=0.3):
        super().__init__()
        self.fc1 = nn.Linear(n_in, hidden)
        self.fc2 = nn.Linear(hidden, EMB)
        self.drop = nn.Dropout(drop)
        self.par = {lv: torch.tensor(parents[lv].tolist()) for lv in parents}
        self.E = nn.ModuleDict({
            str(lv): nn.Embedding(int(parents[lv].max()) + 1, EMB)
            for lv in parents})
        self.E4 = nn.Embedding(n_class, EMB)
        self.logt = nn.Parameter(torch.tensor(np.log(1 / 0.05),
                                              dtype=torch.float32))

    def reaction(self, x):
        return self.fc2(self.drop(F.relu(self.fc1(x))))

    def ec_vectors(self, drop4=0.0):
        v = sum(self.E[str(lv)](self.par[lv]) for lv in self.par)
        e4 = self.E4.weight
        if drop4 > 0:
            keep = (torch.rand(e4.shape[0], 1) >= drop4).float()
            e4 = e4 * keep
        return v + e4

    def forward(self, x, drop4=0.0):
        r = F.normalize(self.reaction(x), dim=1)
        e = F.normalize(self.ec_vectors(drop4), dim=1)
        return self.logt.exp() * r @ e.T


def train_member(X, ec_ids, sel, parents, n_class, hidden, epochs, seed,
                 lr, rev_p=0.3, batch=512, smooth=0.1, drop4=0.2):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Y = soft_targets(ec_ids, sel, n_class)
    net = Dual(X.shape[1], hidden, parents, n_class)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(sel) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                                                total_steps=steps,
                                                pct_start=max(0.1, 3 / steps))
    for ep in range(epochs):
        net.train()
        order = rng.permutation(len(sel))
        t0, tot = time.time(), 0.0
        for s in range(0, len(order), batch):
            b = order[s:s + batch]
            xb = X[sel[b]].astype(np.float32)
            flip = rng.random(len(b)) < rev_p
            if flip.any():  # DRFP is direction-free; only Morgan blocks swap
                xb[flip, :features.NFEAT] = reverse(xb[flip, :features.NFEAT])
            y = to_t(Y[b].toarray())
            y = (1 - smooth) * y + smooth / n_class
            loss = -(y * F.log_softmax(net(to_t(xb), drop4), 1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        print(f"  h{hidden} seed {seed} epoch {ep + 1}/{epochs} "
              f"loss {tot / len(sel):.3f} ({time.time() - t0:.0f}s)",
              flush=True)
    net.eval()
    return net


def export(net):
    with torch.no_grad():
        ec = F.normalize(net.ec_vectors(), dim=1)
    arr = to_np
    return {"W1": arr(net.fc1.weight.T).astype(np.float16),
            "b1": arr(net.fc1.bias),
            "W2": arr(net.fc2.weight.T).astype(np.float16),
            "b2": arr(net.fc2.bias),
            "EC": arr(ec).astype(np.float16),
            "scale": np.array([float(net.logt.exp())], np.float32)}


def to_np(t):
    """torch -> numpy by copying raw memory (local torch/numpy ABI mismatch)."""
    import ctypes
    t = t.detach().contiguous().float()
    buf = (ctypes.c_float * t.numel()).from_address(t.data_ptr())
    return np.ctypeslib.as_array(buf).reshape(tuple(t.shape)).copy()


# -- numpy inference (mirrors model_dual.py) ---------------------------------
def embed_np(w, X, block=2048):
    out = []
    W1, W2 = w["W1"].astype(np.float32), w["W2"].astype(np.float32)
    for s in range(0, len(X), block):
        x = X[s:s + block].astype(np.float32)
        r = np.maximum(x @ W1 + w["b1"], 0) @ W2 + w["b2"]
        out.append(r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True),
                                  1e-9))
    return np.vstack(out)


def net_probs(w, r):
    z = w["scale"][0] * (r @ w["EC"].astype(np.float32).T)
    z -= z.max(1, keepdims=True)
    np.exp(z, out=z)
    return z / z.sum(1, keepdims=True)


def knn_probs(q, ref, ref_ecs, n_class, k=5, tau=0.02, block=1024):
    out = np.zeros((len(q), n_class), np.float32)
    for s in range(0, len(q), block):
        sim = q[s:s + block] @ ref.T
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        ts = np.take_along_axis(sim, top, 1)
        wt = np.exp((ts - ts.max(1, keepdims=True)) / tau)
        wt /= wt.sum(1, keepdims=True)
        for r in range(len(top)):
            for j, v in zip(top[r], wt[r]):
                out[s + r, ref_ecs[j]] += v / len(ref_ecs[j])
    return out


def parent_log(s, par):
    """log of the summed probability of each EC's parent group, per EC."""
    from scipy import sparse
    M = sparse.csr_matrix((np.ones(len(par), np.float32),
                           (np.arange(len(par)), par)))
    S = np.asarray(M.T @ s.T).T  # (n, n_parent)
    return np.log(S[:, par] + 1e-9)


def credit(top1, gold, classes):
    """Per-reaction fractional credit at each EC level."""
    return {lv: np.array([sum(prefix(e, lv) == prefix(classes[c], lv)
                              for e in ecs) / len(ecs)
                          for c, ecs in zip(top1, gold)])
            for lv in (4, 3, 2, 1)}


def weighted_accuracy(top1, gold, classes, w):
    hit = credit(top1, gold, classes)
    return {f"L{lv}": round(float((hit[lv] * w).sum() / w.sum()), 4)
            for lv in (4, 3, 2, 1)}


# -- main -------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="../data/train.parquet")
    ap.add_argument("--val", default="../data/val_inputs.parquet")
    ap.add_argument("--cache", default="../cache")
    ap.add_argument("--mode", choices=["holdout", "full"], required=True)
    ap.add_argument("--members", type=int, default=2)
    ap.add_argument("--first", type=int, default=0,
                    help="full mode: index of the first member to train")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="weights_dual")
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 1 epoch on 5,000 reactions")
    args = ap.parse_args()
    features.NORMALIZE = True
    wdir = ROOT / args.out
    wdir.mkdir(exist_ok=True)
    cache = Path(args.cache)

    rxns, ec_lists = load(args.train)
    classes, parents, ec_ids = label_tables(ec_lists)
    drfp_tr = load_drfp(cache / "drfp_train.npz", rxns)
    t0 = time.time()
    X = build_matrix(rxns, drfp_tr)
    print(f"{len(rxns)} reactions, {len(classes)} ECs, X {X.shape} "
          f"in {time.time() - t0:.0f}s", flush=True)

    if args.mode == "holdout":
        rest, pool = side_split(rxns, 0.15, seed=11)
        if args.quick:
            global MEMBERS
            MEMBERS = [(1024, 1), (2048, 1)]
            rest = rest[:5000]
        val = pd.read_parquet(args.val).rxn_smiles.drop_duplicates().tolist()
        drfp_va = load_drfp(cache / "drfp_val.npz", val)
        pool_sim = tanimoto_max(drfp_tr[pool], drfp_tr[rest])
        val_sim = tanimoto_max(drfp_va, drfp_tr)
        pool_len = np.array([len(rxns[i]) for i in pool])
        val_len = np.array([len(r) for r in val])
        w = val_like_weights(pool_len, pool_sim, val_len, val_sim)
        print(f"pool {len(pool)}  train {len(rest)}  "
              f"pool sim median {np.median(pool_sim):.3f}  "
              f"val sim median {np.median(val_sim):.3f}  "
              f"effective n {w.sum() ** 2 / (w ** 2).sum():.0f}", flush=True)
        gold = [ec_lists[i] for i in pool]
        P, K = 0, 0
        for m in range(args.members):
            hidden, epochs = MEMBERS[m % 2]
            mw = export(train_member(X, ec_ids, rest, parents, len(classes),
                                     hidden, epochs, m, args.lr))
            r_ref, r_q = embed_np(mw, X[rest]), embed_np(mw, X[pool])
            p, k = net_probs(mw, r_q), knn_probs(
                r_q, r_ref, [ec_ids[i] for i in rest], len(classes))
            print(f"member {m} net:", weighted_accuracy(p.argmax(1), gold,
                                                        classes, w),
                  "knn:", weighted_accuracy(k.argmax(1), gold, classes, w),
                  flush=True)
            P, K = P + p, K + k
            np.savez(wdir / f"holdout_member{m}.npz", **mw)
        P, K = P / args.members, K / args.members
        print("ensemble net:", weighted_accuracy(P.argmax(1), gold, classes, w))
        # tune on one half of the pool, report on the other (cross-fitted)
        half = np.random.default_rng(0).random(len(pool)) < 0.5
        hits = {}  # config -> per-reaction credit at each level
        for wk in (0.0, 0.15, 0.25, 0.4):
            s = (1 - wk) * P + wk * K
            L = np.log(s + 1e-9)
            L3 = parent_log(s, parents[3])
            L2 = parent_log(s, parents[2])
            for a3 in (0, 0.1, 0.25, 0.5):
                for a2 in (0, 0.25, 0.5):
                    top = (L + a3 * L3 + a2 * L2).argmax(1)
                    hits[(wk, a3, a2)] = credit(top, gold, classes)
            del s, L, L3, L2
        def score(cfg, mask):
            return {lv: float((hits[cfg][lv] * w)[mask].sum() / w[mask].sum())
                    for lv in (4, 3, 2, 1)}
        everything = np.ones(len(pool), bool)
        best_a = max(hits, key=lambda c: score(c, half)[4])
        best_b = max(hits, key=lambda c: score(c, ~half)[4])
        cross = {f"L{lv}": round((score(best_a, ~half)[lv]
                                  + score(best_b, half)[lv]) / 2, 4)
                 for lv in (4, 3, 2, 1)}
        best = max(hits, key=lambda c: score(c, everything)[4])
        print("cross-fitted decoded:", cross, "chosen (all pool):", best)
        cfg = dict(arch="dual", normalize=True, knn_w=best[0], a3=best[1],
                   a2=best[2], knn_k=5, knn_tau=0.02, lr=args.lr,
                   holdout_crossfit=cross)
        (wdir / "config.json").write_text(json.dumps(cfg, indent=2))
        return

    cfg = json.loads((wdir / "config.json").read_text())
    allr = np.arange(len(rxns))
    flat = np.concatenate(ec_ids)
    off = np.concatenate([[0], np.cumsum([len(e) for e in ec_ids])])
    np.savez(wdir / "labels.npz", flat=flat, off=off, classes=np.array(classes),
             **{f"parent{lv}": parents[lv] for lv in (3, 2, 1)})
    for m in range(args.first, args.first + args.members):
        hidden, epochs = MEMBERS[m % 2]
        mw = export(train_member(X, ec_ids, allr, parents, len(classes),
                                 hidden, epochs, 100 + m, cfg["lr"]))
        mw["R"] = embed_np(mw, X).astype(np.float16)
        np.savez(wdir / f"member{m}.npz", **mw)
        print(f"saved member{m}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
