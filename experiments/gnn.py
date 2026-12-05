"""Graph network classifier over molecular graphs.

Atoms: element, degree, formal charge, H count, aromaticity, ring membership,
hybridisation (51 one-hot values). Bonds: type, ring, conjugation (7 values).
Molecules are normalised like features.py (neutralised, no stereo, [H+]
dropped).

  atom h0      = Linear(atom features)
  each layer   h = LayerNorm(h + MLP(h + sum_j ReLU(h_j + Linear(bond_ij))))
  molecule     sum of atom vectors
  reaction     [|P - R|, P + R] over summed molecule vectors (direction-free)
  head         Linear(1024) -> ReLU -> Dropout -> Linear(768) -> ReLU = embedding,
               with L4/L3/L2/L1 heads as in train.py

Training uses PyTorch (`train_gnn` below); inference (`GNNModel`) is numpy.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ELEMS = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Se", "Si",
         "Fe", "Co", "Mg", "Mn", "Zn", "Cu", "Mo", "Ni", "Na", "K", "Ca",
         "As", "Hg"]
HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2,
       Chem.HybridizationType.SP3, Chem.HybridizationType.SP3D,
       Chem.HybridizationType.SP3D2]
BONDS = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE,
         Chem.BondType.AROMATIC]
N_ATOM = len(ELEMS) + 1 + 7 + 5 + 5 + 2 + len(HYB) + 1   # 51
N_BOND = len(BONDS) + 1 + 2                               # 7
HID, LAYERS = 256, 4
_UNCHARGER = rdMolStandardize.Uncharger()
_ELEM_IDX = {e: i for i, e in enumerate(ELEMS)}


# -- graphs -----------------------------------------------------------------
def mol_graph(smi):
    """SMILES -> (atom features, edge index (2, E), bond features), or None."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    try:
        mol = _UNCHARGER.uncharge(mol)
        Chem.RemoveStereochemistry(mol)
    except Exception:
        pass
    n = mol.GetNumAtoms()
    if n == 0:
        return None
    x = np.zeros((n, N_ATOM), np.float32)
    for a in mol.GetAtoms():
        i, o = a.GetIdx(), 0
        x[i, _ELEM_IDX.get(a.GetSymbol(), len(ELEMS))] = 1
        o += len(ELEMS) + 1
        x[i, o + min(a.GetDegree(), 6)] = 1
        o += 7
        x[i, o + min(max(a.GetFormalCharge(), -2), 2) + 2] = 1
        o += 5
        x[i, o + min(a.GetTotalNumHs(), 4)] = 1
        o += 5
        x[i, o] = a.GetIsAromatic()
        x[i, o + 1] = a.IsInRing()
        o += 2
        h = a.GetHybridization()
        x[i, o + (HYB.index(h) if h in HYB else len(HYB))] = 1
    src, dst, ea = [], [], []
    for b in mol.GetBonds():
        f = np.zeros(N_BOND, np.float32)
        bt = b.GetBondType()
        f[BONDS.index(bt) if bt in BONDS else len(BONDS)] = 1
        f[len(BONDS) + 1] = b.IsInRing()
        f[len(BONDS) + 2] = b.GetIsConjugated()
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        src += [i, j]
        dst += [j, i]
        ea += [f, f]
    ei = np.array([src, dst], np.int64).reshape(2, -1)
    ea = np.array(ea, np.float32).reshape(-1, N_BOND)
    return x, ei, ea


def reaction_molecules(rxns):
    """Unique molecules and, per reaction, (reactant ids, product ids)."""
    index, graphs, sides = {}, [], []
    for rxn in rxns:
        left, _, right = rxn.partition(">>")
        if ">" in left:
            left = left.split(">")[0]
        pair = []
        for side in (left, right):
            ids = []
            for smi in side.split("."):
                if not smi or smi in ("[H+]", "[H]"):
                    continue
                if smi not in index:
                    g = mol_graph(smi)
                    index[smi] = len(graphs) if g is not None else -1
                    if g is not None:
                        graphs.append(g)
                if index[smi] >= 0:
                    ids.append(index[smi])
            pair.append(ids)
        sides.append(tuple(pair))
    return graphs, sides


def batch_graphs(graphs, mol_ids):
    """Concatenate graphs; returns atoms, edges, bond features, atom->mol."""
    xs, eis, eas, owner, off = [], [], [], [], 0
    for k, m in enumerate(mol_ids):
        x, ei, ea = graphs[m]
        xs.append(x)
        eis.append(ei + off)
        eas.append(ea)
        owner.append(np.full(len(x), k, np.int64))
        off += len(x)
    return (np.vstack(xs), np.hstack(eis), np.vstack(eas),
            np.concatenate(owner))


def batch_reactions(graphs, sides, rows):
    """Graph batch plus (reaction, molecule, sign) incidence for `rows`."""
    local, mol_ids, inc = {}, [], []
    for r, i in enumerate(rows):
        for side, ids in enumerate(sides[i]):
            for m in ids:
                if m not in local:
                    local[m] = len(mol_ids)
                    mol_ids.append(m)
                inc.append((r, local[m], side))
    inc = np.array(inc, np.int64).reshape(-1, 3)
    if not mol_ids:
        return None, inc
    return batch_graphs(graphs, mol_ids), inc


# -- numpy forward (inference) ----------------------------------------------
def _ln(h, g, b):
    mu = h.mean(1, keepdims=True)
    var = h.var(1, keepdims=True)
    return (h - mu) / np.sqrt(var + 1e-5) * g + b


def forward_np(w, batch, inc, n_rxn, heads=True):
    """Embeddings (n_rxn, 768) and per-level probabilities for one batch."""
    rep = np.zeros((n_rxn, 2 * HID), np.float32)
    if batch is not None:
        x, ei, ea, owner = batch
        h = x @ w["A_W"] + w["A_b"]
        for l in range(LAYERS):
            msg = np.maximum(h[ei[0]] + ea @ w[f"E{l}_W"] + w[f"E{l}_b"], 0)
            agg = np.zeros_like(h)
            np.add.at(agg, ei[1], msg)
            z = np.maximum((h + agg) @ w[f"M{l}_W1"] + w[f"M{l}_b1"], 0)
            z = z @ w[f"M{l}_W2"] + w[f"M{l}_b2"]
            h = _ln(h + z, w[f"N{l}_g"], w[f"N{l}_b"])
        mol = np.zeros((owner.max() + 1, HID), np.float32)
        np.add.at(mol, owner, h)
        R = np.zeros((n_rxn, HID), np.float32)
        P = np.zeros((n_rxn, HID), np.float32)
        for side, acc in ((0, R), (1, P)):
            sel = inc[:, 2] == side
            np.add.at(acc, inc[sel, 0], mol[inc[sel, 1]])
        rep = np.hstack([np.abs(P - R), P + R])
    hdn = np.maximum(rep @ w["F1_W"] + w["F1_b"], 0)
    e = np.maximum(hdn @ w["F2_W"] + w["F2_b"], 0)
    if not heads:
        return e, None
    probs = {}
    for lv in (4, 3, 2, 1):
        z = e @ w[f"H{lv}"] + w[f"c{lv}"]
        z -= z.max(1, keepdims=True)
        np.exp(z, out=z)
        probs[lv] = z / z.sum(1, keepdims=True)
    return e, probs


def embed_all(w, graphs, sides, rows, block=500, heads=True):
    embs, probs = [], {lv: [] for lv in (4, 3, 2, 1)}
    for s in range(0, len(rows), block):
        part = rows[s:s + block]
        batch, inc = batch_reactions(graphs, sides, part)
        e, p = forward_np(w, batch, inc, len(part), heads)
        embs.append(e)
        if heads:
            for lv in probs:
                probs[lv].append(p[lv])
    return (np.vstack(embs),
            {lv: np.vstack(v) for lv, v in probs.items()} if heads else None)


class GNNModel:
    """Numpy inference; same `parts` contract as model.Model (on rxns)."""

    def __init__(self, wdir):
        wdir = Path(wdir)
        self.cfg = json.loads((wdir / "config.json").read_text())
        lab = np.load(wdir / "labels.npz")
        self.classes = [str(c) for c in lab["classes"]]
        self.parent = {lv: lab[f"parent{lv}"] for lv in (3, 2, 1)}
        flat, off = lab["flat"], lab["off"]
        self.ref_ecs = [flat[off[i]:off[i + 1]] for i in range(len(off) - 1)]
        self.members = []
        for path in sorted(wdir.glob("member*.npz")):
            z = np.load(path)
            self.members.append({k: z[k].astype(np.float32) for k in z.files})
        counts = np.bincount(flat, minlength=len(self.classes))
        self.fallback = self.classes[int(counts.argmax())]

    def _knn(self, q, ref):
        k, tau = self.cfg["knn_k"], self.cfg["knn_tau"]
        out = np.zeros((len(q), len(self.classes)), np.float32)
        sim = q @ ref.T
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        ts = np.take_along_axis(sim, top, 1)
        wt = np.exp((ts - ts.max(1, keepdims=True)) / tau)
        wt /= wt.sum(1, keepdims=True)
        for r in range(len(top)):
            for j, v in zip(top[r], wt[r]):
                out[r, self.ref_ecs[j]] += v / len(self.ref_ecs[j])
        return out

    def parts(self, rxns):
        graphs, sides = reaction_molecules(rxns)
        rows = np.arange(len(rxns))
        n, cfg = len(self.members), self.cfg
        P = {lv: 0.0 for lv in (4, 3, 2, 1)}
        knn = 0.0
        for w in self.members:
            e, p = embed_all(w, graphs, sides, rows)
            for lv in P:
                P[lv] = P[lv] + p[lv] / n
            q = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
            knn = knn + self._knn(q, w["E"]) / n
        return (1 - cfg["knn_w"]) * P[4] + cfg["knn_w"] * knn, P


# -- training (PyTorch) -----------------------------------------------------
def _torch_net(n_out, drop=0.3):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.A = nn.Linear(N_ATOM, HID)
            self.E = nn.ModuleList(nn.Linear(N_BOND, HID) for _ in range(LAYERS))
            self.M = nn.ModuleList(nn.Sequential(
                nn.Linear(HID, HID), nn.ReLU(), nn.Linear(HID, HID))
                for _ in range(LAYERS))
            self.N = nn.ModuleList(nn.LayerNorm(HID) for _ in range(LAYERS))
            self.F1 = nn.Linear(2 * HID, 1024)
            self.F2 = nn.Linear(1024, 768)
            self.drop = nn.Dropout(drop)
            self.heads = nn.ModuleDict({str(lv): nn.Linear(768, n)
                                        for lv, n in n_out.items()})

        def forward(self, x, ei, ea, owner, n_mol, inc, n_rxn):
            h = self.A(x)
            for l in range(LAYERS):
                msg = torch.relu(h[ei[0]] + self.E[l](ea))
                agg = torch.zeros_like(h).index_add_(0, ei[1], msg)
                h = self.N[l](h + self.M[l](h + agg))
            mol = torch.zeros(n_mol, HID).index_add_(0, owner, h)
            R = torch.zeros(n_rxn, HID)
            P = torch.zeros(n_rxn, HID)
            for side, acc in ((0, R), (1, P)):
                sel = inc[:, 2] == side
                acc.index_add_(0, inc[sel, 0], mol[inc[sel, 1]])
            rep = torch.cat([(P - R).abs(), P + R], 1)
            e = torch.relu(self.F2(self.drop(torch.relu(self.F1(rep)))))
            e = self.drop(e)
            return {int(k): head(e) for k, head in self.heads.items()}

    return Net()


def _long(a):
    import torch
    a = np.ascontiguousarray(a, np.int64)
    return torch.frombuffer(bytearray(a.tobytes()),
                            dtype=torch.int64).reshape(a.shape)


def train_gnn(graphs, sides, levels, sel, seed, epochs, lr=1e-3, batch=256):
    """Train one member on reactions `sel`; returns numpy weights."""
    import time

    import torch
    import torch.nn.functional as F

    from train import LEVEL_W, soft_target, to_t
    from train_dual import to_np

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_out = {lv: len(levels[lv]["names"]) for lv in levels}
    Y = {lv: soft_target(levels[lv], sel, n_out[lv]) for lv in levels}
    net = _torch_net(n_out)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(sel) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=steps, pct_start=max(0.1, 3 / steps))
    for ep in range(epochs):
        net.train()
        order = rng.permutation(len(sel))
        t0, tot = time.time(), 0.0
        for s in range(0, len(order), batch):
            b = order[s:s + batch]
            g, inc = batch_reactions(graphs, sides, sel[b])
            if g is None:
                continue
            x, ei, ea, owner = g
            out = net(to_t(x), _long(ei), to_t(ea), _long(owner),
                      int(owner.max()) + 1, _long(inc), len(b))
            loss = sum(LEVEL_W[lv] * -(to_t(Y[lv][b].toarray())
                                       * F.log_softmax(out[lv], 1)).sum(1).mean()
                       for lv in out)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        print(f"  gnn seed {seed} epoch {ep + 1}/{epochs} "
              f"loss {tot / len(sel):.3f} ({time.time() - t0:.0f}s)",
              flush=True)
    net.eval()
    return export_gnn(net)


def export_gnn(net):
    from train_dual import to_np
    w = {"A_W": to_np(net.A.weight.T), "A_b": to_np(net.A.bias),
         "F1_W": to_np(net.F1.weight.T), "F1_b": to_np(net.F1.bias),
         "F2_W": to_np(net.F2.weight.T), "F2_b": to_np(net.F2.bias)}
    for l in range(LAYERS):
        w[f"E{l}_W"] = to_np(net.E[l].weight.T)
        w[f"E{l}_b"] = to_np(net.E[l].bias)
        w[f"M{l}_W1"] = to_np(net.M[l][0].weight.T)
        w[f"M{l}_b1"] = to_np(net.M[l][0].bias)
        w[f"M{l}_W2"] = to_np(net.M[l][2].weight.T)
        w[f"M{l}_b2"] = to_np(net.M[l][2].bias)
        w[f"N{l}_g"] = to_np(net.N[l].weight)
        w[f"N{l}_b"] = to_np(net.N[l].bias)
    for lv in (4, 3, 2, 1):
        w[f"H{lv}"] = to_np(net.heads[str(lv)].weight.T)
        w[f"c{lv}"] = to_np(net.heads[str(lv)].bias)
    return w
