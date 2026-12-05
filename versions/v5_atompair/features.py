"""Directional Morgan reaction features.

For each reaction, Morgan count fingerprints are summed over reactants (R)
and products (P). The feature vector is log1p of these blocks:

  gained  = max(P - R, 0)   radius 2, 2048 bits
  lost    = max(R - P, 0)   radius 2, 2048 bits
  kept    = min(R, P)       radius 2, 2048 bits
  gained1 = max(P - R, 0)   radius 1, 1024 bits   (coarser reaction centre)
  lost1   = max(R - P, 0)   radius 1, 1024 bits

Reversing a reaction swaps gained and lost, so augmentation needs no
re-encoding: see `reverse`.

With NORMALIZE on, each molecule is neutralised and stripped of stereo
before fingerprinting, and [H+] is dropped. Train writes molecules mostly
charged and val mostly neutral; this makes both share fingerprints. The
reaction strings themselves are never changed.
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

B2, B1 = 2048, 1024
NFEAT = 3 * B2 + 2 * B1
_GEN2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=B2)
_GEN1 = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=B1)
_UNCHARGER = rdMolStandardize.Uncharger()
_CACHE: dict[tuple[str, bool], tuple[np.ndarray, np.ndarray]] = {}
NORMALIZE = True  # set from config by train.py / model.py
_ZERO = (np.zeros(B2, np.float32), np.zeros(B1, np.float32))


def _mol_fp(smi):
    key = (smi, NORMALIZE)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    if NORMALIZE and smi in ("[H+]", "[H]"):
        _CACHE[key] = _ZERO
        return _ZERO
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        mol = Chem.MolFromSmiles(smi, sanitize=False)
        if mol is not None:
            try:
                mol.UpdatePropertyCache(strict=False)
                Chem.GetSymmSSSR(mol)
            except Exception:
                mol = None
    if mol is not None and NORMALIZE:
        try:
            mol = _UNCHARGER.uncharge(mol)
            Chem.RemoveStereochemistry(mol)
        except Exception:
            pass
    if mol is None:
        out = _ZERO
    else:
        out = (_GEN2.GetCountFingerprintAsNumPy(mol).astype(np.float32),
               _GEN1.GetCountFingerprintAsNumPy(mol).astype(np.float32))
    _CACHE[key] = out
    return out


def _side(smiles):
    a2 = np.zeros(B2, np.float32)
    a1 = np.zeros(B1, np.float32)
    for smi in smiles.split("."):
        if smi:
            f2, f1 = _mol_fp(smi)
            a2 += f2
            a1 += f1
    return a2, a1


def featurize(rxns):
    """List of reaction SMILES -> float32 array (n, NFEAT)."""
    out = np.zeros((len(rxns), NFEAT), np.float32)
    for i, rxn in enumerate(rxns):
        left, _, right = rxn.partition(">>")
        if ">" in left:  # reactants>agents>products form
            left = left.split(">")[0]
        r2, r1 = _side(left)
        p2, p1 = _side(right)
        d2, d1 = p2 - r2, p1 - r1
        out[i, :B2] = np.maximum(d2, 0)
        out[i, B2:2 * B2] = np.maximum(-d2, 0)
        out[i, 2 * B2:3 * B2] = np.minimum(r2, p2)
        out[i, 3 * B2:3 * B2 + B1] = np.maximum(d1, 0)
        out[i, 3 * B2 + B1:] = np.maximum(-d1, 0)
    np.log1p(out, out=out)
    return out


def reverse(x):
    """Features of the reversed reactions (swap gained/lost blocks)."""
    y = x.copy()
    y[:, :B2], y[:, B2:2 * B2] = x[:, B2:2 * B2], x[:, :B2]
    o = 3 * B2
    y[:, o:o + B1], y[:, o + B1:NFEAT] = x[:, o + B1:NFEAT], x[:, o:o + B1]
    return y


_NORM_SMI: dict[str, str] = {}


def _norm_smiles(smi):
    hit = _NORM_SMI.get(smi)
    if hit is not None:
        return hit
    out = smi
    mol = Chem.MolFromSmiles(smi)
    if mol is not None:
        try:
            mol = _UNCHARGER.uncharge(mol)
            Chem.RemoveStereochemistry(mol)
            out = Chem.MolToSmiles(mol)
        except Exception:
            pass
    _NORM_SMI[smi] = out
    return out


def normalize_rxn(rxn):
    """Reaction SMILES rebuilt from normalised molecules ([H+] dropped).

    Used only as model input; the original string is kept for grouping
    and output.
    """
    left, _, right = rxn.partition(">>")
    if ">" in left:
        left = left.split(">")[0]
    sides = []
    for side in (left, right):
        mols = [_norm_smiles(s) for s in side.split(".")
                if s and s not in ("[H+]", "[H]")]
        sides.append(".".join(mols))
    return ">>".join(sides)


# -- atom-pair view -----------------------------------------------------------
# Same directional layout as the Morgan radius-2 blocks (gained | lost | kept,
# 2048 each), so `reverse` also works on these features.
_GEN_AP = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=B2)
_AP_CACHE: dict[tuple[str, bool], np.ndarray] = {}
NFEAT_AP = 3 * B2


def _mol_ap(smi):
    key = (smi, NORMALIZE)
    hit = _AP_CACHE.get(key)
    if hit is not None:
        return hit
    out = np.zeros(B2, np.float32)
    if not (NORMALIZE and smi in ("[H+]", "[H]")):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            if NORMALIZE:
                try:
                    mol = _UNCHARGER.uncharge(mol)
                    Chem.RemoveStereochemistry(mol)
                except Exception:
                    pass
            out = _GEN_AP.GetCountFingerprintAsNumPy(mol).astype(np.float32)
    _AP_CACHE[key] = out
    return out


def featurize_ap(rxns):
    """List of reaction SMILES -> float32 array (n, NFEAT_AP)."""
    out = np.zeros((len(rxns), NFEAT_AP), np.float32)
    for i, rxn in enumerate(rxns):
        left, _, right = rxn.partition(">>")
        if ">" in left:
            left = left.split(">")[0]
        r = sum((_mol_ap(s) for s in left.split(".") if s),
                np.zeros(B2, np.float32))
        p = sum((_mol_ap(s) for s in right.split(".") if s),
                np.zeros(B2, np.float32))
        d = p - r
        out[i, :B2] = np.maximum(d, 0)
        out[i, B2:2 * B2] = np.maximum(-d, 0)
        out[i, 2 * B2:] = np.minimum(r, p)
    np.log1p(out, out=out)
    return out
