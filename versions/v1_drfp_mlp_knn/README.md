---
license: cc-by-4.0
tags:
  - chemistry
  - enzyme
  - leak-curber
---

# DRFP nearest-neighbour baseline — Leak-CURBER enzyme retrieval

Predicts a fully specified EC number from a reaction SMILES.

## Method

Two scorers over the same DRFP reaction fingerprint (2048 bits, folded),
blended 0.6 / 0.4:

- an MLP classifier, 2048 -> 1024 -> 6533 EC classes, trained with soft targets
  placing 1/n mass on each of a reaction's n recorded ECs, which matches the
  leaderboard's fractional credit rule;
- similarity-weighted k-nearest-neighbour retrieval over 62,720 unique training
  reactions, k = 25, each neighbour weighted `tanimoto ** 3` and split across
  its recorded ECs.

The blend weight was tuned on a held-out 8% slice of training. CPU only.

## Files

| File | Purpose |
|---|---|
| `predict.py` | Entry point: `python /app/predict.py --input X.parquet --output Y.jsonl` |
| `model.py` | Inference core — `Model().predict([rxn_smiles]) -> [[ec, ...]]` |
| `index_fp.npy` | Bit-packed DRFP fingerprints, 62,720 reactions (16 MB) |
| `index_ec.npz` | EC numbers per reaction plus the 6,533-entry EC vocabulary |
| `mlp.npz` | MLP weights, float16 (16 MB) |
| `Dockerfile` | Linux x86-64, Python at `/usr/local/bin/python`, workdir `/app` |

Identical reaction strings are grouped keeping the first ID; repeat IDs are not
emitted. Reactions are not canonicalized.

## Resource use

Measured on one core over the 4,849 unique validation inputs: about 3 s model
load and 106 s inference, well inside the 15-minute budget. Peak memory is
roughly 1.5 GB against the 16 GB limit. Output is under 500 KB, inside the
16 MiB per-file cap.

## Expected accuracy

On a held-out 8% slice of training:

| | L4 | L3 | L2 | L1 |
|---|---|---|---|---|
| kNN only | 0.504 | 0.781 | 0.814 | 0.909 |
| MLP only | 0.599 | 0.851 | 0.880 | 0.926 |
| blend (0.6) | 0.602 | 0.851 | 0.882 | 0.929 |

That slice is easier than the real validation set, so expect lower absolute
numbers in practice.

## Rebuilding the index

Both components are derived only from `train.parquet` of
`starkAhmed43/leak-curber-enzyme-retrieval`: DRFP-encode each unique
`rxn_smiles`, drop reactions that fail to encode, bit-pack the fingerprints and
store the EC numbers recorded for each; then train the MLP on the same
fingerprints with soft EC targets.
