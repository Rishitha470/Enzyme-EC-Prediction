---
license: cc-by-4.0
tags:
- leak-curber
- enzyme
- leaderboard
---
# Leak CURBER enzyme retrieval: directional Morgan MLP ensemble (v3, normalised)

Predicts one EC number per reaction SMILES. CPU-only inference:
`python /app/predict.py --input INPUT.parquet --output OUTPUT.jsonl`.

## Features (`features.py`)

Morgan count fingerprints from RDKit are summed over the reactants (R) and products (P) of each reaction. The model sees log1p of five blocks, 8,192 values in total:

| Block | Meaning | Radius | Bits |
|---|---|---|---|
| gained | max(P − R, 0) | 2 | 2048 |
| lost | max(R − P, 0) | 2 | 2048 |
| kept | min(R, P) | 2 | 2048 |
| gained | max(P − R, 0) | 1 | 1024 |
| lost | max(R − P, 0) | 1 | 1024 |

Reversing a reaction swaps the gained and lost blocks. Training uses this for augmentation.

**Normalisation (new in v3).** Before fingerprinting, each molecule is neutralised (RDKit `Uncharger`) and its stereo is removed, and `[H+]` is dropped. The reaction strings themselves are never altered. Train writes molecules mostly charged (`[H+]` in 30% of reactions) and val mostly neutral (3%). After normalisation, the share of val molecules also seen in train rises from 74% to 80%.

## Model (`train.py`, `model.py`)

- **Ensemble:** 5 MLPs, each 8192 → 1536 → 768, with ReLU and dropout. Each has four output heads, one per EC level (L4, L3, L2, L1). Members differ only in their random seed.
- **Loss:** soft cross-entropy at every level. A reaction with n recorded ECs puts 1/n mass on each of them, matching the leaderboard's fractional credit rule. Level weights are 1.0, 0.5, 0.3 and 0.2.
- **Training:** reversed-reaction augmentation with p = 0.3; AdamW with a one-cycle learning-rate schedule; 20 epochs.
- **Retrieval:** k-nearest-neighbour voting in each member's 768-d embedding space. Cosine similarity, k = 10, softmax weights with τ = 0.03; each neighbour's vote is split equally among its ECs.
- **Decoding:** `0.6·p_mlp + 0.4·p_knn`. On the holdout, the hierarchical L3 term no longer helped, so its weight is 0.

The decoding weights were tuned on a local holdout of 10% of the reactions. Held-out reactions share no reactant or product side with the training part, which mimics the leak-curbed validation split.

## Local holdout (one member, side-disjoint)

| | L4 | L3 | L2 | L1 |
|---|---|---|---|---|
| MLP only | 0.636 | 0.878 | 0.902 | 0.935 |
| kNN only | 0.631 | 0.876 | 0.901 | 0.935 |
| blend | 0.642 | 0.881 | 0.904 | 0.937 |

This holdout comes from train and shares train's notation, so it cannot show the gain from normalisation on val.

These are local numbers, not leaderboard forecasts.

## Reproduce

```bash
python train.py --train ../data/train.parquet --mode holdout --members 1 --normalize 1   # tune, writes weights/config.json
python train.py --train ../data/train.parquet --mode full --members 5      # final weights
```

Training needs PyTorch (CPU is enough). Inference needs only numpy, pandas, pyarrow and RDKit. RDKit is pinned to the version used in training so the fingerprints match.

Only the public training split was used. EC vocabulary: ExPASy ENZYME release 02-Sep-2026 (SIB, CC BY 4.0).
