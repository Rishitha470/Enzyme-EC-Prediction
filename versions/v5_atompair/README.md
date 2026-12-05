---
license: cc-by-4.0
tags:
- leak-curber
- enzyme
- leaderboard
---
# Leak CURBER enzyme retrieval: v5 classifier + dual-encoder ensemble

Predicts one EC number per reaction SMILES. CPU-only inference:
`python /app/predict.py --input INPUT.parquet --output OUTPUT.jsonl`.

## Features

- **Normalisation:** before fingerprinting, each molecule is neutralised (RDKit `Uncharger`) and its stereo is removed, and `[H+]` is dropped. Train writes molecules mostly charged, val mostly neutral. The reaction strings themselves are never altered.
- **Directional Morgan blocks** (`features.py`, 8,192 values): log1p of Morgan counts summed per side.
  - gained, lost and kept substructures at radius 2 (2048 bits each);
  - gained and lost at radius 1 (1024 bits each).
- **DRFP** (`drfp_feats.py`, 2,048 bits, radius 3, rings) of the normalised reaction.
- **Directional atom-pair counts** (`features.py`, 6,144 values): gained, lost and kept atom pairs (2048 bits each).

## Model (`model_v4.py`)

Four groups of networks, 17 in total:

| Group | Members | Input | Network |
|---|---|---|---|
| Morgan classifier | 3 | Morgan blocks | MLP 8192 → 1536 → 768 with L4/L3/L2/L1 heads |
| Morgan+DRFP classifier | 3 | Morgan + DRFP | MLP 10240 → 1536 → 768 with L4/L3/L2/L1 heads |
| Atom-pair classifier | 3 | atom-pair blocks | MLP 6144 → 1536 → 768 with L4/L3/L2/L1 heads |
| Dual encoder | 8 | Morgan + DRFP | reaction tower (→ H → 256, H = 1024/2048) × EC tower |

- **Classifiers:** trained with soft targets (1/n per recorded EC) at every level, reversed-reaction augmentation, 20 epochs. Each blends 0.6·network + 0.4·kNN in its 768-d embedding space (k = 10).
- **Dual encoders:**
  - The EC vector is the sum of learned L1, L2, L3 and L4 prefix embeddings. The L4 term is dropped at random in training, so rare ECs lean on their subclass and class.
  - Logits are a learned temperature times cosine similarity, trained with label smoothing 0.1.
  - Each blends 0.85·network + 0.15·kNN in its 256-d embedding space (k = 5).
- **Final score:** `log(0.6·s_classifiers + 0.4·s_dual) + 0.25·log p_L3(parent subclass)`, where s_classifiers averages the three classifier groups.

## Local validation

The holdout imitates the leak-curbed split:
- a 15% pool of training reactions that share no reactant or product side with the remaining 85%;
- weighted so that its joint distribution of reaction length and best DRFP similarity to training matches the public val inputs (no labels used).

Same holdout, one member per classifier group:

| | L4 | L3 | L2 | L1 |
|---|---|---|---|---|
| Morgan classifier (our v3 recipe) | 0.565 | 0.805 | 0.848 | 0.904 |
| Morgan+DRFP classifier + L3 term | 0.571 | 0.820 | 0.862 | 0.905 |
| dual encoder | 0.558 | 0.805 | 0.844 | 0.893 |
| v4 blend (Morgan + DRFP classifiers, 2 duals) | 0.587 | 0.823 | 0.863 | 0.911 |
| atom-pair classifier alone | 0.551 | 0.797 | 0.838 | 0.891 |
| **v5 blend** (+ atom-pair classifier, 4 duals) | **0.596** | **0.824** | **0.861** | **0.909** |

Leaderboard for v4: L4 0.603. Inference on the 4,849 val inputs takes about 7 minutes on 2 threads. The kNN indices stay float16 in memory, which keeps resident weights near 2.4 GB.

## Reproduce

```bash
python drfp_feats.py --input ../data/train.parquet --output ../cache/drfp_train.npz
python train.py --train ../data/train.parquet --mode full --members 3 --out weights/mlp_morgan
python train.py --train ../data/train.parquet --mode full --members 3 --seed0 10 --out weights/mlp_drfp
python train.py --train ../data/train.parquet --mode full --members 3 --seed0 20 --out weights/mlp_atompair
python train_dual.py --mode full --members 8 --out weights/dual
```

Each group's `config.json` holds its settings. Training needs PyTorch (CPU is enough). Inference needs only numpy, pandas, pyarrow, RDKit and drfp; RDKit is pinned to the version used in training.

Only the public training split was used. EC vocabulary: ExPASy ENZYME release 02-Sep-2026 (SIB, CC BY 4.0). DRFP: Probst et al., 2022 (MIT licence).
