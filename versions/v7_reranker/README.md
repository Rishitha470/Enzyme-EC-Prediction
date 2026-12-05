---
license: cc-by-4.0
tags:
- leak-curber
- enzyme
- leaderboard
---
# Leak CURBER enzyme retrieval: v7 fingerprint ensemble + reaction BERT + learned re-ranker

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

Five groups of networks, 18 in total:

| Group | Members | Input | Network |
|---|---|---|---|
| Morgan classifier | 3 | Morgan blocks | MLP 8192 → 1536 → 768 with L4/L3/L2/L1 heads |
| Morgan+DRFP classifier | 3 | Morgan + DRFP | MLP 10240 → 1536 → 768 with L4/L3/L2/L1 heads |
| Atom-pair classifier | 3 | atom-pair blocks | MLP 6144 → 1536 → 768 with L4/L3/L2/L1 heads |
| Fine-tuned rxnfp BERT | 1 | normalised reaction SMILES tokens | rxnfp BERT (12 layers, 256) → 768 with L4/L3/L2/L1 heads |
| Dual encoder | 8 | Morgan + DRFP | reaction tower (→ H → 256, H = 1024/2048) × EC tower |

- **Classifiers:** trained with soft targets (1/n per recorded EC) at every level, reversed-reaction augmentation, 20 epochs. Each blends 0.6·network + 0.4·kNN in its 768-d embedding space (k = 10).
- **Dual encoders:**
  - The EC vector is the sum of learned L1, L2, L3 and L4 prefix embeddings. The L4 term is dropped at random in training, so rare ECs lean on their subclass and class.
  - Logits are a learned temperature times cosine similarity, trained with label smoothing 0.1.
  - Each blends 0.85·network + 0.15·kNN in its 256-d embedding space (k = 5).
- **Reaction BERT** (`bert_np.py`): the pretrained rxnfp BERT (Schwaller et al., Nat. Mach. Intell. 2021, MIT licence), fine-tuned for EC prediction on a Kaggle GPU (`bert_ec.ipynb`). It is trained with soft targets at all four levels, random molecule order and reversed reactions, and blends 0.6·network + 0.4·kNN on its [CLS] vector (k = 10). At inference the encoder runs in ONNX Runtime (`bert_encoder.onnx`, exported by `export_bert_onnx.py`). It matches the GPU model on its check set: 16/16 top-1, probabilities within 1e-4.
- **Final score:** `s5 = 0.6·s_classifiers + 0.4·s_dual`, then `s = 0.65·s5 + 0.35·s_BERT`; `score = log s + 0.25·log p_L3(parent subclass)`, with p_L3 averaged over the three classifier groups and BERT.
- **Stage-2 re-ranker** (`rerank.py`): for reactions scored by BERT, the blend's top 20 candidate ECs are re-scored by 600 gradient-boosted trees (fitted with scikit-learn on the val-like holdout, evaluated in numpy at inference). Per candidate, the trees see each component's probability, its relative probability and rank, whether that component ranks it first, how many components agree, the classifiers' and BERT's L3 probabilities, subclass and class sums of the blend, and the EC's training frequency. BERT's L4 probabilities keep their top 100 ECs, as in the holdout the trees were fitted on.
- **Time budget:** the fingerprint ensemble is computed for every input first. BERT is then applied shortest reactions first, until 540 s after start (`time_budget_s` in `weights/config.json`). Any reaction it does not reach keeps the fingerprint-ensemble prediction, so a slow machine cannot exceed the evaluation limit.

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
| v5 blend (+ atom-pair classifier, 4 duals) | 0.596 | 0.824 | 0.861 | 0.909 |
| BERT alone (network + kNN) | 0.574 | 0.829 | 0.868 | 0.919 |
| v6 blend (v5 + BERT, share 0.35) | 0.604 | 0.834 | 0.869 | 0.918 |
| **v7: v6 + re-ranker** (5-fold cross-fitted, mean of 3 repeats) | **0.612** | 0.846 | 0.879 | 0.925 |

Leaderboard (L4): v4 0.603, v5 0.612, v6 0.618. The kNN indices stay float16 in memory, which keeps resident weights near 2.4 GB.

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
