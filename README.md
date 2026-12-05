# Enzyme EC-number prediction from reaction SMILES

Predicting which enzyme class (EC number) catalyses a chemical reaction, given only the reaction as text. Built for the **Leak CURBER enzyme-retrieval benchmark**, where the validation and test reactions are deliberately dissimilar to the training reactions, so memorising the training set does not work.

**Final result:** an ensemble of 18 neural networks (fingerprint MLPs, dual encoders and a fine-tuned reaction BERT).

| | L4 (full EC) | L3 | L2 | L1 |
|---|---|---|---|---|
| Validation leaderboard | **0.618** | 0.868 | 0.924 | 0.954 |
| Hidden test set | **0.549** | 0.805 | 0.893 | 0.935 |

It finished **5th** on the final test ranking. Validation L4 accuracy went from 0.300 (v1) to 0.618 (v6) over seven submitted versions, all of which are in [`versions/`](versions/).

---

## The task

- **Input:** a reaction SMILES, e.g. `BrCCBr.O>>OCCBr.Br`. Molecules left of `>>` are consumed and those on the right are produced; `.` separates molecules.
- **Output:** a ranked list of EC numbers, e.g. `3.8.1.5`. An EC number has four levels: class → subclass → sub-subclass → serial number.
- **Metric:** top-1 accuracy at each level (L1–L4), ranked by **L4**. A reaction with *n* recorded ECs gives 1/*n* credit for predicting any one of them.
- **Constraints:** offline CPU inference in Docker with 2 cores and 16 GB RAM. The whole validation set (4,849 reactions), including model loading, must finish within **15 minutes**.

## The data, and why it is hard

- **Training:** 96,966 rows = 63,280 unique reactions, 6,541 distinct ECs. 23% of reactions have more than one EC.
- **Leak-curbed split:** no validation reaction appears in training. The median nearest-neighbour DRFP Tanimoto similarity from a validation reaction to training is **0.46** (it is 1.00 within training).
- **Notation shift:** training mostly writes molecules in their charged form and validation mostly in neutral form. For example, acetate is `CC(=O)[O-]` in training and `CC(=O)O` in validation, and `[H+]` appears in 30% of training reactions but only 3% of validation ones.

---

## Final model (v6)

```
reaction SMILES ──► normalise molecules ──► features
   │
   ├─ 9 MLP classifiers (3 feature views × 3 seeds), each 0.6·network + 0.4·kNN ──► mean = s_mlp
   ├─ 8 dual encoders, each 0.85·network + 0.15·kNN                              ──► mean = s_dual
   │      s5 = 0.6·s_mlp + 0.4·s_dual
   ├─ fine-tuned rxnfp BERT, 0.6·network + 0.4·kNN                               ──► s_bert
   │      s  = 0.65·s5 + 0.35·s_bert     (BERT runs shortest-first within a 540 s budget)
   ▼
score(EC) = log s(EC) + 0.25·log P(L3 subclass of EC)  ──► top-ranked ECs
```

### Preprocessing: molecule normalisation
Each molecule is neutralised (RDKit `Uncharger`), stripped of stereochemistry, and `[H+]` is dropped before featurisation. This makes `CC(=O)[O-]` and `CC(=O)O` give identical fingerprints, and it raised the share of validation molecules also seen in training from 74% to 80%. Original reaction strings are never altered.

### Features (three views of the same reaction)
| View | Size | What it encodes |
|---|---|---|
| Directional Morgan counts | 8,192 | substructures **gained**, **lost** and **kept** between reactants and products (radius 2: 3 × 2,048; radius 1 gained/lost: 2 × 1,024), log(1 + count) |
| DRFP | 2,048 bits | symmetric difference of substructures between the two sides (Probst et al., 2022) |
| Directional atom-pair counts | 6,144 | gained / lost / kept atom pairs (3 × 2,048) |

An enzyme class is defined by the transformation it performs, so the features describe the **change**, not the whole molecule.

### Models
**1. MLP classifiers (9 networks)**: `train.py`, `model.py`
- Architecture: input → 1,536 → 768 (ReLU, dropout 0.3, input dropout 0.1) → four softmax heads for L4 (6,541), L3 (271), L2 (76) and L1 (7).
- Three networks per view (Morgan, Morgan + DRFP, atom-pair), each with a different random seed.
- Soft targets: 1/*n* on each recorded EC, which matches the scoring rule. Level loss weights are 1.0 / 0.5 / 0.3 / 0.2 (L4 → L1); the auxiliary heads teach the shared layers the EC hierarchy.
- Training: AdamW (lr 1e-3, weight decay 1e-4), one-cycle schedule, 20 epochs, batch 256. Reversed-reaction augmentation with p = 0.3 (swaps the gained and lost blocks).
- kNN in the learned 768-d embedding: k = 10, softmax weights with τ = 0.03.

**2. Dual encoders (8 networks)**: `train_dual.py`, `model_dual.py`
- Reaction tower: Morgan + DRFP (10,240) → 1,024 or 2,048 → 256.
- EC tower: `e(EC) = E1[L1] + E2[L2] + E3[L3] + E4[L4]`, so sibling ECs share most of their vector and rare ECs borrow from their family. The L4 term is dropped 20% of the time in training.
- Logits = learned temperature × cosine similarity. Label smoothing 0.1; AdamW, one-cycle schedule, 14 or 17 epochs, batch 512.
- Weaker alone than an MLP (0.558 vs 0.565 on the holdout), but its errors differ, so it was the largest single gain in the ensemble.

**3. Fine-tuned reaction BERT (1 network)**: `bert_ec.ipynb`, `export_bert_onnx.py`, `bert_np.py`
- Starts from the pretrained **rxnfp** BERT (Schwaller et al., 2021): 12 layers, hidden size 256, 4 heads.
- Head: [CLS] → Linear 768 + ReLU → dropout 0.2 → L4/L3/L2/L1 heads, with the same soft targets and level weights as the MLPs.
- Fine-tuned on a Kaggle GPU: AdamW with lr 1e-4 for the body and 1e-3 for the heads, 6% warm-up then linear decay, 15 epochs, batch 64, fp16, gradient clipping. Augmentation: shuffled molecule order and reversed reactions.
- Exported to ONNX and run on CPU with ONNX Runtime; it matched the GPU model on 16/16 check reactions. It is the strongest single model (0.574 on the holdout).

**Decoding:** the blended L4 probability is multiplied by the L3 head's subclass probability raised to the power 0.25. This gentle tie-breaker favours the subclass the more reliable L3 head believes in, and never reorders siblings.

**Time budget:** the fingerprint ensemble scores every reaction first. BERT is then applied shortest-first until 540 s have elapsed (82–90% of validation reactions), and the rest keep the fingerprint prediction. The run therefore cannot exceed the limit.

---

## Version history

| Version | Main change | Val L4 | L3 | L2 | L1 |
|---|---|---|---|---|---|
| [v1](versions/v1_drfp_mlp_knn/) | DRFP fingerprint, one MLP + Tanimoto kNN | 0.300 | 0.557 | 0.658 | 0.774 |
| [v2](versions/v2_directional_morgan/) | Directional (gained/lost/kept) Morgan features, 5 MLPs with hierarchical heads, RDKit pinned | 0.582 | 0.846 | 0.908 | 0.946 |
| [v3](versions/v3_normalisation/) | Molecule normalisation | 0.586 | 0.841 | 0.906 | 0.944 |
| [v4](versions/v4_dual_encoders/) | + Morgan+DRFP MLPs, + 4 dual encoders | 0.603 | 0.857 | 0.914 | 0.948 |
| [v5](versions/v5_atompair/) | + atom-pair MLPs, 8 dual encoders | 0.612 | 0.859 | 0.915 | 0.949 |
| **[v6](versions/v6_bert_final/)** | **+ fine-tuned rxnfp BERT (final)** | **0.618** | **0.868** | **0.924** | **0.954** |
| [v7](versions/v7_reranker/) | + gradient-boosted re-ranker (not selected) | 0.616 | – | – | – |

- **v1 → v2:** v1 scored 0.60 on a random local split but 0.30 on the leaderboard. A random split leaks near-duplicates, and the suspected cause of the low score is an RDKit version mismatch between training and the Docker image. From v2 on, RDKit is pinned and features describe the reaction change.
- **v2 → v3:** normalisation fixes the charged/neutral notation shift (+0.004).
- **v3 → v5:** adding *different* model types and feature views helped more than strengthening one model.
- **v6:** BERT helps most at the L3 and L2 levels.
- **v7:** 600 gradient-boosted trees re-scored the top-20 candidates. +0.008 on the holdout but −0.002 on validation: it was fitted on single-model outputs and applied to ensemble outputs.

### Other models tried (in [`experiments/`](experiments/))
- **Graph neural network** (`gnn.py`): GINE-style message passing over atoms (51 features) and bonds (7 features), 4 layers, hidden size 256. It scored 0.49 alone and was still undertrained after 15 CPU epochs; it added at most +0.002 to the blend, so it was dropped.
- **Int8-quantised BERT:** only 1.3× faster and changed 1.75% of its top-1 predictions, so it was rejected.

---

## Local validation that matched the leaderboard

A random split overestimates accuracy because near-duplicates leak. The holdout used for every decision from v3 on works like this:
1. Hold out **15%** of reactions such that **no held-out reaction shares a whole reactant side or product side** with the training part (`train.side_split`).
2. **Reweight** the held-out reactions so that their joint distribution of (reaction length, best DRFP similarity to training) matches the public validation inputs (`train_dual.val_like_weights`). Only validation *inputs* are used, never labels.

| Recipe | Weighted holdout L4 | Leaderboard L4 |
|---|---|---|
| v3 | 0.565 | 0.586 |
| v4 | 0.587 | 0.603 |
| v5 | 0.596 | 0.612 |
| v6 | 0.604 | 0.618 |

The holdout reads 0.014–0.021 low but **ranks every version in the same order** as the leaderboard.

**Component analysis (same holdout):**

| Configuration | L4 |
|---|---|
| Atom-pair MLP alone | 0.551 |
| Dual encoder alone | 0.558 |
| Morgan MLP alone | 0.565 |
| BERT alone | 0.574 |
| Morgan + Morgan+DRFP MLPs | 0.573 |
| + dual encoders (v4) | 0.587 |
| + atom-pair MLPs (v5) | 0.596 |
| + BERT (v6) | 0.604 |

## Engineering notes
- **Fitting in 15 minutes:** v5 first took 36 minutes because 3.5 GB of float32 kNN tables caused memory swapping. Keeping them in float16 and computing similarities in chunks brought it to 413 s with identical predictions.
- **BERT on CPU:** a pure-numpy encoder was far too slow, partly because of a silent float64 upcast. Exporting to ONNX Runtime made the full validation set take about 7 minutes.
- **Reproducibility:** RDKit and the other dependencies are pinned in each `requirements.txt`, and every Docker build runs `check.py` so a model that cannot load fails at build time.

## Known limitations
- BERT covers only 82–90% of inputs within the time budget.
- Blend weights (0.4, 0.35, 0.25) were chosen from a few values on a single holdout, whose effective sample size is about 1,800.
- Normalisation removes stereochemistry, so stereo-specific enzymes cannot be distinguished.
- The BERT tokenizer regex splits the `>>` arrow into two `[UNK]` tokens rather than rxnfp's single `>>` token. It is consistent between training and inference, but it does not reuse the pretrained arrow embedding.

---

## Repository layout

```
versions/
  v1_drfp_mlp_knn/        inference code of the first submission
  v2_directional_morgan/  note: v2 = v3 code with normalisation off
  v3_normalisation/
  v4_dual_encoders/
  v5_atompair/
  v6_bert_final/          ← final model
  v7_reranker/
experiments/              GNN and holdout evaluation scripts
```

Each version folder is a self-contained submission: `predict.py` (entry point), model code, `Dockerfile`, pinned `requirements.txt` and the `weights/**/config.json` files with every hyperparameter. **Trained weights (about 1.8 GB for v6) and the benchmark data are not included.**

### Final model files (`versions/v6_bert_final/`)
| File | Role |
|---|---|
| `predict.py` | entry point: `python predict.py --input X.parquet --output Y.jsonl` |
| `model_v4.py` | the ensemble: blending, BERT time budget, L3 decoding (the class was introduced in v4 and extended in v5/v6) |
| `model.py`, `model_dual.py`, `bert_np.py` | inference for the MLPs, dual encoders and BERT (each with kNN) |
| `features.py`, `drfp_feats.py` | normalisation and the Morgan, atom-pair and DRFP features |
| `train.py`, `train_dual.py` | training of the MLPs and dual encoders, val-like holdout |
| `make_bert_data.py` | builds the BERT training table (normalised reactions, ECs, holdout split) |
| `bert_ec.ipynb` | BERT fine-tuning on a Kaggle GPU |
| `export_bert_onnx.py` | converts the fine-tuned BERT to ONNX for CPU inference |

## Reproducing v6
Put `train.parquet` and `val_inputs.parquet` in `versions/data/`, then from `versions/v6_bert_final/`:

```bash
pip install -r requirements.txt torch           # torch is needed for training only
python drfp_feats.py --input ../data/train.parquet --output ../cache/drfp_train.npz
python drfp_feats.py --input ../data/val_inputs.parquet --output ../cache/drfp_val.npz
python train.py --train ../data/train.parquet --mode full --members 3 --out weights/mlp_morgan
python train.py --train ../data/train.parquet --mode full --members 3 --seed0 10 --out weights/mlp_drfp
python train.py --train ../data/train.parquet --mode full --members 3 --seed0 20 --out weights/mlp_atompair
python train_dual.py --mode full --members 8 --out weights/dual
python make_bert_data.py --train ../data/train.parquet --out bert_data.parquet
# upload bert_data.parquet to Kaggle as a dataset and run bert_ec.ipynb on a GPU, then put into weights/bert/:
#   bert_full.npz and vocab.txt (notebook outputs), config.json renamed to bert_config.json,
#   and a copy of weights/mlp_morgan/labels.npz
python export_bert_onnx.py --wdir weights/bert
python predict.py --input ../data/val_inputs.parquet --output predictions.jsonl
```

In `full` mode, `train.py` reads its settings (feature view, kNN weight, decoding, epochs) from the `config.json` already in each `weights/` subfolder. Use `--mode holdout` with `train.py` / `train_dual.py` to train on 85% and score the val-like holdout instead.

## Acknowledgements
- **rxnfp** pretrained reaction BERT: Schwaller et al., *Nature Machine Intelligence* 2021 (MIT licence).
- **DRFP**: Probst, Schwaller and Reymond, *Digital Discovery* 2022 (MIT licence).
- **RDKit** for cheminformatics; **ONNX Runtime** for CPU inference.
- EC vocabulary from the ExPASy ENZYME database (SIB, CC BY 4.0).

## License
The code in this repository is released under the [MIT License](LICENSE). Third-party components keep their own licences, as listed above.
