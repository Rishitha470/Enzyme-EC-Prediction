# Enzyme EC-Number Prediction from Reaction SMILES

Given a chemical reaction written as text, predict which **enzyme class (EC number)** catalyses it.

I built this for the **Leak CURBER enzyme-retrieval benchmark**. Its validation and test reactions are deliberately dissimilar to the training reactions, so a model cannot succeed by memorising the training set; it has to generalise to new chemistry.

My final model is an ensemble of **18 neural networks**: fingerprint MLP classifiers, dual encoders and a fine-tuned reaction BERT.

| | L4 (full EC) | L3 | L2 | L1 |
|---|---|---|---|---|
| Validation leaderboard | **0.618** | 0.868 | 0.924 | 0.954 |
| Hidden test set | **0.549** | 0.805 | 0.893 | 0.935 |

**5th place** on the final test ranking. Over seven submitted versions I raised validation L4 accuracy from **0.300 to 0.618**. All seven are in [`versions/`](versions/).

## The project in one minute
- **The question:** a chemical reaction happens in a living cell, for example `1,2-dibromoethane + water → 2-bromoethanol + bromide`. Which kind of enzyme makes it happen? Every enzyme activity has a four-part code, the **EC number** (here `3.8.1.5`, a "haloalkane dehalogenase").
- **The catch:** the reactions I am tested on are deliberately *unlike* the ones I train on, so the model cannot just look up a similar known reaction. It has to understand **what changes chemically** in the reaction.
- **What I built:**
  1. I turn each reaction into numbers that describe which chemical pieces were **gained, lost or kept**.
  2. I train three kinds of neural networks on them, plus a language-model-style network (BERT) that reads the reaction text directly.
  3. I combine all their opinions into one ranked list of EC numbers.
- **How well it works:** the first guess has the exact EC number right for 55% of unseen test reactions (62% on validation), and the broad enzyme class right for 93%. That placed **5th** on the benchmark.
- **The most useful lessons:** a local test that imitates the real test is essential; combining *different* model types beats making one model stronger; and engineering limits (15 minutes, CPU only) shape the design as much as accuracy does.

New to chemistry or machine learning? The [glossary](#glossary) at the end explains every term.

**Documentation:** the full project report ([PDF](docs/Leak_CURBER_Report.pdf)), a plain-language walkthrough ([REPORT.md](docs/REPORT.md)) and the complete experiment log with every setting and score ([EXPERIMENTS.md](docs/EXPERIMENTS.md)).

## Contents
1. [Problem statement](#1-problem-statement)
2. [Dataset](#2-dataset)
3. [Evaluation](#3-evaluation)
4. [My approach](#4-my-approach)
5. [Validation strategy](#5-validation-strategy)
6. [Results and version history](#6-results-and-version-history)
7. [What did not work](#7-what-did-not-work)
8. [Engineering challenges](#8-engineering-challenges)
9. [Limitations and future work](#9-limitations-and-future-work)
10. [Repository layout](#10-repository-layout)
11. [How to run](#11-how-to-run)
12. [Acknowledgements and license](#12-acknowledgements-and-license)

---

## 1. Problem statement

### Enzymes and EC numbers
Enzymes are proteins that speed up specific chemical reactions in living cells. Every enzymatic activity is classified by an **EC (Enzyme Commission) number**: four numbers, each more specific than the last.

| Level | Example | Meaning |
|---|---|---|
| L1 (class) | `3` | Hydrolases (break bonds using water) |
| L2 (subclass) | `3.8` | acting on halide bonds |
| L3 (sub-subclass) | `3.8.1` | in carbon-halide compounds |
| L4 (serial number) | `3.8.1.5` | haloalkane dehalogenase |

There are seven top-level classes: 1 oxidoreductases, 2 transferases, 3 hydrolases, 4 lyases, 5 isomerases, 6 ligases and 7 translocases. The training data contains **6,541** distinct full EC numbers.

### The task
- **Input:** one reaction in **reaction SMILES**, a text notation for chemistry. Molecules to the left of `>>` are consumed and those to the right are produced; `.` separates molecules.
  ```
  BrCCBr.O>>OCCBr.[Br-]
  1,2-dibromoethane + water  →  2-bromoethanol + bromide
  ```
- **Output:** a ranked list of EC numbers, best first. For this reaction the answer is `3.8.1.5`: a carbon-bromine bond is broken by water, which is exactly what a haloalkane dehalogenase does.

### Why it matters
Assigning an enzyme class to a reaction supports enzyme discovery, annotation of metabolic pathways, and the design of biocatalytic routes in synthetic chemistry. In real use, the reactions you want to annotate are often **unlike anything already catalogued**, and the benchmark is built to measure exactly that ability.

### Constraints
- Offline inference on **CPU only**: 2 cores and 16 GB RAM, inside a Docker container.
- The whole validation set (4,849 reactions), including model loading, must finish within **15 minutes**.
- Only the provided training data may be used for training.

---

## 2. Dataset

| File | Columns | Rows | Unique reactions |
|---|---|---|---|
| `train.parquet` | `id`, `rxn_smiles`, `ec_number` | 96,966 | 63,280 |
| `val_inputs.parquet` | `id`, `rxn_smiles` (no labels) | 5,352 | 4,849 |
| test set | hidden, scored by the organisers after the deadline | - | - |

- **One row per (reaction, EC) pair.** A reaction catalysed by several enzymes appears in several rows. **23%** of training reactions have more than one correct EC.
- **Leak-curbed split.** No validation reaction appears in training. The median similarity (DRFP Tanimoto) from a validation reaction to its *nearest* training reaction is only **0.46**; within the training set it is 1.00. A nearest-neighbour lookup therefore performs poorly.
- **Notation shift.** Training mostly writes molecules in their charged form and validation mostly in neutral form. For example, acetate is `CC(=O)[O-]` in training and `CC(=O)O` in validation, and `[H+]` appears in 30% of training reactions but only 3% of validation ones. It is the same chemistry written differently, and it produces different fingerprints.
- **Long tail.** Many ECs have only a handful of training reactions, so rare classes must borrow knowledge from related ones.

The benchmark data is not redistributed in this repository.

---

## 3. Evaluation

- **Only the first prediction counts** (top-1 accuracy).
- Accuracy is computed at all four EC levels. Ranking uses **L4** (all four numbers correct).
- **Fractional credit:** a reaction with *n* recorded ECs gives 1/*n* credit for predicting any one of them.

Worked example: a reaction is recorded with ECs `3.8.1.5` and `3.8.1.3` (so *n* = 2).

| First prediction | L4 credit | L3 credit (`3.8.1`) |
|---|---|---|
| `3.8.1.5` | 0.5 | 1 |
| `3.8.1.2` | 0 | 1 |
| `1.1.1.1` | 0 | 0 |

Scores are averaged over unique reactions.

---

## 4. My approach

```
reaction SMILES ──► normalise molecules ──► three fingerprint views + token sequence
   │
   ├─ 9 MLP classifiers (3 views × 3 seeds), each 0.6·network + 0.4·kNN ──► mean = s_mlp
   ├─ 8 dual encoders, each 0.85·network + 0.15·kNN                     ──► mean = s_dual
   │      s5 = 0.6·s_mlp + 0.4·s_dual
   ├─ fine-tuned rxnfp BERT, 0.6·network + 0.4·kNN                      ──► s_bert
   │      s  = 0.65·s5 + 0.35·s_bert     (BERT runs shortest-first within a 540 s budget)
   ▼
score(EC) = log s(EC) + 0.25·log P(L3 subclass of EC)  ──► ranked ECs
```

### 4.1 Preprocessing: molecule normalisation
Before featurising, I neutralise every molecule (RDKit `Uncharger`), remove stereochemistry, and drop free `[H+]`. After this, `CC(=O)[O-]` and `CC(=O)O` give identical fingerprints. The share of validation molecules also seen in training rose from **74% to 80%**. The original reaction strings are never altered.

### 4.2 Features: three views of the reaction change
An enzyme class is defined by the **transformation** it performs, so my features describe what changes, not the whole molecule.

| View | Size | What it encodes |
|---|---|---|
| Directional Morgan counts | 8,192 | substructures **gained**, **lost** and **kept** between reactants and products (radius 2: 3 × 2,048; radius 1 gained/lost: 2 × 1,024), stored as log(1 + count) |
| DRFP | 2,048 bits | substructures present on only one side of the reaction (Probst et al., 2022) |
| Directional atom-pair counts | 6,144 | gained / lost / kept atom pairs (3 × 2,048) |

In the example above, the gained/lost blocks say "C-Br bond lost, C-O bond gained", which is the signature of a dehalogenase.

### 4.3 Models

**MLP classifiers (9 networks):** [`train.py`](versions/v6_bert_final/train.py), [`model.py`](versions/v6_bert_final/model.py)
- Architecture: input → 1,536 → 768 (ReLU, dropout 0.3, input dropout 0.1) → four softmax heads for L4 (6,541 classes), L3 (271), L2 (76) and L1 (7).
- I trained three networks on each feature view (Morgan, Morgan + DRFP, atom-pair), each with a different random seed, and average them.
- **Soft targets:** 1/*n* on each recorded EC, mirroring the scoring rule. Level loss weights are 1.0 / 0.5 / 0.3 / 0.2 (L4 → L1). The auxiliary heads teach the shared layers the EC hierarchy.
- **Training:** AdamW (lr 1e-3, weight decay 1e-4), one-cycle schedule, 20 epochs, batch 256. Reversed-reaction augmentation with p = 0.3 (a reaction run backwards keeps its EC; in feature space, gained and lost swap).
- **kNN:** each network also retrieves the 10 most similar training reactions in its learned 768-d embedding (cosine, softmax weights with τ = 0.03) and lets them vote.

**Dual encoders (8 networks):** [`train_dual.py`](versions/v6_bert_final/train_dual.py), [`model_dual.py`](versions/v6_bert_final/model_dual.py)
- **Reaction tower:** Morgan + DRFP (10,240) → 1,024 or 2,048 → 256.
- **EC tower:** `e(EC) = E1[L1] + E2[L2] + E3[L3] + E4[L4]`. Sibling ECs share three of their four parts, so a rare EC borrows from its family. I drop the L4 term 20% of the time in training to strengthen that.
- **Prediction:** learned temperature × cosine(reaction vector, EC vector) → softmax. Label smoothing 0.1; AdamW, one-cycle schedule, 14 or 17 epochs, batch 512.
- Weaker alone than an MLP (0.558 vs 0.565 on my holdout), but its errors differ, so adding it was the largest single gain in the ensemble.

**Fine-tuned reaction BERT (1 network):** [`bert_ec.ipynb`](versions/v6_bert_final/bert_ec.ipynb), [`export_bert_onnx.py`](versions/v6_bert_final/export_bert_onnx.py), [`bert_np.py`](versions/v6_bert_final/bert_np.py)
- I started from the pretrained **rxnfp** BERT (Schwaller et al., 2021), a Transformer already trained on millions of reactions: 12 layers, hidden size 256, 4 attention heads.
- I added a head: [CLS] → Linear 768 + ReLU → dropout 0.2 → L4/L3/L2/L1 heads, with the same soft targets and level weights as the MLPs.
- I fine-tuned it on a Kaggle GPU: AdamW with lr 1e-4 for the pretrained body and 1e-3 for the new heads, 6% warm-up then linear decay, 15 epochs, batch 64, mixed precision, gradient clipping. Augmentation: shuffled molecule order and reversed reactions.
- For CPU inference I exported the encoder to ONNX and run it with ONNX Runtime. It matched the GPU model on 16/16 check reactions. It is my strongest single model (0.574 on the holdout).

### 4.4 Ensemble and decoding
- **Blend:** classifiers 0.6 + dual encoders 0.4, then that blend 0.65 + BERT 0.35. I chose the weights on my validation-like holdout (Section 5).
- **Hierarchical decoding:** each EC's blended probability is multiplied by its L3 subclass probability raised to the power 0.25. The L3 head is far more reliable (about 87% vs 62% at L4), so this acts as a gentle tie-breaker between candidates from different subclasses. It never reorders siblings.
- **Time budget:** the fingerprint ensemble scores every reaction first. BERT is then applied shortest-first until 540 s have elapsed (82 to 90% of validation reactions); the rest keep the fingerprint prediction. The run cannot exceed the time limit.

---

## 5. Validation strategy

A random train/test split badly overestimates accuracy, because near-duplicate reactions leak across it. My first version scored 0.60 on a random split and 0.30 on the leaderboard. So I built a holdout that imitates the leak-curbed split:

1. **Side-disjoint split:** hold out **15%** of reactions (9,493) such that no held-out reaction shares a whole reactant side or product side with the remaining 85%.
2. **Reweighting:** weight each held-out reaction so that the holdout's joint distribution of (reaction length, best DRFP similarity to training) matches the public validation **inputs**. No validation labels are used.

| Recipe | Weighted holdout L4 | Leaderboard L4 |
|---|---|---|
| v3 | 0.565 | 0.586 |
| v4 | 0.587 | 0.603 |
| v5 | 0.596 | 0.612 |
| v6 | 0.604 | 0.618 |

The holdout reads 0.014 to 0.021 low, but it **ranks every version in the same order** as the leaderboard, so I tested every change on it before submitting.

---

## 6. Results and version history

| Version | Main change | Val L4 | L3 | L2 | L1 |
|---|---|---|---|---|---|
| [v1](versions/v1_drfp_mlp_knn/) | DRFP fingerprint, one MLP + Tanimoto kNN | 0.300 | 0.557 | 0.658 | 0.774 |
| [v2](versions/v2_directional_morgan/) | Directional (gained/lost/kept) Morgan features, 5 MLPs with hierarchical heads, RDKit pinned | 0.582 | 0.846 | 0.908 | 0.946 |
| [v3](versions/v3_normalisation/) | Molecule normalisation | 0.586 | 0.841 | 0.906 | 0.944 |
| [v4](versions/v4_dual_encoders/) | + Morgan+DRFP MLPs, + 4 dual encoders | 0.603 | 0.857 | 0.914 | 0.948 |
| [v5](versions/v5_atompair/) | + atom-pair MLPs, 8 dual encoders | 0.612 | 0.859 | 0.915 | 0.949 |
| **[v6](versions/v6_bert_final/)** | **+ fine-tuned rxnfp BERT (final)** | **0.618** | **0.868** | **0.924** | **0.954** |
| [v7](versions/v7_reranker/) | + gradient-boosted re-ranker (not selected) | 0.616 | - | - | - |

- **v1 → v2:** I switched to features that describe the reaction change, and pinned RDKit. The suspected cause of v1's very low score is an RDKit version mismatch between training and the Docker image, which changes the fingerprint bits.
- **v2 → v3:** normalisation fixed the charged/neutral notation shift (+0.004).
- **v3 → v5:** adding *different* model types and feature views helped more than strengthening one model.
- **v6:** BERT helped most at L3 and L2.
- **Test vs validation:** the drop from validation to test is largest at L4 (−0.069) and smallest at L1 (−0.019). On unfamiliar reactions the model still finds the right class and usually the right subclass; it loses ground mainly on the final digit. About two-thirds of validation L4 errors fall in the correct subclass.

### Component analysis (validation-like holdout)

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

A component's value to the ensemble is **not** predicted by its standalone accuracy: the two weakest single models still raised the ensemble, because their errors are different.

---

## 7. What did not work
- **Graph neural network** ([`experiments/gnn.py`](experiments/gnn.py)): GINE-style message passing over atoms (51 features) and bonds (7 features), 4 layers, hidden size 256. It scored 0.49 alone and was still undertrained after 15 CPU epochs. It added at most +0.002 to the blend, so I dropped it.
- **Gradient-boosted re-ranker (v7):** 600 trees re-scored the top-20 candidates. It gained +0.008 on the holdout but lost 0.002 on validation, because I fitted it on single-model outputs and applied it to ensemble outputs, whose probabilities look different.
- **Int8-quantised BERT:** only 1.3× faster, and it changed 1.75% of BERT's top-1 predictions, so I rejected it.
- **Random-split validation:** misleading (see Section 5).

## 8. Engineering challenges
- **Fitting in 15 minutes:** v5 first took 36 minutes, because 3.5 GB of float32 kNN tables caused memory swapping. Keeping them in float16 and computing similarities in chunks brought it to 413 s with identical predictions.
- **Running BERT on CPU:** a pure-numpy encoder was far too slow, partly because of a silent float64 upcast. Exporting to ONNX Runtime made the full validation set take about 7 minutes.
- **Reproducibility:** I pinned RDKit and every other dependency in each `requirements.txt`, and every Docker build runs `check.py`, so a model that cannot load fails at build time rather than during evaluation.

## 9. Limitations and future work
- BERT covers only 82 to 90% of inputs within the time budget. A smaller or distilled transformer would cover all of them.
- I chose the blend weights (0.4, 0.35, 0.25) from a few values on a single holdout, whose effective sample size is about 1,800. Cross-fitting would give a less optimistic estimate.
- Normalisation removes stereochemistry, so stereo-specific enzymes cannot be told apart.
- The BERT tokenizer regex splits the `>>` arrow into two `[UNK]` tokens instead of rxnfp's single `>>` token. It is consistent between training and inference, but it does not reuse the pretrained arrow embedding.
- With GPU training, the GNN could be trained to convergence and re-evaluated.

---

## 10. Repository layout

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
docs/                     project report (PDF), plain-language report, full experiment log
```

Each version folder is a self-contained submission: `predict.py` (entry point), model code, `Dockerfile`, pinned `requirements.txt`, and the `weights/**/config.json` files holding every hyperparameter. **Trained weights (about 1.8 GB for v6) and the benchmark data are not included.**

### Final model files (`versions/v6_bert_final/`)
| File | Role |
|---|---|
| `predict.py` | entry point: `python predict.py --input X.parquet --output Y.jsonl` |
| `model_v4.py` | the ensemble: blending, BERT time budget, L3 decoding (the class was introduced in v4 and extended in v5 and v6) |
| `model.py`, `model_dual.py`, `bert_np.py` | inference for the MLPs, dual encoders and BERT, each with kNN |
| `features.py`, `drfp_feats.py` | normalisation and the Morgan, atom-pair and DRFP features |
| `train.py`, `train_dual.py` | training of the MLPs and dual encoders, and the validation-like holdout |
| `make_bert_data.py` | builds the BERT training table (normalised reactions, ECs, holdout split) |
| `bert_ec.ipynb` | BERT fine-tuning on a Kaggle GPU |
| `export_bert_onnx.py` | converts the fine-tuned BERT to ONNX for CPU inference |
| `weights/config.json` | blend weights and time budget |

---

## 11. How to run

### Output format
`predict.py` reads a parquet file with `id` and `rxn_smiles` columns and writes JSON Lines, one line per unique reaction:
```json
{"id": "v_0000001", "prediction": ["3.8.1.5", "3.8.1.3", "3.8.1.2"]}
```

### Reproducing v6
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

In `full` mode, `train.py` reads its settings (feature view, kNN weight, decoding, epochs) from the `config.json` already in each `weights/` subfolder. Use `--mode holdout` with `train.py` or `train_dual.py` to train on 85% and score the validation-like holdout instead.

### Docker
```bash
docker build -t ec-predict versions/v6_bert_final
docker run --rm -v "$PWD/data:/data" ec-predict python /app/predict.py --input /data/val_inputs.parquet --output /data/predictions.jsonl
```
The image needs the trained weights inside `versions/v6_bert_final/weights/` at build time.

---

## Glossary
| Term | Meaning |
|---|---|
| **Enzyme** | a protein that speeds up a specific chemical reaction in a living cell |
| **EC number** | four-level code for an enzyme's activity, from broad class (L1) to exact activity (L4), e.g. `3.8.1.5` |
| **SMILES / reaction SMILES** | text notation for molecules; in a reaction, `>>` separates reactants from products and `.` separates molecules |
| **Fingerprint** | a fixed-length vector recording which small chemical substructures a molecule or reaction contains |
| **Morgan fingerprint** | substructures made of an atom and its neighbours up to a given radius (number of bonds) |
| **DRFP** | a reaction fingerprint built from substructures that appear on only one side of the reaction |
| **Atom-pair fingerprint** | pairs of atoms together with the number of bonds between them |
| **Tanimoto similarity** | overlap of two bit fingerprints: shared bits divided by bits set in either, from 0 to 1 |
| **Normalisation** | rewriting every molecule in one standard form (neutral charges, no stereochemistry, no free protons) so the same molecule always gives the same fingerprint |
| **MLP** | multi-layer perceptron: stacked fully connected layers, the basic feed-forward neural network |
| **Softmax** | turns a list of scores into probabilities that add up to 1 |
| **Soft targets** | training labels that share probability between several correct answers (1/*n* each) instead of a single 1 |
| **Auxiliary heads** | extra outputs (L1, L2, L3) trained alongside the main L4 output to teach the network the EC hierarchy |
| **Embedding** | the vector a network computes internally for an input; similar inputs get nearby embeddings |
| **kNN** | k-nearest neighbours: find the k most similar training examples and let them vote |
| **Dual encoder** | two networks mapping two kinds of objects (here reactions and EC numbers) into the same vector space, compared by cosine similarity |
| **Transformer / BERT** | a neural network that reads a sequence of tokens and uses attention to relate every token to every other |
| **Fine-tuning** | continuing to train a pretrained model on a new task |
| **ONNX / ONNX Runtime** | a portable format for trained networks, and a fast engine that runs them on CPU |
| **Ensemble / blend** | combining several models' predictions, here by weighted averaging |
| **Holdout** | data kept aside during training to measure accuracy locally |
| **Leak-curbed split** | a train/test split built so that test reactions have no near-duplicates in training |
| **Top-1 accuracy** | the share of cases where the first prediction is correct |

---

## 12. Acknowledgements and license
- **rxnfp** pretrained reaction BERT: Schwaller et al., *Nature Machine Intelligence* 2021 (MIT licence).
- **DRFP**: Probst, Schwaller and Reymond, *Digital Discovery* 2022 (MIT licence).
- **RDKit** for cheminformatics; **ONNX Runtime** for CPU inference; **PyTorch** for training.
- EC vocabulary from the ExPASy ENZYME database (SIB, CC BY 4.0).

The code in this repository is released under the [MIT License](LICENSE). Third-party components keep their own licences, as listed above.
