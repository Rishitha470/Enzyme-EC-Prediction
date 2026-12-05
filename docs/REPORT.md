# Leak CURBER enzyme retrieval: project report

**Participant:** rishithakanugula26 · **Final model:** v6 · **Final result:** 5th on the test leaderboard (L4 = 0.549)

This report explains the whole project in plain language: what the task was, the background ideas, every version I built and why, what worked, what didn't, and where everything lives in the code. The detailed experiment log with every number is in `EXPERIMENTS.md`.

---

## 1. The task in one paragraph

Enzymes are proteins that speed up chemical reactions in living things. Every known enzyme function has an **EC number** (Enzyme Commission number), a four-part code such as `3.8.1.5`. The digits go from general to specific:

| Level | Example | Meaning |
|---|---|---|
| L1 | `3` | hydrolases (enzymes that break bonds using water) |
| L2 | `3.8` | acting on halide bonds |
| L3 | `3.8.1` | in carbon-halide compounds |
| L4 | `3.8.1.5` | haloalkane dehalogenase, one specific enzyme function |

I was given a **chemical reaction** and had to predict **which EC number catalyses it**. The reaction is written as a *reaction SMILES*, a text format for molecules:

```
BrCCBr.O>>OCCBr.[Br-]
reactants >> products
```

Here 1,2-dibromoethane + water → 2-bromoethanol + bromide: a haloalkane dehalogenase reaction, EC `3.8.1.5`.

**Scoring:** only the first predicted EC counts, scored at each level L1 to L4 ("top-1 accuracy"). Submissions are **ranked by L4**, the hardest level. If a reaction has several correct ECs, a prediction earns a fractional share, for example 1/2 if there are two.

**Rules that shaped my design:**
- Inference runs on **CPU only**: 2 cores, 16 GB RAM, **15 minutes** for everything, and no internet.
- The model is uploaded to a public Hugging Face repo, built with Docker, and run by the organisers.
- 2 submissions per day, 20 in total.

---

## 2. The data, and what "Leak CURBER" means

| | Rows | Unique reactions |
|---|---|---|
| `train.parquet` (with EC labels) | 96,966 | 63,280 (6,541 different ECs) |
| `val_inputs.parquet` (no labels) | 5,352 | 4,849 |
| test | hidden | hidden |

About 23% of training reactions have more than one correct EC.

**"Leak-curbed" split.** In many datasets, near-identical reactions sit in both training and test, so a model can score well just by memorising. Here the organisers deliberately prevented that:
- **No** val reaction appears in train.
- Only 12 to 16% of val reactions share even a whole reactant side or product side with a training reaction.
- When measuring how similar each val reaction is to its closest training reaction (DRFP Tanimoto similarity, explained in §3), the typical val reaction scores about **0.46**. A typical training reaction compared with the rest of train scores **1.00**, because near-duplicates are common inside train.

**Why this mattered:** the model has to **generalise to new chemistry**, not look things up. It also meant my first local test, a random slice of train, was far too easy and gave misleadingly high scores (see §4).

**A second discovery, the notation shift.** Train and val write the same molecules differently:

| Pattern in the reaction text | Train | Val |
|---|---|---|
| contains `[H+]` (a free proton) | 30% | 3% |
| any negative charge | 44% | 21% |
| neutral acid group `C(=O)O` | 34% | 55% |

Train mostly writes molecules **charged**, as they exist in a cell (for example acetate `CC(=O)[O-]`). Val mostly writes them **neutral** (acetic acid `CC(=O)O`). To a computer these look like different molecules, even though they are the same chemistry. Fixing this became version v3 (§5).

---

## 3. Background ideas you need

### 3.1 Turning molecules into numbers: fingerprints

Neural networks need numbers, not text. A **molecular fingerprint** is a long vector that records which small chemical substructures a molecule contains.

- **Morgan fingerprint:** for every atom, look at its neighbourhood up to a radius (1 or 2 bonds away), turn each neighbourhood into an ID number with a hash function, and count how often each ID appears. I fold the IDs into 2048 or 1024 slots. "Count" versions store how many times each substructure appears.
- **Atom-pair fingerprint:** records pairs of atoms and the distance between them. It's a different view of the same molecule.
- **DRFP** (Differential Reaction FingerPrint): built for *reactions*. It takes the substructures that appear on only one side of the reaction, so it captures **what changed**, and folds them into 2048 bits.

### 3.2 Directional reaction features (my main input)

An enzyme is defined by **what it does to the molecule**, not by the whole molecule. So I compute Morgan counts summed over all reactants (R) and all products (P), then build blocks:

| Block | Formula | Meaning |
|---|---|---|
| gained | max(P − R, 0) | substructures created by the reaction |
| lost | max(R − P, 0) | substructures destroyed |
| kept | min(R, P) | substructures that stay the same (context) |

I use these at radius 2 (2048 values each) and gained/lost at radius 1 (1024 each), giving **8,192 numbers per reaction**, then apply `log(1 + x)` so large counts don't dominate.

A nice trick follows from this: **reversing a reaction just swaps "gained" and "lost"**. That gives free extra training data (data augmentation), because the same enzyme usually catalyses both directions.

### 3.3 Normalisation

Before fingerprinting, I rewrite every molecule in one standard form:
- **neutralise charges** (RDKit's `Uncharger`: `[O-]` → `O` and so on);
- **remove stereo** information (`@`, `@@`);
- **drop free protons** `[H+]`.

This fixes the train/val notation shift from §2. After normalisation, the share of val molecules that also appear in train rose from **74% to 80%**. The original reaction text is never changed for grouping or output, only internally for the features.

### 3.4 The deep-learning models

**(a) MLP classifier** (multi-layer perceptron, the simplest neural network)
```
8192 inputs → 1536 → 768 (embedding) → 4 output heads
```
- One output head per EC level: L4 (6,541 classes), plus smaller L3, L2 and L1 heads.
- The extra heads are **auxiliary tasks**: learning the broad class helps learn the specific one.
- **Soft targets:** if a reaction has 2 correct ECs, the target puts 0.5 on each, which matches how the leaderboard scores.

**(b) Dual encoder** (two towers)
- A *reaction tower* turns the reaction into a 256-number vector.
- An *EC tower* gives every EC a 256-number vector built as `embedding(L1) + embedding(L2) + embedding(L3) + embedding(L4)`.
- The score for an EC is the cosine similarity between the two vectors.
- Because related ECs share their L1 to L3 embeddings, a **rare EC can borrow knowledge from its subclass**. During training the L4 part is randomly dropped, which forces this.

**(c) Fine-tuned reaction BERT** (Transformer)
- **rxnfp** is a BERT model (12 layers, published by Schwaller et al., 2021) already trained on millions of reactions, so it "reads" reaction SMILES like text.
- I took it and **fine-tuned** it to predict EC numbers. This is *transfer learning*.
- Training needs a GPU, so I trained it on a free **Kaggle GPU** notebook (`versions/v6_bert_final/bert_ec.ipynb`).

**(d) kNN retrieval** (nearest neighbours)
- Every network also produces an *embedding* (its internal vector) for each reaction.
- For a new reaction I find the 5 to 10 training reactions with the most similar embeddings and let them **vote** for their ECs.
- The kNN is not trained itself, but it relies on the networks' learned embeddings.

### 3.5 Ensembling

Several models that make **different mistakes** can be averaged so the mistakes partly cancel. The biggest lesson of the project: **combining different model types helped more than making any single model stronger.**

---

## 4. How I tested locally (the val-like holdout)

I only got 2 submissions a day, so I needed a reliable local test. This took three attempts.

1. **Random 8 to 10% slice of train** (v1 to v3): far too easy, because of the near-duplicates. It predicted 0.646 for v2, while the real val score was 0.582.
2. **Side-disjoint split:** hold out reactions that share no reactant side or product side with training. Better, but still easier than val.
3. **Val-like weighted holdout** (from v4 on):
   - Take a 15% side-disjoint pool of reactions.
   - Measure each pool reaction's **length** and its **similarity to the rest of training**.
   - **Weight** the pool reactions so these two properties match the real val set. No val labels are needed, only the val inputs.
   - Tune settings on one half and score on the other half ("cross-fitting"), so the score isn't inflated by the tuning itself.

The weighted holdout consistently **underestimated val by about 0.016 to 0.021, but ranked models correctly**. That's what matters for choosing between them.

---

## 5. The journey: every version

| Version | What changed | Val L4 | Rank |
|---|---|---|---|
| v1 | DRFP → MLP + kNN | 0.300 | 11 |
| v2 | Directional Morgan features, 5 MLPs, kNN, L3 term | 0.582 | 7 |
| v3 | + molecule normalisation | 0.586 | 7 |
| v4 | + DRFP-input MLPs + 4 dual encoders | 0.603 | 6 |
| v5 | + atom-pair MLPs + 4 more dual encoders | 0.612 | 8 |
| **v6** | **+ fine-tuned reaction BERT** | **0.618** | **7** |
| v7 | + gradient-boosted re-ranker | 0.616 | - |

**v1 → 0.300.** This was a **bug, not a bad idea**. The most likely cause, never fully verified: the Docker image used a different RDKit version from training, so the DRFP fingerprints at test time didn't match the ones the model learned. Fix from v2 on: **pin the RDKit version** to the one used in training.

**v2 → 0.582.** I rebuilt everything around the directional features of §3.2: 5 MLPs with L1 to L3 heads, soft targets, reverse augmentation, kNN in the MLP's embedding space, and a small bonus for ECs whose L3 subclass is also likely (the "L3 term").

**v3 → 0.586.** Added normalisation (§3.3). The local holdout showed no gain, because the holdout came from train and had no notation shift to fix. On val it gave **+0.004 L4**. Lesson: a local test can only measure what it actually contains.

**v4 → 0.603.** I built a dual encoder, and also built the val-like holdout (§4). Findings:
- The dual encoder **alone was worse** than my MLP (0.552 vs 0.565 on the holdout).
- **Blended with the MLPs it gave +0.022.** Different model types make different mistakes.
- Adding DRFP as an extra input to the MLPs also helped slightly.

**v5 → 0.612.** Added a third input view, **atom-pair** fingerprints (+0.006 on the holdout), and 4 more dual encoders (+0.002, which is within noise). 17 networks in total.
- **Problem found:** inference took 36 minutes on the laptop, over the 15-minute limit. The weights needed 3.5 GB of RAM and the laptop was swapping to disk.
- **Fix:** keep the large kNN lookup tables in 16-bit floats and convert them in small chunks. That brought it to 7 minutes, with identical predictions.

**v6 → 0.618 (final).** Added the fine-tuned reaction BERT, the strongest single model at 0.574 alone on the holdout. Blended at a 0.35 share it gave about +0.009 on the holdout and **+0.0065 L4 / +0.009 L3 on val**. The engineering problems:
- BERT in plain numpy would take about 26 minutes. I exported it to **ONNX** and ran it with **ONNX Runtime**, a fast CPU engine, which gave 7 minutes for BERT.
- Still too slow together with v5, so I added a **time budget**: the v5 ensemble predicts every reaction first, then BERT improves reactions **shortest first** until 540 seconds have passed. Reactions it doesn't reach keep the v5 answer, so the evaluation **cannot time out**.
- On the laptop BERT covered about 82 to 90% of val reactions within the budget.

**v7 → 0.616 (not used).** A "re-ranker": 600 gradient-boosted decision trees that re-score the top 20 candidate ECs using every model's opinion as features. It was +0.008 on the holdout but **−0.002 on val**. The likely reason: it was trained on single-model outputs from the holdout, but at test time it saw outputs from full ensembles, which are smoother and better calibrated. So **v6 stayed my final model**.

---

## 6. The final model (v6) in one picture

```
reaction SMILES
   │
   ├─ normalise molecules ─┬─ Morgan blocks (8192) ──► 3 MLPs ─────────────┐
   │                       ├─ Morgan + DRFP (10240) ─► 3 MLPs ─────────────┤ each: 0.6·network
   │                       ├─ atom-pair blocks (6144) ► 3 MLPs ────────────┤      + 0.4·kNN
   │                       └─ Morgan + DRFP ─────────► 8 dual encoders ────┤
   │                                                                       │
   │      s5 = 0.6 · mean(3 MLP groups) + 0.4 · mean(dual encoders)  ◄─────┘
   │
   └─ SMILES tokens ──► fine-tuned BERT (ONNX) ──► 0.6·network + 0.4·kNN = s_BERT
                         (shortest reactions first, until the 540 s budget)

   s = 0.65 · s5 + 0.35 · s_BERT
   score(EC) = log s + 0.25 · log P(L3 subclass of that EC)
   prediction = the EC with the highest score
```

**18 neural networks:** 9 MLPs, 8 dual encoders and 1 Transformer. Inference uses only numpy and ONNX Runtime; PyTorch is needed only for training.

---

## 7. What didn't work (and why that's useful)

| Idea | Result | Why |
|---|---|---|
| Dual encoder alone | 0.552 vs 0.565 for the MLP | Weaker alone, but **very useful in the blend** |
| Graph neural network (GNN) | 0.493 alone, about +0.000 to 0.002 in the blend | Undertrained: only 15 CPU epochs, at 4 min each. Dropped. |
| Int8-quantised BERT | Only 1.3× faster, and changed 1.75% of answers | Not worth the accuracy risk |
| "How unusual is this reaction" features for the re-ranker | Made it worse | Added noise |
| Re-ranker (v7) | +0.008 on the holdout, −0.002 on val | Mismatch between the training setup (single models) and test (ensembles) |
| Random holdout | Overestimated val by about 0.06 | Near-duplicates inside train |

---

## 8. Final results

**Validation leaderboard:** best L4 **0.618** (v6), rank 7.

**Test leaderboard (final):** 5th place with v6.

| v6 | L4 | L3 | L2 | L1 |
|---|---|---|---|---|
| Validation | 0.618 | 0.868 | 0.924 | 0.954 |
| **Test** | **0.549** | **0.805** | **0.893** | **0.935** |
| Difference | −0.069 | −0.063 | −0.031 | −0.019 |

The test set was harder than val. The drop is largest at L4 and smallest at L1, so on unfamiliar reactions the model still finds the right class and usually the right subclass, and loses ground mainly on the last digit. I moved **up from 7th on val to 5th on test**, which suggests my model **generalised well**.

---

## 9. Main lessons

1. **Build a trustworthy local test first.** Most early mistakes came from a test that was easier than the real one.
2. **Look at the data.** The charged-vs-neutral notation shift was only found by counting patterns in the text.
3. **Diversity beats strength in ensembles.** A weaker model with different mistakes added more than a stronger copy.
4. **Engineering limits are real constraints.** RAM, the 15-minute limit and library versions caused as many problems as accuracy did. Pin versions, measure time, and design so the model can't time out.
5. **A local gain isn't guaranteed to transfer** if training and test conditions differ (the v7 re-ranker).

---

## 10. Where things are

| Path | What it is |
|---|---|
| `docs/EXPERIMENTS.md` | Full experiment log with every number |
| `versions/v6_bert_final/features.py` | Directional Morgan and atom-pair features, normalisation |
| `versions/v6_bert_final/drfp_feats.py` | DRFP features |
| `versions/v6_bert_final/train.py`, `model.py` | MLP classifier: training and inference |
| `versions/v6_bert_final/train_dual.py`, `model_dual.py` | Dual encoder, plus the val-like holdout code |
| `versions/v6_bert_final/bert_ec.ipynb` | BERT fine-tuning notebook (Kaggle GPU) |
| `versions/v6_bert_final/bert_np.py`, `export_bert_onnx.py` | BERT inference and ONNX export |
| `versions/v7_reranker/model_v4.py` | Combines everything (v4 to v7), including the time budget |
| `experiments/gnn.py`, `versions/v7_reranker/rerank.py` | The GNN and re-ranker experiments (not in the final model) |
| `experiments/eval_*.py` | Holdout evaluations behind each decision |
| `versions/v6_bert_final/` | The exact final submitted model |

## Glossary

- **EC number:** four-level code for an enzyme's function.
- **SMILES:** text notation for molecules; `>>` separates reactants from products.
- **Fingerprint:** a vector recording which substructures a molecule contains.
- **Tanimoto similarity:** overlap between two fingerprints, from 0 (none) to 1 (identical).
- **MLP:** basic feed-forward neural network.
- **Embedding:** the vector a network produces internally; similar inputs get similar embeddings.
- **kNN:** predict by letting the k most similar training examples vote.
- **Fine-tuning:** taking a pretrained model and training it further on your task.
- **Ensemble / blend:** averaging several models' predictions.
- **Holdout:** data kept aside to test the model locally.
- **ONNX Runtime:** a fast engine for running trained neural networks on CPU.
