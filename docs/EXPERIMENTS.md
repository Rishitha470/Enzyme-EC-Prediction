# Leak CURBER enzyme retrieval: experiment log

Paths below refer to my original working folders: `model/` and `upload_vN/` correspond to [`versions/`](../versions/) and [`experiments/`](../experiments/) in this repository, and `kaggle/` to the BERT notebook in [`versions/v6_bert_final/`](../versions/v6_bert_final/).

Task: predict the EC number of a reaction SMILES. Ranked by top-1 accuracy at L4 on a leak-curbed validation split.
Participant: rishithakanugula26. Deadline: 2026-11-07 23:59 IST.

## Data observations

- Train: 96,966 rows, 63,280 unique reactions, 6,541 ECs; 23% of reactions have more than one EC. Val: 4,849 unique reactions.
- No val reaction appears in train, and only 12 to 16% share a whole reactant or product side with a training reaction.
- DRFP Tanimoto similarity to the nearest training reaction: val median 0.46 (90th percentile 0.55). For a random training reaction against the rest of train the median is 1.00.
- Val reactions are shorter (median 132 characters vs 257 in train).
- **Notation shift** (share of reactions containing the pattern):

  | Pattern | Train | Val |
  |---|---|---|
  | `[H+]` | 0.302 | 0.032 |
  | `C(=O)[O-]` | 0.228 | 0.118 |
  | any negative charge | 0.443 | 0.206 |
  | `[NH3+]` / `[NH2+]` | 0.087 | 0.013 |
  | neutral `C(=O)O` | 0.338 | 0.545 |

  Train mostly writes molecules charged (as at physiological pH); val mostly writes them neutral.

## Models

### v1: DRFP + MLP + kNN (HF: rishithakanugula26/enzyme-retrieval-v1)

- Features: DRFP, 2048 bits.
- MLP 2048 → 1024 → 6533 ECs with soft 1/n targets, blended 0.6/0.4 with Tanimoto kNN (k = 25, weight sim³).
- Local, random 8% held-out slice: L4 0.602 / L3 0.851 / L2 0.882 / L1 0.929.
- Leaderboard ("sub2"): **L4 0.300 / L3 0.557 / L2 0.658 / L1 0.774**.
- The score is far below the local estimate. Suspected cause, not verified: the Docker image uses RDKit 2025.3.3 while training used a different version, so the DRFP bits differ.
- "sub1": details not recorded.

### v2: directional Morgan MLP ensemble (HF: rishithakanugula26/enzyme-retrieval-v2)

- Features, 8,192 values: log1p of Morgan counts summed per side, in five blocks: gained, lost and kept at radius 2 (2048 bits each), plus gained and lost at radius 1 (1024 bits each).
- 5 MLPs, each 8192 → 1536 → 768, with L4/L3/L2/L1 heads; soft 1/n targets; level loss weights 1/0.5/0.3/0.2.
- Training: reversed-reaction augmentation (p = 0.3); AdamW with one-cycle schedule, lr 1e-3; 20 epochs; batch 256.
- kNN in each member's embedding space: k = 10, softmax τ = 0.03.
- Decoding: `log(0.6·p_mlp + 0.4·p_knn) + 0.25·log p_L3`.
- RDKit pinned to 2026.9.1 for both training and inference.
- Local holdout: 10% of reactions, chosen so no held-out reaction shares a reactant or product side with training. One member:

  | | L4 | L3 | L2 | L1 |
  |---|---|---|---|---|
  | MLP only | 0.638 | 0.877 | 0.901 | 0.935 |
  | kNN only | 0.634 | 0.879 | 0.902 | 0.937 |
  | blend + hierarchical decoding | 0.646 | 0.886 | 0.909 | 0.939 |

- Inference: 91 s on 2 threads for val. Repo size 648 MB.
- Leaderboard ("sub3"): **L4 0.582 / L3 0.846 / L2 0.908 / L1 0.946**, rank 7.

### v3: v2 + molecule normalisation (in progress)

- Same as v2, but each molecule is normalised before fingerprinting: `[H+]` dropped, charges neutralised (RDKit Uncharger), stereo removed. The reaction strings themselves are never altered.
- Motivation: the notation shift above.
- Effect on overlap: the share of val molecules also seen in train rises from 0.738 (raw) to 0.796 (normalised).
- Local holdout: same split and seed as v2, so the numbers are directly comparable. One member:

  | | L4 | L3 | L2 | L1 |
  |---|---|---|---|---|
  | MLP only | 0.636 | 0.878 | 0.902 | 0.935 |
  | kNN only | 0.631 | 0.876 | 0.901 | 0.935 |
  | blend (kNN weight 0.4, no hierarchical term) | 0.642 | 0.881 | 0.904 | 0.937 |

- Interpretation: no change against v2 (0.646), within noise. The holdout comes from train and shares train's charged notation, so it cannot show the gain from fixing the train→val notation shift. Only the leaderboard can test that.
- Full 5-member ensemble trained into `model/weights_v3/` and staged for upload in `upload_v3/`.
- Val inference: 82 s on 2 threads. The first prediction differs from v2 on 698 of 4,849 val inputs (14%).
- Leaderboard ("sub3_norm", HF: rishithakanugula26/enzyme-retrieval-v3): **L4 0.5862 / L3 0.8414 / L2 0.9063 / L1 0.9437**, rank 7.
- Against v2: L4 +0.004, while L3/L2/L1 drop by 0.002 to 0.005. Normalisation gives a small L4 gain. The lower L3 is probably due to dropping the hierarchical L3 term, which was tuned on a holdout that does not resemble val.
- Lesson: decisions tuned on the train-derived holdout do not transfer reliably to val. A val-like holdout is needed.

### v4: dual encoder (in progress)

Files: `model/train_dual.py`, `model/model_dual.py`, `model/drfp_feats.py`.

- **Features**, 10,240 values:
  - v3's normalised directional Morgan blocks (8,192);
  - DRFP of the normalised reaction (2,048 bits, radius 3, rings).
  - DRFP could not encode 1,430 of 63,280 training reactions (2.3%) or 50 of 4,849 val reactions (1%); those keep only their Morgan features.
- **Reaction tower:** Linear(10240 → H) → ReLU → Dropout 0.3 → Linear(→ 256).
- **EC tower:** e(c) = E1[L1] + E2[L2] + E3[L3] + E4[c]. The E4 term is dropped with p = 0.2 in training, so rare ECs lean on their subclass and class.
- **Logits:** learned temperature × cosine(reaction, EC).
- **Loss:** soft 1/n targets with label smoothing 0.1. Reverse augmentation applies to the Morgan blocks only, since DRFP is direction-free.
- **Training:** AdamW with one-cycle schedule, lr 1e-3, batch 512.
- **Members:** alternate H = 1024 (14 epochs) and H = 2048 (17 epochs). The plan is 10 for the full ensemble.
- **kNN** in the 256-d embedding space: k = 5, τ = 0.02.
- **Decoding:** s = (1 − w)·p_net + w·p_knn; score = log s + a3·log S3 + a2·log S2, where S3 and S2 are summed s over the EC's subclass and class.
- **Val-like holdout (new):**
  - 15% side-disjoint pool (9,493 reactions), trained on the rest.
  - Each pool reaction is weighted so the pool's joint distribution of (reaction length, best DRFP similarity to the rest of train) matches val's. Effective sample size about 3,900.
  - Decoding is tuned on one half and scored on the other (cross-fitted).
- Holdout details:
  - Pool 9,493 reactions, training part 53,787.
  - Median best DRFP similarity of pool reactions to the training part is 1.00, against 0.59 for val. After normalisation many side-disjoint reactions still have a near-identical twin in training, for example forms differing only in stereo or charge.
  - The weighting therefore concentrates on the rare dissimilar pool reactions, so the effective sample size is about 1,780.
- Holdout results (weighted val-like holdout, 2 members):

  | | L4 | L3 | L2 | L1 |
  |---|---|---|---|---|
  | member 0 (H = 1024), network | 0.539 | 0.799 | 0.836 | 0.892 |
  | member 0, kNN | 0.542 | 0.787 | 0.829 | 0.886 |
  | member 1 (H = 2048), network | 0.540 | 0.800 | 0.840 | 0.891 |
  | 2-member ensemble, network | 0.552 | 0.811 | 0.849 | 0.898 |
  | + kNN + hierarchical decoding (cross-fitted) | 0.552 | 0.812 | 0.854 | 0.901 |

  - Chosen decoding: kNN weight 0.15, a3 = 0.5, a2 = 0.5.
  - This holdout is much harder than the old one (0.55 vs 0.64) and closer to val (v3 scored 0.586 there).
- **v3 recipe scored on the same val-like holdout** (`model/eval_v3_valike.py`, 1 member):

  | | L4 | L3 | L2 | L1 |
  |---|---|---|---|---|
  | v3 MLP only | 0.564 | 0.814 | 0.853 | 0.903 |
  | v3 kNN only | 0.552 | 0.801 | 0.843 | 0.902 |
  | v3 as submitted (0.6/0.4 blend) | 0.565 | 0.805 | 0.848 | 0.904 |
  | v3 + 0.25·log p_L3 head (v2 decoding) | **0.568** | **0.816** | **0.858** | **0.909** |
  | v3 + subclass/class-sum decoding (0.5/0.5) | 0.565 | 0.810 | 0.852 | 0.908 |

- **Conclusion:** my dual-encoder implementation (0.552 with 2 members) is *worse* than one v3 classifier (0.565), so the full 10-member dual ensemble was not trained.
- **Calibration:** v3 scores 0.565 on this holdout and 0.586 on real val, a gap of about 0.02. The old holdout was off by about 0.06, so the val-like holdout is the one to use for decisions.
- **Combination test** (`model/eval_combos.py`, same val-like holdout, 1 member per classifier, 2 dual members):

  | | L4 | L3 | L2 | L1 |
  |---|---|---|---|---|
  | Morgan classifier (= v3) | 0.565 | 0.805 | 0.848 | 0.904 |
  | Morgan classifier + L3 term | 0.568 | 0.816 | 0.858 | 0.909 |
  | Morgan+DRFP classifier | 0.568 | 0.809 | 0.854 | 0.900 |
  | Morgan+DRFP classifier + L3 term | 0.571 | 0.820 | 0.862 | 0.905 |
  | dual encoder (2 members) | 0.558 | 0.805 | 0.844 | 0.893 |
  | both classifiers | 0.573 | 0.810 | 0.854 | 0.903 |
  | both classifiers + L3 | 0.572 | 0.819 | 0.860 | 0.910 |
  | both classifiers + dual (0.2) + L3 | 0.581 | 0.821 | 0.860 | 0.910 |
  | both classifiers + dual (0.33) + L3 | 0.585 | 0.822 | 0.861 | 0.911 |
  | **both classifiers + dual (0.5) + L3** | **0.587** | **0.823** | **0.863** | **0.911** |
  | Morgan classifier + dual (0.5) + L3 | 0.579 | 0.820 | 0.859 | 0.913 |

- **Findings:**
  - Adding DRFP to the classifier gives a small gain (+0.003).
  - The dual encoder is weaker alone but **complementary**: blending it with the classifiers gives +0.014 over the two classifiers, and +0.022 over v3.
  - Diversity of model types matters more than any single model's strength.
  - Caveat: the dual weight of 0.5 was picked from 3 values on this same holdout, so the score may be slightly optimistic.

### v4: classifier + dual-encoder ensemble (training)

- Groups:
  - 3 Morgan classifiers (v3 recipe, seeds 0 to 2);
  - 3 Morgan+DRFP classifiers (seeds 10 to 12);
  - 4 dual encoders (H 1024/2048 alternating, seeds 100 to 103).
- Each classifier blends 0.6·net + 0.4·kNN; each dual blends 0.85·net + 0.15·kNN.
- Final score: s = 0.5·mean(classifier groups) + 0.5·dual; score = log s + 0.25·log p_L3 (mean of the classifier L3 heads).
- Code: `model/model_v4.py`. Weights: `model/weights_v4/{mlp_morgan,mlp_drfp,dual}`.
- Expected val: the holdout gives 0.587. v3 was underestimated by about 0.02, which would suggest roughly 0.60 to 0.61 (rough estimate).
- Trained 2026-10-31 22:45 → 2026-11-01 11:02 (paused overnight while the laptop slept).
- Staged in `upload_v4/` (1.1 GB). Val inference: 249 s on 2 threads; the output passes all format checks.
- The first prediction differs from v3 on 718 of 4,849 val inputs.
- Leaderboard ("sub4", HF: rishithakanugula26/enzyme-retrieval-v4): **L4 0.6031 / L3 0.8568 / L2 0.9142 / L1 0.948**, rank 6.
- Against v3: L4 +0.017, L3 +0.015, L2 +0.008, L1 +0.004. Best on every level so far.
- The val-like holdout predicted 0.587, and val came out at 0.603. Like v3 (0.565 → 0.586), the holdout is pessimistic by about 0.016 to 0.021 but **ranks models correctly**, so it is reliable for model selection.

### v5 candidates (holdout test running, `model/eval_v5.py`)

- **More dual-encoder members:** 2 → 4 on the holdout; 4 → 8 planned in the full model.
- **New atom-pair classifier group:** same classifier recipe on directional atom-pair counts (gained, lost and kept, 2048 bits each; normalised molecules).
- Each component's holdout predictions are cached in `cache/holdout/`, so later experiments only train new parts.
- Results (val-like holdout; classifier groups have 1 member each):

  | | L4 | L3 | L2 | L1 |
  |---|---|---|---|---|
  | atom-pair classifier alone | 0.551 | 0.797 | 0.838 | 0.891 |
  | v4 recipe (morgan + drfp classifiers, 2 duals, 0.5) | 0.587 | 0.823 | 0.863 | 0.911 |
  | morgan + drfp, 4 duals, 0.4 | 0.587 | 0.822 | 0.861 | 0.912 |
  | morgan + drfp, 4 duals, 0.5 | 0.589 | 0.822 | 0.861 | 0.911 |
  | morgan + drfp, 4 duals, 0.6 | 0.587 | 0.821 | 0.861 | 0.911 |
  | **morgan + drfp + atom-pair, 4 duals, 0.4** | **0.596** | 0.824 | 0.861 | 0.909 |
  | morgan + drfp + atom-pair, 4 duals, 0.5 | 0.594 | 0.822 | 0.860 | 0.908 |
  | morgan + drfp + atom-pair, 4 duals, 0.6 | 0.587 | 0.821 | 0.859 | 0.907 |
  | morgan + drfp + atom-pair, 2 duals, 0.5 | 0.590 | 0.824 | 0.860 | 0.908 |

- Findings:
  - The v4 recipe reproduces exactly (0.5871), so the cache is consistent.
  - 4 duals instead of 2 gives +0.002, within noise.
  - The atom-pair group adds +0.006: weaker alone (0.551) but diverse.
  - Best so far is +0.008 over the v4 recipe, at dual weight 0.4.

### GNN classifier (holdout test running, `model/gnn.py`, `model/eval_gnn.py`)

- My own GINE-style network in plain PyTorch.
- **Atoms:** 51 one-hot features (element, degree, charge, H count, aromatic, ring, hybridisation). **Bonds:** 7 (type, ring, conjugated). Molecules are normalised as in v3.
- **Message passing:** 4 layers, h = LayerNorm(h + MLP(h + Σ ReLU(h_j + Linear(bond)))), hidden size 256.
- **Readout:** sum over atoms per molecule. The reaction is represented as [|P − R|, P + R], which is direction-free.
- **Head:** classifier recipe (1024 → 768 embedding, L4 to L1 heads, soft targets), blended 0.6·net + 0.4·kNN; 15 epochs.
- Inference is pure numpy (matches PyTorch to within 2e-6), so the Docker image needs no PyTorch. Training-reaction embeddings are precomputed and shipped.
- Training: 48,753 unique molecule graphs, about 4 min per epoch on CPU, 15 epochs (loss 13.7 → 2.7, still falling).
- Results (val-like holdout):

  | | L4 | L3 | L2 | L1 |
  |---|---|---|---|---|
  | GNN network only | 0.457 | 0.771 | 0.833 | 0.902 |
  | GNN network + kNN | 0.493 | 0.778 | 0.834 | 0.896 |
  | morgan + drfp, 4 duals 0.5 (no GNN) | 0.589 | 0.822 | 0.861 | 0.911 |
  | morgan + drfp + gnn as classifier group, 4 duals 0.5 | 0.587 | 0.822 | 0.863 | 0.914 |
  | morgan + drfp, 4 duals 0.5, GNN share 0.15 | 0.591 | 0.822 | 0.862 | 0.913 |
  | morgan + drfp + atom-pair, 4 duals 0.5 (no GNN) | 0.594 | 0.822 | 0.860 | 0.908 |
  | morgan + drfp + atom-pair + gnn group, 4 duals 0.5 | 0.593 | 0.824 | 0.863 | 0.911 |
  | morgan + drfp + atom-pair, 4 duals 0.5, GNN share 0.15 | 0.596 | 0.824 | 0.862 | 0.910 |
  | same, GNN share 0.25 | 0.593 | 0.821 | 0.861 | 0.909 |
  | same, GNN share 0.33 | 0.587 | 0.822 | 0.861 | 0.909 |

- **Conclusion: dropped.**
  - The GNN is much weaker alone (0.49 vs 0.55 to 0.57 for the fingerprint models) and undertrained after 15 CPU epochs.
  - In the blend it adds at most +0.002, within noise, and larger shares hurt.
  - Training it to convergence would cost many CPU hours with no evidence of payoff before the deadline.

### v5: v4 + atom-pair classifier group + 4 more dual encoders (training)

- Groups:
  - v4's 3 Morgan classifiers, 3 Morgan+DRFP classifiers and 4 dual encoders, reused unchanged;
  - **3 new atom-pair classifiers** (seeds 20 to 22);
  - **4 new dual encoders** (seeds 104 to 107), giving 8 duals.
- Blend: s = 0.6·mean(3 classifier groups) + 0.4·mean(8 duals); score = log s + 0.25·log p_L3.
- Holdout: 0.596 (v4 recipe 0.587). Expected val roughly 0.61 to 0.62 (rough estimate).
- Weights: `model/weights_v5/`, staged in `upload_v5/` (1.7 GB).
- **Inference time problem:**
  - The first val run took 2,165 s on 2 threads, far over the 15-minute limit.
  - Cause: 3.5 GB of float32 weights against about 4 GB of free RAM on the laptop, so Windows swapped.
  - Fix: keep the kNN indices (E/R) in float16 and convert them in 8,192-row chunks while computing similarities (`model.chunked_sim`).
  - Result: 413 s with identical predictions (0 differences).
- Val output: valid. The first prediction differs from v4 on 322 of 4,849 inputs.
- Leaderboard ("sub5", HF: rishithakanugula26/enzyme-retrieval-v5): **L4 0.6116 / L3 0.8592 / L2 0.9150 / L1 0.9489**, rank 8.
- Against v4: L4 +0.0085, L3 +0.002, L2 +0.001, L1 +0.001. The holdout predicted +0.008, an accurate prediction of the gain.

### Fine-tuned reaction BERT (rxnfp), trained on Kaggle GPU

- Motivation: a pretrained reaction transformer reads the reaction text directly, a different view from the fingerprints.
- **Model:** rxnfp `bert_pretrained` (Schwaller et al., MIT licence; 12 layers, hidden 256, 4 heads, vocab 591).
- **Input:** my normalised reaction string; 1% of tokens are outside the vocabulary and about 1.4% of reactions exceed 512 tokens.
- **Head:** [CLS] → ReLU(Linear 768) → L4/L3/L2/L1 heads with soft 1/n targets, level weights 1/0.5/0.3/0.2.
- **Augmentation:** random molecule order within each side (p = 0.5) and reversed reaction (p = 0.3).
- **Training:** AdamW (BERT lr 1e-4, heads 1e-3), 6% warmup then linear decay, 15 epochs, batch 64, fp16 autocast.
- Notebook: `kaggle/bert_ec.ipynb`, input `kaggle/bert_data.parquet` (normalised reactions, ECs, the same holdout split). Run 1 trains on the holdout split; run 2 on all data.
- **Holdout results** (val-like weighted):

  | | L4 | L3 | L2 | L1 |
  |---|---|---|---|---|
  | BERT network only | 0.566 | 0.823 | 0.862 | 0.916 |
  | BERT kNN only (CLS, k = 10, τ = 0.03) | 0.558 | 0.830 | 0.873 | 0.918 |
  | **BERT 0.6 net + 0.4 kNN** | **0.574** | 0.829 | 0.868 | 0.919 |
  | v5 recipe (no BERT) | 0.596 | 0.824 | 0.861 | 0.909 |
  | v5 + BERT share 0.15 | 0.601 | 0.825 | 0.862 | 0.909 |
  | v5 + BERT share 0.25 | 0.602 | 0.830 | 0.867 | 0.912 |
  | **v5 + BERT share 0.35, L3 term incl. BERT** | **0.604** | **0.834** | **0.869** | **0.918** |
  | v5 + BERT share 0.5 | 0.601 | 0.838 | 0.871 | 0.920 |
  | BERT as 4th classifier group, duals 0.4 | 0.602 | 0.829 | 0.867 | 0.912 |

  - BERT is the strongest single model (0.574 vs 0.565 for the Morgan classifier).
  - It adds +0.009 L4 and +0.010 L3 over v5.
- **CPU inference:**
  - The numpy re-implementation matches the GPU (16/16 top-1, max probability difference 1e-4), but takes about 26 min for val.
  - The first numpy version silently ran in float64: in numpy 2, a float64 *scalar* upcasts float32 arrays. Long reactions dominate the cost through attention and elementwise passes.
  - Exported to ONNX (`model/export_bert_onnx.py`) and run in ONNX Runtime: matches the GPU (16/16), 420 s for val on 2 threads.
  - On Windows, onnxruntime must be imported before pandas/pyarrow or it segfaults at import (DLL clash).
  - Int8 dynamic quantisation: 302 s vs 399 s (only 1.3× faster), but it changes 1.75% of BERT's top-1 predictions on val. Rejected.
  - Local timing pitfalls:
    - A VirtualBox VM (3.2 GB) left only 0.4 GB of RAM free, so everything swapped.
    - Scripts fed through stdin hang on Windows: the DRFP multiprocessing pool's spawned workers cannot import `<stdin>` and are respawned forever. Tests must run as script files.

### v6: v5 + fine-tuned BERT with a time budget

- Blend: s5 = v5 blend; s = 0.65·s5 + 0.35·s_BERT; the L3 term averages the 3 classifier groups and BERT's L3 head.
- **Time budget:** the full v5 prediction is computed for all inputs first. BERT is then applied shortest-first until `time_budget_s` after start, and reactions it does not reach keep the v5 prediction. This guarantees the evaluation cannot time out because of BERT.
- Regression: with BERT absent, the restructured code reproduces submitted v5 exactly (500/500).
- Val run (2 threads, 600 s budget): 605 s in total, BERT applied to 4,352/4,849 reactions (90%), output valid. The first prediction differs from v5 on 572 inputs.
- Budget then lowered to **540 s**, for margin for the image pull (about 2.5 GB image) and model load.
- Holdout estimate: 0.604, against 0.596 for the v5 recipe. That assumes BERT on 100% of reactions; with about 90% coverage the gain will be slightly smaller.
- Staged in `upload_v6/` (1.8 GB).
- Leaderboard (HF: rishithakanugula26/enzyme-retrieval-v6, shown under the name "sub5"): **L4 0.6181 / L3 0.8683 / L2 0.9238 / L1 0.9543**, rank 7.
- Against v5: L4 +0.0065, L3 +0.009, L2 +0.009, L1 +0.005. As on the holdout, BERT helps the higher EC levels most. The evaluation completed within the time limit.

### v7: v6 + learned stage-2 re-ranker (`model/rerank.py`, `model/eval_rerank.py`)

- **Candidates:** the v6 blend's top 20 ECs. Weighted recall@20 on the val-like holdout is 0.904.
- **31 features per candidate:**
  - blend score, gap to the best score, rank;
  - for each of 5 components (Morgan, DRFP, atom-pair classifiers; dual mean; BERT): log probability, log ratio to that component's best, rank among the candidates, and whether the component ranks it first;
  - number of components ranking it first;
  - classifiers' and BERT's L3 probabilities;
  - log subclass and class sums of the blend;
  - log training frequency of the EC;
  - top-1/top-2 gap and number of distinct component top-1s.
- **Model:** sklearn HistGradientBoostingClassifier (binary target: candidate is a recorded EC), weighted by the val-like weights. Exported to numpy (`rerank.export_hgb` / `predict_trees`), which matches sklearn exactly.
- **Cross-fitted holdout results** (5 folds, L4 gain over the v6 blend's 0.6041):

  | Trees | learning rate | leaves | mean gain | 3 repeats |
  |---|---|---|---|---|
  | **600** | **0.03** | **15** | **+0.0082** | +0.0073, +0.0080, +0.0094 |
  | 300 | 0.05 | 15 | +0.0064 | +0.0043, +0.0099, +0.0049 |
  | 150 | 0.05 | 7 | +0.0019 | +0.0001, +0.0046, +0.0009 |

  - The re-ranker also adds about +0.01 L3 and +0.01 L2 (single run, 600 trees: L3 0.846, L2 0.879, L1 0.925).
- **Tried and rejected:** reaction-context features (DRFP similarity to train, length, molecule counts). They did not help (600 trees: 0.601).
- **Risk:** the trees are fitted on single-member holdout components, but at test time they see full ensembles (3 members, 8 duals). Most features are relative or rank-based to limit this mismatch.
- **Inference:**
  - Only reactions that BERT reached are re-ranked; the rest keep the v5 prediction.
  - BERT p4 is truncated to its top 100, as in the holdout.
  - The frequency feature uses all training counts scaled by |rest|/|all|.
- Staged in `upload_v7/` (1.8 GB).
- Val run (2 threads, 540 s BERT budget): 562 s in total; BERT applied to and re-ranked 3,968/4,849 reactions (82%); output valid. The first prediction differs from the local v6 run (600 s budget) on 473 inputs.
- Leaderboard ("sub6", HF: rishithakanugula26/enzyme-retrieval-v7, commit 59f2697c6075): **L4 0.6162**.
- **The re-ranker did not transfer:** val L4 fell 0.002 against v6 (0.6181), although the holdout predicted +0.008. The likely cause is the mismatch noted above: the trees were fitted on single-member holdout components but scored full ensembles at test time.

## Leaderboard progression

| Version | Leaderboard name | L4 | L3 | L2 | L1 | Rank |
|---|---|---|---|---|---|---|
| v1 | sub2 | 0.300 | 0.557 | 0.658 | 0.774 | 11 |
| v2 | sub3 | 0.582 | 0.846 | 0.908 | 0.946 | 7 |
| v3 | sub3_norm | 0.586 | 0.841 | 0.906 | 0.944 | 7 |
| v4 | sub4 | 0.603 | 0.857 | 0.914 | 0.948 | 6 |
| v5 | sub5 | 0.612 | 0.859 | 0.915 | 0.949 | 8 |
| v6 | sub5 (v6 upload) | 0.618 | 0.868 | 0.924 | 0.954 | 7 |
| v7 | sub6 | 0.616 | - | - | - | - |

Leaderboard names to repos (from commit hashes): sub4 = v4 (`cb483c41813a`); first sub5 = v5 (`48234c7c7911`); second sub5 = v6 (`2fff154b6268`); sub6 = v7 (`59f2697c6075`).

## Final test result

The test leaderboard lists **"sub5": L4 0.5489 / L3 0.8045 / L2 0.8928 / L1 0.9347, rank 5**. This is almost certainly **v6** (fingerprint ensemble + fine-tuned BERT): it has my best val score, and the rules use the nominated or best-val submission.

| Split | L4 | L3 | L2 | L1 |
|---|---|---|---|---|
| Validation (v6) | 0.6181 | 0.8683 | 0.9238 | 0.9543 |
| **Test (v6)** | **0.5489** | **0.8045** | **0.8928** | **0.9347** |
| Difference | −0.069 | −0.064 | −0.031 | −0.020 |

From validation to test L4 fell by 0.069 and L1 by only 0.020. My rank rose from 7th (val) to 5th (test), so my model generalised comparatively well.
