# v2: directional Morgan MLP ensemble

Validation leaderboard: **L4 0.582 / L3 0.846 / L2 0.908 / L1 0.946**.

v2 has no separate code folder: it is the code in [`../v3_normalisation/`](../v3_normalisation/) with molecule normalisation switched off.

```bash
cd ../v3_normalisation
python train.py --train ../data/train.parquet --mode full --members 5 --normalize 0
```

`model.py` reads `"normalize"` from `weights/config.json`, so weights trained this way also run without normalisation at inference.

## What changed from v1
- **Features:** DRFP bits were replaced by directional Morgan counts. The 8,192 values cover substructures gained, lost and kept at radius 2 (2,048 each) plus gained and lost at radius 1 (1,024 each), as log(1 + count).
- **Model:** 5 MLPs, 8192 → 1536 → 768, with L4/L3/L2/L1 heads, soft 1/n targets and level loss weights 1 / 0.5 / 0.3 / 0.2.
- **Training:** reversed-reaction augmentation (p = 0.3), AdamW with a one-cycle schedule (lr 1e-3), 20 epochs, batch 256.
- **kNN** in each member's 768-d embedding: k = 10, τ = 0.03.
- **Decoding:** `log(0.6·p_mlp + 0.4·p_knn) + 0.25·log p_L3`.
- **RDKit** pinned to the same version for training and inference.
