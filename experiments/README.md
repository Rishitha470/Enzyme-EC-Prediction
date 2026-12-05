# Experiments

Scripts used during development to compare models on the val-like holdout. They import the modules in [`../versions/v7_reranker/`](../versions/v7_reranker/), the latest working copy, so run them with that folder on the path:

```bash
cd experiments
PYTHONPATH=../versions/v7_reranker python eval_gnn.py
```

| Script | Purpose |
|---|---|
| `gnn.py` | GINE-style graph neural network: 51 atom features, 7 bond features, 4 message-passing layers (hidden 256), sum readout, reaction = [\|P − R\|, P + R], classifier head with kNN. Inference in pure numpy. |
| `eval_gnn.py` | trains the GNN on the 85% split and tests it alone and in the blend. Result: 0.49 L4 alone, at most +0.002 in the blend, so it was dropped. |
| `eval_v3_valike.py` | scores the v3 recipe on the val-like holdout (calibration against the leaderboard) |
| `eval_combos.py` | compares blends of classifier groups and dual encoders (v4 recipe) |
| `eval_v5.py` | the v5 recipe: adding atom-pair classifiers and more dual encoders |
| `eval_bert.py` | blends the Kaggle BERT holdout predictions with the v5 recipe; chose the BERT weight of 0.35 |

The re-ranker experiment (`eval_rerank.py`, `rerank.py`) is in `versions/v7_reranker/`.
