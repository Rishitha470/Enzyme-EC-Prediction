"""Build bert_data.parquet, the input of the Kaggle BERT notebook.

One row per unique training reaction: the normalised reaction string, its
recorded ECs joined by '|', and its split ('pool' = the 15% val-like holdout
used by train_dual.py, 'rest' = the other 85%).

  python make_bert_data.py --train ../data/train.parquet --out bert_data.parquet
"""
import argparse

import pandas as pd

from features import normalize_rxn
from train import load, side_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="../data/train.parquet")
    ap.add_argument("--out", default="bert_data.parquet")
    args = ap.parse_args()
    rxns, ec_lists = load(args.train)
    rest, pool = side_split(rxns, 0.15, seed=11)  # same split as train_dual.py
    split = ["rest"] * len(rxns)
    for i in pool:
        split[i] = "pool"
    pd.DataFrame({"idx": range(len(rxns)),
                  "rxn": [normalize_rxn(r) for r in rxns],
                  "ecs": ["|".join(e) for e in ec_lists],
                  "split": split}).to_parquet(args.out, index=False)
    print(f"wrote {len(rxns)} reactions ({len(pool)} pool) to {args.out}")


if __name__ == "__main__":
    main()
