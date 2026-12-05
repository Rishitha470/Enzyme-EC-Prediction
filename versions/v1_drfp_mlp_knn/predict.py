#!/usr/bin/env python3
"""Leak-CURBER enzyme retrieval - batch inference.

Invoked by the evaluator as:

    python /app/predict.py --input INPUT.parquet --output OUTPUT.jsonl

Reads a Parquet file with columns `id` and `rxn_smiles`, groups identical
reaction strings keeping the first ID of each group, and writes one JSON
Lines record per unique input:

    {"id": "v_0000001", "prediction": ["1.1.1.1", ...]}

Repeat IDs are deliberately not emitted - the evaluator rejects them.
Reactions are never canonicalized; grouping is on the exact string.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_ECS = 10  # evaluator rejects predictions longer than this


def load_vocabulary():
    """Permitted ECs, if the vocabulary file was shipped alongside."""
    path = os.path.join(HERE, "ec_vocabulary.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        for key in ("ec_numbers", "ec_vocabulary", "vocabulary", "ecs"):
            if key in data:
                data = data[key]
                break
        else:
            data = list(data.keys())
    return {str(e) for e in data}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch", type=int, default=2000)
    args = ap.parse_args()

    t0 = time.time()

    import pandas as pd
    from model import Model

    df = pd.read_parquet(args.input, columns=["id", "rxn_smiles"])
    # first ID of each unique reaction string, in file order
    first = df.drop_duplicates(subset="rxn_smiles", keep="first")
    ids = first["id"].tolist()
    rxns = first["rxn_smiles"].tolist()
    print(f"{len(df)} rows -> {len(rxns)} unique inputs", flush=True)

    model = Model()
    vocab = load_vocabulary()
    fallback = model.fallback
    if vocab and fallback not in vocab:
        fallback = sorted(vocab)[0]
    print(f"index loaded in {time.time() - t0:.1f}s", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    written = 0
    with open(args.output, "w") as fh:
        for start in range(0, len(rxns), args.batch):
            chunk = rxns[start:start + args.batch]
            preds = model.predict(chunk)
            for _id, pred in zip(ids[start:start + len(chunk)], preds):
                # de-duplicate, keep order, drop anything outside the vocabulary
                seen, clean = set(), []
                for ec in pred:
                    if ec in seen:
                        continue
                    if vocab is not None and ec not in vocab:
                        continue
                    seen.add(ec)
                    clean.append(ec)
                    if len(clean) == MAX_ECS:
                        break
                if not clean:  # never emit an empty prediction: it scores zero
                    clean = [fallback]
                fh.write(json.dumps({"id": _id, "prediction": clean}) + "\n")
                written += 1
            print(f"  {min(start + args.batch, len(rxns))}/{len(rxns)} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    assert written == len(rxns), f"wrote {written}, expected {len(rxns)}"
    print(f"wrote {written} predictions to {args.output} "
          f"in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
