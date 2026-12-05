"""Offline CPU inference: python /app/predict.py --input X.parquet --output Y.jsonl"""
try:  # load before pandas/pyarrow: on Windows the reverse order crashes
    import onnxruntime  # noqa: F401
except ImportError:
    pass
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from inputs import prepare_inputs

MAX_ECS = 10


def predict_file(input_path, output_path):
    t0 = time.time()
    root = Path(__file__).parent
    vocab = set(json.loads((root / "ec_vocabulary.json").read_text()))
    frame = prepare_inputs(pd.read_parquet(input_path))
    cfg = json.loads((root / "weights/config.json").read_text())
    if cfg.get("arch") == "v4":
        from model_v4 import V4Model as Model
    elif cfg.get("arch") == "dual":
        from model_dual import DualModel as Model
    else:
        from model import Model
    model = Model()
    fallback = model.fallback if model.fallback in vocab else sorted(vocab)[0]
    print(f"{len(frame)} unique inputs; model loaded in {time.time() - t0:.1f}s",
          flush=True)
    kw = {}
    if cfg.get("time_budget_s"):  # optional parts stop at this deadline
        kw["deadline"] = t0 + cfg["time_budget_s"]
    preds = model.predict(frame.rxn_smiles.tolist(), **kw)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(output_path).open("w") as output:
        for key, pred in zip(frame.id, preds):
            clean = [ec for ec in dict.fromkeys(pred) if ec in vocab][:MAX_ECS]
            output.write(json.dumps({"id": key,
                                     "prediction": clean or [fallback]}) + "\n")
    print(f"wrote {len(frame)} predictions in {time.time() - t0:.1f}s",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    predict_file(args.input, args.output)
