"""DRFP of normalised reactions (2048 bits, radius 3, rings), in parallel."""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np

NBITS = 2048


def _encode_chunk(rxns):
    from drfp import DrfpEncoder
    from features import normalize_rxn
    out = np.zeros((len(rxns), NBITS), np.uint8)
    for i, rxn in enumerate(rxns):
        try:
            out[i] = DrfpEncoder.encode([normalize_rxn(rxn)],
                                        n_folded_length=NBITS)[0]
        except Exception:
            pass  # unparsable reaction: all-zero row
    return out


def encode_drfp(rxns, n_jobs=1, chunk=200):
    """List of reaction SMILES -> uint8 array (n, 2048) of 0/1 bits."""
    rxns = list(rxns)
    if n_jobs <= 1 or len(rxns) <= chunk:
        return _encode_chunk(rxns)
    parts = [rxns[s:s + chunk] for s in range(0, len(rxns), chunk)]
    with Pool(n_jobs) as pool:
        return np.vstack(pool.map(_encode_chunk, parts))


if __name__ == "__main__":
    import argparse
    import time

    import pandas as pd

    ap = argparse.ArgumentParser(description="Cache DRFP bits for a split.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--jobs", type=int, default=10)
    args = ap.parse_args()
    rxns = pd.read_parquet(args.input).rxn_smiles.drop_duplicates().tolist()
    t0 = time.time()
    bits = encode_drfp(rxns, args.jobs)
    np.savez_compressed(args.output, bits=np.packbits(bits, axis=1),
                        rxns=np.array(rxns, dtype=object))
    print(f"{len(rxns)} reactions in {time.time() - t0:.0f}s, "
          f"empty rows: {int((bits.sum(1) == 0).sum())}")
