"""Leak-CURBER enzyme retrieval - MLP + kNN hybrid.

Two scorers over the same DRFP reaction fingerprint, blended:

  * an MLP classifier (2048 -> 1024 -> 6533 EC classes) trained with soft
    targets that put 1/n mass on each of a reaction's n recorded ECs, which
    matches the leaderboard's fractional credit rule;
  * similarity-weighted k-nearest-neighbour retrieval over the training
    reactions, which stays strong where a near-duplicate exists.

Final score = ALPHA * mlp_probs + (1 - ALPHA) * normalised_knn_votes.

Entry point:

    from model import Model
    Model().predict(["BrCCBr.O>>OCCBr.[Br-]"])  -> [["3.8.1.5", ...]]
"""
from __future__ import annotations

import os
import numpy as np
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
NBITS = 2048
DEFAULT_K = 25
DEFAULT_POWER = 3.0
DEFAULT_ALPHA = 0.6   # weight on the MLP; tuned on a held-out training slice
DEFAULT_TOPN = 5


class Model:
    def __init__(self, index_dir: str = HERE, k: int = DEFAULT_K,
                 power: float = DEFAULT_POWER, alpha: float = DEFAULT_ALPHA,
                 topn: int = DEFAULT_TOPN):
        self.k = k
        self.power = power
        self.alpha = alpha
        self.topn = topn

        packed = np.load(os.path.join(index_dir, "index_fp.npy"))
        bits = np.unpackbits(packed, axis=1)[:, :NBITS].astype(np.float32)
        self.ref = sparse.csr_matrix(bits)
        self.ref_t = self.ref.T.tocsc()
        self.ref_norm = np.asarray(self.ref.sum(axis=1)).ravel()

        z = np.load(os.path.join(index_dir, "index_ec.npz"), allow_pickle=True)
        self.ec_flat = z["flat"]
        self.ec_off = z["off"]
        self.vocab = [str(v) for v in z["vocab"]]
        self.n_class = len(self.vocab)

        w = np.load(os.path.join(index_dir, "mlp.npz"))
        self.W1 = w["W1"].astype(np.float32)
        self.b1 = w["b1"].astype(np.float32)
        self.W2 = w["W2"].astype(np.float32)
        self.b2 = w["b2"].astype(np.float32)

        counts = np.bincount(self.ec_flat, minlength=self.n_class)
        self.fallback = self.vocab[int(counts.argmax())]

        self._encoder = None

    # -- fingerprinting ----------------------------------------------------
    def _encode(self, rxns):
        if self._encoder is None:
            from drfp import DrfpEncoder
            self._encoder = DrfpEncoder
        out = np.zeros((len(rxns), NBITS), dtype=np.float32)
        for i, s in enumerate(rxns):
            try:
                out[i] = self._encoder.encode([s], n_folded_length=NBITS,
                                              show_progress_bar=False)[0]
            except Exception:
                pass  # all-zero row -> fallback prediction
        return sparse.csr_matrix(out)

    # -- scorers -----------------------------------------------------------
    def _mlp_probs(self, Q):
        H = np.maximum(Q @ self.W1 + self.b1, 0.0)
        logits = H @ self.W2 + self.b2
        logits -= logits.max(axis=1, keepdims=True)
        np.exp(logits, out=logits)
        logits /= logits.sum(axis=1, keepdims=True)
        return logits

    def _knn_votes(self, Q, q_norm):
        inter = np.asarray((Q @ self.ref_t).todense(), dtype=np.float32)
        denom = q_norm[:, None] + self.ref_norm[None, :] - inter
        np.maximum(denom, 1e-9, out=denom)
        sim = inter / denom

        votes = np.zeros((Q.shape[0], self.n_class), dtype=np.float32)
        kk = min(self.k, sim.shape[1])
        idx = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
        for row in range(sim.shape[0]):
            nbr = idx[row]
            for ref_i, sim_i in zip(nbr, sim[row, nbr]):
                if sim_i <= 0:
                    continue
                lo, hi = self.ec_off[ref_i], self.ec_off[ref_i + 1]
                ec_ids = self.ec_flat[lo:hi]
                w = (float(sim_i) ** self.power) / len(ec_ids)
                for e in ec_ids:
                    votes[row, e] += w
        total = votes.sum(axis=1, keepdims=True)
        total[total == 0] = 1.0
        return votes / total

    # -- prediction --------------------------------------------------------
    def predict(self, rxns, block: int = 400):
        """rxns: list of reaction SMILES. Returns list of ranked EC lists."""
        if isinstance(rxns, str):
            rxns = [rxns]
        Q = self._encode(list(rxns))
        q_norm = np.asarray(Q.sum(axis=1)).ravel()

        results = []
        for start in range(0, Q.shape[0], block):
            stop = min(start + block, Q.shape[0])
            Qb = Q[start:stop]
            score = (self.alpha * self._mlp_probs(Qb)
                     + (1.0 - self.alpha)
                     * self._knn_votes(Qb, q_norm[start:stop]))

            n = min(self.topn, self.n_class)
            top = np.argpartition(-score, n - 1, axis=1)[:, :n]
            for row in range(score.shape[0]):
                cand = top[row]
                cand = cand[np.argsort(-score[row, cand])]
                if score[row, cand[0]] <= 0:
                    results.append([self.fallback])
                else:
                    results.append([self.vocab[i] for i in cand])
        return results


if __name__ == "__main__":
    import json
    import sys

    m = Model()
    samples = sys.argv[1:] or ["BrCCBr.O>>OCCBr.[Br-]", "CC(=O)OC>>CC(=O)O.CO"]
    for rxn, pred in zip(samples, m.predict(samples)):
        print(json.dumps({"rxn_smiles": rxn, "prediction": pred}))
