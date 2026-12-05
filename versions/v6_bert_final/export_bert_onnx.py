"""Export the fine-tuned rxnfp BERT encoder (weights_bert/bert_full.npz) to
ONNX: inputs ids/mask (batch, length), output the [CLS] vector (batch, 256).

  python export_bert_onnx.py --wdir weights_bert
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train import to_t


class Encoder(torch.nn.Module):
    def __init__(self, w, cfg):
        super().__init__()
        self.L, self.H = cfg["num_hidden_layers"], cfg["num_attention_heads"]
        self.eps = cfg["layer_norm_eps"]
        self.D = cfg["hidden_size"]
        for k, v in w.items():
            self.register_buffer(k.replace(".", "_"), to_t(v))

    def g(self, k):
        return getattr(self, k.replace(".", "_"))

    def forward(self, ids, mask):
        n = ids.shape[1]
        p = "bert.embeddings."
        pos = torch.arange(n, device=ids.device)
        x = (F.embedding(ids, self.g(p + "word_embeddings.weight"))
             + F.embedding(pos, self.g(p + "position_embeddings.weight"))[None]
             + self.g(p + "token_type_embeddings.weight")[0])
        D = self.D
        x = F.layer_norm(x, (D,), self.g(p + "LayerNorm.weight"),
                         self.g(p + "LayerNorm.bias"), self.eps)
        bias = (1.0 - mask[:, None, None, :].float()) * -1e9
        hd = D // self.H
        for l in range(self.L):
            p = f"bert.encoder.layer.{l}."
            lin = lambda h, k: F.linear(h, self.g(p + k + ".weight"),
                                        self.g(p + k + ".bias"))
            q, k, v = (lin(x, f"attention.self.{m}").view(-1, n, self.H, hd)
                       .transpose(1, 2) for m in ("query", "key", "value"))
            a = torch.softmax(q @ k.transpose(-1, -2) / hd ** 0.5 + bias, -1)
            ctx = (a @ v).transpose(1, 2).reshape(-1, n, D)
            x = F.layer_norm(x + lin(ctx, "attention.output.dense"), (D,),
                             self.g(p + "attention.output.LayerNorm.weight"),
                             self.g(p + "attention.output.LayerNorm.bias"),
                             self.eps)
            h = F.gelu(lin(x, "intermediate.dense"))
            x = F.layer_norm(x + lin(h, "output.dense"), (D,),
                             self.g(p + "output.LayerNorm.weight"),
                             self.g(p + "output.LayerNorm.bias"), self.eps)
        return x[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wdir", default="weights_bert")
    args = ap.parse_args()
    wdir = Path(args.wdir)
    cfg = json.loads((wdir / "bert_config.json").read_text())
    z = np.load(wdir / "bert_full.npz")
    w = {k: z[k].astype(np.float32) for k in z.files
         if k.startswith("bert.") and "position_ids" not in k}
    enc = Encoder(w, cfg).eval()
    ids = torch.tensor([[12, 16, 16, 13], [12, 16, 13, 0]])
    mask = (ids != 0).long()
    torch.onnx.export(enc, (ids, mask), str(wdir / "bert_encoder.onnx"),
                      input_names=["ids", "mask"], output_names=["cls"],
                      dynamic_axes={"ids": {0: "b", 1: "n"},
                                    "mask": {0: "b", 1: "n"}},
                      opset_version=17, do_constant_folding=True)
    print("exported", wdir / "bert_encoder.onnx")


if __name__ == "__main__":
    main()
