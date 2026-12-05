"""Build-time smoke test: load the shipped model and predict one reaction."""
import json
from pathlib import Path

cfg = json.loads((Path(__file__).parent / "weights/config.json").read_text())
if cfg.get("arch") == "v4":
    from model_v4 import V4Model as Model
elif cfg.get("arch") == "dual":
    from model_dual import DualModel as Model
else:
    from model import Model

if __name__ == "__main__":
    print(Model().predict(["BrCCBr.O>>OCCBr.[Br-]", "CC(=O)OC>>CC(=O)O.CO"]))
