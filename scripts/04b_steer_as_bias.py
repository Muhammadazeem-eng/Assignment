"""Activation steering is a weight edit in disguise.

Adding a constant vector to the residual stream after block L is exactly the same
computation as giving that block's MLP output layer a bias. Qwen2.5 ships without
MLP biases, so the "edit" here adds one tensor of d_model = 896 numbers (0.00018%
of the parameter count). This script

  1. bakes the dev-selected steering vector in as `layers[L].mlp.down_proj.bias`,
  2. re-runs the held-out test set and checks the outputs match the hook version,
  3. runs the regression suite on the edited model (the hook version could not be
     scored by the teacher-forced tests without this).

    python scripts/04b_steer_as_bias.py [--smoke]
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wsp import common as C, edits as E, evals as EV, tasks as T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
OUT = C.RESULTS / ("smoke" if args.smoke else "main")
if args.smoke:
    T.MAX_NEW = 8
sel = C.load_json(OUT / "selection.json")["selection"]["steer"]
if sel is None:
    sys.exit("no steering configuration was selected on dev; nothing to bake in")
L, alpha = sel["layer"], sel["alpha"]
C.set_seed()
model, tok = C.load_model()
vec = alpha * torch.load(OUT / "cache" / "stats.pt")["steer"][L]

lin = E.layers(model)[L].mlp.down_proj
assert lin.bias is None
lin.bias = torch.nn.Parameter(vec.to(lin.weight.dtype).clone(), requires_grad=False)

TEST = T.ntrex("test", 2 if args.smoke else 40)
with C.Timer("steer-as-bias test"):
    rows = T.run(model, tok, TEST)
hook = C.load_json(OUT / "test" / f"steer_L{L}_a{alpha}.json")
same = sum(a["hyp"] == b["hyp"] for a, b in zip(rows, hook["rows"]))
meta = {"source": "steer_as_bias", "layer": L, "alpha": alpha, "n_weights": int(vec.numel()),
        "vec_norm": float(vec.norm()), "identical_outputs_vs_hook": same, "n": len(rows)}
print(f"outputs identical to the hook version: {same}/{len(rows)}", flush=True)
C.save_json({"summary": T.summarise(rows), "meta": meta, "rows": rows}, OUT / "test" / "steer_as_bias.json")
with C.Timer("steer-as-bias regress"):
    reg = EV.regression_suite(model, tok, smoke=args.smoke, max_new_tokens=T.MAX_NEW)
C.save_json(reg, OUT / "regress" / "steer.json")
m, n, t = reg["minimal_pairs"], reg["nll"], reg["en2sv"]
print(f"REGRESS steer gender={m['gender']['acc']:.3f} v2={m['v2']['acc']:.3f} nll sv={n['sv']:.3f} "
      f"en={n['en']:.3f} nb={n['nb']:.3f} da={n['da']:.3f} en2sv chrF={t['chrf_sent']:.1f}", flush=True)
