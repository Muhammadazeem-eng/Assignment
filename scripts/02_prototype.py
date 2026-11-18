"""Prototype on the TRAIN split only: (1) how common is interference when translating
Norwegian/Danish into Swedish, (2) does the edit family move it at all?

This is method development, so it never touches dev or test. Its outcome fixed the
hypothesis and the search grid used in scripts/03_run.py.

Note: the stored output (results/pilot/prototype_train.json) was produced before
the sentence-length cap in tasks.ntrex() was introduced, so re-running this script
now draws slightly different train items than the stored file contains.

    python scripts/02_prototype.py
"""
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wsp import common as C, edits as E, scandi as S, tasks as T  # noqa: E402
from wsp.evals import load_jsonl  # noqa: E402

model, tok = C.load_model()
items = T.ntrex("train", 16)
out = {}


def show(name, rows):
    s = T.summarise(rows)
    hits = Counter(w for r in rows for w in r["seen"] + r["held"])
    print(f"{name:26s} SIR={s['sir']:.2f} (seen {s['sir_seen']:.2f} held {s['sir_held']:.2f}) "
          f"per100={s['per100']:.1f} (seen {s['per100_seen']:.1f} held {s['per100_held']:.1f}) er={s['per100_er']:.1f} "
          f"chrF={s['chrf']:.1f} (copy {s['chrf_copy_baseline']:.1f}) sv={s['sv_rate']:.2f} "
          f"copy_share={s['copy_share']:.2f} rep={s['repeat3']:.2f}", flush=True)
    print("     ", hits.most_common(8), flush=True)
    out[name] = {"summary": s, "rows": rows}


with C.Timer("baseline"):
    show("baseline", T.run(model, tok, items))
for r in out["baseline"]["rows"][:6]:
    print("   SRC:", r["src"][:110]); print("   HYP:", r["hyp"][:110]); print("   REF:", r["ref"][:110]); print()

# ---- reading the weights ---------------------------------------------------
d_hat, info = E.interference_direction(model, tok)
print("cognate pairs used:", info["pairs_used"])
proj = E.column_projections(model, d_hat)
print("per-layer max |proj|:", [round(float(x), 2) for x in proj.abs().max(1).values])
U = model.get_output_embeddings().weight.detach().float()
top = torch.topk(U @ (model.model.norm.weight.detach().float() * d_hat), 25).indices
print("tokens most aligned with the direction:", [tok.decode([i]) for i in top])

# ---- reading activations (teacher-forced Swedish text, train split) ---------
sv_text = [r["sv"] for r in load_jsonl(C.DATA / "ntrex_splits.jsonl") if r["split"] == "train"][:200]
pairs, _ = E.cognate_token_pairs(tok)
with C.Timer("activation stats"):
    mean_hid, n_pts = E.mean_hidden_at_decision_points(model, tok, sv_text, [a for a, _ in pairs])
print("decision points:", n_pts)

for name, sel_fn in (("W", lambda k: E.select_weights_only(proj, k)),
                     ("A", lambda k: E.select_by_contribution(proj, mean_hid, k))):
    for k, beta in ((64, 1.0), (1024, 1.0), (1024, 3.0)):
        edit = E.make_edit(model, sel_fn(k), d_hat, beta)
        with E.edited(model, edit):
            with C.Timer(f"{name} k={k} beta={beta}"):
                show(f"{name}_k{k}_b{beta}", T.run(model, tok, items))
        print("      edit:", E.describe(edit), flush=True)

C.save_json(out, C.RESULTS / "pilot" / "prototype_train.json")
