"""Follow-up ablation, run AFTER the regression suite showed that the selected edit
lowers Swedish gender-agreement accuracy (en/ett).

Hypothesis: the damage comes from one ingredient of the direction, the cognate pair
"ett" (Swedish) vs "et" (Norwegian/Danish). Pushing towards "ett" over "et" also
pushes towards "ett" over "en", which is a different, purely Swedish decision.

Test: rebuild the direction without that pair, keep everything else identical
(same activation statistics, same k and beta as the dev-selected edit), and re-run
the held-out test set and the minimal pairs.

This is post-hoc: it was designed after seeing a test-time regression, so its
result is exploratory and is reported as such.

    python scripts/04c_ablation_ett.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wsp import common as C, edits as E, evals as EV, scandi as S, tasks as T  # noqa: E402

OUT = C.RESULTS / "main"
sel = C.load_json(OUT / "selection.json")["selection"]
cfg = sel["A_b8"]
C.set_seed()
model, tok = C.load_model()
st = torch.load(OUT / "cache" / "stats.pt")
d_full, mean_hid = st["d_hat"], st["mean_hid"]

cogn = {k: v for k, v in S.COGNATES.items() if k != "ett"}
d_abl, info = E.interference_direction(model, tok, cogn)
proj = E.column_projections(model, d_abl)
sel_abl = E.select_by_contribution(proj, mean_hid, cfg["k"])
sel_full = E.select_by_contribution(st["proj"], mean_hid, cfg["k"])
edit = E.make_edit(model, sel_abl, d_abl, cfg["beta"])

# How much does each direction favour "ett" over "en"? (logit change per unit step)
U = model.get_output_embeddings().weight.detach().float()
gain = model.model.norm.weight.detach().float()
tid = lambda w: tok.encode(" " + w, add_special_tokens=False)[0]
en_ett = gain * (U[tid("ett")] - U[tid("en")])
read = {"cos_full_vs_ablated": float(d_full @ d_abl),
        "ett_minus_en_logit_per_unit_step_along_full_direction": float(en_ett @ d_full),
        "ett_minus_en_logit_per_unit_step_along_ablated_direction": float(en_ett @ d_abl),
        "neuron_overlap_with_selected_edit": len(set(sel_abl) & set(sel_full)), "k": cfg["k"],
        "pairs_used": info["pairs_used"]}
print(read, flush=True)

pairs = EV.load_jsonl(C.DATA / "minimal_pairs_sv.jsonl")
with E.edited(model, edit):
    with C.Timer("ablation test"):
        rows = T.run(model, tok, T.ntrex("test", 40))
    with C.Timer("ablation minimal pairs"):
        mp = EV.eval_minimal_pairs(model, tok, pairs)
s = T.summarise(rows)
C.save_json({"summary": s, "rows": rows,
             "meta": {"source": "A_no_ett", "k": cfg["k"], "beta": cfg["beta"], **E.describe(edit), **read}},
            OUT / "test" / "A_no_ett.json")
C.save_json({"minimal_pairs": mp["summary"], "minimal_pairs_rows": mp["rows"]}, OUT / "regress" / "A_no_ett.json")
print(f"TEST A_no_ett per100={s['per100']:.1f} sir={s['sir']:.2f} sv={s['sv_rate']:.2f} chrF={s['chrf_sent']:.1f} "
      f"| gender={mp['summary']['gender']['acc']:.3f} v2={mp['summary']['v2']['acc']:.3f}", flush=True)
