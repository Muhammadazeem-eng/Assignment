"""Main experiment. One command, cached per condition (safe to interrupt and resume).

    python scripts/03_run.py            # full run, ~2 h on a laptop CPU
    python scripts/03_run.py --smoke    # 3-minute end-to-end check with tiny sizes

Stages
  stats    read the weights (direction, column projections) and one batch of
           teacher-forced activations on TRAIN Swedish text.
  dev      "optimising the edit through model feedback": for each edit source,
           generate on the DEV split for every (k, beta) in a fixed grid, in a
           fixed random order. Budget b = best of the first b evaluations.
  test     held-out TEST split: baseline, selected edits at budgets 0/4/8, random
           controls, prompting, decoding settings, activation steering.
  regress  regression suite on the key conditions.

Edit sources:  A = activation-informed neuron choice,  W = weights-only,
               Rf = random direction given the SAME feedback budget.
"""
import argparse
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wsp import common as C, edits as E, evals as EV, scandi as S, tasks as T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--stage", default="all", choices=["all", "stats", "dev", "test", "regress"])
args = ap.parse_args()

SMOKE = args.smoke
OUT = C.RESULTS / ("smoke" if SMOKE else "main")
N_DEV, N_TEST = (2, 2) if SMOKE else (16, 40)            # per source language
if SMOKE:
    T.MAX_NEW = 8
GRID = [(64, 1.0), (1024, 1.0)] if SMOKE else [(k, b) for k in (64, 256, 1024, 4096) for b in (1.0, 2.0)]
ORDER = list(GRID)
random.Random(C.SEED).shuffle(ORDER)                      # fixed evaluation order
APRIORI = (64, 1.0)                                       # paper-sized edit, full ablation
BUDGETS = (0, 1, 2) if SMOKE else (0, 4, 8)
CHRF_SLACK, REP_SLACK = 1.0, 0.05                         # guard: no loss of quality on dev

C.set_seed()
model, tok = C.load_model()
N_PARAMS = sum(p.numel() for p in model.parameters())
D_MLP = E.layers(model)[0].mlp.down_proj.in_features


def checksum() -> float:
    """Edits are applied in place and undone; this proves the base weights come back."""
    return float(sum(blk.mlp.down_proj.weight.double().sum() for blk in E.layers(model)))


CHECKSUM0 = checksum()


def cached(stage: str, name: str, fn):
    p = OUT / stage / f"{name}.json"
    if p.exists():
        return C.load_json(p)
    with C.Timer(f"{stage}/{name}"):
        res = fn()
    C.save_json(res, p)
    return res


# =========================================================================== #
# stats: reading weights, reading activations
# =========================================================================== #
def get_stats():
    p = OUT / "cache" / "stats.pt"
    if p.exists():
        return torch.load(p)
    ntrain = [r for r in EV.load_jsonl(C.DATA / "ntrex_splits.jsonl") if r["split"] == "train"]
    a, b = (20, 30) if SMOKE else (200, 300)
    d_hat, info = E.interference_direction(model, tok)
    proj = E.column_projections(model, d_hat)
    pairs, _ = E.cognate_token_pairs(tok)
    with C.Timer("activations at Swedish decision points"):
        mean_hid, n_pts = E.mean_hidden_at_decision_points(
            model, tok, [r["sv"] for r in ntrain[:a]], [x for x, _ in pairs])
    with C.Timer("mean residuals for steering"):
        res = {l: E.mean_residuals(model, tok, [r[l] for r in ntrain[a:b]]) for l in ("sv", "nb", "da")}
    st = {"d_hat": d_hat, "info": info, "proj": proj, "mean_hid": mean_hid, "n_points": n_pts,
          "steer": res["sv"] - (res["nb"] + res["da"]) / 2,
          "resid_norm": torch.stack([res[l].norm(dim=1) for l in ("sv", "nb", "da")]).mean(0)}
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(st, p)
    return st


ST = get_stats()
d_hat, proj, mean_hid = ST["d_hat"], ST["proj"], ST["mean_hid"]
contrib = mean_hid * proj                                   # signed push towards nb/da, per neuron


def read_analysis():
    U = model.get_output_embeddings().weight.detach().float()
    gain = model.model.norm.weight.detach().float()
    eff = U @ (gain * d_hat)                                # logit change per unit step along d_hat
    out = {"cognate_pairs_used": ST["info"]["pairs_used"], "n_decision_points": ST["n_points"],
           "tokens_raised": [tok.decode([i]) for i in torch.topk(eff, 30).indices],
           "tokens_lowered": [tok.decode([i]) for i in torch.topk(-eff, 30).indices],
           "total_harmful_contribution": float(contrib.clamp(min=0).sum()),
           "total_helpful_contribution": float((-contrib).clamp(min=0).sum()), "by_k": {}}
    for k in (64, 256, 1024, 4096):
        w, a = E.select_weights_only(proj, k), E.select_by_contribution(proj, mean_hid, k)
        cw = torch.tensor([float(contrib[L, j]) for L, j in w])
        ca = torch.tensor([float(contrib[L, j]) for L, j in a])
        hist = lambda sel: {L: sum(1 for l, _ in sel if l == L) for L in sorted({l for l, _ in sel})}
        out["by_k"][k] = {
            "overlap": len(set(w) & set(a)), "jaccard": len(set(w) & set(a)) / len(set(w) | set(a)),
            "W_frac_harmful_sign": float((cw > 0).float().mean()),
            "W_net_contribution": float(cw.sum()), "W_harmful_part": float(cw.clamp(min=0).sum()),
            "W_helpful_part": float((-cw).clamp(min=0).sum()),
            "A_net_contribution": float(ca.sum()),
            "W_layers": hist(w), "A_layers": hist(a),
        }
    return out


cached("read", "read_analysis", read_analysis)
_proj_r = {}


def build(source: str, k: int, beta: float, seed: int = 0):
    """Returns (edit, selection)."""
    sel_a = E.select_by_contribution(proj, mean_hid, k)
    if source == "A":
        return E.make_edit(model, sel_a, d_hat, beta), sel_a
    if source == "W":
        sel = E.select_weights_only(proj, k)
        return E.make_edit(model, sel, d_hat, beta), sel
    ref = E.make_edit(model, sel_a, d_hat, beta)["fro_norm"]          # controls are norm-matched to A
    if source == "Rf":      # random direction, own top-|projection| columns
        d_r = E.random_direction(E.d_model(model), 1000 + seed)
        if seed not in _proj_r:
            _proj_r[seed] = E.column_projections(model, d_r)
        sel = E.select_weights_only(_proj_r[seed], k)
        return E.make_edit(model, sel, d_r, beta, match_norm=ref), sel
    if source == "Rm":      # random direction in A's columns
        d_r = E.random_direction(E.d_model(model), 2000 + seed)
        return E.make_edit(model, sel_a, d_r, beta, match_norm=ref), sel_a
    if source == "Rc":      # true direction in random columns of the same layers
        sel = E.select_random_like(sel_a, D_MLP, 3000 + seed)
        return E.make_edit(model, sel, d_hat, beta, match_norm=ref), sel
    raise ValueError(source)


def run_edit(items, source, k, beta, seed=0):
    edit, sel = build(source, k, beta, seed)
    with E.edited(model, edit):
        rows = T.run(model, tok, items)
    meta = {"source": source, "k": k, "beta": beta, "seed": seed, **E.describe(edit),
            "pct_of_params": 100 * edit["n_weights"] / N_PARAMS}
    return {"summary": T.summarise(rows), "meta": meta, "rows": rows}


def run_plain(items, meta=None, **kw):
    rows = T.run(model, tok, items, **kw)
    return {"summary": T.summarise(rows), "meta": meta or {}, "rows": rows}


if args.stage == "stats":
    sys.exit(0)

# =========================================================================== #
# dev: selection with behavioural feedback
# =========================================================================== #
DEV = T.ntrex("dev", N_DEV)
base_dev = cached("dev", "baseline", lambda: run_plain(DEV))["summary"]
print(f"dev baseline: per100={base_dev['per100']:.1f} chrF={base_dev['chrf_sent']:.1f}", flush=True)


def feasible(s):
    return s["chrf_sent"] >= base_dev["chrf_sent"] - CHRF_SLACK and s["repeat3"] <= base_dev["repeat3"] + REP_SLACK


def pick(evals, guarded=True):
    """evals: list of dicts with summary+meta. Lowest interference among feasible
    candidates; None means 'keep the unedited model'."""
    cands = [e for e in evals if not guarded or feasible(e["summary"])]
    cands = [e for e in cands if e["summary"]["per100"] < base_dev["per100"]]
    if not cands:
        return None
    return min(cands, key=lambda e: (e["summary"]["per100"], e["meta"]["k"] * e["meta"]["beta"]))


dev_evals = {}
for source in ("A", "W", "Rf"):
    dev_evals[source] = []
    for k, beta in ORDER:
        r = cached("dev", f"{source}_k{k}_b{beta}", lambda: run_edit(DEV, source, k, beta))
        dev_evals[source].append(r)
        s = r["summary"]
        print(f"  dev {source} k={k:5d} beta={beta}: per100={s['per100']:5.1f} sir={s['sir']:.2f} "
              f"chrF={s['chrf_sent']:5.1f} rep={s['repeat3']:.2f} feasible={feasible(s)}", flush=True)

selection = {}
for source in ("A", "W", "Rf"):
    for b in BUDGETS:
        if b == 0:
            selection[f"{source}_b0"] = {"source": source, "k": APRIORI[0], "beta": APRIORI[1]}
        else:
            e = pick(dev_evals[source][:b])
            selection[f"{source}_b{b}"] = None if e is None else {"source": source, "k": e["meta"]["k"], "beta": e["meta"]["beta"]}
e = pick(dev_evals["A"], guarded=False)
selection["A_naive"] = None if e is None else {"source": "A", "k": e["meta"]["k"], "beta": e["meta"]["beta"]}

# activation steering (conventional comparator): layer / strength chosen on dev too
STEER_GRID = [(11, 1.0), (17, 1.0)] if SMOKE else [(11, 1.0), (11, 2.0), (17, 1.0), (17, 2.0)]


def run_steer(items, L, alpha):
    with E.steering(model, L, alpha * ST["steer"][L]):
        rows = T.run(model, tok, items)
    return {"summary": T.summarise(rows), "rows": rows,
            "meta": {"source": "steer", "layer": L, "alpha": alpha, "k": L, "beta": alpha,
                     "vec_norm": float(alpha * ST["steer"][L].norm()), "resid_norm": float(ST["resid_norm"][L])}}


steer_evals = [cached("dev", f"steer_L{L}_a{a}", lambda: run_steer(DEV, L, a)) for L, a in STEER_GRID]
for r in steer_evals:
    s = r["summary"]
    print(f"  dev steer L={r['meta']['layer']} a={r['meta']['alpha']}: per100={s['per100']:5.1f} "
          f"chrF={s['chrf_sent']:5.1f} rep={s['repeat3']:.2f} feasible={feasible(s)}", flush=True)
e = pick(steer_evals)
selection["steer"] = None if e is None else {"layer": e["meta"]["layer"], "alpha": e["meta"]["alpha"]}

C.save_json({"grid": GRID, "order": ORDER, "apriori": APRIORI, "budgets": BUDGETS,
             "guard": {"chrf_slack": CHRF_SLACK, "repeat_slack": REP_SLACK},
             "dev_baseline": base_dev, "selection": selection,
             "n_dev_generations": {**{s: len(v) for s, v in dev_evals.items()}, "steer": len(steer_evals)}},
            OUT / "selection.json")
print("selection:", selection, flush=True)
if args.stage == "dev":
    sys.exit(0)

# =========================================================================== #
# test: held-out evaluation
# =========================================================================== #
TEST = T.ntrex("test", N_TEST)
results = {"baseline": cached("test", "baseline", lambda: run_plain(TEST))}


def test_edit(name, cfg, source=None, seed=0):
    if cfg is None:                       # selection said: keep the unedited model
        results[name] = {**results["baseline"], "meta": {"source": source, "k": 0, "beta": 0, "no_edit": True}}
        return
    src = source or cfg["source"]
    key = f"{src}_k{cfg['k']}_b{cfg['beta']}_s{seed}"
    results[name] = cached("test", key, lambda: run_edit(TEST, src, cfg["k"], cfg["beta"], seed))


main_cfg = selection[f"A_b{BUDGETS[-1]}"] or {"source": "A", "k": APRIORI[0], "beta": APRIORI[1]}
for name in [f"A_b{b}" for b in reversed(BUDGETS)] + [f"W_b{b}" for b in reversed(BUDGETS)]:
    test_edit(name, selection[name])
for seed in range(1 if SMOKE else 3):     # random direction, A's neurons, norm-matched
    test_edit(f"Rm_s{seed}", main_cfg, "Rm", seed)
for b in BUDGETS:                         # random direction given the same feedback budget
    test_edit(f"Rf_b{b}", selection[f"Rf_b{b}"])
for seed in range(1 if SMOKE else 2):     # true direction, random neurons, norm-matched
    test_edit(f"Rc_s{seed}", main_cfg, "Rc", seed)
test_edit("A_naive", selection["A_naive"])

# --- alternatives that do not touch the weights -----------------------------
STRICT = C.SYS_DEFAULT + (" Du är en professionell översättare. Skriv alltid på korrekt svenska och "
                          "använd aldrig norska eller danska ord.")
shots = T.ntrex("train", 1)               # one Norwegian and one Danish worked example (train split)
HISTORY = [(T.user_prompt(it), it["ref"]) for it in shots]
bias_ids = E.marker_token_ids(tok, S.SEEN)
results["prompt_strict"] = cached("test", "prompt_strict", lambda: run_plain(TEST, {"system": STRICT}, system=STRICT))
results["prompt_fewshot2"] = cached("test", "prompt_fewshot2",
                                    lambda: run_plain(TEST, {"history": HISTORY}, history=HISTORY))
results["decode_rp1.1"] = cached("test", "decode_rp1.1",
                                 lambda: run_plain(TEST, {"repetition_penalty": 1.1}, repetition_penalty=1.1))
results["decode_rp1.3"] = cached("test", "decode_rp1.3",
                                 lambda: run_plain(TEST, {"repetition_penalty": 1.3}, repetition_penalty=1.3))
results["decode_tokenbias"] = cached(
    "test", "decode_tokenbias",
    lambda: run_plain(TEST, {"bias": 4.0, "n_tokens": len(bias_ids), "tokens": [tok.decode([i]) for i in bias_ids]},
                      logits_processor=[E.TokenBias(bias_ids, 4.0)]))
if selection["steer"] is not None:
    sc = selection["steer"]
    results["steer"] = cached("test", f"steer_L{sc['layer']}_a{sc['alpha']}", lambda: run_steer(TEST, sc["layer"], sc["alpha"]))
else:
    results["steer"] = {**results["baseline"], "meta": {"source": "steer", "no_edit": True}}

for name, r in results.items():
    s = r["summary"]
    print(f"TEST {name:18s} per100={s['per100']:5.1f} (seen {s['per100_seen']:4.1f} held {s['per100_held']:4.1f}) "
          f"sir={s['sir']:.2f} sv={s['sv_rate']:.2f} chrF={s['chrf_sent']:5.1f} copy={s['copy_share']:.2f} "
          f"rep={s['repeat3']:.2f}", flush=True)
C.save_json({n: {"summary": r["summary"], "meta": r["meta"]} for n, r in results.items()}, OUT / "test_summary.json")
assert checksum() == CHECKSUM0, "base weights were not restored exactly"
if args.stage == "test":
    sys.exit(0)

# =========================================================================== #
# regress: does the edit break anything else?
# =========================================================================== #
def regress():
    return EV.regression_suite(model, tok, smoke=SMOKE, max_new_tokens=T.MAX_NEW)


def regress_edit(name, cfg, source=None, seed=0):
    if cfg is None:
        return
    src = source or cfg["source"]
    edit, _ = build(src, cfg["k"], cfg["beta"], seed)

    def fn():
        with E.edited(model, edit):
            return regress()

    reg[name] = cached("regress", name, fn)


reg = {"baseline": cached("regress", "baseline", regress)}
regress_edit(f"A_b{BUDGETS[-1]}", selection[f"A_b{BUDGETS[-1]}"])
regress_edit("A_b0", selection["A_b0"])
regress_edit(f"W_b{BUDGETS[-1]}", selection[f"W_b{BUDGETS[-1]}"] or selection["W_b0"])
regress_edit("Rm_s0", main_cfg, "Rm", 0)
regress_edit("A_naive", selection["A_naive"])
for name, r in reg.items():
    m, n, t = r["minimal_pairs"], r["nll"], r["en2sv"]
    print(f"REGRESS {name:10s} gender={m['gender']['acc']:.3f} v2={m['v2']['acc']:.3f} "
          f"nll sv={n['sv']:.3f} en={n['en']:.3f} nb={n['nb']:.3f} da={n['da']:.3f} "
          f"en2sv chrF={t['chrf_sent']:.1f} sv_rate={t['sv_rate']:.2f} rep={t['repeat3']:.2f}", flush=True)
C.save_json({n: {k: v for k, v in r.items() if not k.endswith("_rows")} for n, r in reg.items()},
            OUT / "regress_summary.json")
assert checksum() == CHECKSUM0, "base weights were not restored exactly"
print("done", flush=True)
