"""Turn the cached runs into tables, paired-bootstrap intervals, examples and figures.

    python scripts/05_analyze.py [--smoke]

Writes  results/<run>/summary.json, tables.md, examples.md  (figures: 05b_figures.py)
No model is loaded; this only reads the JSON written by 03_run.py / 04_lora.py.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wsp import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
OUT = C.RESULTS / ("smoke" if args.smoke else "main")
N_PARAMS = 494_032_768
B = 5000
rng = np.random.default_rng(C.SEED)

sel = C.load_json(OUT / "selection.json")
budgets = sel["budgets"]
bmax = budgets[-1]


def load(stage, key):
    p = OUT / stage / f"{key}.json"
    return C.load_json(p) if p.exists() else None


def edit_key(cfg, source=None, seed=0):
    return None if cfg is None else f"{source or cfg['source']}_k{cfg['k']}_b{cfg['beta']}_s{seed}"


# --------------------------------------------------------------------------- #
# Collect test conditions: name -> (label, family, result, n_dev_generations)
# --------------------------------------------------------------------------- #
base = load("test", "baseline")
main_cfg = sel["selection"][f"A_b{bmax}"] or {"source": "A", "k": sel["apriori"][0], "beta": sel["apriori"][1]}
conds = {"baseline": ("Unedited model", "base", base, 0)}


def add(name, label, family, res, ndev):
    if res is not None:
        conds[name] = (label, family, res, ndev)


for b in budgets:
    for src, word in (("A", "activation-informed"), ("W", "weights-only")):
        cfg = sel["selection"][f"{src}_b{b}"]
        res = base if cfg is None else load("test", edit_key(cfg))
        lab = f"Edit {src} ({word}), {b} dev passes" + ("" if cfg else " -> kept unedited")
        add(f"{src}_b{b}", lab, "edit", res, b)
    cfg = sel["selection"][f"Rf_b{b}"]
    add(f"Rf_b{b}", f"Random direction, {b} dev passes" + ("" if cfg else " -> kept unedited"), "control",
        base if cfg is None else load("test", edit_key(cfg)), b)
for s in range(3):
    add(f"Rm_s{s}", f"Random direction in A's neurons (seed {s})", "control", load("test", edit_key(main_cfg, "Rm", s)), 0)
for s in range(2):
    add(f"Rc_s{s}", f"True direction in random neurons (seed {s})", "control", load("test", edit_key(main_cfg, "Rc", s)), 0)
add("A_no_ett", "Edit A rebuilt without the ett/et pair (post-hoc)", "edit", load("test", "A_no_ett"), bmax)
ncfg = sel["selection"]["A_naive"]
add("A_naive", "Edit A, interference-only objective", "edit", None if ncfg is None else load("test", edit_key(ncfg)), bmax)
add("prompt_strict", "Prompt: 'never use Norwegian/Danish words'", "noweights", load("test", "prompt_strict"), 0)
add("prompt_fewshot2", "Prompt: 2 worked examples", "noweights", load("test", "prompt_fewshot2"), 0)
add("decode_rp1.1", "Decoding: repetition penalty 1.1", "noweights", load("test", "decode_rp1.1"), 0)
add("decode_rp1.3", "Decoding: repetition penalty 1.3", "noweights", load("test", "decode_rp1.3"), 0)
add("decode_tokenbias", "Decoding: logit bias on marker tokens", "noweights", load("test", "decode_tokenbias"), 0)
sc = sel["selection"]["steer"]
add("steer", "Activation steering (dev-tuned)" + ("" if sc else " -> kept unedited"), "noweights",
    base if sc is None else load("test", f"steer_L{sc['layer']}_a{sc['alpha']}"), sel["n_dev_generations"]["steer"])
add("lora", "LoRA fine-tune (158 train pairs)", "lora", load("test", "lora"), 0)


def dictionary_postedit(res):
    """Zero-compute comparator: take the UNEDITED model's outputs and swap the
    Norwegian/Danish members of the cognate pairs (the same pairs the edit direction
    is built from) for their Swedish counterparts with a regex. No model involved."""
    import re

    from sacrebleu.metrics import CHRF

    from wsp import scandi as S

    inv = {o: sv for sv, others in S.COGNATES.items() for o in others}
    pat = re.compile(r"(?<![^\W\d_])(" + "|".join(sorted(inv, key=len, reverse=True)) + r")(?![^\W\d_])", re.I)
    fix = lambda m: inv[m.group(0).lower()].capitalize() if m.group(0)[0].isupper() else inv[m.group(0).lower()]
    chrf, rows = CHRF(), []
    for r in res["rows"]:
        hyp = pat.sub(fix, r["hyp"])
        a = S.analyse(hyp)
        src_words, hyp_words = set(S.words(r["src"])), S.words(hyp)
        rows.append({**r, "hyp": hyp, "lang": C.lang_id(hyp), "chrf": chrf.sentence_score(hyp, [r["ref"]]).score,
                     "copy_share": sum(w in src_words for w in hyp_words) / max(1, len(hyp_words)),
                     **{k: a[k] for k in ("n_words", "seen", "held", "n_seen", "n_held", "n_markers", "n_er")}})
    return {"rows": rows, "meta": {"source": "postedit", "n_rules": len(inv)}}


POSTEDIT = dictionary_postedit(base)
C.save_json(POSTEDIT, OUT / "test" / "postedit_dict.json")
add("postedit_dict", f"Post-edit: regex swap of the {POSTEDIT['meta']['n_rules']} cognate forms", "noweights", POSTEDIT, 0)

ids = [r["id"] for r in base["rows"]]


def arrays(res):
    rows = {r["id"]: r for r in res["rows"]}
    rs = [rows[i] for i in ids]
    g = lambda k: np.array([float(r[k]) for r in rs])
    return {"mark": g("n_markers"), "seen": g("n_seen"), "held": g("n_held"), "words": g("n_words"),
            "chrf": g("chrf"), "sv": np.array([float(r["lang"] == "sv") for r in rs]),
            "any": (g("n_markers") > 0).astype(float), "copy": g("copy_share"), "rep": g("repeat3")}


A0 = arrays(base)
boot_idx = rng.integers(0, len(ids), size=(B, len(ids)))


def ci(stat_fn):
    v = np.array([stat_fn(ix) for ix in boot_idx])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def per100(a, ix, key="mark"):
    return 100 * a[key][ix].sum() / max(1.0, a["words"][ix].sum())


summary = {"n_test": len(ids), "bootstrap": B, "conditions": {}}
allix = np.arange(len(ids))
for name, (label, fam, res, ndev) in conds.items():
    a = arrays(res)
    meta = res.get("meta", {})
    row = {
        "label": label, "family": fam, "dev_generations": ndev,
        "k": meta.get("k"), "beta": meta.get("beta"), "n_weights": meta.get("n_weights"),
        "pct_params": (100 * meta["n_weights"] / N_PARAMS) if meta.get("n_weights") else 0.0,
        "layers": meta.get("layers"),
        "per100": per100(a, allix), "per100_seen": per100(a, allix, "seen"), "per100_held": per100(a, allix, "held"),
        "sir": float(a["any"].mean()), "sv_rate": float(a["sv"].mean()), "chrf": float(a["chrf"].mean()),
        "copy_share": float(a["copy"].mean()), "repeat3": float(a["rep"].mean()),
        "per100_ci": ci(lambda ix: per100(a, ix)), "chrf_ci": ci(lambda ix: a["chrf"][ix].mean()),
        "sir_ci": ci(lambda ix: a["any"][ix].mean()),
        "d_per100": per100(a, allix) - per100(A0, allix),
        "d_per100_ci": ci(lambda ix: per100(a, ix) - per100(A0, ix)),
        "d_chrf": float((a["chrf"] - A0["chrf"]).mean()),
        "d_chrf_ci": ci(lambda ix: (a["chrf"][ix] - A0["chrf"][ix]).mean()),
        "d_sv": float((a["sv"] - A0["sv"]).mean()),
        "d_sv_ci": ci(lambda ix: (a["sv"][ix] - A0["sv"][ix]).mean()),
        "d_held": per100(a, allix, "held") - per100(A0, allix, "held"),
        "d_held_ci": ci(lambda ix: per100(a, ix, "held") - per100(A0, ix, "held")),
        "d_seen": per100(a, allix, "seen") - per100(A0, allix, "seen"),
        "d_seen_ci": ci(lambda ix: per100(a, ix, "seen") - per100(A0, ix, "seen")),
    }
    summary["conditions"][name] = row
summary["copy_source_chrf"] = float(np.mean([r["chrf_copy"] for r in base["rows"]]))

# --------------------------------------------------------------------------- #
# Failure removal vs capability: where does the chrF change come from?
# --------------------------------------------------------------------------- #
main_name = f"A_b{bmax}"


def decompose(name):
    a = arrays(conds[name][2])
    had = A0["mark"] > 0
    out = {"n_base_with_markers": int(had.sum()), "n_base_clean": int((~had).sum()),
           "cleaned": int(((a["mark"] == 0) & had).sum()),
           "newly_dirty": int(((a["mark"] > 0) & ~had).sum()),
           "d_chrf_base_with_markers": float((a["chrf"] - A0["chrf"])[had].mean()) if had.any() else None,
           "d_chrf_base_clean": float((a["chrf"] - A0["chrf"])[~had].mean()) if (~had).any() else None}
    cl = (a["mark"] == 0) & had
    out["d_chrf_cleaned_items"] = float((a["chrf"] - A0["chrf"])[cl].mean()) if cl.any() else None
    if cl.sum() >= 5:                       # bootstrap over the cleaned items only
        d = (a["chrf"] - A0["chrf"])[cl]
        bi = rng.integers(0, len(d), size=(B, len(d)))
        out["d_chrf_cleaned_items_ci"] = [float(np.percentile(d[bi].mean(1), 2.5)), float(np.percentile(d[bi].mean(1), 97.5))]
        out["copy_share_cleaned_before_after"] = [float(A0["copy"][cl].mean()), float(a["copy"][cl].mean())]
    return out


summary["decomposition"] = {n: decompose(n) for n in conds if n != "baseline"}

# --------------------------------------------------------------------------- #
# Regression suite
# --------------------------------------------------------------------------- #
reg = {}
sab = load("test", "steer_as_bias")
if sab is not None:
    summary["steer_as_bias"] = {**sab["meta"], "pct_params": 100 * sab["meta"]["n_weights"] / N_PARAMS}
for name in ["baseline", f"A_b{bmax}", "A_b0", f"W_b{bmax}", "Rm_s0", "A_naive", "steer", "lora"]:
    r = load("regress", name)
    if r is not None:
        reg[name] = r
from wsp.evals import load_jsonl  # noqa: E402

# which article is the grammatical one in each gender pair ("en" common, "ett" neuter)
ARTICLE = {}
for p in load_jsonl(C.DATA / "minimal_pairs_sv.jsonl"):
    if p["phenomenon"] == "gender":
        g = next(a for a, b in zip(p["good"].split(), p["bad"].split()) if a != b)
        ARTICLE[p["id"]] = g.lower()


def mp_stats(mp_rows, b_rows):
    rows = {x["id"]: x for x in mp_rows}
    disc = {}
    for ph in ("gender", "v2"):
        pid = [i for i in rows if rows[i]["phenomenon"] == ph]
        disc[ph] = {"lost": sum(b_rows[i]["correct"] and not rows[i]["correct"] for i in pid),
                    "gained": sum(rows[i]["correct"] and not b_rows[i]["correct"] for i in pid)}
    by_art = {}
    for art in ("en", "ett"):
        pid = [i for i in rows if ARTICLE.get(i) == art]
        by_art[art] = {"n": len(pid), "acc": sum(rows[i]["correct"] for i in pid) / max(1, len(pid)),
                       "mean_margin": float(np.mean([rows[i]["margin"] for i in pid]))}
    return disc, by_art


if "baseline" in reg:
    b_rows = {r["id"]: r for r in reg["baseline"]["minimal_pairs_rows"]}
    summary["regress"] = {}
    abl = load("regress", "A_no_ett")
    if abl is not None:
        disc, by_art = mp_stats(abl["minimal_pairs_rows"], b_rows)
        summary["ablation_no_ett"] = {"gender": abl["minimal_pairs"]["gender"], "v2": abl["minimal_pairs"]["v2"],
                                      "discordant": disc, "gender_by_article": by_art,
                                      "meta": load("test", "A_no_ett")["meta"]}
    for name, r in reg.items():
        disc, by_art = mp_stats(r["minimal_pairs_rows"], b_rows)
        tr_b = {x["id"]: x["chrf"] for x in reg["baseline"]["en2sv_rows"]}
        d = np.array([x["chrf"] - tr_b[x["id"]] for x in r["en2sv_rows"]])
        bi = rng.integers(0, len(d), size=(B, len(d)))
        summary["regress"][name] = {
            "gender": r["minimal_pairs"]["gender"], "v2": r["minimal_pairs"]["v2"], "discordant": disc,
            "gender_by_article": by_art, "nll": r["nll"], "d_nll": {l: r["nll"][l] - reg["baseline"]["nll"][l] for l in r["nll"]},
            "en2sv": r["en2sv"], "d_en2sv_chrf": float(d.mean()),
            "d_en2sv_chrf_ci": [float(np.percentile(d[bi].mean(1), 2.5)), float(np.percentile(d[bi].mean(1), 97.5))],
        }

# dev search trace and the weight-reading analysis, copied in for convenience
summary["selection"] = sel
dev = {}
for src in ("A", "W", "Rf"):
    dev[src] = []
    for k, beta in sel["order"]:
        r = load("dev", f"{src}_k{k}_b{beta}")
        if r:
            s = r["summary"]
            dev[src].append({"k": k, "beta": beta, "per100": s["per100"], "sir": s["sir"], "chrf": s["chrf_sent"],
                             "repeat3": s["repeat3"], "sv_rate": s["sv_rate"],
                             "feasible": s["chrf_sent"] >= sel["dev_baseline"]["chrf_sent"] - sel["guard"]["chrf_slack"]
                             and s["repeat3"] <= sel["dev_baseline"]["repeat3"] + sel["guard"]["repeat_slack"]})
summary["dev_trace"] = dev
ra = load("read", "read_analysis")
summary["read_analysis"] = ra
C.save_json(summary, OUT / "summary.json")

# --------------------------------------------------------------------------- #
# Markdown tables
# --------------------------------------------------------------------------- #
f1 = lambda x: f"{x:.1f}"
ci_s = lambda c: f"[{c[0]:+.1f}, {c[1]:+.1f}]"
L = ["## Held-out test (n = %d translations, greedy decoding)\n" % len(ids),
     "Copying the source verbatim scores chrF %.1f.\n" % summary["copy_source_chrf"],
     "| Condition | Weights changed | Dev gens | NO/DA markers per 100 words (seen / held-out) | Outputs with any marker | "
     "Identified as Swedish | chrF vs gold | Δ chrF vs unedited [95% CI] | Repetition |",
     "|---|---|---|---|---|---|---|---|---|"]
for name, r in summary["conditions"].items():
    w = "-" if not r["n_weights"] else f"{r['n_weights']:,} ({r['pct_params']:.3f}%)"
    L.append(f"| {r['label']} | {w} | {r['dev_generations']} | {f1(r['per100'])} ({f1(r['per100_seen'])} / {f1(r['per100_held'])}) | "
             f"{100 * r['sir']:.0f}% | {100 * r['sv_rate']:.0f}% | {f1(r['chrf'])} | "
             f"{r['d_chrf']:+.1f} {ci_s(r['d_chrf_ci'])} | {r['repeat3']:.2f} |")
L += ["", "## Change in interference vs the unedited model (paired bootstrap, 95% CI)\n",
      "| Condition | Δ markers/100 words | Δ seen markers | Δ held-out markers | Δ Swedish-identified |", "|---|---|---|---|---|"]
for name, r in summary["conditions"].items():
    if name == "baseline":
        continue
    L.append(f"| {r['label']} | {r['d_per100']:+.1f} {ci_s(r['d_per100_ci'])} | {r['d_seen']:+.1f} {ci_s(r['d_seen_ci'])} | "
             f"{r['d_held']:+.1f} {ci_s(r['d_held_ci'])} | {100 * r['d_sv']:+.0f} pp [{100 * r['d_sv_ci'][0]:+.0f}, {100 * r['d_sv_ci'][1]:+.0f}] |")
if "regress" in summary:
    L += ["", "## Regression suite\n",
          "| Condition | Gender agreement (300 pairs) | Verb-second (104 pairs) | NLL sv | NLL en | NLL nb | NLL da | "
          "EN→SV chrF | Δ EN→SV chrF [95% CI] | EN→SV repetition |", "|---|---|---|---|---|---|---|---|---|---|"]
    def reg_label(name):
        if name == f"W_b{bmax}" and sel["selection"][f"W_b{bmax}"] is None:
            return "Edit W (weights-only), a-priori k=%d" % sel["apriori"][0]   # dev search kept nothing
        return conds[name][0] if name in conds else name

    for name, r in summary["regress"].items():
        lab = reg_label(name)
        d = r["discordant"]
        L.append(f"| {lab} | {100 * r['gender']['acc']:.1f}% (−{d['gender']['lost']}/+{d['gender']['gained']}) | "
                 f"{100 * r['v2']['acc']:.1f}% (−{d['v2']['lost']}/+{d['v2']['gained']}) | "
                 + " | ".join(f"{r['nll'][l]:.3f} ({r['d_nll'][l]:+.3f})" for l in ("sv", "en", "nb", "da"))
                 + f" | {r['en2sv']['chrf_sent']:.1f} | {r['d_en2sv_chrf']:+.1f} {ci_s(r['d_en2sv_chrf_ci'])} | {r['en2sv']['repeat3']:.2f} |")
    L += ["", "## Gender agreement split by which article is correct\n",
          "| Condition | Correct article is *en* (common gender) | Correct article is *ett* (neuter) |", "|---|---|---|"]
    rows_g = [(reg_label(n), r["gender_by_article"]) for n, r in summary["regress"].items()]
    if "ablation_no_ett" in summary:
        rows_g.append(("Edit A rebuilt without the ett/et pair (post-hoc)", summary["ablation_no_ett"]["gender_by_article"]))
    for lab, g in rows_g:
        L.append(f"| {lab} | {100 * g['en']['acc']:.1f}% of {g['en']['n']} | {100 * g['ett']['acc']:.1f}% of {g['ett']['n']} |")
L += ["", "## Where the chrF change comes from\n",
      "Of the %d test outputs, %d contained a Norwegian/Danish marker before any intervention.\n"
      % (len(ids), int((A0["mark"] > 0).sum())),
      "| Condition | Outputs that became marker-free | Δ chrF on those outputs [95% CI] | Source-copy share on those outputs, before → after | Outputs that newly gained a marker |",
      "|---|---|---|---|---|"]
for name, dcp in summary["decomposition"].items():
    if name in conds and conds[name][1] != "control" and dcp.get("d_chrf_cleaned_items_ci") and name not in ("A_b4",):
        cb = dcp["copy_share_cleaned_before_after"]
        L.append(f"| {conds[name][0]} | {dcp['cleaned']} | {dcp['d_chrf_cleaned_items']:+.1f} {ci_s(dcp['d_chrf_cleaned_items_ci'])} | "
                 f"{cb[0]:.2f} → {cb[1]:.2f} | {dcp['newly_dirty']} |")
L += ["", "## Dev search trace (order of evaluation; dev baseline: %.1f markers/100 words, chrF %.1f)\n"
      % (sel["dev_baseline"]["per100"], sel["dev_baseline"]["chrf_sent"]),
      "| # | k columns | beta | A: markers / chrF / rep | W: markers / chrF / rep | Random: markers / chrF / rep |", "|---|---|---|---|---|---|"]
for i in range(len(sel["order"])):
    cell = lambda s: (f"{dev[s][i]['per100']:.1f} / {dev[s][i]['chrf']:.1f} / {dev[s][i]['repeat3']:.2f}"
                      + ("" if dev[s][i]["feasible"] else " ✗")) if i < len(dev[s]) else "-"
    L.append(f"| {i + 1} | {sel['order'][i][0]} | {sel['order'][i][1]} | {cell('A')} | {cell('W')} | {cell('Rf')} |")
L.append("\n✗ = rejected by the guard (dev chrF more than 1.0 below unedited, or repetition up by more than 0.05).")
if ra:
    L += ["", "## What weights-only reading selects, checked against activations\n",
          "| k | Overlap W∩A | Share of W's neurons that actually push towards NO/DA | W: net signed contribution removed | A: net signed contribution removed |",
          "|---|---|---|---|---|"]
    for k, v in ra["by_k"].items():
        L.append(f"| {k} | {v['overlap']} | {100 * v['W_frac_harmful_sign']:.0f}% | {v['W_net_contribution']:+.2f} | {v['A_net_contribution']:+.2f} |")
(OUT / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")

# --------------------------------------------------------------------------- #
# Examples (deterministic choice: first test items whose baseline output has markers)
# --------------------------------------------------------------------------- #
show = [n for n in ("baseline", main_name, "A_naive", "postedit_dict", "steer", "decode_rp1.3", "lora")
        if n in conds]
by = {n: {r["id"]: r for r in conds[n][2]["rows"]} for n in show}
picked = []
for lang in ("nb", "da"):
    picked += [r["id"] for r in base["rows"] if r["src_lang"] == lang and r["n_markers"] > 0][:3]
E_ = ["# Example outputs (held-out test items)\n",
      "Chosen mechanically: the first three Norwegian-source and first three Danish-source test items whose "
      "unedited output contains a Norwegian/Danish marker. chrF against the gold reference in brackets.\n"]
for i in picked:
    r0 = by["baseline"][i]
    E_ += [f"### {i}", f"- **Source ({r0['src_lang']})**: {r0['src']}", f"- **Gold Swedish**: {r0['ref']}"]
    for n in show:
        r = by[n][i]
        E_.append(f"- **{conds[n][0]}** [{r['chrf']:.0f}]: {r['hyp']}")
    E_.append("")
(OUT / "examples.md").write_text("\n".join(E_) + "\n", encoding="utf-8")

print((OUT / "tables.md").read_text(encoding="utf-8"))
