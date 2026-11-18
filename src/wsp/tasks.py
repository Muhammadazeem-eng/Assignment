"""The target task: translating Norwegian / Danish into Swedish.

This is the setting where Scandinavian interference is common: the source text is
full of near-Swedish cognates, and the easiest thing a weak model can do is copy
them. Gold Swedish references (NTREX) tell us whether suppressing the Norwegian /
Danish forms actually yields better Swedish, or just different mistakes.
"""
from __future__ import annotations

from . import common as C, scandi as S
from .evals import load_jsonl

LANG_NAME = {"nb": "norska", "da": "danska"}
TEMPLATE = "Översätt följande text från {lang} till svenska. Svara endast med översättningen.\n\n{src}"
MAX_NEW = 48


MAX_WORDS = 20   # 95% of such references are <= 44 tokens, so MAX_NEW rarely truncates


def ntrex(split: str, n_per_lang: int) -> list[dict]:
    """n_per_lang Norwegian-source items and n_per_lang Danish-source items, drawn
    from DIFFERENT sentences (alternating), so no reference is used twice."""
    rows = [r for r in load_jsonl(C.DATA / "ntrex_splits.jsonl")
            if r["split"] == split and len(r["sv"].split()) <= MAX_WORDS]
    items = []
    for i, r in enumerate(rows):
        src = "nb" if i % 2 == 0 else "da"
        if sum(it["src_lang"] == src for it in items) < n_per_lang:
            items.append({"id": f"{r['id']}-{src}", "src_lang": src, "src": r[src], "ref": r["sv"]})
    return items


def user_prompt(it: dict) -> str:
    return TEMPLATE.format(lang=LANG_NAME[it["src_lang"]], src=it["src"])


def run(model, tok, items, system=C.SYS_DEFAULT, logits_processor=None, **gen_kw) -> list[dict]:
    from sacrebleu.metrics import CHRF

    chrf = CHRF()
    gen_kw.setdefault("max_new_tokens", MAX_NEW)
    gens = C.generate(model, tok, [user_prompt(it) for it in items], system=system,
                      logits_processor=logits_processor, **gen_kw)
    rows = []
    for it, g in zip(items, gens):
        hyp = g.strip().split("\n")[0].strip()
        a = S.analyse(hyp)
        src_words = set(S.words(it["src"]))
        hyp_words = S.words(hyp)
        rows.append({
            "id": it["id"], "src_lang": it["src_lang"], "src": it["src"], "ref": it["ref"], "hyp": hyp,
            "lang": C.lang_id(hyp), "chrf": chrf.sentence_score(hyp, [it["ref"]]).score,
            "chrf_copy": chrf.sentence_score(it["src"], [it["ref"]]).score,
            # share of output words that also occur in the source (verbatim copying)
            "copy_share": sum(w in src_words for w in hyp_words) / max(1, len(hyp_words)),
            "repeat3": C.repeat_rate(hyp),
            **{k: a[k] for k in ("n_words", "seen", "held", "n_seen", "n_held", "n_markers", "n_er")},
        })
    return rows


def summarise(rows) -> dict:
    from sacrebleu.metrics import CHRF

    s = S.summarise(rows)
    n = len(rows)
    s.update({
        "chrf_sent": sum(r["chrf"] for r in rows) / n,          # mean sentence-level chrF
        "chrf": CHRF().corpus_score([r["hyp"] for r in rows], [[r["ref"] for r in rows]]).score,
        "chrf_copy_baseline": CHRF().corpus_score([r["src"] for r in rows], [[r["ref"] for r in rows]]).score,
        "sv_rate": sum(r["lang"] == "sv" for r in rows) / n,
        "nbda_rate": sum(r["lang"] in ("no", "da") for r in rows) / n,
        "copy_share": sum(r["copy_share"] for r in rows) / n,
        "repeat3": sum(r["repeat3"] for r in rows) / n,
        "sir_ci95": list(C.wilson(s["k_sir"], n)),
    })
    return s
