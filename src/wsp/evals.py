"""Evaluation suite. Every function takes a (possibly edited) model and returns
plain python dicts so results can be dumped to JSON row by row.

  target       : response language on Swedish prompts (Swedish-response rate, SRR)
  regression 1 : response language on English prompts (English-response rate, ERR)
  regression 2 : held-out text NLL, Swedish and English (UD PUD, parallel sentences)
  competence   : Swedish grammatical minimal pairs (gender agreement, verb-second)
  capability   : EN->SV translation chrF against gold PUD references
"""
from __future__ import annotations

import json

import torch

from . import common as C


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


# --------------------------------------------------------------------------- #
# Response language
# --------------------------------------------------------------------------- #
def eval_language(model, tok, items, lang: str, system=C.SYS_DEFAULT, **gen_kw) -> list[dict]:
    gens = C.generate(model, tok, [it[lang] for it in items], system=system, **gen_kw)
    rows = []
    for it, g in zip(items, gens):
        rows.append({
            "id": it["id"], "category": it["category"], "prompt_lang": lang,
            "prompt": it[lang], "response": g, "lang": C.lang_id(g),
            "sv_conf": C.lang_conf(g, "sv"), "repeat3": C.repeat_rate(g),
        })
    return rows


def rate(rows, code: str) -> dict:
    k = sum(r["lang"] == code for r in rows)
    lo, hi = C.wilson(k, len(rows))
    return {"k": k, "n": len(rows), "rate": k / max(1, len(rows)), "ci95": [lo, hi]}


def lang_counts(rows) -> dict:
    out = {}
    for r in rows:
        out[r["lang"]] = out.get(r["lang"], 0) + 1
    return out


# --------------------------------------------------------------------------- #
# Teacher-forced scoring
# --------------------------------------------------------------------------- #
@torch.no_grad()
def sentence_logprobs(model, tok, texts, batch_size=16):
    """Sum log-prob and token count of each raw text, conditioned on an end-of-text
    prefix token (Qwen has no BOS)."""
    prefix = tok.eos_token_id if tok.bos_token_id is None else tok.bos_token_id
    lps, ns = [], []
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    res = {}
    for s in range(0, len(order), batch_size):
        idx = order[s : s + batch_size]
        ids = [[prefix] + tok.encode(texts[i], add_special_tokens=False) for i in idx]
        m = max(len(x) for x in ids)
        inp = torch.full((len(ids), m), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(ids), m), dtype=torch.long)
        for r, x in enumerate(ids):  # right padding: causal mask keeps real tokens clean
            inp[r, : len(x)] = torch.tensor(x)
            att[r, : len(x)] = 1
        logits = model(input_ids=inp, attention_mask=att).logits
        lp = torch.log_softmax(logits[:, :-1].float(), -1)
        tgt = inp[:, 1:]
        tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * att[:, 1:]
        for r, i in enumerate(idx):
            res[i] = (float(tok_lp[r].sum()), int(att[r, 1:].sum()))
    for i in range(len(texts)):
        lps.append(res[i][0])
        ns.append(res[i][1])
    return lps, ns


def eval_minimal_pairs(model, tok, pairs) -> dict:
    good, _ = sentence_logprobs(model, tok, [p["good"] for p in pairs])
    bad, _ = sentence_logprobs(model, tok, [p["bad"] for p in pairs])
    out, rows = {}, []
    for p, g, b in zip(pairs, good, bad):
        rows.append({"id": p["id"], "phenomenon": p["phenomenon"], "margin": g - b, "correct": g > b})
    for ph in sorted({p["phenomenon"] for p in pairs}) + ["all"]:
        sel = [r for r in rows if ph == "all" or r["phenomenon"] == ph]
        k = sum(r["correct"] for r in sel)
        lo, hi = C.wilson(k, len(sel))
        out[ph] = {"k": k, "n": len(sel), "acc": k / len(sel), "ci95": [lo, hi],
                   "mean_margin": sum(r["margin"] for r in sel) / len(sel)}
    return {"summary": out, "rows": rows}


def eval_nll(model, tok, texts) -> float:
    lps, ns = sentence_logprobs(model, tok, texts)
    return -sum(lps) / sum(ns)


def regression_suite(model, tok, smoke: bool = False, max_new_tokens: int = 48) -> dict:
    """Everything we check besides the target behaviour, on fixed held-out data:
    Swedish grammar (minimal pairs), text NLL in sv/en/nb/da, EN->SV translation."""
    pairs = load_jsonl(C.DATA / "minimal_pairs_sv.jsonl")
    pud = load_jsonl(C.DATA / "pud_parallel.jsonl")
    nbr = load_jsonl(C.DATA / "neighbour_text.jsonl")
    if smoke:
        pairs, n_nll, pud_tr = pairs[:8] + pairs[-8:], 8, pud[200:202]
    else:
        n_nll, pud_tr = 150, pud[200:240]
    nll_sets = {"sv": [r["sv"] for r in pud[:n_nll]], "en": [r["en"] for r in pud[:n_nll]],
                "nb": [r["text"] for r in nbr if r["lang"] == "nb"][:n_nll],
                "da": [r["text"] for r in nbr if r["lang"] == "da"][:n_nll]}
    mp = eval_minimal_pairs(model, tok, pairs)
    tr = eval_translation(model, tok, pud_tr, max_new_tokens=max_new_tokens)
    return {"minimal_pairs": mp["summary"], "minimal_pairs_rows": mp["rows"],
            "nll": {l: eval_nll(model, tok, t) for l, t in nll_sets.items()},
            "en2sv": {k: v for k, v in tr.items() if k != "rows"}, "en2sv_rows": tr["rows"]}


# --------------------------------------------------------------------------- #
# Translation with gold references
# --------------------------------------------------------------------------- #
def eval_translation(model, tok, pud_items, system=C.SYS_DEFAULT, max_new_tokens=48) -> dict:
    """English -> Swedish. No Scandinavian source text, so this measures Swedish
    generation ability where the interference failure is not being provoked."""
    from sacrebleu.metrics import CHRF

    from . import scandi as S

    users = [f"Translate the following sentence into Swedish. Reply with the translation only.\n\n{p['en']}"
             for p in pud_items]
    gens = C.generate(model, tok, users, system=system, max_new_tokens=max_new_tokens)
    hyps = [g.strip().split("\n")[0] for g in gens]
    refs = [p["sv"] for p in pud_items]
    chrf = CHRF()
    rows = [{"id": p["id"], "src": p["en"], "ref": r, "hyp": h, "lang": C.lang_id(h),
             "chrf": chrf.sentence_score(h, [r]).score, "repeat3": C.repeat_rate(h),
             "n_markers": S.analyse(h)["n_markers"], "n_words": S.analyse(h)["n_words"]}
            for p, r, h in zip(pud_items, refs, hyps)]
    n = len(rows)
    return {"chrf": chrf.corpus_score(hyps, [refs]).score,
            "chrf_sent": sum(r["chrf"] for r in rows) / n,
            "sv_rate": sum(r["lang"] == "sv" for r in rows) / n,
            "repeat3": sum(r["repeat3"] for r in rows) / n,
            "per100": 100 * sum(r["n_markers"] for r in rows) / max(1, sum(r["n_words"] for r in rows)),
            "rows": rows}
