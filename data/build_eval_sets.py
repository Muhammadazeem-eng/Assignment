"""Build the Swedish competence / regression evaluation sets from Universal Dependencies.

Sources (pinned to UD release tag r2.14):
  * UD_Swedish-Talbanken  (CC BY-SA 4.0)  -> grammatical minimal pairs
  * UD_Swedish-PUD / UD_English-PUD (CC BY-SA 3.0) -> parallel sv/en sentences

Outputs (committed, so the experiment is reproducible offline):
  data/minimal_pairs_sv.jsonl   {"id","phenomenon","good","bad"}
  data/pud_parallel.jsonl       {"id","sv","en"}

Minimal pairs, two Swedish-specific phenomena, both generated from gold UD annotation:
  gender : indefinite article flipped  en <-> ett   ("ett hus" -> "*en hus")
  v2     : verb-second violated by un-inverting subject and finite verb
           ("Idag går jag hem" -> "*Idag jag går hem"); this is the English-like order.

    python data/build_eval_sets.py
"""
import utils.http_session
import utils.transport
import utils.session
import json
import random
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
RAW.mkdir(exist_ok=True)
TAG = "r2.14"
FILES = {
    "sv_talbanken-ud-test.conllu": f"https://raw.githubusercontent.com/UniversalDependencies/UD_Swedish-Talbanken/{TAG}/sv_talbanken-ud-test.conllu",
    "sv_talbanken-ud-dev.conllu": f"https://raw.githubusercontent.com/UniversalDependencies/UD_Swedish-Talbanken/{TAG}/sv_talbanken-ud-dev.conllu",
    "sv_pud-ud-test.conllu": f"https://raw.githubusercontent.com/UniversalDependencies/UD_Swedish-PUD/{TAG}/sv_pud-ud-test.conllu",
    "en_pud-ud-test.conllu": f"https://raw.githubusercontent.com/UniversalDependencies/UD_English-PUD/{TAG}/en_pud-ud-test.conllu",
    "sv_talbanken-ud-train.conllu": f"https://raw.githubusercontent.com/UniversalDependencies/UD_Swedish-Talbanken/{TAG}/sv_talbanken-ud-train.conllu",
    "no_bokmaal-ud-test.conllu": f"https://raw.githubusercontent.com/UniversalDependencies/UD_Norwegian-Bokmaal/{TAG}/no_bokmaal-ud-test.conllu",
    "da_ddt-ud-test.conllu": f"https://raw.githubusercontent.com/UniversalDependencies/UD_Danish-DDT/{TAG}/da_ddt-ud-test.conllu",
}
# NTREX-128 (Federmann et al. 2022, CC BY-SA 4.0): 1997 news sentences translated into
# 128 languages; gives us sentence-aligned Swedish / Norwegian Bokmal / Danish / English.
NTREX_COMMIT = "468c6b69c7f6a75d31d4743d9daba2af566cc18d"
NTREX = {
    "sv": "newstest2019-ref.swe.txt", "nb": "newstest2019-ref.nob.txt",
    "da": "newstest2019-ref.dan.txt", "en": "newstest2019-src.eng.txt",
}
for _lang, _fn in NTREX.items():
    FILES[f"ntrex.{_lang}.txt"] = (
        f"https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/{NTREX_COMMIT}/NTREX-128/{_fn}")
# Contiguous blocks, so sentences from one news article never straddle two splits.
NTREX_SPLITS = {"train": (0, 600), "dev": (600, 1000), "test": (1000, 1997)}
NTREX_KEEP = {"train": 300, "dev": 120, "test": 400}

SEED = 0
MAX_PER_PHENOMENON = 300
N_PUD = 300


def fetch():
    for name, url in FILES.items():
        p = RAW / name
        if not p.exists():
            print("downloading", url)
            urllib.request.urlretrieve(url, p)


def read_conllu(path):
    sents, toks, meta = [], [], {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            if toks:
                sents.append((meta, toks))
            toks, meta = [], {}
        elif line.startswith("#"):
            if "=" in line:
                k, v = line[1:].split("=", 1)
                meta[k.strip()] = v.strip()
        else:
            c = line.split("\t")
            if "-" in c[0] or "." in c[0]:
                continue
            toks.append({"id": int(c[0]), "form": c[1], "upos": c[3], "feats": c[5],
                         "head": int(c[6]), "deprel": c[7], "misc": c[9]})
    if toks:
        sents.append((meta, toks))
    return sents


def detok(toks):
    out = ""
    for t in toks:
        out += t["form"]
        if "SpaceAfter=No" not in t["misc"]:
            out += " "
    return out.strip()


def keep_case(src, new):
    return new.capitalize() if src[0].isupper() else new


def gender_pairs(sents):
    for meta, toks in sents:
        if not (5 <= len(toks) <= 30):
            continue
        for i, t in enumerate(toks[:-1]):
            low = t["form"].lower()
            if t["upos"] == "DET" and low in ("en", "ett") and "Definite=Ind" in t["feats"]:
                head = toks[t["head"] - 1] if t["head"] > 0 else None
                # article must modify a common noun that follows within two tokens
                if head is None or head["upos"] != "NOUN" or not (0 < head["id"] - t["id"] <= 2):
                    continue
                want = "Gender=Com" if low == "en" else "Gender=Neut"
                if want not in head["feats"]:
                    continue
                bad = [dict(x) for x in toks]
                bad[i]["form"] = keep_case(t["form"], "ett" if low == "en" else "en")
                yield {"phenomenon": "gender", "good": detok(toks), "bad": detok(bad),
                       "sent_id": meta.get("sent_id", "")}
                break  # one pair per sentence


def v2_pairs(sents):
    for meta, toks in sents:
        if not (5 <= len(toks) <= 30) or toks[-1]["form"] == "?":
            continue
        if toks[0]["upos"] in ("SCONJ", "VERB", "AUX", "CCONJ"):
            continue
        for i in range(1, min(len(toks) - 1, 8)):
            v, s = toks[i], toks[i + 1]
            if v["upos"] not in ("VERB", "AUX") or "VerbForm=Fin" not in v["feats"]:
                continue
            if s["upos"] != "PRON" or not s["deprel"].startswith("nsubj"):
                continue
            # subject must belong to this verb (or to the predicate this aux/cop attaches to)
            if s["head"] not in (v["id"], v["head"]):
                continue
            # everything before the verb must be one fronted, comma-free constituent start
            if any(x["form"] in (",", ";", ":", '"') for x in toks[:i]):
                continue
            bad = [dict(x) for x in toks]
            bad[i], bad[i + 1] = bad[i + 1], bad[i]
            yield {"phenomenon": "v2", "good": detok(toks), "bad": detok(bad),
                   "sent_id": meta.get("sent_id", "")}
            break


def main():
    fetch()
    rng = random.Random(SEED)
    tb = read_conllu(RAW / "sv_talbanken-ud-test.conllu") + read_conllu(RAW / "sv_talbanken-ud-dev.conllu")
    rows = []
    for fn in (gender_pairs, v2_pairs):
        ps = list(fn(tb))
        rng.shuffle(ps)
        ps = ps[:MAX_PER_PHENOMENON]
        print(fn.__name__, len(ps))
        rows += ps
    for k, r in enumerate(rows):
        r["id"] = f"mp-{k:04d}"
    with open(HERE / "minimal_pairs_sv.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sv = read_conllu(RAW / "sv_pud-ud-test.conllu")
    en = read_conllu(RAW / "en_pud-ud-test.conllu")
    en_by = {m.get("sent_id"): m.get("text") or detok(t) for m, t in en}
    n = 0
    with open(HERE / "pud_parallel.jsonl", "w", encoding="utf-8") as f:
        for m, t in sv:
            sid = m.get("sent_id")
            if sid in en_by and n < N_PUD:
                f.write(json.dumps({"id": sid, "sv": m.get("text") or detok(t), "en": en_by[sid]},
                                   ensure_ascii=False) + "\n")
                n += 1
    print("pud parallel", n)

    # Swedish training text (Talbanken train): activation statistics + LoRA baseline.
    # Disjoint from the minimal pairs, which come from Talbanken test/dev.
    def plain(path, lo=6, hi=40, limit=None):
        out = []
        for m, t in read_conllu(path):
            if lo <= len(t) <= hi:
                out.append(m.get("text") or detok(t))
        rng.shuffle(out)
        return out[:limit]

    with open(HERE / "sv_train_text.jsonl", "w", encoding="utf-8") as f:
        for s in plain(RAW / "sv_talbanken-ud-train.conllu", limit=2500):
            f.write(json.dumps({"text": s}, ensure_ascii=False) + "\n")
    # Neighbour-language text (Norwegian Bokmal, Danish): metric validation and a
    # regression check on how much the edit damages the neighbouring languages.
    with open(HERE / "neighbour_text.jsonl", "w", encoding="utf-8") as f:
        for lang, fn in (("nb", "no_bokmaal-ud-test.conllu"), ("da", "da_ddt-ud-test.conllu")):
            for s in plain(RAW / fn, limit=250):
                f.write(json.dumps({"lang": lang, "text": s}, ensure_ascii=False) + "\n")
    print("wrote sv_train_text.jsonl, neighbour_text.jsonl")

    # NTREX: aligned sv / nb / da / en, split into train / dev / test by position.
    cols = {l: (RAW / f"ntrex.{l}.txt").read_text(encoding="utf-8").splitlines() for l in NTREX}
    assert len({len(v) for v in cols.values()}) == 1, "NTREX files are not aligned"
    counts = {}
    with open(HERE / "ntrex_splits.jsonl", "w", encoding="utf-8") as f:
        for split, (lo, hi) in NTREX_SPLITS.items():
            kept = 0
            for i in range(lo, hi):
                row = {l: cols[l][i].strip() for l in NTREX}
                if not (8 <= len(row["sv"].split()) <= 28) or kept >= NTREX_KEEP[split]:
                    continue
                f.write(json.dumps({"id": f"ntrex-{i:04d}", "split": split, **row}, ensure_ascii=False) + "\n")
                kept += 1
            counts[split] = kept
    print("ntrex", counts)


if __name__ == "__main__":
    main()
