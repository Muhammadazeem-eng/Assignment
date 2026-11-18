"""Norwegian/Danish interference in Swedish text: lexicon and metrics.

The failure we target: a small multilingual model answers a Swedish prompt in
"Swedish" but slips in Norwegian/Danish forms ("og", "er", "ikke", "være").

Two disjoint marker sets, fixed before any dev/test generation was inspected:

  SEEN      Norwegian/Danish members of the cognate pairs that DEFINE the edit
            direction (and the logit-bias baseline).
  HELD_OUT  Other unambiguous Norwegian/Danish forms, plus any word containing
            'ae'/'o-slash' letters, which Swedish never uses. Nothing is derived
            from these, so a drop here means the edit generalised beyond the
            tokens it was built from.

Words that are also valid Swedish are deliberately excluded (e.g. "andre", "store",
"denne", "blev", "ned"). "er" is the most frequent leak but is also a Swedish
pronoun ("tack för er hjälp"), so it is reported separately and is NOT part of the
primary metric.
"""
from __future__ import annotations

import re

# Swedish word -> Norwegian (Bokmal) / Danish counterparts. Defines the direction.
COGNATES = {
    "är": ["er"],
    "och": ["og"],
    "vara": ["være"],
    "detta": ["dette"],
    "inte": ["ikke"],
    "jag": ["jeg"],
    "från": ["fra"],
    "också": ["også"],
    "mycket": ["meget", "mye"],
    "efter": ["etter"],
    "till": ["til"],
    "att": ["at"],
    "ett": ["et"],
    "vad": ["hva", "hvad"],
    "hur": ["hvordan"],
    "mellan": ["mellom", "mellem"],
    "något": ["noe", "noget"],
}
AMBIGUOUS = {"er"}
SEEN = sorted({w for ws in COGNATES.values() for w in ws} - AMBIGUOUS)

HELD_OUT = sorted("""
seg deg meg hun dere jeres deres hendes hvis fordi uten uden gjennom gennem selv noen nogen
nogle mange veldig blive bliver kunne måte måde bruke bruge bruker bruger hvor hvilken hvilke
hver enten siden af ud op opp ind inn lidt litt kun bare nok godt skal vil hadde havde ble
tage gi sier siger annet andet alle hele disse sine mine sammen mere bedre nye lang gammel
hvem hvorfor da enn der her aldri altid ofte igjen allerede kanskje måske ganske vel nei takk
hei ei lage
""".split())

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_SEEN, _HELD = set(SEEN), set(HELD_OUT)


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def analyse(text: str) -> dict:
    """Marker hits in one response."""
    ws = words(text)
    seen = [w for w in ws if w in _SEEN]
    held = [w for w in ws if w not in _SEEN and (w in _HELD or "æ" in w or "ø" in w)]
    er = [w for w in ws if w == "er"]
    return {
        "n_words": len(ws),
        "seen": seen, "held": held, "n_er": len(er),
        "n_seen": len(seen), "n_held": len(held), "n_markers": len(seen) + len(held),
    }


def summarise(rows: list[dict]) -> dict:
    """rows: outputs of analyse(). Primary metric = `sir` (share of responses with at
    least one unambiguous marker); `per100` = markers per 100 words."""
    n = max(1, len(rows))
    nw = max(1, sum(r["n_words"] for r in rows))
    return {
        "n": len(rows),
        "sir": sum(r["n_markers"] > 0 for r in rows) / n,
        "sir_seen": sum(r["n_seen"] > 0 for r in rows) / n,
        "sir_held": sum(r["n_held"] > 0 for r in rows) / n,
        "sir_incl_er": sum((r["n_markers"] + r["n_er"]) > 0 for r in rows) / n,
        "per100": 100 * sum(r["n_markers"] for r in rows) / nw,
        "per100_seen": 100 * sum(r["n_seen"] for r in rows) / nw,
        "per100_held": 100 * sum(r["n_held"] for r in rows) / nw,
        "per100_er": 100 * sum(r["n_er"] for r in rows) / nw,
        "k_sir": sum(r["n_markers"] > 0 for r in rows),
        "n_words": nw,
    }
