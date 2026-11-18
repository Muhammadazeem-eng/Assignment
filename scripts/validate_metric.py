"""Sanity-check the interference metric on gold text (no model involved).

A useful marker lexicon must be ~silent on real Swedish and loud on real
Norwegian/Danish. Also prints the rate on the pilot generations (train prompts).

    python scripts/validate_metric.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wsp import common as C, scandi as S  # noqa: E402
from wsp.evals import load_jsonl  # noqa: E402

out = {"seen_markers": S.SEEN, "held_out_markers": S.HELD_OUT}
sets = {
    "gold_swedish_PUD": [r["sv"] for r in load_jsonl(C.DATA / "pud_parallel.jsonl")],
    "gold_swedish_Talbanken_train": [r["text"] for r in load_jsonl(C.DATA / "sv_train_text.jsonl")][:500],
    "gold_norwegian_bokmal": [r["text"] for r in load_jsonl(C.DATA / "neighbour_text.jsonl") if r["lang"] == "nb"],
    "gold_danish": [r["text"] for r in load_jsonl(C.DATA / "neighbour_text.jsonl") if r["lang"] == "da"],
    "gold_english_PUD": [r["en"] for r in load_jsonl(C.DATA / "pud_parallel.jsonl")],
}
for name, texts in sets.items():
    rows = [S.analyse(t) for t in texts]
    s = S.summarise(rows)
    hits = Counter(w for r in rows for w in r["seen"] + r["held"])
    print(f"{name:32s} n={s['n']:4d} SIR={s['sir']:.3f} per100={s['per100']:.2f} "
          f"(seen {s['per100_seen']:.2f} / held {s['per100_held']:.2f}) er/100={s['per100_er']:.2f}")
    print("     top hits:", hits.most_common(12))
    out[name] = {**s, "top_hits": hits.most_common(20)}

pilot = C.RESULTS / "pilot" / "pilot_qwen25_05b.json"
if pilot.exists():
    p = json.loads(pilot.read_text(encoding="utf-8"))
    for cond, d in p["conditions"].items():
        rows = [S.analyse(r["response"]) for r in d["rows"]]
        s = S.summarise(rows)
        hits = Counter(w for r in rows for w in r["seen"] + r["held"])
        print(f"pilot/{cond:26s} n={s['n']:4d} SIR={s['sir']:.3f} incl_er={s['sir_incl_er']:.3f} "
              f"per100={s['per100']:.2f} er/100={s['per100_er']:.2f}  {hits.most_common(8)}")
        out[f"pilot/{cond}"] = {**s, "top_hits": hits.most_common(20)}
C.save_json(out, C.RESULTS / "metric_validation.json")
