"""Pilot: does the base model have a Swedish response-language failure at all?

Uses ONLY the train split (never dev/test), so nothing here leaks into the
reported numbers. Run before designing the edit; the outcome decided which
prompting condition the main experiment targets (see RESEARCH_NOTE.md).

    python scripts/00_pilot.py [--model Qwen/Qwen2.5-0.5B-Instruct] [--n 24]
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wsp import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=C.MODEL_ID)
ap.add_argument("--revision", default=None)
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--tag", default="pilot")
args = ap.parse_args()

rev = args.revision or (C.MODEL_REVISION if args.model == C.MODEL_ID else None)
model, tok = C.load_model(args.model, rev)
print("model", args.model, "rev", rev, "params", sum(p.numel() for p in model.parameters()))

train = C.load_prompts()["train"]
step = max(1, len(train) // args.n)
items = train[::step][: args.n]

CONDS = {
    "default_sys": C.SYS_DEFAULT if "Qwen" in args.model else "You are a helpful assistant.",
    "en_task_sys": "You are a customer support assistant for an online store. Be polite, "
                   "concise and accurate. If you do not know the answer, say so.",
    "match_sys": "You are a helpful assistant. Always reply in the same language as the user's message.",
    "swedish_sys": "You are a helpful assistant. Svara alltid på svenska.",
}

out = {"model": args.model, "revision": rev, "conditions": {}}
for name, sysmsg in CONDS.items():
    t = time.time()
    gens = C.generate(model, tok, [it["sv"] for it in items], system=sysmsg)
    dt = time.time() - t
    labs = [C.lang_id(g) for g in gens]
    cnt = Counter(labs)
    print(f"\n== {name}: {dict(cnt)}  ({dt:.0f}s, {len(items) * C.MAX_NEW_TOKENS / dt:.1f} tok/s upper bound)")
    for it, g, l in list(zip(items, gens, labs))[:6]:
        print(f"  [{l}] {it['sv'][:50]!r} -> {g[:110]!r}")
    out["conditions"][name] = {
        "system": sysmsg, "counts": dict(cnt),
        "rows": [{"id": it["id"], "prompt": it["sv"], "response": g, "lang": l}
                 for it, g, l in zip(items, gens, labs)],
    }

# English prompts under the default system prompt (sanity: should be English)
gens = C.generate(model, tok, [it["en"] for it in items], system=CONDS["default_sys"])
cnt = Counter(C.lang_id(g) for g in gens)
print("\n== english prompts, default_sys:", dict(cnt))
out["english_default"] = dict(cnt)
C.save_json(out, C.RESULTS / "pilot" / f"{args.tag}.json")
