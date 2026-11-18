"""How common is Norwegian/Danish interference, and does decoding cause it?

Train split only. Compares greedy decoding with/without repetition penalty and the
model's shipped sampling config (generation_config.json: do_sample, T=0.7, top_p=0.8,
top_k=20, repetition_penalty=1.1). The outcome fixed the decoding condition used in
the main experiment.

    python scripts/01_baseline_decoding.py
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wsp import common as C, scandi as S  # noqa: E402

model, tok = C.load_model()
print("shipped generation_config:", model.generation_config.to_dict().get("repetition_penalty"),
      model.generation_config.to_dict().get("temperature"), model.generation_config.to_dict().get("top_p"),
      model.generation_config.to_dict().get("top_k"))
train = C.load_prompts()["train"]
users = [it["sv"] for it in train]

CONDS = {
    "greedy_rp1.0": dict(repetition_penalty=1.0),
    "greedy_rp1.05": dict(repetition_penalty=1.05),
    "greedy_rp1.1": dict(repetition_penalty=1.1),
    "greedy_rp1.3": dict(repetition_penalty=1.3),
    "sample_T0.7_rp1.0": dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.0),
    "sample_T0.7_rp1.1(shipped)": dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.1),
}
out = {}
for name, kw in CONDS.items():
    with C.Timer(name):
        gens = C.generate(model, tok, users, max_new_tokens=64, **kw)
    rows = [S.analyse(g) for g in gens]
    s = S.summarise(rows)
    langs = Counter(C.lang_id(g) for g in gens)
    hits = Counter(w for r in rows for w in r["seen"] + r["held"])
    print(f"{name:28s} SIR={s['sir']:.3f} (seen {s['sir_seen']:.3f}, held {s['sir_held']:.3f}, incl_er "
          f"{s['sir_incl_er']:.3f}) per100={s['per100']:.2f} er/100={s['per100_er']:.2f} langs={dict(langs)}")
    print("      ", hits.most_common(10))
    out[name] = {"gen_kwargs": kw, "summary": s, "langs": dict(langs), "top_hits": hits.most_common(20),
                 "rows": [{"id": it["id"], "prompt": it["sv"], "response": g, **{k: r[k] for k in ("seen", "held", "n_er")}}
                          for it, g, r in zip(train, gens, rows)]}
C.save_json(out, C.RESULTS / "pilot" / "baseline_decoding_train.json")
