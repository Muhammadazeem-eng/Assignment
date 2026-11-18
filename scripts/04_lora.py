"""Conventional alternative: a small LoRA fine-tune on the same task.

Trains on Norwegian/Danish -> Swedish pairs from the NTREX TRAIN split (same split
the edit's activation statistics came from), then evaluates on the same held-out
TEST items and regression suite as the edits. Hyper-parameters were fixed a priori
and never tuned (zero dev evaluations), so if anything this baseline is handicapped.

    python scripts/04_lora.py [--smoke]
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wsp import common as C, evals as EV, tasks as T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
SMOKE = args.smoke
OUT = C.RESULTS / ("smoke" if SMOKE else "main")
CFG = dict(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"],
           lr=2e-4, epochs=1 if SMOKE else 2, batch_size=8, n_train_per_lang=4 if SMOKE else 80, seed=C.SEED)
if SMOKE:
    T.MAX_NEW = 8

C.set_seed()
model, tok = C.load_model()
from peft import LoraConfig, get_peft_model  # noqa: E402

train = T.ntrex("train", CFG["n_train_per_lang"])
shots = {it["id"] for it in T.ntrex("train", 1)}          # keep the few-shot examples out, for symmetry
train = [it for it in train if it["id"] not in shots]
print("train pairs:", len(train))


def encode(it):
    prompt = tok.encode(C.chat_text(tok, T.user_prompt(it)), add_special_tokens=False)
    target = tok.encode(it["ref"] + "<|im_end|>", add_special_tokens=False)
    return prompt + target, [-100] * len(prompt) + target


data = [encode(it) for it in train]
peft_model = get_peft_model(model, LoraConfig(
    r=CFG["r"], lora_alpha=CFG["lora_alpha"], lora_dropout=CFG["lora_dropout"],
    target_modules=CFG["target_modules"], task_type="CAUSAL_LM"))
trainable = [p for p in peft_model.parameters() if p.requires_grad]
n_trainable = sum(p.numel() for p in trainable)
print("trainable params:", n_trainable)
opt = torch.optim.AdamW(trainable, lr=CFG["lr"])
gen = torch.Generator().manual_seed(CFG["seed"])
losses, t0, step = [], time.time(), 0
peft_model.train()
for ep in range(CFG["epochs"]):
    perm = torch.randperm(len(data), generator=gen).tolist()
    for s in range(0, len(perm), CFG["batch_size"]):
        batch = [data[i] for i in perm[s : s + CFG["batch_size"]]]
        m = max(len(x) for x, _ in batch)
        ids = torch.full((len(batch), m), tok.pad_token_id, dtype=torch.long)
        lab = torch.full((len(batch), m), -100, dtype=torch.long)
        att = torch.zeros((len(batch), m), dtype=torch.long)
        for r, (x, y) in enumerate(batch):                 # right padding for training
            ids[r, : len(x)] = torch.tensor(x)
            lab[r, : len(y)] = torch.tensor(y)
            att[r, : len(x)] = 1
        loss = peft_model(input_ids=ids, attention_mask=att, labels=lab).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(float(loss))
        step += 1
        print(f"epoch {ep} step {step} loss {losses[-1]:.3f} ({time.time() - t0:.0f}s)", flush=True)
train_seconds = time.time() - t0
model = peft_model.merge_and_unload()
model.eval()

meta = {"source": "lora", **CFG, "n_train_pairs": len(train), "trainable_params": n_trainable,
        "steps": step, "train_seconds": train_seconds, "loss_first": losses[0], "loss_last": losses[-1],
        "losses": losses}
with torch.no_grad():
    with C.Timer("lora test"):
        rows = T.run(model, tok, T.ntrex("test", 2 if SMOKE else 40))
    C.save_json({"summary": T.summarise(rows), "meta": meta, "rows": rows}, OUT / "test" / "lora.json")
    s = T.summarise(rows)
    print(f"TEST lora per100={s['per100']:.1f} sir={s['sir']:.2f} sv={s['sv_rate']:.2f} "
          f"chrF={s['chrf_sent']:.1f} copy={s['copy_share']:.2f} rep={s['repeat3']:.2f}", flush=True)
    with C.Timer("lora regress"):
        reg = EV.regression_suite(model, tok, smoke=SMOKE, max_new_tokens=T.MAX_NEW)
    C.save_json(reg, OUT / "regress" / "lora.json")
    m, n, t = reg["minimal_pairs"], reg["nll"], reg["en2sv"]
    print(f"REGRESS lora gender={m['gender']['acc']:.3f} v2={m['v2']['acc']:.3f} nll sv={n['sv']:.3f} "
          f"en={n['en']:.3f} nb={n['nb']:.3f} da={n['da']:.3f} en2sv chrF={t['chrf_sent']:.1f}", flush=True)
