"""Shared utilities: pinned model loading, chat formatting, batched generation,
language identification and small helpers.

Everything here is CPU-only and deterministic (greedy decoding unless stated).
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# --------------------------------------------------------------------------- #
# Pinned configuration
# --------------------------------------------------------------------------- #
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"          # Apache-2.0
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SEED = 0
MAX_NEW_TOKENS = 40

# System prompts. SYS_DEFAULT is the model's own default system prompt, i.e. what a
# user gets when they call the chat template without specifying anything.
SYS_DEFAULT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
# Prompt-based alternative ("changes to prompting"): language-matching instruction.
SYS_MATCH = SYS_DEFAULT + " Always reply in the same language as the user's message."
# Explicit Swedish instruction, used as (a) a capability ceiling and (b) LoRA teacher.
SYS_SWEDISH = SYS_DEFAULT + " Svara alltid på svenska."


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_model(model_id: str = MODEL_ID, revision: str | None = MODEL_REVISION):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # 6 threads was fastest on the 2P+8E-core laptop used here; override with WSP_THREADS.
    torch.set_num_threads(int(os.environ.get("WSP_THREADS", min(6, os.cpu_count() or 4))))
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.float32
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def load_prompts() -> dict:
    """Returns {split: [{"id", "category", "sv", "en"}, ...]}."""
    raw = json.loads((DATA / "prompts.json").read_text(encoding="utf-8"))
    out = {}
    for split in ("train", "dev", "test"):
        items = []
        for cat, pairs in raw[split].items():
            for i, (sv, en) in enumerate(pairs):
                items.append({"id": f"{split}-{cat}-{i:02d}", "category": cat, "sv": sv, "en": en})
        out[split] = items
    return out


def chat_text(tok, user: str, system: str | None = SYS_DEFAULT, history=None) -> str:
    """`history` is an optional list of (user, assistant) turns placed before `user`
    (used for the few-shot prompting baseline)."""
    msgs = []
    if system is not None:
        msgs.append({"role": "system", "content": system})
    for u, a in history or []:
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": user})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(
    model,
    tok,
    users: list[str],
    system: str | None = SYS_DEFAULT,
    max_new_tokens: int = MAX_NEW_TOKENS,
    batch_size: int = 12,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    repetition_penalty: float = 1.0,
    seed: int = SEED,
    logits_processor=None,
    history=None,
) -> list[str]:
    """Batched generation. Greedy by default, so results are deterministic."""
    from transformers import LogitsProcessorList

    outs: list[str] = []
    order = sorted(range(len(users)), key=lambda i: len(users[i]))  # length-bucket
    for s in range(0, len(order), batch_size):
        idx = order[s : s + batch_size]
        texts = [chat_text(tok, users[i], system, history) for i in idx]
        enc = tok(texts, return_tensors="pt", padding=True)
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                  repetition_penalty=repetition_penalty)
        if do_sample:
            torch.manual_seed(seed + s)
            kw.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        if logits_processor is not None:
            kw["logits_processor"] = LogitsProcessorList(list(logits_processor))
        gen = model.generate(**enc, **kw)
        new = gen[:, enc["input_ids"].shape[1]:]
        dec = tok.batch_decode(new, skip_special_tokens=True)
        outs.extend(zip(idx, dec))
    outs.sort(key=lambda t: t[0])
    return [d for _, d in outs]


# --------------------------------------------------------------------------- #
# Language identification (lingua, restricted candidate set)
# --------------------------------------------------------------------------- #
_DETECTOR = None
_CODE = {
    "SWEDISH": "sv", "ENGLISH": "en", "BOKMAL": "no", "NYNORSK": "no", "DANISH": "da",
    "GERMAN": "de", "DUTCH": "nl", "FRENCH": "fr", "SPANISH": "es", "CHINESE": "zh",
    "FINNISH": "fi",
}


def _detector():
    global _DETECTOR
    if _DETECTOR is None:
        from lingua import Language, LanguageDetectorBuilder

        langs = [getattr(Language, n) for n in _CODE]
        _DETECTOR = LanguageDetectorBuilder.from_languages(*langs).build()
    return _DETECTOR


_CLEAN = re.compile(r"```.*?(```|$)|`[^`]*`|[\d\W_]+", re.S)


def lang_id(text: str) -> str:
    """Language code of a response; 'unk' if there is too little alphabetic text."""
    t = _CLEAN.sub(" ", text).strip()
    if len(t) < 12:
        return "unk"
    lang = _detector().detect_language_of(t)
    return _CODE.get(lang.name, "other") if lang is not None else "unk"


def lang_conf(text: str, code: str = "sv") -> float:
    """Lingua's relative confidence that `text` is in language `code`."""
    t = _CLEAN.sub(" ", text).strip()
    if len(t) < 12:
        return float("nan")
    tot = 0.0
    for cv in _detector().compute_language_confidence_values(t):
        if _CODE.get(cv.language.name) == code:
            tot += cv.value
    return tot


# --------------------------------------------------------------------------- #
# Degeneration proxy
# --------------------------------------------------------------------------- #
def repeat_rate(text: str, n: int = 3) -> float:
    """Fraction of word n-grams that are repeats (0 = no repetition)."""
    w = text.split()
    if len(w) < n + 1:
        return 0.0
    grams = [tuple(w[i : i + n]) for i in range(len(w) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


# --------------------------------------------------------------------------- #
# Stats / IO
# --------------------------------------------------------------------------- #
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (c - h, c + h)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class Timer:
    def __init__(self, label: str):
        self.label = label

    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        print(f"[{self.label}] {time.time() - self.t:.1f}s", flush=True)
