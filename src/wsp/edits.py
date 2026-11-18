"""The interference direction, neuron selection rules and the weight edit.

Edit family (mirrors the paper's Qwen edit, which subtracted one direction from 64
output columns of an MLP `down_proj`):

    for each selected MLP neuron (layer L, column j):
        W_down[L][:, j]  -=  beta * (W_down[L][:, j] . d_hat) * d_hat

`d_hat` is a unit direction in the residual stream along which the model prefers
Norwegian/Danish cognates over their Swedish counterparts. beta = 1 removes the
neuron's ability to write along d_hat; beta > 1 reverses it. Only existing tensors
change (k * d_model numbers); nothing is added to the architecture.

How (d_hat, neurons) are obtained is the experimental variable:

  weights ("W")     : d_hat from unembedding rows of cognate pairs; neurons ranked by
                      |column . d_hat|. Zero forward passes. The sign of a neuron's
                      effect is unknowable here (hidden = silu(gate)*up can be +/-).
  activations ("A") : same d_hat; neurons ranked by their MEAN SIGNED contribution
                      E[a_j] * (column_j . d_hat) at Swedish decision points, from
                      one batch of forward passes on Swedish text. No generation.
  random ("R")      : a random unit direction in place of d_hat, ranked as in "W",
                      rescaled to the same Frobenius norm of change. Control.

Layer/size/strength (k, beta) are either fixed a priori or tuned with behavioural
feedback on the dev split; see scripts/03_select.py.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

from . import scandi as S


def layers(model):
    return model.model.layers


def d_model(model) -> int:
    return model.config.hidden_size


# --------------------------------------------------------------------------- #
# Reading weights only
# --------------------------------------------------------------------------- #
def cognate_token_pairs(tok, cognates=None):
    """(sv_token_id, nb/da_token_id) for cognate pairs where both sides are a single
    token (with leading space, lower-case and capitalised)."""
    cognates = cognates or S.COGNATES
    pairs, used = [], []
    for sv, others in cognates.items():
        for o in others:
            for f in (str.lower, str.capitalize):
                a = tok.encode(" " + f(sv), add_special_tokens=False)
                b = tok.encode(" " + f(o), add_special_tokens=False)
                if len(a) == 1 and len(b) == 1 and a != b:
                    pairs.append((a[0], b[0]))
                    used.append((f(sv), f(o)))
    return pairs, used


def interference_direction(model, tok, cognates=None):
    """Residual-stream direction that raises logit(nb/da cognate) - logit(sv cognate).

    logits = U @ (gain * r / rms(r)), so the sensitive direction in r is
    gain * (U[nb] - U[sv]), averaged over cognate pairs. No forward pass involved.
    """
    pairs, used = cognate_token_pairs(tok, cognates)
    U = model.get_output_embeddings().weight.detach().float()
    gain = model.model.norm.weight.detach().float()
    diffs = torch.stack([U[b] - U[a] for a, b in pairs])
    d = gain * diffs.mean(0)
    return d / d.norm(), {"pairs_used": used, "n_pairs": len(pairs)}


def column_projections(model, d_hat) -> torch.Tensor:
    """[n_layers, d_mlp] projection of every MLP output column onto d_hat."""
    return torch.stack([blk.mlp.down_proj.weight.detach().float().T @ d_hat for blk in layers(model)])


def random_direction(d: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(d, generator=g)
    return v / v.norm()


# --------------------------------------------------------------------------- #
# Reading activations (teacher-forced forward passes on Swedish text, no generation)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def mean_hidden_at_decision_points(model, tok, texts, target_ids, batch_size=16):
    """Mean MLP hidden activation (input of down_proj) per layer, averaged over the
    positions whose NEXT gold token is one of `target_ids` (a Swedish cognate), i.e.
    the moments at which the model must choose the Swedish form."""
    n_layers = len(layers(model))
    grabbed = {}

    def mk(i):
        def hook(mod, inp):
            grabbed[i] = inp[0].detach()
        return hook

    handles = [layers(model)[i].mlp.down_proj.register_forward_pre_hook(mk(i)) for i in range(n_layers)]
    tgt = torch.tensor(sorted(set(target_ids)))
    total = torch.zeros(n_layers, layers(model)[0].mlp.down_proj.in_features)
    count = 0
    prefix = tok.eos_token_id if tok.bos_token_id is None else tok.bos_token_id
    try:
        for s in range(0, len(texts), batch_size):
            ids = [[prefix] + tok.encode(t, add_special_tokens=False) for t in texts[s : s + batch_size]]
            m = max(len(x) for x in ids)
            inp = torch.full((len(ids), m), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(ids), m), dtype=torch.long)
            for r, x in enumerate(ids):
                inp[r, : len(x)] = torch.tensor(x)
                att[r, : len(x)] = 1
            model(input_ids=inp, attention_mask=att)
            nxt = torch.isin(inp[:, 1:], tgt) & att[:, 1:].bool()      # [b, m-1]
            mask = torch.zeros_like(att, dtype=torch.bool)
            mask[:, :-1] = nxt
            if mask.any():
                for i in range(n_layers):
                    total[i] += grabbed[i][mask].float().sum(0)
                count += int(mask.sum())
    finally:
        for h in handles:
            h.remove()
    return total / max(1, count), count


@torch.no_grad()
def mean_residuals(model, tok, texts, batch_size=16) -> torch.Tensor:
    """[n_layers, d_model] mean residual stream after each block, averaged over all
    real token positions of raw `texts`. Used for the activation-steering baseline."""
    prefix = tok.eos_token_id if tok.bos_token_id is None else tok.bos_token_id
    total, count = None, 0
    for s in range(0, len(texts), batch_size):
        ids = [[prefix] + tok.encode(t, add_special_tokens=False) for t in texts[s : s + batch_size]]
        m = max(len(x) for x in ids)
        inp = torch.full((len(ids), m), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(ids), m), dtype=torch.long)
        for r, x in enumerate(ids):
            inp[r, : len(x)] = torch.tensor(x)
            att[r, : len(x)] = 1
        hs = model(input_ids=inp, attention_mask=att, output_hidden_states=True).hidden_states[1:]
        mask = att.bool()
        mask[:, 0] = False                                   # skip the prefix token
        cur = torch.stack([h[mask].float().sum(0) for h in hs])
        total = cur if total is None else total + cur
        count += int(mask.sum())
    return total / count


# --------------------------------------------------------------------------- #
# Selection rules -> list of (layer, column)
# --------------------------------------------------------------------------- #
def _topk_flat(score: torch.Tensor, k: int):
    flat = torch.topk(score.flatten(), k).indices
    n = score.shape[1]
    return [(int(i // n), int(i % n)) for i in flat]


def select_weights_only(proj: torch.Tensor, k: int):
    return _topk_flat(proj.abs(), k)


def select_by_contribution(proj: torch.Tensor, mean_hidden: torch.Tensor, k: int):
    return _topk_flat(mean_hidden * proj, k)  # most positive = pushes towards nb/da


def select_random_like(sel, d_mlp: int, seed: int):
    """Random columns with the same number of columns per layer as `sel`."""
    g = torch.Generator().manual_seed(seed)
    per_layer = {}
    for L, _ in sel:
        per_layer[L] = per_layer.get(L, 0) + 1
    out = []
    for L, n in sorted(per_layer.items()):
        out += [(L, int(j)) for j in torch.randperm(d_mlp, generator=g)[:n]]
    return out


# --------------------------------------------------------------------------- #
# Building and applying edits
# --------------------------------------------------------------------------- #
def make_edit(model, sel, d_hat, beta: float, match_norm: float | None = None) -> dict:
    """Edit = per-layer column deltas. If `match_norm` is given the whole edit is
    rescaled to that Frobenius norm (used for the random control)."""
    by_layer = {}
    for L, j in sel:
        by_layer.setdefault(L, []).append(j)
    parts = []
    for L, cols in sorted(by_layer.items()):
        cols_t = torch.tensor(sorted(cols))
        W = layers(model)[L].mlp.down_proj.weight.detach().float()
        p = W[:, cols_t].T @ d_hat                       # [k_L]
        parts.append({"layer": L, "cols": cols_t, "delta": -beta * torch.outer(d_hat, p)})
    norm = float(torch.sqrt(sum((p["delta"] ** 2).sum() for p in parts)))
    if match_norm is not None and norm > 0:
        for p in parts:
            p["delta"] *= match_norm / norm
        norm = match_norm
    return {"parts": parts, "fro_norm": norm, "n_weights": sum(p["delta"].numel() for p in parts),
            "n_columns": len(sel), "layers": {p["layer"]: len(p["cols"]) for p in parts}}


@contextmanager
def edited(model, edit):
    """Temporarily apply an edit in place; restores the exact original values on exit."""
    saved = []
    try:
        if edit is not None:
            for p in edit["parts"]:
                W = layers(model)[p["layer"]].mlp.down_proj.weight
                saved.append((W, p["cols"], W.data[:, p["cols"]].clone()))
                W.data[:, p["cols"]] += p["delta"].to(W.dtype)
        yield model
    finally:
        for W, cols, orig in reversed(saved):
            W.data[:, cols] = orig


def describe(edit) -> dict:
    return {k: edit[k] for k in ("fro_norm", "n_weights", "n_columns", "layers")}


# --------------------------------------------------------------------------- #
# Conventional comparators that leave the weights untouched
# --------------------------------------------------------------------------- #
@contextmanager
def steering(model, L: int, vec: torch.Tensor):
    """Activation steering: add `vec` to the residual stream after block L, all positions."""
    def hook(mod, inp, out):
        if isinstance(out, tuple):
            return (out[0] + vec.to(out[0].dtype),) + tuple(out[1:])
        return out + vec.to(out.dtype)

    h = layers(model)[L].register_forward_hook(hook)
    try:
        yield model
    finally:
        h.remove()


def marker_token_ids(tok, words) -> list[int]:
    """Single-token ids of marker words, word-initial form only (leading space,
    lower/capitalised). Bare forms like 'et'/'er' are also Swedish suffixes
    ('hus-et', 'bil-er'), so biasing them would damage Swedish morphology."""
    ids = set()
    for w in words:
        for f in (str.lower, str.capitalize):
            t = tok.encode(" " + f(w), add_special_tokens=False)
            if len(t) == 1:
                ids.add(t[0])
    return sorted(ids)


class TokenBias:
    """LogitsProcessor: subtract a constant from a fixed set of token ids."""

    def __init__(self, ids, bias: float):
        self.ids = torch.tensor(ids)
        self.bias = bias

    def __call__(self, input_ids, scores):
        scores[:, self.ids] -= self.bias
        return scores
