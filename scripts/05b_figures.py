"""Figures for the report, drawn from results/main/summary.json (run 05_analyze.py first).

    python scripts/05b_figures.py

fig_main.png   every condition on the held-out test set: interference and chrF change,
               with paired-bootstrap 95% intervals.
fig_dev.png    the dev search itself: what each (k, beta) did to interference and chrF.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wsp import common as C  # noqa: E402

OUT = C.RESULTS / "main"
FIG = C.ROOT / "report"
FIG.mkdir(exist_ok=True)
S = C.load_json(OUT / "summary.json")
cs = S["conditions"]
bmax = S["selection"]["budgets"][-1]

# Palette: validated reference palette (first three categorical slots pass the
# colour-blind checks for all pairs); neutrals for the baseline and the controls.
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF})

# ------------------------------------------------------------------ fig_main
k_main = cs[f"A_b{bmax}"]["k"]
ROWS = [
    ("head", "Weight edits (one direction removed from k MLP columns)"),
    ("A_b0", "Activation-informed, a-priori (k=64)", BLUE, "o"),
    (f"A_b{bmax}", f"Activation-informed, dev-selected (k={k_main})", BLUE, "o"),
    ("A_no_ett", "  same, direction built without ett/et (post-hoc)", BLUE, "o"),
    ("A_naive", "Activation-informed, chosen on interference alone", BLUE, "o"),
    ("W_b0", "Weights-only, a-priori (k=64)", BLUE, "o"),
    ("head", "Random-edit controls (norm-matched)"),
    (["Rm_s0", "Rm_s1", "Rm_s2"], "Random direction in the same neurons (3 seeds)", MUTED, "x"),
    (["Rc_s0", "Rc_s1"], "True direction in random neurons (2 seeds)", MUTED, "x"),
    (f"Rf_b{bmax}", f"Random direction, own {bmax}-pass dev search", MUTED, "x"),
    ("head", "No weight change"),
    ("prompt_strict", "Prompt: 'never use Norwegian or Danish words'", ORANGE, "s"),
    ("prompt_fewshot2", "Prompt: two worked examples", ORANGE, "s"),
    ("decode_tokenbias", "Decoding: logit bias on the 20 seen forms", ORANGE, "s"),
    ("decode_rp1.1", "Decoding: repetition penalty 1.1", ORANGE, "s"),
    ("decode_rp1.3", "Decoding: repetition penalty 1.3", ORANGE, "s"),
    ("postedit_dict", "Regex swap of the cognate forms in the output", ORANGE, "s"),
    ("steer", "Activation steering, dev-selected", ORANGE, "s"),
    ("head", "Gradient training"),
    ("lora", "LoRA fine-tune on 158 train pairs", AQUA, "D"),
]
ROWS = [r for r in ROWS if r[0] == "head" or all(n in cs for n in (r[0] if isinstance(r[0], list) else [r[0]]))]
CLIP = -13.0
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 0.27 * len(ROWS) + 1.2), dpi=200, sharey=True,
                             gridspec_kw={"width_ratios": [1, 1], "wspace": 0.14})
yt, yl = [], []
for i, row in enumerate(ROWS):
    y = len(ROWS) - i
    if row[0] == "head":
        a1.text(-0.02, y, row[1], transform=a1.get_yaxis_transform(), ha="right", va="center", fontsize=8.2,
                color=INK, fontweight="bold")
        continue
    names, label, col, mk = row
    names = names if isinstance(names, list) else [names]
    yt.append(y)
    yl.append(label)
    for n in names:
        r = cs[n]
        kw = dict(color=col, marker=mk, ms=6 if mk != "x" else 5.5, mew=1.4, mec=col if mk == "x" else SURF,
                  ls="none", zorder=3)
        a1.plot([r["per100_ci"][0], r["per100_ci"][1]], [y, y], color=col, lw=1.2, alpha=0.55, zorder=2)
        a1.plot(r["per100"], y, **kw)
        lo, hi, d = r["d_chrf_ci"][0], r["d_chrf_ci"][1], r["d_chrf"]
        if d < CLIP:                                   # off-scale: pin to the edge and say so
            a2.annotate(f"{d:+.1f}", (CLIP + 0.2, y), xytext=(CLIP + 1.6, y), fontsize=7.5, color=INK2, va="center",
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.2))
        else:
            a2.plot([max(lo, CLIP), hi], [y, y], color=col, lw=1.2, alpha=0.55, zorder=2)
            a2.plot(d, y, **kw)
b = cs["baseline"]
a1.axvline(b["per100"], color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
a1.text(b["per100"], len(ROWS) + 0.75, f"unedited: {b['per100']:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
a2.axvline(0, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
a2.text(0, len(ROWS) + 0.75, f"unedited: chrF {b['chrf']:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
a1.set_yticks(yt)
a1.set_yticklabels(yl, color=INK2, fontsize=8)
a1.set_ylim(0.3, len(ROWS) + 0.7)
a1.set_xlim(left=-0.4)
a2.set_xlim(CLIP, 9)
a1.set_xlabel("NO/DA forms per 100 output words\n(lower = less interference)")
a2.set_xlabel("Change in chrF vs gold Swedish\n(right = better translation)")
for a in (a1, a2):
    a.grid(axis="x", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.tick_params(axis="y", length=0)
a2.spines["left"].set_visible(False)
fig.suptitle("Held-out test: removing interference barely moves translation quality",
             x=0.01, y=0.985, ha="left", color=INK, fontsize=10, fontweight="bold")
fig.subplots_adjust(left=0.43, right=0.985, top=0.92, bottom=0.115)
fig.savefig(FIG / "fig_main.png")
plt.close(fig)

# ------------------------------------------------------------------- fig_dev
dv, sel = S["dev_trace"], S["selection"]
base = sel["dev_baseline"]
fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=200)
ax.axhspan(base["chrf_sent"] - sel["guard"]["chrf_slack"], 41, color=GRID, alpha=0.45, zorder=0, lw=0)
ax.text(0.4, base["chrf_sent"] - sel["guard"]["chrf_slack"] + 0.25, "accepted by the quality guard", fontsize=7.5,
        color=MUTED, va="bottom")
SER = (("A", BLUE, "o", "Activation-informed edit"), ("W", ORANGE, "s", "Weights-only edit"),
       ("Rf", AQUA, "D", "Random direction"))
for src, col, mk, lab in SER:
    ax.scatter([d["per100"] for d in dv[src]], [d["chrf"] for d in dv[src]], s=52, marker=mk, color=col,
               edgecolor=SURF, linewidth=1.3, zorder=3, label=lab)
OFF = {(64, 1.0): (7, -11), (64, 2.0): (-4, -13), (256, 1.0): (6, 5), (256, 2.0): (7, -3), (1024, 1.0): (7, -3),
       (1024, 2.0): (7, 4), (4096, 1.0): (7, -3), (4096, 2.0): (7, -9)}
for d in dv["A"]:
    ax.annotate(f"k={d['k']}, β={d['beta']:g}", (d["per100"], d["chrf"]), xytext=OFF[(d["k"], d["beta"])],
                textcoords="offset points", fontsize=7.5, color=INK2)
ax.scatter([base["per100"]], [base["chrf_sent"]], s=150, marker="*", color=INK, edgecolor=SURF, linewidth=1.2,
           zorder=4, label="Unedited model")
ax.set_xlabel("Norwegian/Danish forms per 100 output words on dev  (lower = less interference)")
ax.set_ylabel("chrF against gold Swedish on dev")
ax.set_ylim(0, 41)
ax.set_xlim(left=-0.6)
ax.grid(color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7.5, loc="lower right", labelcolor=INK2)
ax.set_title("Dev search: every step that removes interference also costs quality", loc="left", color=INK,
             fontsize=10, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "fig_dev.png")
plt.close(fig)
print("wrote", FIG / "fig_main.png", FIG / "fig_dev.png")
