# Weight-space programming for Swedish: does removing a symptom fix the model?

Candidate assignment for SE.LLMA, responding to
[*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/)
(Takehi, Teoh, Zhang, Khattab, 2026).

**Question.** A small multilingual model asked to translate Norwegian or Danish
into Swedish mostly copies the source. Can a paper-style weight edit (one direction
removed from a few MLP output columns) remove that Norwegian/Danish interference,
and if it does, has the model become better at Swedish or has it only stopped
showing the symptom?

**Answer.** It removed the symptom and nothing else. On 80 held-out translations:

| | NO/DA forms per 100 words | Identified as Swedish | chrF vs gold | Swedish gender agreement |
|---|---|---|---|---|
| Unedited `Qwen2.5-0.5B-Instruct` | 11.5 | 31% | 37.0 | 64.7% |
| Activation-informed edit (0.046% of weights) | 6.3 | 56% | 37.1 | 55.3% |
| Weights-only edit | 12.0 | 32% | 37.4 | 65.0% |
| Random-edit controls (6 runs) | 11.0–12.2 | 30–35% | 36.6–37.1 | 65.3% (1 run) |
| Edit chosen on interference alone | 0.0 | 56% | 4.7 | 35.0% |
| Activation steering | 4.7 | 72% | 38.9 | 68.7% |
| LoRA, 158 pairs, 10 min on CPU | 2.1 | 79% | 38.8 | 67.7% |

- [RESEARCH_NOTE.md](RESEARCH_NOTE.md): the two-page note.
- [report/report.pdf](report/report.pdf): the full report (critique of the article,
  method, all tables with confidence intervals, examples, limitations). Source:
  [report/REPORT.md](report/REPORT.md). Word version:
  [report/report.docx](report/report.docx).
- [AI_USAGE.md](AI_USAGE.md): which AI tools were used and for what.

## Repository layout

| Path | What it is |
|---|---|
| `src/wsp/edits.py` | The direction, neuron-selection rules, the weight edit, steering |
| `src/wsp/scandi.py` | Norwegian/Danish marker lexicon and the interference metric |
| `src/wsp/tasks.py` | The Norwegian/Danish → Swedish translation task |
| `src/wsp/evals.py` | Regression suite: minimal pairs, NLL, EN→SV translation |
| `scripts/00_pilot.py`, `01_baseline_decoding.py`, `02_prototype.py` | Pilots on the **train** split that shaped the design, including two abandoned hypotheses |
| `scripts/validate_metric.py` | Checks the interference metric on gold Swedish/Norwegian/Danish text |
| `scripts/03_run.py` | **Main experiment**: dev selection → held-out test → regression suite |
| `scripts/04_lora.py` | LoRA baseline |
| `scripts/04b_steer_as_bias.py` | Steering stored as a bias; its regression suite |
| `scripts/04c_ablation_ett.py` | Post-hoc ablation of the `ett`/`et` pair |
| `scripts/05_analyze.py`, `05b_figures.py` | Tables, paired bootstrap, examples, figures |
| `scripts/06_build_report.py` | `report/REPORT.md` → `report/report.pdf` |
| `data/` | Evaluation data built from UD and NTREX (licences below) |
| `results/main/` | Every generation per condition as JSON; `tables.md`, `examples.md`, `summary.json`, run logs |
| `results/pilot/`, `results/metric_validation.json` | Pilot outputs and metric validation |

## Reproduce

CPU only. On a 12th-gen Intel i5 laptop (15 W, no GPU) the main experiment took
91 minutes and the three follow-ups 33 minutes. The model download is about 1 GB.

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux/macOS: source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python scripts/03_run.py --smoke      # optional 5-minute end-to-end check -> results/smoke/
python scripts/03_run.py              # dev search, held-out test, regression suite
python scripts/04b_steer_as_bias.py
python scripts/04c_ablation_ett.py
python scripts/04_lora.py
python scripts/05_analyze.py          # -> results/main/tables.md, examples.md, summary.json
python scripts/05b_figures.py         # -> report/fig_main.png, report/fig_dev.png
python scripts/06_build_report.py     # -> report/report.pdf (needs Edge or Chrome)
```

Each condition is cached as JSON under `results/main/`, so an interrupted run
resumes where it stopped. **To recompute from scratch, delete `results/main/`
first**; otherwise the scripts reuse the committed results. Decoding is greedy and
all seeds are fixed, so a rerun on the same software versions should reproduce the
numbers; small differences are possible across CPUs and BLAS builds. The data files
in `data/` are committed; `python data/build_eval_sets.py` rebuilds them from the
pinned upstream sources.

## Configuration

| | |
|---|---|
| Model | `Qwen/Qwen2.5-0.5B-Instruct`, revision `7ae557604adf67be50417f59c2c2f167def9a775`, float32 (Apache-2.0) |
| Decoding | Greedy, `max_new_tokens=48`, default Qwen system prompt, unless a condition says otherwise |
| Seeds | `0` for the dev evaluation order, bootstrap and LoRA; random-direction seeds 1000 (dev search), 2000–2002 (same neurons), 3000–3001 (random neurons) |
| Edit grid | k ∈ {64, 256, 1024, 4096} MLP columns × β ∈ {1, 2}; a-priori choice k = 64, β = 1 |
| Dev guard | chrF no more than 1.0 below unedited; repetition no more than +0.05 |
| Splits | NTREX lines 0–599 train, 600–999 dev, 1000–1996 test (contiguous, so one news article never spans two splits); sentences of at most 20 words |
| Sizes | 200 train sentences for activation statistics, 100 more per language for the steering vector, 158 train pairs for LoRA, 32 dev translations, 80 test translations |
| LoRA | r = 8, α = 16, `q_proj` + `v_proj`, lr 2e-4, batch 8, 2 epochs (40 steps), not tuned |
| Statistics | Paired bootstrap over test items, 5,000 resamples, 95% percentile intervals |
| Software | Python 3.12, torch 2.15.0 (CPU), transformers 5.23.0, peft 0.21.3; see `requirements.txt` |

## Data and licences

| Data | Source | Licence | Used for |
|---|---|---|---|
| `data/ntrex_splits.jsonl` | [NTREX-128](https://github.com/MicrosoftTranslator/NTREX) @ `468c6b6` (Federmann et al., 2022) | CC BY-SA 4.0 | Target task: aligned sv / nb / da / en news sentences |
| `data/minimal_pairs_sv.jsonl` | Generated from [UD Swedish-Talbanken](https://github.com/UniversalDependencies/UD_Swedish-Talbanken) r2.14 | CC BY-SA 4.0 | Swedish grammar regression (gender agreement, verb-second) |
| `data/pud_parallel.jsonl` | UD Swedish-PUD / English-PUD r2.14 | CC BY-SA 3.0 | NLL regression, EN→SV translation |
| `data/neighbour_text.jsonl` | UD Norwegian-Bokmaal, UD Danish-DDT r2.14 | CC BY-SA 4.0 | Metric validation, Norwegian/Danish NLL |
| `data/sv_train_text.jsonl` | UD Swedish-Talbanken r2.14 (train) | CC BY-SA 4.0 | Metric validation |
| `data/prompts.json` | Written for this project (synthetic) | CC0 | Pilot only |

Derived files in `data/` and the model outputs quoting them in `results/` inherit
CC BY-SA 4.0. The code is released under the MIT licence (`LICENSE`). No model
weights are redistributed: the edits are deterministic functions of the public
checkpoint and are recomputed by the scripts.
