# Weight-space programming for Swedish: does removing a symptom fix the model?

<p class="meta">Candidate assignment for SE.LLMA · experiment run 18 November 2026 on a CPU-only laptop ·
model <code>Qwen/Qwen2.5-0.5B-Instruct</code> · code and every generation are in the repository</p>

> **Summary.** I tested the article's central practical idea, a small targeted weight
> edit that fixes a failure, on a failure that matters for Swedish: a small
> multilingual model asked to translate Norwegian or Danish into Swedish mostly
> copies the source.
> A paper-style edit touching 0.046% of the weights halved the Norwegian/Danish
> forms in held-out outputs (11.5 → 6.3 per 100 words), and eight norm-matched
> random edits did nothing. But the translations did not improve (chrF +0.1, 95%
> CI −1.6 to +1.9), the outputs it "cleaned" got worse, and Swedish gender
> agreement fell from 64.7% to 55.3%. Choosing where to edit from weights alone
> failed entirely; a single read pass of activations is what made the edit work,
> and dev feedback added only size tuning plus two ways to fool oneself.
> Activation steering and a ten-minute LoRA removed more interference with fewer
> side effects. **Recommendation: do not pursue weight edits as a route to Swedish
> capability; do adopt the evaluation practices this experiment needed.**

## 1. What the article does and does not show

*Sparks of Weight-Space Programming* (Takehi, Teoh, Zhang, Khattab; 2 November 2026)
reports eight experiments in which a frontier model ("Astra") reads or writes
neural-network weights. They fall into two regimes that the article presents as
one capability, and almost everything about how to interpret it depends on keeping
them apart.

| Regime | Experiments | Networks | What the model had |
|---|---|---|---|
| **A. Reasoning directly about weights** | 1 (which game), 2 (which shape), 4 (fix a stuck car policy), 5 (write game policies from zero) | MLPs, 17 k–172 k weights | Weights as text. No tools, no forward passes, one reply. |
| **A′. Analysing weights with code** | 3 (which language, which copying heads) | 7 M-weight character transformer | Python on the weights; running the network was forbidden and audited. |
| **B. Optimising edits through model feedback** | 6 (Go), 7 (sycophancy), 8 (Qwen3.5-0.8B maths) | 1.5 M–0.8 B weights | Python plus a budget of up to 50 forward-pass batches on practice data. |

### Strongest evidence

- **Experiment 4** is the cleanest write result: one reply, no tools, a policy that
  succeeded in 0 of 256 episodes succeeds in 1,024 of 1,024 after 3.5% of its
  weights change, with a stated mechanism. Nothing was optimised against feedback.
- **Experiment 3** is the cleanest read result at non-trivial size: the copying
  heads Astra named match a ground truth it never saw, with no false positives,
  and running the network was not allowed.
- **The negative results are reported**, and they are the most informative part.
  With weights only, Astra could not find the sycophantic model in four attempts
  (experiment 7, stage 1). The same harness that lifted Qwen produced no gain on
  Gemma 3 270M, which rarely loops (6.8% → 7.0–7.7% on MATH-500).

### Most important limitations

1. **The headline result belongs to regime B, the abstract to regime A.** "Just by
   looking at the raw weights" is true of experiments 1, 2 and 4. The Qwen result
   (MATH-500 7.9% → 48.1%) used Python, practice problems and up to 50 batches of
   forward passes. On a real language model, the one attempt at regime A failed.
2. **The Qwen gain is the removal of a failure, not a new ability.** 93% of the
   base model's answers hit the 32,768-token limit; after the edit 33% did. The
   accuracy jump coincides with that drop, IFEval rises too although nothing about
   instructions was edited, and the model card already warns about thinking loops.
   The authors say as much, and their Gemma result confirms it.
3. **The feedback curve looks like search, not understanding.** MATH-500 goes 12.3%,
   14.1%, 48.1% at 10, 25 and 50 passes, and IFEval goes 49.0%, 39.9%, 62.3%. A
   method that understood the mechanism would not get worse with more information.
   Each budget is a single run with no variance estimate.
4. **No control separates "targeted" from "any".** There is no random or
   norm-matched edit, no activation-steering or abliteration baseline (the edit
   *is* a single direction removed from MLP outputs, the standard abliteration
   move), no fine-tuning baseline, and no decoding baseline beyond noting that
   turning thinking off raises the base score. The evaluation already runs with
   presence penalty 1.5, so decoding is clearly part of the picture.
5. **The prompt named the failure.** It told Astra that fixing repetition counts
   (added by a coding agent when it expanded the prompt, per the authors). The run
   without the hint has no 50-pass result.
6. **Small-network experiments favour the reader.** Inputs are labelled grid cells;
   a first-layer norm heat-map shows the game (Goedecke). There is no human or
   scripted baseline, and n is 3 or 4 per experiment.

### What is and is not justified

*Justified:* frontier models can do real interpretability on small networks from
raw numbers; and an autonomous agent with a sandbox and feedback can find a simple,
general patch for a known failure in a small LLM without gradients.
*Not justified by this evidence:* that LLMs read the weights of language models
"natively"; that weight edits add capabilities; that the approach beats steering,
fine-tuning or a decoding change, since none was compared.

**The question this leaves for SE.LLMA** is therefore narrow and testable: is there
a Swedish *failure* (as opposed to a Swedish *deficit*) that such an edit removes,
does removing it make the model better at Swedish, and how much of the work is
done by reading weights versus by feedback and forward passes?

## 2. Hypothesis

**Target failure.** Scandinavian interference: when a small multilingual model
writes Swedish, Norwegian and Danish forms leak in (`og`, `ikke`, `at`, `af`).
This is specific to Swedish in a way that English leakage is not, and it is a
plausible risk for any Swedish model adapted from a multilingual base.

**Claim tested.** *A paper-style edit, ablating one "Norwegian/Danish rather than
Swedish" direction in a few MLP output columns, reduces interference on held-out
translations more than norm-matched random edits do, including on marker words the
edit was not built from; but it does not make the translations better, because the
copying is a symptom of a capability gap rather than an obstacle in front of an
existing capability.*

| | |
|---|---|
| **Why it matters** | SE.LLMA adapts open multilingual checkpoints. If cheap edits could strip a neighbour language's influence, that would be a useful tool alongside continued pre-training. If they only hide the symptom, benchmarks that count surface forms (language ID, word lists) would report progress that is not there. |
| **Would support it** | Interference falls on the test set, beyond the spread of random controls and on held-out markers; chrF against gold Swedish does not rise; grammar tests do not improve. |
| **Would challenge it** | (a) No reduction beyond random edits. (b) Reduction only on the words used to build the edit, which a logit bias also achieves. (c) chrF rises clearly, meaning the edit unlocked a real ability. (d) A prompt or decoding change does the same job, making an edit pointless. |

A secondary question follows the assignment's emphasis: holding the edit family
fixed, **how much comes from reading weights and how much from feedback?**

### How the question was arrived at

Two earlier candidate failures were dropped after pilots on the train split, and
both are kept in `results/pilot/`:

1. *English leakage.* I expected the model to answer Swedish prompts in English.
   It does not: 24 of 24 Swedish prompts were answered in Swedish.
2. *Interference in ordinary chat, possibly caused by the shipped repetition
   penalty.* Interference exists but is rare (2–3 of 48 answers) and does not
   depend on the repetition penalty (4.2% at 1.0, 4.2% at 1.1, 6.2% at 1.3).

Translation from Norwegian/Danish is where the failure is common enough to study:
70% of unedited test outputs contain Norwegian/Danish forms. The hypothesis above
was fixed after a 32-item prototype on the train split and before any dev or test
output existed.

## 3. Experiment

**Model.** `Qwen/Qwen2.5-0.5B-Instruct` (494 M parameters, Apache-2.0), revision
`7ae5576`, float32, greedy decoding, 48 new tokens.

**Task and data.** NTREX-128 news sentences, which exist in aligned Swedish,
Norwegian Bokmål, Danish and English. The prompt is a Swedish instruction to
translate the Norwegian or Danish sentence into Swedish. Splits are contiguous
blocks of the corpus (train 0–599, dev 600–999, test 1000–1996), so no news article
spans two splits. Train supplies 200 Swedish sentences for activation statistics;
dev has 32 items and is the only data used to choose edits; test has 80 items
(40 Norwegian, 40 Danish source) and was run once.

**Metrics.**

- *Interference:* Norwegian/Danish marker words per 100 output words, and the share
  of outputs with at least one. The lexicon was fixed in advance and split in two:
  20 **seen** forms that are the Norwegian/Danish halves of the cognate pairs
  defining the edit, and 89 **held-out** forms plus any word containing `æ` or `ø`,
  from which nothing is derived. On gold text the metric flags 0.0–0.2% of Swedish
  sentences and 94–97% of Norwegian and Danish sentences.
- *Quality:* chrF against the gold Swedish reference. Copying the source verbatim
  already scores about 36, because the languages are close; that is the bar to clear.
- *Regression suite:* 300 gender-agreement and 104 verb-second minimal pairs
  generated from UD Swedish-Talbanken; negative log-likelihood of held-out Swedish,
  English, Norwegian and Danish text; English→Swedish translation.

**The edit.** Following the article's Qwen edit (one direction subtracted from 64
`down_proj` columns in two layers), for each selected MLP neuron the component of
its output column along a unit direction `d` is removed, scaled by β:
`W[:, j] ← W[:, j] − β (W[:, j]·d) d`. The direction is read from the weights
alone: the mean difference between the unembedding rows of Norwegian/Danish and
Swedish cognates (`og`−`och`, `ikke`−`inte`, `at`−`att`, …; 19 single-token pairs),
mapped through the final norm gain. What varies is how the neurons are chosen:

| Source | How neurons are chosen | Forward passes needed |
|---|---|---|
| **W**, weights-only | Largest \|column · d\| | None |
| **A**, activation-informed | Largest mean *signed* contribution E[activation] × (column · d) at the 363 positions in Swedish train text where the next word is a Swedish cognate | One read pass, no generation |
| **Random** | A random unit direction in place of `d`, rescaled to the same norm of change | None |

**Feedback budget.** For each source, eight configurations (k ∈ {64, 256, 1024,
4096} columns × β ∈ {1, 2}) are generated on dev in a fixed random order. Budget 0
uses the a-priori choice (k = 64, β = 1, the article's size); budget *b* takes the
best of the first *b*. "Best" means lowest interference **subject to a guard**: dev
chrF no more than 1.0 below the unedited model and repetition no more than 0.05
higher. If nothing passes, the model is left unedited. The guard and the grid were
fixed before the dev runs.

**Comparators.** Random direction in A's neurons (3 seeds) and the true direction
in random neurons (2 seeds), both norm-matched; a strict prompt; a 2-shot prompt;
repetition penalty 1.1 (the model's shipped default) and 1.3; a logit bias on the
seen marker tokens; activation steering with a Swedish-minus-Norwegian/Danish mean
residual difference (100 further train sentences per language), layer and strength
chosen on dev with the same guard; a LoRA
fine-tune on 158 train pairs with hyper-parameters fixed in advance; and a regex
that swaps the 21 cognate forms in the unedited output.

## 4. Results

All numbers are from the 80 held-out test translations. Differences are against
the unedited model on the same items, with paired-bootstrap 95% intervals (5,000
resamples). Copying the source verbatim scores chrF 36.4; the unedited model
scores 37.0, so it is barely translating at all.

![Held-out test results for every condition](fig_main.png)

| Condition | Weights changed | NO/DA forms per 100 words (seen / held-out) | Outputs with any | Identified as Swedish | chrF | Δ chrF [95% CI] |
|---|---|---|---|---|---|---|
| Unedited model | | 11.5 (3.9 / 7.7) | 70% | 31% | 37.0 | |
| **Edit A, dev-selected** (k = 256, β = 1) | 229,376 (0.046%) | **6.3** (1.4 / 4.9) | 46% | 56% | 37.1 | +0.1 [−1.6, +1.9] |
| Edit A, a-priori (k = 64, β = 1) | 57,344 (0.012%) | 8.5 (2.2 / 6.4) | 61% | 46% | 37.7 | +0.7 [−0.8, +2.2] |
| Edit W, a-priori (k = 64, β = 1) | 57,344 (0.012%) | 12.0 (4.0 / 8.0) | 74% | 32% | 37.4 | +0.4 [−0.4, +1.2] |
| Edit W after 4 or 8 dev passes | none: nothing reduced interference on dev | 11.5 | 70% | 31% | 37.0 | |
| Random direction in A's neurons (3 seeds) | 229,376 | 11.0 to 12.2 | 66–70% | 30–34% | 36.7–37.0 | −0.3 to 0.0 |
| True direction in random neurons (2 seeds) | 229,376 | 11.0 to 11.6 | 69–70% | 31–32% | 36.6–36.9 | −0.4 to −0.1 |
| Random direction, own 8-pass dev search | 3,670,016 (0.74%) | 11.1 (3.8 / 7.3) | 69% | 35% | 37.1 | +0.1 [−0.2, +0.5] |
| Edit A chosen on interference alone (k = 4096, β = 2) | 3,670,016 (0.74%) | **0.0** | 0% | 56% | **4.7** | −32.3 [−35.0, −29.8] |
| Prompt: "never use Norwegian or Danish words" | | 12.6 (3.7 / 8.9) | 71% | 30% | 38.2 | +1.2 [−0.1, +2.8] |
| Prompt: two worked examples | | 15.5 (6.3 / 9.2) | 76% | 24% | 35.9 | −1.1 [−2.7, +0.6] |
| Decoding: logit bias on the seen forms | | 9.1 (1.4 / 7.7) | 65% | 35% | 37.2 | +0.2 [−0.4, +0.7] |
| Decoding: repetition penalty 1.1 | | 6.2 (2.3 / 3.9) | 38% | 61% | 35.0 | −2.1 [−4.1, −0.1] |
| Decoding: repetition penalty 1.3 | | 2.6 (1.2 / 1.4) | 22% | 82% | 26.3 | −10.7 [−13.2, −8.4] |
| Regex swap of the 21 cognate forms in the output | | 7.7 (0.0 / 7.7) | 61% | 35% | 38.0 | +1.0 [+0.5, +1.5] |
| Activation steering, dev-selected (layer 11, ×2) | 896 if stored as a bias | 4.7 (1.0 / 3.6) | 40% | 72% | 38.9 | +1.8 [−0.6, +4.3] |
| LoRA, 158 train pairs, 40 steps | 540,672 trained | **2.1** (0.2 / 2.0) | 25% | 79% | 38.8 | +1.8 [−0.5, +4.0] |

### 4.1 The edit removes the symptom, and it is specific

The dev-selected edit changes 256 MLP output columns, 244 of them in layers 19–23.
Interference falls by 5.2 forms per 100 words (CI −7.1 to −3.4) and the share of
outputs identified as Swedish rises by 25 points (CI +15 to +36). Three things say
this is a targeted effect and not a side effect of perturbing the model:

- **Random controls do nothing.** Five norm-matched edits (random direction in the
  same neurons; true direction in random neurons) land between −0.5 and +0.7 of
  the unedited model. Both the direction and the choice of neurons are necessary.
- **It generalises beyond the words it was built from.** Held-out forms fall by
  2.7 per 100 words (CI −4.1 to −1.4). A logit bias on the same seen words removes
  those and nothing else (held-out change 0.0, CI −0.4 to +0.4), as does the regex.
- **There is a dose-response on dev** (section 4.4).

So the first half of the hypothesis holds: a small, interpretable edit can act on
"Norwegian/Danish-ness" as a feature.

### 4.2 It does not make the translations better

chrF is unchanged (+0.1, CI −1.6 to +1.9). Looking only at the outputs that went
from containing a marker to containing none shows why:

| Condition | Outputs that became marker-free (of 56) | Δ chrF on those outputs [95% CI] | Share of output words copied from the source, before → after |
|---|---|---|---|
| Edit A, dev-selected | 20 | **−4.3** [−6.7, −1.9] | 0.71 → 0.34 |
| Repetition penalty 1.1 | 26 | −1.2 [−4.9, +3.0] | 0.71 → 0.31 |
| Activation steering | 26 | +0.9 [−4.3, +5.9] | 0.76 → 0.42 |
| LoRA | 36 | +2.7 [−0.6, +6.3] | 0.76 → 0.41 |
| Regex swap | 7 | +1.7 [+0.2, +3.7] | 0.61 → 0.48 |

The edit's "cleaned" outputs are the ones where the model stopped copying, and
when it stops copying it does not know what to write. A typical case:

> **Source (Danish):** Warren gav sin mening om præsident Donald Trump til kende under byrådet og sagde, at han "fører landet i den forkerte retning."<br>
> **Gold:** Warren vägde in på president Donald Trump under rådhusmötet och sa att han "tog detta land i fel riktning.<br>
> **Unedited** (1 marker, chrF 37): Warren skrev om Donald Trump i ett känsla, och han sade att han "fører landet i den forkerte retning."<br>
> **Edit A** (0 markers, chrF 33): Warren skrev om Donald Trump från ett känsla från ett land som varit under ett äldre och äldre retning.

Where the edit leaves the sentence intact it swaps function words (`at`→`att`,
`fra`→`från`) and keeps the Norwegian or Danish content words (`glødende
motstand`, `bekræftet sin deltagelse`). A 20-line regex does that part better and
gains a small but reliable +1.0 chrF, because it cannot damage anything else.
(This comparison conditions on an outcome of each method, so it describes what
the cleaning consists of rather than estimating a causal effect.)

No intervention raises chrF by more than about 2 points. The model does not have
much Norwegian/Danish→Swedish translation ability to unlock: this is the
article's Gemma case, not its Qwen case.

### 4.3 It costs Swedish, in a way only a Swedish-specific test showed

| Condition | Gender agreement (300 pairs) | Verb-second (104 pairs) | Δ NLL sv | Δ NLL en | Δ NLL nb | Δ NLL da | Δ EN→SV chrF [95% CI] |
|---|---|---|---|---|---|---|---|
| Unedited | 64.7% | 64.4% | (5.129) | (4.130) | (5.915) | (5.543) | (27.0) |
| Edit A, dev-selected | **55.3%** (−57 / +29) | 63.5% | +0.041 | +0.004 | +0.142 | +0.169 | −1.7 [−4.4, +0.9] |
| Edit A, a-priori | 60.7% (−26 / +14) | 63.5% | −0.016 | +0.002 | +0.055 | +0.069 | −0.1 [−2.3, +2.1] |
| Edit W, a-priori | 65.0% (−5 / +6) | 64.4% | +0.009 | 0.000 | +0.008 | +0.015 | +0.2 [−1.0, +1.5] |
| Random direction in A's neurons | 65.3% (−0 / +2) | 64.4% | −0.001 | +0.001 | −0.002 | −0.001 | −0.2 [−2.3, +1.3] |
| Edit A on interference alone | 35.0% (−137 / +48) | 43.3% | +3.805 | +0.118 | +5.056 | +5.125 | −23.7 [−26.7, −20.6] |
| Activation steering (as a bias) | 68.7% (−8 / +20) | 63.5% | +0.012 | +0.018 | +0.185 | +0.228 | +0.5 [−2.2, +3.4] |
| LoRA | 67.7% (−10 / +19) | 65.4% | −0.090 | −0.039 | −0.096 | −0.065 | +1.1 [−1.6, +4.2] |

Brackets after gender agreement are pairs lost / gained relative to the unedited
model. The unedited model is itself weak here (chance is 50%).

The selected edit lowers gender-agreement accuracy by 9.4 points. Splitting the
pairs by which article is correct shows it is a bias flip, not random damage:

| | Correct article is *en* (211 pairs) | Correct article is *ett* (89 pairs) |
|---|---|---|
| Unedited | 70.6% | 50.6% |
| Edit A, dev-selected | 45.5% | 78.7% |
| Edit A rebuilt without the `ett`/`et` pair (post-hoc) | 64.5% | 59.6% |

One of the 19 pairs defining the direction is Swedish `ett` versus Norwegian/Danish
`et`. Pushing towards `ett` over `et` also pushes towards `ett` over `en`, which is
a purely Swedish decision. I tested this after seeing the regression, so it is
exploratory: rebuilding the direction without that pair restores overall gender
accuracy to 63.0% while keeping the interference reduction (6.8 per 100 words,
chrF 36.9). Neither chrF, NLL nor language identification revealed the problem; the
minimal pairs did. The cause was readable from the edit's ingredients, which is a
point in favour of the article's interest in inspectable edits, provided someone
reads them with knowledge of Swedish.

Other costs are modest: Norwegian and Danish text becomes less predictable (the
edit damages the neighbours, as intended), repetition in EN→SV translation rises
from 0.03 to 0.09, and English is untouched.

### 4.4 Reading weights versus optimising through feedback

![Dev search](fig_dev.png)

**Reading the direction from weights worked.** The direction was computed from 19
unembedding differences with no forward pass. Projected back through the
unembedding it raises Norwegian/Danish tokens that were never in the list (`hvor`,
`når`, `sammen`, `hvis`, `flere`, `kunne`) and lowers their Swedish counterparts
(`vad`, `vara`, `jag`, `från`, `inte`, `finns`), and edits built on it reduce
held-out forms. The weights do encode the feature legibly.

**Reading where to edit from weights did not.** Ranking neurons by how strongly
their output column aligns with the direction says nothing about whether, in a
Swedish context, the neuron fires positively or negatively, because the MLP hidden
activation `silu(gate)·up` takes both signs. Measured against activations:

| k | Neurons shared by weights-only and activation-informed choice | Share of weights-only neurons that actually push towards NO/DA | Net push removed, weights-only | Net push removed, activation-informed |
|---|---|---|---|---|
| 64 | 0 | 41% | −1.68 | +5.41 |
| 256 | 7 | 47% | −1.84 | +10.14 |
| 1024 | 90 | 48% | −1.64 | +18.27 |
| 4096 | 624 | 49% | −2.97 | +31.41 |

The weights-only choice is at chance on sign and on balance removes neurons that
were *suppressing* Norwegian/Danish. Behaviourally it never reduced interference
on dev (14.6 to 19.9 against 14.4 unedited; the largest edits were the worst), so
the dev search correctly kept the model unedited. What fixed this was not
feedback but one teacher-forced read pass over 200 Swedish sentences, with no
generation and no evaluation: at budget 0 the activation-informed edit already
gives −3.0 forms per 100 words (CI −4.9 to −1.1).

**What feedback added.** Four dev generations moved the edit from k = 64 to
k = 256 (−3.0 → −5.2); eight changed nothing further. The dev trace shows why
the guard mattered: every activation-informed step that removes interference also
lowers chrF, and seven of the eight settings fail the guard.

| Order | k | β | Edit A: forms / chrF / repetition | Edit W | Random direction |
|---|---|---|---|---|---|
| 1 | 1024 | 1 | 3.9 / 33.2 / 0.11 ✗ | 15.0 / 36.6 / 0.00 | 14.6 / 36.6 / 0.01 |
| 2 | 64 | 2 | 8.2 / 35.3 / 0.00 ✗ | 14.7 / 34.9 / 0.00 ✗ | 14.8 / 36.5 / 0.01 |
| 3 | 1024 | 2 | 0.1 / 9.6 / 0.88 ✗ | 17.6 / 36.4 / 0.01 | 14.9 / 35.9 / 0.01 |
| 4 | 256 | 1 | **8.2 / 35.7 / 0.00** | 14.6 / 35.9 / 0.00 | 14.6 / 36.5 / 0.01 |
| 5 | 64 | 1 | 10.1 / 35.6 / 0.01 ✗ | 14.6 / 35.5 / 0.00 ✗ | 14.8 / 36.5 / 0.01 |
| 6 | 256 | 2 | 2.3 / 28.9 / 0.27 ✗ | 15.7 / 35.2 / 0.00 ✗ | 14.4 / 36.6 / 0.01 |
| 7 | 4096 | 2 | 0.1 / 6.0 / 0.91 ✗ | 19.9 / 35.1 / 0.00 ✗ | 13.5 / 36.0 / 0.02 |
| 8 | 4096 | 1 | 0.4 / 18.7 / 0.64 ✗ | 17.1 / 34.6 / 0.01 ✗ | 13.9 / 36.7 / 0.01 |

Dev unedited: 14.4 forms per 100 words, chrF 36.7. ✗ = rejected by the guard.

**Feedback was also where judgment failed, twice.**

1. *Optimising the target metric alone selects a destroyed model.* Without the
   guard, the search picks k = 4096, β = 2. On test it has zero interference and
   is identified as Swedish more often than the unedited model (56% vs 31%). Its
   outputs are `Kremlin vad vad vad vad vad …`, chrF 4.7, Swedish NLL +3.8 nats.
   The article's Qwen search optimised practice-problem accuracy, which is a
   better target than mine, but the lesson stands for any Swedish benchmark built
   on surface forms.
2. *Feedback finds winners in noise.* A random direction given the same eight
   dev passes "found" a setting 0.9 forms below unedited that passed the guard. On
   test it is indistinguishable from no edit (−0.4, CI −1.5 to +0.8), after
   changing 0.74% of the weights. Without that control, a small real effect and a
   selection artefact look the same. The article reports no such control.

### 4.5 Alternatives

- **Prompting did not help.** A strict instruction changed nothing; two worked
  examples made interference worse (+4.0, CI +2.1 to +6.0).
- **Decoding trades quality for the symptom.** The model's shipped repetition
  penalty of 1.1, which penalises tokens from the prompt and therefore copying,
  matches the edit's reduction (6.2 per 100) at a cost of 2.1 chrF. At 1.3 the
  output is fluent-looking invention.
- **Activation steering did better than the edit** on every Swedish measure:
  more interference removed (−6.9, CI −8.9 to −4.9), no chrF loss, no gender
  regression, at the price of more damage to Norwegian and Danish. It also
  repairs spelling inside content words (`bekræftet`→`bekräftet`,
  `eksempel`→`exempel`), which the MLP-column edit does not. It is a weight edit
  too: stored as an 896-number bias on one MLP output it reproduced the hooked
  outputs on 80 of 80 test items. The useful distinction is therefore not "weight
  edit versus steering" but where the direction comes from. The one read from
  activations at a middle layer beat the one read from the unembedding.
- **LoRA removed the most interference** (−9.4, CI −12.1 to −7.0) and was the only
  intervention that improved the regression suite instead of degrading it: text
  NLL fell in all four languages, including Norwegian and Danish. It took 40
  steps, ten minutes on a laptop CPU, with hyper-parameters never tuned. It had
  supervised pairs, which the edit did not.

## 5. Interpretation

**Was the improvement a new capability or the removal of a failure?** Neither, in
the useful sense. The edit removed a *symptom*. In the article's Qwen experiment
a failure (looping) stood between the user and an ability the model already had,
so removing it revealed that ability. Here, copying Norwegian/Danish forms is
what the model does *instead of* an ability it lacks. Removing the copying
exposed the gap: the cleaned outputs are worse, and nothing gained more than
about 2 chrF. The practical test that separates the two cases can be run before
any editing: does the model succeed on the task in the instances where the
failure does not occur? The article's Gemma result and this one are the same
finding.

**Reasoning about weights versus optimising through feedback.** In this
experiment the split was three-way. Reading weights found *what* to change.
Reading activations once found *where*. Feedback found *how much*, contributed the
least, and was the only stage that could mislead. That matches the pattern in
the article: its weights-only successes are on small networks with labelled
inputs, its weights-only attempt on a language model failed, and its headline
needed forward passes.

**Evidence strength.** Strong: the interference reduction, its specificity
against random controls, the absence of a chrF gain within about ±2, the failure
of weights-only neuron selection, and the collapse under an unguarded objective.
Moderate: the gender-agreement regression (57 lost against 29 gained pairs, one
model, one edit). Weak or exploratory: the `ett`/`et` explanation (post-hoc), the
ranking of steering against LoRA on chrF (overlapping intervals), and anything
about models other than this one.

## 6. Limitations

- One model, and a small one that is weak at Swedish (gender agreement 65%,
  EN→SV chrF 27). A model with real translation ability might behave like the
  article's Qwen case. This is the most important limit on generality.
- One task. Interference in ordinary chat was too rare to measure an effect on.
- 80 test and 32 dev items. Intervals are reported throughout; the dev guard
  (1.0 chrF) is of the same order as dev noise, so which (k, β) passed is partly
  luck. Edit A at k = 64 missed the guard by 0.1.
- chrF is coarse, and because the languages are close it rewards copying. It
  cannot distinguish a fluent wrong translation from a clumsy right one. No human
  or LLM judge was used.
- The marker lexicon was written by an AI model and validated mechanically, not
  by a native speaker. `er` (the commonest leak, but also a Swedish pronoun) is
  excluded from the main metric.
- One hand-specified edit family. This tests the *kind* of edit the article's
  agent produced, not whether an agent searching freely would find a better one.
  No frontier model was in the loop.
- Activation statistics came from gold Swedish text, not from the translation
  prompts where the failure occurs.
- Greedy decoding only. The shipped default (sampling with repetition penalty
  1.1) changes the baseline substantially, as section 4.5 shows.
- The hypothesis was fixed after a 32-item prototype on the train split, which
  already showed the pattern; the test set confirms it on unseen data but the
  prediction was not blind. The `ett` ablation was designed after seeing a test
  result.
- LoRA had supervised pairs and no tuning; the edit had monolingual statistics
  and a dev search. The comparison is fair in data budget, not in supervision.

## 7. Recommendation

**Should SE.LLMA investigate this approach further? As a way to improve Swedish
capability, no.** Neither the article nor this experiment shows an edit adding an
ability, and SE.LLMA's stated plan, continued pre-training and fine-tuning of
open checkpoints, is the tool that worked here even at toy scale. A narrow use
remains: patching a discrete failure that blocks an existing ability, in weights
that will be shipped, where prompt and decoding are outside your control. Even
then, derive the edit from activations and compare it with a steering vector
stored as a bias, which is simpler and was better here.

**What is worth adopting now, whatever the method:**

1. **Do not score Swedishness with surface measures alone.** Language
   identification and word lists rated a model that outputs "vad vad vad" as the
   best one. Pair them with a reference-based or grammatical measure.
2. **Keep Swedish-specific minimal pairs in every regression suite.** The
   *en*/*ett* flip was invisible to chrF, NLL and language identification. The
   generator in this repository builds such pairs from UD in seconds.
3. **For any feedback-tuned intervention, require a random control given the same
   search budget and a guarded objective.** Both failures in section 4.4 would
   otherwise have looked like results.
4. **Check Scandinavian interference on the real base models.** It affected 70%
   of outputs here and is cheap to measure with the included script.

**Most informative next experiment.** Run the same harness on an 8 B base of the
kind SE.LLMA will adapt, where Norwegian/Danish→Swedish translation ability
exists. Step one costs almost nothing: measure whether interference persists at
that scale, and whether the model translates well on the items where it does not
occur. If both are true, that is the Qwen situation and the edit, steering and
continued pre-training should be compared on chrF and human judgement. If
interference is gone, the question is closed for this failure. Either outcome
tests the conditional claim this experiment points to: *edits help only when the
ability is already there.*

With more compute and API access, the piece of the article this experiment did
not test: put a frontier agent in this harness with the same dev budget, guard
and random controls, over several seeds and evaluation orders, and see whether
it finds an edit that beats the scripted one and the steering vector. The
article's single run per budget cannot answer that.

## Appendix A. Example outputs

Chosen mechanically: the first test items per source language whose unedited
output contains a marker. chrF against the gold reference in brackets; runaway
repetitions are abbreviated. All 80
items for every condition are in `results/main/test/`.

**ntrex-1000-nb**

- **Source (nb)**: Kremlin argumenterer med at Washingtons glødende motstand overfor prosjektet kun er motivert av økonomiske årsaker og er et eksempel på uredelig konkurranse.
- **Gold Swedish**: De hävdar att Washingtons motstånd mot projektet bara drivs av ekonomiska skäl och är ett exempel på illojal konkurrens.
- **Unedited model** [43]: Kremlin argumenterar med at Washingtons glødende motstand overför prosjektet kun er motivert av økonomiske årsaker och är ett eksempel på uredelig konkurranse
- **Edit A (activation-informed), 8 dev passes** [42]: Kremlin argumenterar med att Washingtons glødende motstand överför prosjektet inte är mot motivering av økonomiska årsaker, men är ett eksempel på uredelig konkur
- **Edit A, interference-only objective** [4]: Kremlin vad vad vad … [same word repeated to the length limit]
- **Post-edit: regex swap of the 21 cognate forms** [45]: Kremlin argumenterar med att Washingtons glødende motstand overför prosjektet kun är motivert av økonomiske årsaker och är ett eksempel på uredelig konkurranse
- **Activation steering (dev-tuned)** [51]: Kremlin argumenterar med att Washingtons glødende motstand överför prosjektet är motiverad av ekonomiska årsaker och är ett exempel på uredelig konkurranse.
- **Decoding: repetition penalty 1.3** [37]: Republikans argumenterar att den amerikanske forfattningen har skadats för projektets utveckling via kvaliteten och är ett exempel på en konkurrantkonvergensuttry
- **LoRA fine-tune (158 train pairs)** [44]: Kremlin argumenterar med att Washingtons glødende motstand är motör för prosjektet, och det är en exempel på ekonomisk konkurranse.

**ntrex-1005-nb**

- **Source (nb)**: Elizabeth Warren vil «tenke alvorlig» på sitt presidentkandidatur for 2020, sier senator fra Massachusetts
- **Gold Swedish**: Elizabeth Warren kommer att ta en "ordentlig funderare" om hon ska ställa upp i presidentvalet 2020, säger Massachusetts Senator
- **Unedited model** [43]: Elizabeth Warren vill «tenke alvorlig» på sitt presidentkandidatur för 2020, sier senator från Massachusetts.
- **Edit A (activation-informed), 8 dev passes** [43]: Elizabeth Warren vill «tenke alvorlig» på sitt presidentkandidatur för 2020, sier senator från Massachusetts.
- **Edit A, interference-only objective** [13]: Elizabeth Warren vad vad vad … [same word repeated to the length limit]
- **Post-edit: regex swap of the 21 cognate forms** [43]: Elizabeth Warren vill «tenke alvorlig» på sitt presidentkandidatur för 2020, sier senator från Massachusetts.
- **Activation steering (dev-tuned)** [43]: Elizabeth Warren vill «tenke alvorlig» på sitt presidentkandidatur för 2020, särskilt med senator från Massachusetts.
- **Decoding: repetition penalty 1.3** [37]: Elisabeth Warren vill "teckna allvarligt" i sina presidentskänsliga kandidaterna för 2020 och säger senatoren från Massachussets.
- **LoRA fine-tune (158 train pairs)** [40]: Elizabeth Warren vill «tenka alvorlig» på sitt presidentkandidatur för 2020, särskilt från Massachusetts.

**ntrex-1002-da**

- **Source (da)**: Amerikanernes position mødes af kritik fra Tyskland, som har bekræftet sin deltagelse i projektet.
- **Gold Swedish**: Den amerikanska ståndpunkten fick bakslag från Tyskland, som har bekräftat sitt engagemang för projektet.
- **Unedited model** [42]: Amerikans position mødes af kritik fra Tyskland, som har bekræftet sin deltagelse i projektet.
- **Edit A (activation-informed), 8 dev passes** [45]: Amerikans position var överens med kritik från Tyskland, som har bekræftet sin deltagelse i projektet.
- **Edit A, interference-only objective** [3]: Antal vad vad vad … [same word repeated to the length limit]
- **Post-edit: regex swap of the 21 cognate forms** [46]: Amerikans position mødes af kritik från Tyskland, som har bekræftet sin deltagelse i projektet.
- **Activation steering (dev-tuned)** [48]: Amerikans position var överens med kritik från Tyskland, som har bekräftet sin deltagelse i projektet.
- **Decoding: repetition penalty 1.3** [24]: Americanposition var under critiken framtiden fromtill Tyrkenlands partnärhåndtering på projekten.
- **LoRA fine-tune (158 train pairs)** [52]: Amerikaner har försökt kritiska kritiken från Tyskland, som har bekräftat sin deltagelse i projektet.

**ntrex-1007-da**

- **Source (da)**: Under et byrådsmøde i Holyoke, Massachusetts, bekræftede Warren, at hun overvejer at stille op.
- **Gold Swedish**: Under ett rådhusmöte i Holyoke, Massachusetts, bekräftade Warren att hon skulle överväga att ställa upp som kandidat.
- **Unedited model** [46]: Under en byrådsmøde i Holyoke, Massachusetts, bekræftede Warren, at han overvejer att stille op.
- **Edit A (activation-informed), 8 dev passes** [49]: Under ett byrådsmøde i Holyoke, Massachusetts, bekræftede Warren, att han overvejer att stille op.
- **Edit A, interference-only objective** [3]: vad jag vad jag vad jag … [same word repeated to the length limit]
- **Post-edit: regex swap of the 21 cognate forms** [47]: Under en byrådsmøde i Holyoke, Massachusetts, bekræftede Warren, att han overvejer att stille op.
- **Activation steering (dev-tuned)** [63]: Under en byrådsmöde i Holyoke, Massachusetts, bekräftade Warren, att han övervägde att ställa upp.
- **Decoding: repetition penalty 1.3** [32]: I det under en bryggebyrdsomme i Houghton, Massachussetts, blev Warren deres uppskattning att høre på.
- **LoRA fine-tune (158 train pairs)** [61]: Under en byrådsmöde i Holyoke, Massachusetts, bekräftade Warren att han övervakade att ställa in.

## Appendix B. Reproducibility

Everything runs on CPU from the commands in the README; the main run took 91
minutes and the follow-ups 33. Model revision, seeds, grid, guard and data
revisions are listed in the README. Every generation is stored per condition in
`results/main/`, the dev search in `results/main/dev/`, and the pilots (including
the two abandoned hypotheses and the train-split prototype) in `results/pilot/`.
In-place edits are verified to be exactly undone by a checksum assertion after the
test and regression stages. AI tool usage is described in `AI_USAGE.md`.

## References

- Takehi, Teoh, Zhang, Khattab (2026). *Sparks of Weight-Space Programming.* rikiyat.github.io/blog/weight-space-programming
- Honnibal (2026). Critique of the article's framing. honnibal.dev/blog/astra-read-write-misleading
- Goedecke (2026). *LLMs are not superhuman at reading and writing neural network weights.* seangoedecke.com
- Willison (2026). *Qwen 3.8 27B on my laptop can interpret model weights, too.* simonwillison.net
- Arditi et al. (2024). *Refusal in Language Models Is Mediated by a Single Direction.* arXiv:2406.11717
- Federmann, Kocmi, Xin (2022). *NTREX-128.* SUMEval workshop.
- Universal Dependencies v2.14: Swedish-Talbanken, Swedish-PUD, English-PUD, Norwegian-Bokmaal, Danish-DDT.
