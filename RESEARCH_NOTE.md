# Research note: does a targeted weight edit make a model better at Swedish, or only hide a symptom?

**Bottom line.** A paper-style weight edit (0.046% of weights) halved the
Norwegian/Danish forms a 0.5 B model produces when translating into Swedish, and
random edits of the same size did nothing. The translations did not improve, the
outputs it "cleaned" got worse, and Swedish gender agreement fell from 64.7% to
55.3%. Choosing the edit from weights alone failed; one read pass of activations
is what made it work. Steering and a ten-minute LoRA did better. I would not pursue
weight edits as a route to Swedish capability, but the evaluation lessons apply
to SE.LLMA directly. Full tables, examples and method are in the PDF report
submitted alongside this repository.

## 1. The article

It mixes two regimes. **(A)** Reasoning about raw weights with no tools or forward
passes: small MLPs, e.g. fixing a stuck policy in one reply. This is its strongest
evidence, with experiment 3 (copying heads found without running the network).
**(B)** An agent with Python and up to 50 batches of forward passes optimising an
edit: the headline Qwen result (MATH-500 7.9% → 48.1%).

Main limitations: the Qwen gain is the removal of a failure (answers hitting the
token limit fell from 93% to 33%; the same method gave nothing on Gemma, which
rarely loops); the feedback curve looks like search (12%, 14%, 48% at 10, 25, 50
passes, one run each); and no control separates a targeted edit from any edit (no
random edit, steering, fine-tuning or decoding baseline). The only weights-only
attempt on a language model failed. "An agent with feedback can patch a known
failure" is supported. "Edits add capability" is not.

## 2. Hypothesis

**Failure.** Scandinavian interference: Norwegian/Danish forms (`og`, `ikke`,
`af`) in Swedish output. Pilots ruled out two other candidates (the model does not
drift to English; interference in chat is rare). In Norwegian/Danish→Swedish
translation it is the norm: 70% of outputs are affected, and the model barely
beats copying the source (chrF 37.0 vs 36.4).

**Claim.** *Removing one "Norwegian/Danish rather than Swedish" direction from a
few MLP columns reduces interference on held-out data more than random edits,
including on words the edit was not built from, but does not improve the
translations, because copying is a symptom of a capability gap, not an obstacle
in front of an existing capability.* This matters because SE.LLMA adapts
multilingual checkpoints, and surface measures of Swedishness would then report
progress that is not there. **Support:** interference falls beyond random
controls while chrF and grammar do not rise. **Challenge:** no effect beyond
random; effect only on seen words; a clear chrF gain; or a prompt or decoding
change that does the same. Secondary question: how much comes from reading
weights, how much from feedback?

## 3. Experiment

`Qwen/Qwen2.5-0.5B-Instruct`, greedy, CPU. NTREX-128 news sentences aligned in
Swedish/Norwegian/Danish: train (activation statistics), dev (32 items, the only
data used to choose edits), test (80 items). Interference is counted with a
lexicon fixed in advance, 20 *seen* forms that define the edit and 89 *held-out*
ones (0–0.2% false positives on gold Swedish). Quality is chrF against gold
Swedish. Regressions: 404 Swedish minimal pairs, text NLL in four languages,
EN→SV translation.

The edit follows the article's: remove direction `d` from k MLP output columns.
`d` is read from weights (unembedding of `og`−`och`, `ikke`−`inte`, …). Neurons
are chosen from **weights only** (largest alignment with `d`) or
**activation-informed** (largest signed contribution on 200 Swedish sentences;
one read pass, no generation). Eight (k, strength) settings are tried on dev in a
fixed order under a guard (dev chrF within 1.0 of unedited); budget 0 is an
a-priori setting. A random direction gets the same search.

## 4. Results (test, n = 80; 95% paired-bootstrap CI)

| Condition | NO/DA forms per 100 words | Identified as Swedish | Δ chrF |
|---|---|---|---|
| Unedited | 11.5 | 31% | (37.0) |
| **Edit, activation-informed, dev-selected** | **6.3** | 56% | +0.1 [−1.6, +1.9] |
| Edit, weights-only | 12.0 | 32% | +0.4 [−0.4, +1.2] |
| Random edits (6 runs, incl. one with dev search) | 11.0–12.2 | 30–35% | −0.4 to +0.1 |
| Edit chosen on interference alone | 0.0 | 56% | −32.3 [−35.0, −29.8] |
| Repetition penalty 1.1 (model's default) | 6.2 | 61% | −2.1 [−4.1, −0.1] |
| Activation steering | 4.7 | 72% | +1.8 [−0.6, +4.3] |
| LoRA, 158 train pairs, 10 min CPU | 2.1 | 79% | +1.8 [−0.5, +4.0] |

- **The edit is specific.** Interference falls by 5.2 [−7.1, −3.4]; random
  controls stay within ±0.7; held-out forms fall too (−2.7 [−4.1, −1.4]), which a
  logit bias on the same words does not achieve (0.0).
- **It does not improve translation.** The 20 outputs that became marker-free got
  worse (−4.3 chrF [−6.7, −1.9]): the model stopped copying without knowing what
  to write. A regex over the unedited output gains more (+1.0 [+0.5, +1.5]).
- **It costs Swedish.** Gender agreement drops 64.7% → 55.3% because the model's
  bias flips from *en* to *ett*; the direction contains the pair `ett`/`et`.
  Removing that pair (post-hoc) restores 63.0%. Only the minimal pairs showed it.
- **Reading vs feedback.** Reading the *direction* from weights worked (it raises
  unseen Norwegian/Danish tokens). Reading *where to edit* did not: weights-only
  picks shared 0 of 64 neurons with the activation-informed ones, had the right
  sign 41% of the time, and never reduced interference on dev. Feedback added
  only size tuning (−3.0 → −5.2) and two traps: unguarded, it selects a model
  that outputs "vad vad vad…" with zero interference; given a random direction,
  it selects a dev "winner" that vanishes on test.
- **Alternatives.** Prompting did not help. Steering removed more with no grammar
  loss and is itself a weight edit (as an 896-number bias it reproduces 80/80
  outputs). LoRA removed the most and improved NLL in all four languages.

## 5. Interpretation and limits

The article's Qwen edit removed an obstacle in front of an ability the model had.
Here the "failure" is what the model does *instead of* an ability it lacks, so
removing it exposed the gap: the article's Gemma result, not its Qwen result.

Limits: one small model that is weak at Swedish; one task; 80 test items; chrF
rewards near-copies; an AI-written lexicon validated mechanically, not by a
native speaker; one hand-specified edit family with no frontier agent in the
loop; the hypothesis was fixed after a train-split prototype; the `ett` ablation
is post-hoc.

## 6. Recommendation

**Do not pursue weight edits to improve Swedish capability.** Keep them as a
narrow patch for a discrete failure that blocks an existing ability, and derive
them from activations. **Adopt regardless:** never score Swedishness on surface
measures alone; keep Swedish minimal pairs in every regression suite; require a
random control with equal search budget and a guarded objective for any
feedback-tuned intervention.

**Next experiment.** Run this harness on an 8 B base of the kind SE.LLMA will
adapt, where translation ability exists. First check whether interference
persists and whether the model translates well when it does not occur. If so,
compare the edit, steering and continued pre-training on chrF. That tests the
conditional claim directly: edits help only when the ability is already there.
