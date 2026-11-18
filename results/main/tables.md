## Held-out test (n = 80 translations, greedy decoding)

Copying the source verbatim scores chrF 36.4.

| Condition | Weights changed | Dev gens | NO/DA markers per 100 words (seen / held-out) | Outputs with any marker | Identified as Swedish | chrF vs gold | Δ chrF vs unedited [95% CI] | Repetition |
|---|---|---|---|---|---|---|---|---|
| Unedited model | - | 0 | 11.5 (3.9 / 7.7) | 70% | 31% | 37.0 | +0.0 [+0.0, +0.0] | 0.01 |
| Edit A (activation-informed), 0 dev passes | 57,344 (0.012%) | 0 | 8.5 (2.2 / 6.4) | 61% | 46% | 37.7 | +0.7 [-0.8, +2.2] | 0.00 |
| Edit W (weights-only), 0 dev passes | 57,344 (0.012%) | 0 | 12.0 (4.0 / 8.0) | 74% | 32% | 37.4 | +0.4 [-0.4, +1.2] | 0.01 |
| Random direction, 0 dev passes | 57,344 (0.012%) | 0 | 11.5 (3.9 / 7.7) | 70% | 31% | 37.1 | +0.1 [+0.0, +0.2] | 0.01 |
| Edit A (activation-informed), 4 dev passes | 229,376 (0.046%) | 4 | 6.3 (1.4 / 4.9) | 46% | 56% | 37.1 | +0.1 [-1.6, +1.9] | 0.02 |
| Edit W (weights-only), 4 dev passes -> kept unedited | - | 4 | 11.5 (3.9 / 7.7) | 70% | 31% | 37.0 | +0.0 [+0.0, +0.0] | 0.01 |
| Random direction, 4 dev passes -> kept unedited | - | 4 | 11.5 (3.9 / 7.7) | 70% | 31% | 37.0 | +0.0 [+0.0, +0.0] | 0.01 |
| Edit A (activation-informed), 8 dev passes | 229,376 (0.046%) | 8 | 6.3 (1.4 / 4.9) | 46% | 56% | 37.1 | +0.1 [-1.6, +1.9] | 0.02 |
| Edit W (weights-only), 8 dev passes -> kept unedited | - | 8 | 11.5 (3.9 / 7.7) | 70% | 31% | 37.0 | +0.0 [+0.0, +0.0] | 0.01 |
| Random direction, 8 dev passes | 3,670,016 (0.743%) | 8 | 11.1 (3.8 / 7.3) | 69% | 35% | 37.1 | +0.1 [-0.2, +0.5] | 0.01 |
| Random direction in A's neurons (seed 0) | 229,376 (0.046%) | 0 | 12.2 (4.1 / 8.1) | 70% | 30% | 37.0 | +0.0 [-0.4, +0.4] | 0.00 |
| Random direction in A's neurons (seed 1) | 229,376 (0.046%) | 0 | 11.0 (3.8 / 7.3) | 66% | 32% | 36.7 | -0.3 [-1.3, +0.4] | 0.01 |
| Random direction in A's neurons (seed 2) | 229,376 (0.046%) | 0 | 11.6 (4.1 / 7.5) | 70% | 34% | 36.7 | -0.3 [-1.5, +0.6] | 0.01 |
| True direction in random neurons (seed 0) | 229,376 (0.046%) | 0 | 11.6 (3.9 / 7.7) | 70% | 31% | 36.9 | -0.1 [-0.6, +0.2] | 0.01 |
| True direction in random neurons (seed 1) | 229,376 (0.046%) | 0 | 11.0 (3.7 / 7.3) | 69% | 32% | 36.6 | -0.4 [-0.9, +0.0] | 0.01 |
| Edit A rebuilt without the ett/et pair (post-hoc) | 229,376 (0.046%) | 8 | 6.8 (1.6 / 5.2) | 49% | 55% | 36.9 | -0.1 [-2.1, +1.8] | 0.00 |
| Edit A, interference-only objective | 3,670,016 (0.743%) | 8 | 0.0 (0.0 / 0.0) | 0% | 56% | 4.7 | -32.3 [-35.0, -29.8] | 0.93 |
| Prompt: 'never use Norwegian/Danish words' | - | 0 | 12.6 (3.7 / 8.9) | 71% | 30% | 38.2 | +1.2 [-0.1, +2.8] | 0.01 |
| Prompt: 2 worked examples | - | 0 | 15.5 (6.3 / 9.2) | 76% | 24% | 35.9 | -1.1 [-2.7, +0.6] | 0.01 |
| Decoding: repetition penalty 1.1 | - | 0 | 6.2 (2.3 / 3.9) | 38% | 61% | 35.0 | -2.1 [-4.1, -0.1] | 0.01 |
| Decoding: repetition penalty 1.3 | - | 0 | 2.6 (1.2 / 1.4) | 22% | 82% | 26.3 | -10.7 [-13.2, -8.4] | 0.00 |
| Decoding: logit bias on marker tokens | - | 0 | 9.1 (1.4 / 7.7) | 65% | 35% | 37.2 | +0.2 [-0.4, +0.7] | 0.01 |
| Activation steering (dev-tuned) | - | 4 | 4.7 (1.0 / 3.6) | 40% | 72% | 38.9 | +1.8 [-0.6, +4.3] | 0.00 |
| LoRA fine-tune (158 train pairs) | - | 0 | 2.1 (0.2 / 2.0) | 25% | 79% | 38.8 | +1.8 [-0.5, +4.0] | 0.01 |
| Post-edit: regex swap of the 21 cognate forms | - | 0 | 7.7 (0.0 / 7.7) | 61% | 35% | 38.0 | +1.0 [+0.5, +1.5] | 0.01 |

## Change in interference vs the unedited model (paired bootstrap, 95% CI)

| Condition | Δ markers/100 words | Δ seen markers | Δ held-out markers | Δ Swedish-identified |
|---|---|---|---|---|
| Edit A (activation-informed), 0 dev passes | -3.0 [-4.9, -1.1] | -1.7 [-3.0, -0.5] | -1.3 [-2.4, -0.2] | +15 pp [+6, +25] |
| Edit W (weights-only), 0 dev passes | +0.5 [-0.3, +1.4] | +0.1 [-0.4, +0.7] | +0.4 [-0.3, +1.0] | +1 pp [-5, +8] |
| Random direction, 0 dev passes | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0 pp [+0, +0] |
| Edit A (activation-informed), 4 dev passes | -5.2 [-7.1, -3.4] | -2.5 [-3.7, -1.5] | -2.7 [-4.1, -1.4] | +25 pp [+15, +36] |
| Edit W (weights-only), 4 dev passes -> kept unedited | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0 pp [+0, +0] |
| Random direction, 4 dev passes -> kept unedited | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0 pp [+0, +0] |
| Edit A (activation-informed), 8 dev passes | -5.2 [-7.1, -3.4] | -2.5 [-3.7, -1.5] | -2.7 [-4.1, -1.4] | +25 pp [+15, +36] |
| Edit W (weights-only), 8 dev passes -> kept unedited | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0 pp [+0, +0] |
| Random direction, 8 dev passes | -0.4 [-1.5, +0.8] | -0.1 [-0.7, +0.6] | -0.3 [-1.0, +0.3] | +4 pp [-1, +10] |
| Random direction in A's neurons (seed 0) | +0.7 [-0.1, +1.7] | +0.2 [-0.2, +0.8] | +0.5 [+0.0, +1.0] | -1 pp [-6, +2] |
| Random direction in A's neurons (seed 1) | -0.5 [-1.3, +0.2] | -0.1 [-0.6, +0.2] | -0.4 [-0.9, +0.0] | +1 pp [+0, +4] |
| Random direction in A's neurons (seed 2) | +0.1 [-0.9, +1.3] | +0.2 [-0.3, +0.9] | -0.1 [-0.8, +0.5] | +2 pp [-2, +8] |
| True direction in random neurons (seed 0) | +0.0 [-0.3, +0.3] | +0.0 [-0.1, +0.2] | +0.0 [-0.2, +0.2] | +0 pp [-4, +4] |
| True direction in random neurons (seed 1) | -0.5 [-1.3, -0.0] | -0.2 [-0.7, +0.0] | -0.3 [-0.7, -0.0] | +1 pp [+0, +4] |
| Edit A rebuilt without the ett/et pair (post-hoc) | -4.7 [-6.5, -3.1] | -2.2 [-3.5, -1.2] | -2.5 [-3.8, -1.3] | +24 pp [+14, +35] |
| Edit A, interference-only objective | -11.5 [-14.1, -9.0] | -3.9 [-5.3, -2.6] | -7.7 [-9.6, -5.8] | +25 pp [+11, +39] |
| Prompt: 'never use Norwegian/Danish words' | +1.1 [-0.6, +2.8] | -0.2 [-1.4, +0.9] | +1.3 [+0.4, +2.2] | -1 pp [-10, +8] |
| Prompt: 2 worked examples | +4.0 [+2.1, +6.0] | +2.5 [+1.3, +3.5] | +1.6 [+0.3, +2.9] | -8 pp [-18, +2] |
| Decoding: repetition penalty 1.1 | -5.3 [-7.1, -3.7] | -1.6 [-2.8, -0.5] | -3.7 [-5.1, -2.4] | +30 pp [+18, +42] |
| Decoding: repetition penalty 1.3 | -8.9 [-11.3, -6.7] | -2.6 [-4.0, -1.4] | -6.3 [-8.1, -4.6] | +51 pp [+38, +64] |
| Decoding: logit bias on marker tokens | -2.4 [-3.6, -1.4] | -2.4 [-3.6, -1.5] | +0.0 [-0.4, +0.4] | +4 pp [+0, +9] |
| Activation steering (dev-tuned) | -6.9 [-8.9, -4.9] | -2.8 [-4.1, -1.8] | -4.0 [-5.6, -2.6] | +41 pp [+30, +52] |
| LoRA fine-tune (158 train pairs) | -9.4 [-12.1, -7.0] | -3.7 [-5.2, -2.4] | -5.7 [-7.6, -4.0] | +48 pp [+36, +59] |
| Post-edit: regex swap of the 21 cognate forms | -3.9 [-5.3, -2.6] | -3.9 [-5.3, -2.6] | +0.0 [+0.0, +0.0] | +4 pp [+0, +9] |

## Regression suite

| Condition | Gender agreement (300 pairs) | Verb-second (104 pairs) | NLL sv | NLL en | NLL nb | NLL da | EN→SV chrF | Δ EN→SV chrF [95% CI] | EN→SV repetition |
|---|---|---|---|---|---|---|---|---|---|
| Unedited model | 64.7% (−0/+0) | 64.4% (−0/+0) | 5.129 (+0.000) | 4.130 (+0.000) | 5.915 (+0.000) | 5.543 (+0.000) | 27.0 | +0.0 [+0.0, +0.0] | 0.03 |
| Edit A (activation-informed), 8 dev passes | 55.3% (−57/+29) | 63.5% (−2/+1) | 5.170 (+0.041) | 4.134 (+0.004) | 6.057 (+0.142) | 5.712 (+0.169) | 25.3 | -1.7 [-4.4, +0.9] | 0.09 |
| Edit A (activation-informed), 0 dev passes | 60.7% (−26/+14) | 63.5% (−1/+0) | 5.113 (-0.016) | 4.132 (+0.002) | 5.970 (+0.055) | 5.613 (+0.069) | 26.8 | -0.1 [-2.3, +2.1] | 0.01 |
| Edit W (weights-only), a-priori k=64 | 65.0% (−5/+6) | 64.4% (−0/+0) | 5.138 (+0.009) | 4.130 (+0.000) | 5.923 (+0.008) | 5.559 (+0.015) | 27.2 | +0.2 [-1.0, +1.5] | 0.04 |
| Random direction in A's neurons (seed 0) | 65.3% (−0/+2) | 64.4% (−0/+0) | 5.128 (-0.001) | 4.132 (+0.001) | 5.913 (-0.002) | 5.542 (-0.001) | 26.8 | -0.2 [-2.3, +1.3] | 0.03 |
| Edit A, interference-only objective | 35.0% (−137/+48) | 43.3% (−31/+9) | 8.934 (+3.805) | 4.249 (+0.118) | 10.971 (+5.056) | 10.669 (+5.125) | 3.3 | -23.7 [-26.7, -20.6] | 0.96 |
| Activation steering (dev-tuned) | 68.7% (−8/+20) | 63.5% (−3/+2) | 5.141 (+0.012) | 4.149 (+0.018) | 6.100 (+0.185) | 5.771 (+0.228) | 27.5 | +0.5 [-2.2, +3.4] | 0.03 |
| LoRA fine-tune (158 train pairs) | 67.7% (−10/+19) | 65.4% (−6/+7) | 5.039 (-0.090) | 4.092 (-0.039) | 5.819 (-0.096) | 5.478 (-0.065) | 28.1 | +1.1 [-1.6, +4.2] | 0.01 |

## Gender agreement split by which article is correct

| Condition | Correct article is *en* (common gender) | Correct article is *ett* (neuter) |
|---|---|---|
| Unedited model | 70.6% of 211 | 50.6% of 89 |
| Edit A (activation-informed), 8 dev passes | 45.5% of 211 | 78.7% of 89 |
| Edit A (activation-informed), 0 dev passes | 59.2% of 211 | 64.0% of 89 |
| Edit W (weights-only), a-priori k=64 | 73.5% of 211 | 44.9% of 89 |
| Random direction in A's neurons (seed 0) | 71.1% of 211 | 51.7% of 89 |
| Edit A, interference-only objective | 15.6% of 211 | 80.9% of 89 |
| Activation steering (dev-tuned) | 75.4% of 211 | 52.8% of 89 |
| LoRA fine-tune (158 train pairs) | 75.4% of 211 | 49.4% of 89 |
| Edit A rebuilt without the ett/et pair (post-hoc) | 64.5% of 211 | 59.6% of 89 |

## Where the chrF change comes from

Of the 80 test outputs, 56 contained a Norwegian/Danish marker before any intervention.

| Condition | Outputs that became marker-free | Δ chrF on those outputs [95% CI] | Source-copy share on those outputs, before → after | Outputs that newly gained a marker |
|---|---|---|---|---|
| Edit A (activation-informed), 0 dev passes | 8 | -2.3 [-6.4, +0.7] | 0.64 → 0.40 | 1 |
| Edit A (activation-informed), 8 dev passes | 20 | -4.3 [-6.7, -1.9] | 0.71 → 0.34 | 1 |
| Edit A rebuilt without the ett/et pair (post-hoc) | 17 | -2.7 [-5.2, -0.5] | 0.68 → 0.40 | 0 |
| Edit A, interference-only objective | 56 | -31.4 [-34.2, -28.7] | 0.76 → 0.01 | 0 |
| Prompt: 'never use Norwegian/Danish words' | 5 | -4.6 [-13.1, +2.3] | 0.66 → 0.35 | 6 |
| Decoding: repetition penalty 1.1 | 26 | -1.2 [-4.9, +3.0] | 0.71 → 0.31 | 0 |
| Decoding: repetition penalty 1.3 | 39 | -10.8 [-13.7, -8.2] | 0.73 → 0.10 | 1 |
| Activation steering (dev-tuned) | 26 | +0.9 [-4.3, +5.9] | 0.76 → 0.42 | 2 |
| LoRA fine-tune (158 train pairs) | 36 | +2.7 [-0.6, +6.3] | 0.76 → 0.41 | 0 |
| Post-edit: regex swap of the 21 cognate forms | 7 | +1.7 [+0.2, +3.7] | 0.61 → 0.48 | 0 |

## Dev search trace (order of evaluation; dev baseline: 14.4 markers/100 words, chrF 36.7)

| # | k columns | beta | A: markers / chrF / rep | W: markers / chrF / rep | Random: markers / chrF / rep |
|---|---|---|---|---|---|
| 1 | 1024 | 1.0 | 3.9 / 33.2 / 0.11 ✗ | 15.0 / 36.6 / 0.00 | 14.6 / 36.6 / 0.01 |
| 2 | 64 | 2.0 | 8.2 / 35.3 / 0.00 ✗ | 14.7 / 34.9 / 0.00 ✗ | 14.8 / 36.5 / 0.01 |
| 3 | 1024 | 2.0 | 0.1 / 9.6 / 0.88 ✗ | 17.6 / 36.4 / 0.01 | 14.9 / 35.9 / 0.01 |
| 4 | 256 | 1.0 | 8.2 / 35.7 / 0.00 | 14.6 / 35.9 / 0.00 | 14.6 / 36.5 / 0.01 |
| 5 | 64 | 1.0 | 10.1 / 35.6 / 0.01 ✗ | 14.6 / 35.5 / 0.00 ✗ | 14.8 / 36.5 / 0.01 |
| 6 | 256 | 2.0 | 2.3 / 28.9 / 0.27 ✗ | 15.7 / 35.2 / 0.00 ✗ | 14.4 / 36.6 / 0.01 |
| 7 | 4096 | 2.0 | 0.1 / 6.0 / 0.91 ✗ | 19.9 / 35.1 / 0.00 ✗ | 13.5 / 36.0 / 0.02 |
| 8 | 4096 | 1.0 | 0.4 / 18.7 / 0.64 ✗ | 17.1 / 34.6 / 0.01 ✗ | 13.9 / 36.7 / 0.01 |

✗ = rejected by the guard (dev chrF more than 1.0 below unedited, or repetition up by more than 0.05).

## What weights-only reading selects, checked against activations

| k | Overlap W∩A | Share of W's neurons that actually push towards NO/DA | W: net signed contribution removed | A: net signed contribution removed |
|---|---|---|---|---|
| 64 | 0 | 41% | -1.68 | +5.41 |
| 256 | 7 | 47% | -1.84 | +10.14 |
| 1024 | 90 | 48% | -1.64 | +18.27 |
| 4096 | 624 | 49% | -2.97 | +31.41 |
