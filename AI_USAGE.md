# AI usage

**Tools.** Claude Code (Anthropic, model Claude Fable 5.2), used as a coding
agent in VS Code with shell, file-system and web-search access.

**Contributions of the coding agent**

- Summarised the article, the authors' model card and log repository, and three
  public critiques (Honnibal, Goedecke, Willison).
- Proposed the research question and experimental design, including the controls,
  the dev/test separation and the guard on the selection objective.
- Wrote the code in `src/`, `scripts/` and `data/build_eval_sets.py`.
- Wrote the parallel Swedish/English chat prompts in `data/prompts.json` (pilot
  only) and the Norwegian/Danish marker lexicon in `src/wsp/scandi.py`. Both were
  fixed before any dev or test output was inspected.
- Ran the pilots and the experiment on CPU, produced the analysis, and drafted the
  research note and report.

**What AI was not used for**

- Judging or labelling outputs. Every reported number comes from deterministic
  code: a fixed word lexicon, the `lingua` language identifier, chrF from
  `sacrebleu`, and log-probabilities from the model under test.
- Editing weights. The edit in this experiment is hand-specified and closed-form;
  the article's claim that an LLM can discover such an edit by itself is discussed
  but not tested.

**My role.** I set the brief and its constraints: run everything locally on a
CPU-only laptop, keep the experiment within the assignment's time budget, and
research the article and its critiques before designing anything. I directed the
work as it progressed, questioned the results (whether the edit had really
improved the model, and which model had been trained), flagged example outputs
that were unreadable as presented, and asked for the proofreading pass that found
four out-of-date confidence intervals. I reviewed the design and results and am
responsible for the conclusions.

**Known weak points**

- The marker lexicon was validated mechanically (0–0.2% false positives on gold
  Swedish, 94–97% of gold Norwegian/Danish sentences flagged; see
  `results/metric_validation.json`) but not reviewed by a native speaker.
- The two design pivots described in the note were decided from pilot data on the
  train split only.
