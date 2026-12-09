clear# REGDET

LLM regression detector. Full README is rewritten on Day 10.

## Dataset

REGDET uses **PolyAI/banking77** (77 banking intents, CC-BY-4.0, attribution: PolyAI).

- Source: https://huggingface.co/datasets/PolyAI/banking77
- Split: original train (10,003) is split 80/20 into train (8,002) and dev (2,001), stratified, seed 42. The original test split (3,080) is untouched and reserved for final evaluation. Never tune against it.
- Regenerate: `python scripts/prepare_banking77.py`
- Provenance, hashes and checks: `data/banking77/data_card.md`

Known data issues (reported, not removed): 3 exact duplicate texts within train, 1 within test, 1 shared train/dev, 5 shared train/test, 2 shared dev/test.

The mock provider is an oracle (it returns gold labels), so mock runs test the pipeline, not model quality.

## Regression detection

REGDET compares a baseline and a candidate on the *same* examples (same dataset
fingerprint, label order and example IDs; a mismatch is a hard error).

- **Metric:** macro-F1 delta over all 77 intents. Invalid outputs and API failures count
  as wrong predictions and are never dropped.
- **Uncertainty:** paired bootstrap CI over examples (2,000 resamples, seed 42). A McNemar
  test on per-example correctness is reported as a supplementary signal.
- **Statuses:**
  - `FAILED`: drop ≥ 0.03 and the CI upper bound is below 0.
  - `WARNING`: drop ≥ 0.01 (CI may include 0).
  - `PASS`: otherwise (an improvement is also PASS; the detector only flags drops).
  - `INCONCLUSIVE`: fewer than 200 examples or more than 5% invalid/failed outputs, so a
    provider problem is not reported as a model regression.
- **Thresholds** are configurable in `RegressionConfig`.

### Reproduce

```
python scripts/export_predictions.py          # paired TF-IDF/LLM predictions (385-example dev subset, resumable)
python scripts/regdet_compare.py --baseline reports/predictions/tfidf_dev.json --candidate reports/predictions/llm_dev.json
python scripts/validate_detector.py --base reports/predictions/tfidf_dev.json
python scripts/export_predictions.py --tag run2 --min-interval 10   # second identical LLM run
python scripts/aa_llm_noise.py --a reports/predictions/llm_dev.json --b reports/predictions/llm_dev_run2.json
python scripts/real_regressions.py            # induced real regressions, full dev set, no API
```

`python scripts/real_regressions.py --with-embeddings` needs `sentence-transformers`, which
conflicts with the `huggingface-hub` version required by `datasets`. Run it in a separate
environment (`python -m venv .venv-embeddings`, then `pip install numpy scikit-learn scipy sentence-transformers`).
The results below were reproduced identically in that clean environment.

## Results

### Detector validation (simulated candidates)
Candidates derived from the real TF-IDF dev predictions (385-example stratified
dev subset, 20 seeds per scenario):

| Scenario | PASS | WARNING | FAILED | mean ΔF1 |
|---|---|---|---|---|
| A/A identical | 20 | 0 | 0 | +0.0000 |
| A/A symmetric noise 1% | 20 | 0 | 0 | -0.0003 |
| random degrade 1% | 3 | 17 | 0 | -0.0105 |
| random degrade 2% | 0 | 20 | 0 | -0.0215 |
| random degrade 5% | 0 | 0 | 20 | -0.0504 |
| random degrade 10% | 0 | 0 | 20 | -0.1002 |
| targeted: 10 intents × 50% broken | 0 | 0 | 20 | -0.0608 |

### Induced real regressions (full dev set, n=2,001)
Baseline: TF-IDF + logistic regression (macro-F1 0.8719). Each candidate was retrained
on the training split only.

| Candidate | macro-F1 | delta | 95% CI | status |
|---|---|---|---|---|
| control: identical retrain | 0.8719 | +0.0000 | [+0.000, +0.000] | PASS |
| unigrams only | 0.8720 | +0.0001 | [-0.012, +0.011] | PASS |
| min_df=5 | 0.8678 | -0.0040 | [-0.013, +0.005] | PASS |
| strong regularisation (C=0.1) | 0.6122 | -0.2597 | [-0.282, -0.241] | FAILED |
| 50% of training data | 0.8349 | -0.0369 | [-0.050, -0.026] | FAILED |
| 20% of training data | 0.7440 | -0.1278 | [-0.149, -0.110] | FAILED |
| 10% label noise in training | 0.8557 | -0.0162 | [-0.025, -0.008] | WARNING |
| 30% label noise in training | 0.7939 | -0.0780 | [-0.096, -0.063] | FAILED |
| MiniLM embeddings + LR | 0.9235 | +0.0516 | [+0.037, +0.068] | PASS (improvement) |

The regressions are induced, but each is a genuinely retrained model. Dev-set results only.

### TF-IDF vs LLM (dev subset, n=385)
`openai/gpt-oss-20b` (Groq), prompt `788bfd5e`: macro-F1 0.8128 vs 0.8385 for TF-IDF
(Δ -0.026, 95% CI [-0.076, +0.021]); status WARNING, not significant. 4.4% of LLM calls
returned unusable JSON.

### LLM run-to-run noise (A/A)
Two runs of the identical configuration on the same 385-example dev subset: 375/385
predictions identical (97.4%); 358/362 (98.9%) among examples valid in both runs.
Macro-F1 on those differed by -0.002 (95% CI [-0.012, +0.006]). The unusable-JSON rate
varied between runs (4.4% vs 6.0%), so a run can cross the 5% INCONCLUSIVE limit by chance.

## Limitations

- The simulated scenarios are not a statistical calibration of the thresholds. The induced
  regressions are deliberate retrains, not natural drift or a provider model update.
- The LLM comparisons use 385 examples: CIs are wide, only large regressions are detected
  reliably, and per-intent comparisons (5 examples each) are noisy.
- LLM output is not exactly repeatable at `temperature=0`: some failed calls succeeded on
  retry, and the unusable-JSON rate differed between two identical runs.
- Results depend on one provider and model snapshot. Groq's free tier (200k tokens/day,
  8k tokens/minute) limits a full 385-example run to about one day's budget.
- All reported numbers are dev-set results. The test split has not been used.
