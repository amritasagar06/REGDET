# REGDET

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
  - `PASS`: otherwise.
  - `INCONCLUSIVE`: fewer than 200 examples or more than 5% invalid/failed outputs, so a
    provider problem is not reported as a model regression.
- **Thresholds** are configurable in `RegressionConfig`.

```
python scripts/export_predictions.py          # paired TF-IDF/LLM predictions (dev subset)
python scripts/regdet_compare.py --baseline reports/predictions/tfidf_dev.json --candidate reports/predictions/llm_dev.json
python scripts/validate_detector.py --base reports/predictions/tfidf_dev.json
```

### Detector validation
Simulated candidates derived from the real TF-IDF dev predictions (385-example stratified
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

### TF-IDF vs LLM (dev subset, n=385)
`openai/gpt-oss-20b` (Groq), prompt `788bfd5e`: macro-F1 0.8128 vs 0.8385 for TF-IDF
(Δ -0.026, 95% CI [-0.076, +0.021]); status WARNING, not significant. 4.4% of LLM calls
returned unusable JSON.

### Limitations
- Scenario validation uses simulated regressions, not real model upgrades, and is not a
  statistical calibration.
- 385 examples give wide CIs; only large regressions are detected reliably, and per-intent
  comparisons (5 examples each) are noisy.
- LLM output is not exactly repeatable at `temperature=0` (some failed calls succeeded on retry).
- Results depend on one provider and model snapshot.
