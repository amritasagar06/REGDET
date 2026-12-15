![REGDET](docs/banner.png)

# REGDET: catch LLM regressions before they ship

[![ci](https://github.com/amritasagar06/REGDET/actions/workflows/ci.yml/badge.svg)](https://github.com/amritasagar06/REGDET/actions/workflows/ci.yml)

A changed prompt or model can make an AI feature worse without any error being raised, and a
single accuracy number can hide which cases broke. REGDET runs the old and new versions on the
same labelled examples, measures the difference, and reports whether it is a real drop, noise,
or an invalid measurement (for example a provider outage).

The task is classifying banking customer messages into 77 intents (BANKING77).

## What is implemented

| Part | What it does |
|---|---|
| Classifiers | LLM (any OpenAI-compatible API) and a TF-IDF + logistic regression baseline |
| Evaluation | Accuracy, macro/weighted precision, recall and F1, per-intent metrics, confusion matrix |
| Regression detector | Paired macro-F1 delta with bootstrap CI and McNemar test |
| Operations | Latency, tokens, estimated cost, call and cost limits, resumable LLM runs |
| Delivery | Streamlit dashboard, GitHub Actions, non-root Docker image |

**Experimental:** the detector thresholds are chosen values, not statistically calibrated.

## Screenshots

Comparing the LLM with the TF-IDF baseline:

![Dashboard comparison view showing a WARNING verdict](docs/dashboard-compare.png)

A single run over the 2,001-example dev split:

![Dashboard run view with macro-F1, accuracy and weighted-F1](docs/dashboard-run.png)

The Docker image running the offline check (`regdet-check`, finished) and the dashboard (`regdet-dashboard`):

![Docker Desktop showing the two REGDET containers](docs/docker-desktop.png)

## Architecture

```mermaid
flowchart LR
    D[BANKING77 splits] --> L[LLM classifier]
    D --> T[TF-IDF baseline]
    L --> P[Per-example predictions]
    T --> P
    P --> E[Evaluator]
    P --> R[Regression detector]
    E --> F[(JSON reports)]
    R --> F
    F --> S[Streamlit dashboard]
```

## Quick start

Python 3.11. No API key is needed for these steps.

```bash
git clone https://github.com/amritasagar06/REGDET
cd REGDET
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install --no-deps -e .
python -m pytest -q -m "not network"
ruff check .

# demo: an unchanged candidate passes, a degraded one fails
python scripts/ci_eval.py

# baseline model, induced regressions and dashboard
python scripts/run_tfidf_baseline.py
python scripts/real_regressions.py --out reports/real_regressions_local.json
streamlit run dashboard/app.py
```

`ci_eval.py` uses a fake model client, so it tests the pipeline, not model or prompt quality.

## Using a real LLM

Copy `.env.example` to `.env`. Never commit `.env`.

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | Provider key (a free Groq key works) |
| `OPENAI_BASE_URL` | OpenAI-compatible endpoint |
| `REGDET_MODEL` | Model name |

```bash
python scripts/run_tfidf_baseline.py            # needed first: writes the paired baseline
python scripts/export_predictions.py --limit 10 # smoke test, 10 calls
python scripts/export_predictions.py            # 385 calls, resumable
python scripts/regdet_compare.py --baseline reports/predictions/tfidf_dev.json --candidate reports/predictions/llm_dev.json
```

## Docker

```bash
docker build -t regdet .
docker run --rm regdet    # offline pass/fail check
docker run --rm -p 8501:8501 -v "${PWD}/reports:/app/reports" regdet streamlit run dashboard/app.py --server.address 0.0.0.0
```

Open http://localhost:8501. If that port is taken, use `-p 8502:8501` and open port 8502.

## CI

One workflow, three jobs: `test` (lint, secret scan, unit tests), `eval` (offline pass/fail check
on a fixed 385-example dev subset) and `docker` (build, run, non-root check).
CI makes no paid API calls and needs no key.

## Dataset

[PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77) by PolyAI, licensed CC-BY-4.0
(Casanueva et al., 2020, *Efficient Intent Detection with Dual Sentence Encoders*).

- The original train split (10,003) is split 80/20 into train (8,002) and dev (2,001), stratified, seed 42.
- The original test split (3,080) is untouched and reserved for final evaluation. Never tune against it.
- Regenerate: `python scripts/prepare_banking77.py`. Hashes and checks: `data/banking77/data_card.md`.
- Known duplicates (reported, not removed): 3 within train, 1 within test, 1 shared train/dev,
  5 shared train/test, 2 shared dev/test.

## How the detector decides

Baseline and candidate must share the dataset fingerprint, label order and example IDs; a mismatch
is an error. Invalid outputs and API failures count as wrong and are never dropped. The confidence
interval is a paired bootstrap over examples (2,000 resamples, seed 42).

Rules are checked in this order:

1. `INCONCLUSIVE`: fewer than 200 paired examples.
2. `FAILED`: invalid-output rate (of answered examples) up 10 points or more, with 200+ answered.
3. `INCONCLUSIVE`: provider or unknown errors above 5%.
4. `FAILED`: macro-F1 drop of at least 0.03 and the CI upper bound below 0.
5. `WARNING`: macro-F1 drop of at least 0.01, or invalid-output rate up 3 points or more.
6. `PASS`: otherwise, including improvements.

The 3 and 10 point margins are chosen, not calibrated.

## Results

All numbers are **dev split** results. The test split has not been used.

### TF-IDF baseline (full dev set, n=2,001)

| Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|
| 0.8771 | 0.8719 | 0.8773 |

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
returned unusable JSON. Accuracy was 0.8052 vs 0.8390. Settings: temperature 0, JSON mode on.

Operations for this run: latency p50 567 ms and p95 950 ms (last model call of each request),
122 retries, no API errors, estimated cost US$0.032. The cost is a lower bound because 14 calls
returned no token usage.

The paired predictions are in `reports/predictions/`, so this comparison reproduces without a key.

### LLM run-to-run noise (A/A)
Two runs of the identical configuration on the same 385-example dev subset: 375/385
predictions identical (97.4%); 358/362 (98.9%) among examples valid in both runs.
Macro-F1 on those differed by -0.002 (95% CI [-0.012, +0.006]). The unusable-JSON rate
varied between runs (4.4% vs 6.0%), which is why the invalid-output margins are wider than that.

## Reproducing the experiments

```bash
python scripts/run_tfidf_baseline.py
python scripts/real_regressions.py           # no API; overwrites reports/real_regressions.json
python scripts/regdet_compare.py --baseline reports/predictions/tfidf_dev.json --candidate reports/predictions/llm_dev.json   # no API
python scripts/validate_detector.py --base reports/predictions/tfidf_dev.json   # no API
# the two commands below need an API key
python scripts/export_predictions.py --tag run2 --min-interval 10
python scripts/aa_llm_noise.py --a reports/predictions/llm_dev.json --b reports/predictions/llm_dev_run2.json
```

The MiniLM row needs `--with-embeddings` in a separate environment, because `sentence-transformers`
conflicts with the versions `datasets` needs:
`pip install numpy scikit-learn scipy sentence-transformers`.

## Limitations

- **Dataset scope:** one English, single-domain benchmark of short messages. Results may not
  carry over to other tasks.
- **Model variability:** output is not exactly repeatable at `temperature=0`, and the
  unusable-JSON rate changes between identical runs.
- **Provider dependency:** one provider and one model. Groq's free-tier limits restrict run size.
- **Cost figures** are estimates from `config/pricing.json` (see its `as_of` date).
- **Statistics:** thresholds are not calibrated. The 385-example LLM comparisons have wide
  intervals, and per-intent results (5 examples each) are noisy.
- **Induced regressions** are deliberate retrains, not natural drift or a provider model update.
- **CI** uses a fake model client, so it cannot judge the quality of a prompt change.

## Future work

- Final evaluation on the held-out test split.
- Slack alerts for regression verdicts.
- Live LLM evaluation in CI with a same-provider baseline.

## Licence

Code: MIT (see `LICENSE`). BANKING77: CC-BY-4.0 by PolyAI.
