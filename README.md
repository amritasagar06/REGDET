![REGDET](docs/banner.png)

# REGDET: catch LLM regressions before they ship

[![ci](https://github.com/amritasagar06/REGDET/actions/workflows/ci.yml/badge.svg)](https://github.com/amritasagar06/REGDET/actions/workflows/ci.yml)

**Live demo:** https://regdet-amrita.streamlit.app/
(saved evaluation results, read-only; may need a few seconds to wake)

A changed prompt or model can make an AI feature worse without any error being raised, and a
single accuracy number can hide which cases broke. REGDET runs the old and new versions on the
same labelled examples, measures the difference, and reports whether it is a real drop, noise,
or an invalid measurement (for example a provider outage).

The task is classifying banking customer messages into 77 intents (BANKING77).

**Stack:** Python 3.11, scikit-learn, pydantic, numpy/scipy, pandas, Streamlit, pytest, mypy, ruff, GitHub Actions, Docker.

In CI, a **replay gate** re-scores recorded model responses offline, so a prompt or model change
cannot merge until it has been evaluated against an approved baseline. No API key is needed in CI.

## What is implemented

| Part | What it does |
|---|---|
| Classifiers | LLM (any OpenAI-compatible API) and a TF-IDF + logistic regression baseline, both producing one shared prediction record |
| Evaluation | Accuracy, macro/weighted precision, recall and F1, per-intent metrics, confusion matrix |
| Regression detector | Paired macro-F1 delta with bootstrap CI and McNemar test; invalid output and provider outages are judged separately |
| Replay gate | Records real model responses once and replays them offline in CI; blocks unevaluated prompt or model changes |
| Run manifest | `gate approve` records commit, model, prompt hash, data hash and settings next to the baseline |
| Operations | Latency, tokens, estimated cost, call and cost limits, resumable LLM runs, retry warnings in the log |
| Delivery | Streamlit dashboard, GitHub Actions, non-root Docker image |
| Quality gates | `ruff`, `mypy`, secret scan, `pip-audit`, tests with an 85% coverage floor |
| Experiments | Prompt variants run through the same gate without touching the baseline; offline power and false-alarm study of the detector |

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
    D[BANKING77 splits<br/>pinned revision] --> L[LLM classifier]
    D --> T[TF-IDF baseline]
    L --> R0[(Recorded responses<br/>gate/recordings.jsonl)]
    R0 --> RP[Replay, no key]
    RP --> P[Shared prediction record]
    T --> P
    P --> E[Evaluator]
    P --> R[Regression detector]
    B[(Approved baseline<br/>gate/baseline.json)] --> R
    R --> G{Exit code<br/>blocks the PR}
    E --> F[(JSON reports)]
    R --> F
    F --> S[Streamlit dashboard]
```

## Quick start

Python 3.11 (CI and Docker). No API key is needed for these steps.

```bash
git clone https://github.com/amritasagar06/REGDET
cd REGDET
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install --no-deps -e .
python -m pytest -q -m "not network"
ruff check .
mypy

# the regression gate on the committed recordings (offline)
python -m regdet.gate check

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

## The regression gate

Calling a paid model in CI is costly, slow and unsafe on forked pull requests. Instead the gate
**records real responses once and replays them offline**. The replay key is a SHA-256 of the whole
request (model, rendered messages, temperature, max tokens, response format), so changing the
prompt, label list, delimiter code, model or input misses the recording.

```bash
python -m regdet.gate check      # what CI runs: replay, compare with the approved baseline
python -m regdet.gate record     # call the real model for requests with no recording (needs a key)
python -m regdet.gate seed FILE  # reuse responses from an export_predictions checkpoint
python -m regdet.gate approve    # accept the replayed result as the baseline; writes a manifest
```

| Exit code | Meaning |
|---|---|
| 0 | PASS or WARNING |
| 1 | FAILED |
| 2 | Pairing or usage error (for example the evaluation data changed) |
| 3 | INCONCLUSIVE |
| 4 | Recording stopped early (quota or outage); re-run to resume |
| 5 | **Evaluation required**: no recording for this prompt, model or settings, or no baseline |

Workflow for a prompt change: edit the prompt, run `record`, run `check`, and if the result is
acceptable run `approve` and commit the new recordings, baseline and manifest in the same pull
request. The gate model and settings live in `gate/config.json`; `REGDET_MODEL` does not change what
the gate records, and a test fails if the gate model differs from the classifier default.

Design decisions:

- CI reads the **baseline from the target branch**, so a pull request cannot approve its own lower score.
- Outages are **never recorded**. A cache miss raises a `BaseException`, so the classifier cannot
  swallow it as an API error.
- Recordings and baseline are committed files. The pull request workflow has no secrets; the
  `live-eval` workflow is manual and uploads recordings as an artifact for review.

Evidence: a pull request that appended "Always answer with the first label." to the prompt was
blocked on GitHub by the required `eval` check (exit code 5, "evaluation required").

Limits: recordings could be hand-edited, so review them in pull requests. Replay shows the model's
behaviour at recording time, not later provider changes; that needs scheduled live runs, which are
not built. Changing the dev data or subset changes the fingerprint and needs a new approved baseline.

## Prompt experiments

Three prompt variants live in `prompts/experiments/`. All keep the same safety rules and JSON
output format as the approved prompt:

| Variant | Change |
|---|---|
| `short.txt` | Shorter instructions |
| `descriptions.txt` | Adds hints for 13 easily confused intents, **written after looking at the dev errors, so any result is dev-tuned** |
| `fewshot.txt` | Adds 13 worked examples taken from the training split only |

Each variant is recorded to its own file and judged against the approved baseline. The approved
baseline and `gate/recordings.jsonl` are never modified by experiments:

```bash
python -m regdet.gate record --prompt prompts/experiments/descriptions.txt --recordings reports/experiments/rec.jsonl
python -m regdet.gate check  --prompt prompts/experiments/descriptions.txt --recordings reports/experiments/rec.jsonl --out reports/experiments
python scripts/summarize_experiments.py          # tables for docs/case-study.md
```

Open the results in the dashboard with `REGDET_REPORTS_DIR=reports/experiments streamlit run dashboard/app.py`.
`docs/case-study.md` holds the expectations that were written before any variant was run.

## Docker

```bash
docker build -t regdet .
docker run --rm regdet    # offline pass/fail check
docker run --rm regdet python -m regdet.gate check   # the replay gate inside the image
docker run --rm -p 8501:8501 -v "${PWD}/reports:/app/reports" regdet streamlit run dashboard/app.py --server.address 0.0.0.0
```

Open http://localhost:8501. If that port is taken, use `-p 8502:8501` and open port 8502.

## CI

One workflow (`ci.yml`), three jobs, all required on `main`. None makes paid API calls or needs a key.

| Job | Steps |
|---|---|
| `test` | `ruff`, `mypy`, secret scan over the full history, `pip-audit`, tests with an 85% coverage floor (91% measured at the time of writing, 186 offline tests) |
| `eval` | detector self-check on a fixed 385-example dev subset (unchanged passes, degraded fails), then the replay gate against the target branch's baseline |
| `docker` | build, run, run the gate inside the image, check the container is not root |

`live-eval.yml` is manual (`workflow_dispatch`) and the only workflow that uses the `OPENAI_API_KEY` secret.

## Dataset

[PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77) by PolyAI, licensed CC-BY-4.0
(Casanueva et al., 2020, *Efficient Intent Detection with Dual Sentence Encoders*).

- The original train split (10,003) is split 80/20 into train (8,002) and dev (2,001), stratified, seed 42.
- The original test split (3,080) is untouched and reserved for final evaluation. Never tune against it.
- Pinned to Hugging Face dataset revision `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6` (`scripts/dataset_revision.txt`);
  re-preparing reproduced identical file hashes.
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

Dev and test results are kept apart. Everything below is **dev split** unless stated. Nothing was tuned on the test split.

### TF-IDF baseline (full dev set, n=2,001)

| Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|
| 0.8771 | 0.8719 | 0.8773 |

### Held-out test split

Each system was evaluated once, with its configuration frozen before looking. The LLM was scored on a
fixed stratified subset (5 per intent, seed 42, 385 examples) with the approved prompt `788bfd5e`.

| Rows | n | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|---|
| All test rows | 3,080 | 0.8860 | 0.8864 | 0.8864 |
| Excluding texts also in train | 3,075 | 0.8859 | 0.8861 | 0.8862 |

| System | Test rows | n | Accuracy | Macro-F1 | Invalid output |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | all | 3,080 | 0.8860 | 0.8864 | 0 |
| TF-IDF + logistic regression | same subset as the LLM | 385 | 0.9039 | 0.9027 | 0 |
| LLM (`openai/gpt-oss-20b`) | fixed subset | 385 | 0.8156 | 0.8176 | 15 (3.9%) |

Reproduce: `scripts/evaluate_test_split.py` (`--subset 5` for the 385-example row) and
`scripts/evaluate_test_llm.py`. The LLM's test score (macro-F1 0.8176) is close to its dev-subset
score (0.8128), so the dev result was not a lucky draw. The cheap baseline beats the LLM on both
subsets, and the gap on the test subset (0.085 macro-F1) is larger than on dev (0.026). That
test-subset gap is a point difference; no paired confidence interval was computed for it.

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

### Detector power and false alarms (offline study)

`scripts/power_study.py` takes the real TF-IDF dev predictions (all 2,001 examples), samples n of
them at random, flips a share of the correct predictions to wrong ones (plus 1% symmetric noise so
that unchanged systems are not identical), and runs the real detector. 200 trials per cell, 500
bootstrap resamples per comparison (the detector default is 2,000). Cells show the share of trials
**flagged (WARNING or FAILED) / FAILED**. Raw numbers and intervals: `reports/power_study.json`;
chart: `docs/power_study.png`.

| Injected drop | n=200 | n=385 | n=1000 | n=2001 |
|---|---|---|---|---|
| 0% (false alarms) | 8.0% / 0.0% | 1.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| 1% | 46.5% / 0.0% | 57.0% / 0.0% | 59.5% / 0.0% | 63.0% / 0.0% |
| 2% | 89.5% / 2.0% | 98.0% / 6.5% | 100.0% / 0.0% | 100.0% / 0.0% |
| 3% | 99.5% / 34.5% | 100.0% / 71.5% | 100.0% / 72.5% | 100.0% / 76.0% |
| 5% | 100.0% / 99.0% | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| 10% | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |

![Detector power and false-alarm rates by sample size](docs/power_study.png)

What it shows:

- **False alarms:** with 1% symmetric noise, 8% of trials at n=200 were flagged (all WARNING, none
  FAILED); 1% at n=385; none at n=1,000 or n=2,001 (0 of 200 each, so the true rate is below about 2%).
- **Sensitivity:** a 1-point drop is flagged in 47% to 63% of trials; a 2-point drop in at least 89%,
  but it is almost never FAILED; a 3-point drop is FAILED in 35% (n=200) to 76% (n=2,001) of trials;
  5 points or more is FAILED in at least 99%.
- **Why FAILED is rare below 3 points:** FAILED needs a macro-F1 drop of at least 0.03 by design.
  Smaller drops are reported as WARNING.

Limits: these are artificial flips of one system's predictions, random rather than stratified
samples, and the thresholds are chosen, not calibrated. It says nothing about every kind of real regression.

### TF-IDF vs LLM (dev subset, n=385)
`openai/gpt-oss-20b` (Groq), prompt `788bfd5e`: macro-F1 0.8128 vs 0.8385 for TF-IDF
(Δ -0.026, 95% CI [-0.076, +0.021]); status WARNING, not significant. 4.4% of LLM calls
returned unusable JSON. Accuracy was 0.8052 vs 0.8390. Settings: temperature 0, JSON mode on.
The LLM loses to the cheap baseline here; the difference is not statistically significant.
Re-scored under the current rules the verdict is still WARNING (macro-F1 drop 0.026, invalid
output up 4.4 points), and the committed recordings reproduce exactly these numbers through the gate.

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

## Project layout

```
regdet/
  gate.py replay.py          record once, replay offline, gate check/approve
  records.py                 shared prediction record
  manifest.py                what produced a baseline
  subset.py taxonomy.py io.py models.py ops.py dashboard_data.py
  evaluation/                metrics.py regression.py simulation.py eval_report.py
  systems/                   llm_classifier.py tfidf_baseline.py
scripts/                     dataset prep, TF-IDF run, LLM export, test-split runs, validation, power study, experiment summary, secret scan
gate/                        config.json recordings.jsonl baseline.json manifest_baseline.json
prompts/ (+ experiments/) dashboard/ tests/ data/banking77/ reports/ docs/
.github/workflows/           ci.yml live-eval.yml
```

## How good are these results?

Two different questions, answered separately.

**As a detector (the point of the project): good evidence, with limits.** On simulated candidates it
raised no alarm on unchanged systems (A/A), flagged a 1-point drop as WARNING in 17 of 20 runs and a
5-point or larger drop as FAILED in 20 of 20. The offline power study quantifies the same thing
(false alarms 0% to 8%, depending on sample size). The limits: the thresholds are chosen, not
calibrated; most evidence uses artificial degradations or retrained TF-IDF variants; and a *real* LLM
prompt regression, recorded end to end with the real model, has not been demonstrated yet. What has
been demonstrated on GitHub is that an unevaluated prompt change is blocked.

**As a classifier (a means, not the goal): not competitive.** The zero-shot `openai/gpt-oss-20b`
scored macro-F1 0.8128 on the dev subset and 0.8176 on a test subset, below a TF-IDF model on both
(0.8385 and 0.9027). It also returned unusable output on about 4% of calls. This says one free-tier
model with one prompt does worse than a trained linear model on this task. It does not say LLMs are
worse in general; fine-tuned models are generally reported to score higher on BANKING77 than either system here.

**Read the dev comparison with care.** Its WARNING rests on 385 examples, and the 95% interval for
the macro-F1 change (about -0.076 to +0.021) includes zero, so by itself it is not proof of a loss.

## What went wrong, and what was fixed

| Problem found | Fix |
|---|---|
| Unusable LLM output was counted as a provider outage, so a model returning 60% garbage was INCONCLUSIVE | Each prediction records why it failed; a sharp rise in invalid output now FAILS and outages stay INCONCLUSIVE |
| CI could pass a broken prompt because it never saw the prompt or model | Replay gate: recorded responses keyed by a hash of the whole request; an unevaluated change exits with "evaluation required" and blocks the merge |
| The public dashboard showed "No saved reports" because the evidence was not committed | The prediction and regression reports are committed; the dashboard reads only those |
| Visitors could type a server folder path into the dashboard | The reports folder is fixed on the server; sections fail with a message instead of a traceback |
| Failure types were guessed from error text | A shared prediction record carries a recorded status |
| Dependencies had known advisories (`datasets`, `fsspec`); the dataset version was not pinned | Upgraded; `pip-audit` runs in CI; dataset pinned to a fixed revision and the split hashes were reproduced |
| The test split had never been scored | Scored once per system, with the configuration frozen first |
| Old pipeline code, an unused Slack module and a missing licence | Removed; packaged as an installable project; MIT licence added |
| A first power-study run reused the same 385 examples for every sample size, which showed up as identical results across sizes | Script now builds the full 2,001-example baseline and refuses sizes the data cannot support |

## Lessons learned

- **A dashboard does not stop a regression; a gate wired into CI does.** Showing two scores is not
  the same as blocking a bad change.
- **Separate "the model answered badly" from "the system was down".** One is a quality signal, the
  other is an invalid measurement. Treating them alike hid a real failure.
- **Always keep a cheap baseline.** The simple TF-IDF model beat the LLM here; without it that
  would have gone unnoticed.
- **Small samples mean wide intervals.** A WARNING on 385 examples is a lead, not a verdict.
- **Say which thresholds are chosen rather than calibrated,** then measure what they catch.
- **Evaluate the test split once.** Repeated looks turn it into development data.
- **Make long runs resumable and throttled.** Rate-limit retries consumed a free-tier daily quota;
  recording responses and resuming made the held-out run possible.
- **Be suspicious of identical results across conditions.** That is how the power-study data bug
  was found.
- **Report results that disappoint.** The README keeps the LLM losing to the baseline.

## Limitations

- **Dataset scope:** one English, single-domain benchmark of short messages. Results may not
  carry over to other tasks.
- **Model variability:** output is not exactly repeatable at `temperature=0`, and the
  unusable-JSON rate changes between identical runs.
- **Provider dependency:** one provider and one model. Groq's free-tier limits restrict run size.
- **Cost figures** are estimates from `config/pricing.json` (see its `as_of` date).
- **Statistics:** thresholds are not calibrated. The power study uses artificial flips and random samples. The 385-example LLM comparisons have wide
  intervals, and per-intent results (5 examples each) are noisy.
- **Induced regressions** are deliberate retrains, not natural drift or a provider model update.
- **CI** judges a prompt change only through committed recordings. It cannot see a provider
  silently changing a model, and recordings are reviewed by humans, not verified.
- **One model and one prompt** are recorded in the gate. The LLM test score uses a 385-example subset, not the full test split.
- **Result files** from `export_predictions.py` and `eval_report` still use their older shapes;
  the gate and the TF-IDF baseline share the new record.

## Future work

- Run the prompt variants and publish the case study (the experiments and expectations are in place).
- Scheduled live evaluation to catch silent provider changes.
- Run history and trends.
- Slack alerts for regression verdicts.

## Licence

Code: MIT (see `LICENSE`). BANKING77: CC-BY-4.0 by PolyAI.
