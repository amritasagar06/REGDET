"""REGDET dashboard. Shows saved reports only: every number comes from a file, nothing is hard-coded.

    streamlit run dashboard/app.py
    REGDET_REPORTS_DIR=other/folder streamlit run dashboard/app.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import pandas as pd
import streamlit as st

from regdet.dashboard_data import (
    RunView,
    ScanResult,
    aa_rows,
    compare_story,
    detector_rows,
    detector_settings,
    detector_summary,
    explain_decision,
    match_run,
    real_regression_rows,
    reports_signature,
    run_story,
    scan_reports,
    top_confusions,
)

st.set_page_config(page_title="REGDET dashboard", layout="wide")

DEFAULT_DIR = os.environ.get("REGDET_REPORTS_DIR", "reports")
COMMANDS = """python scripts/prepare_banking77.py
python scripts/run_tfidf_baseline.py
python scripts/export_predictions.py --limit 10
python scripts/regdet_compare.py --baseline reports/predictions/tfidf_dev.json --candidate reports/predictions/llm_dev.json"""

BLUE, GREY, AMBER, RED = "#1f6feb", "#8c959f", "#d4a017", "#cf222e"


# ----------------------------- formatting helpers ----------------------------- #
def f4(x) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def pct(x) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def ms(x) -> str:
    return "n/a" if x is None else f"{x:,.0f} ms"


def money(x) -> str:
    return "n/a" if x is None else f"${x:,.4f}"


def num(x) -> str:
    return "n/a" if x is None else f"{x:,}"


def table(rows: list[dict], columns: list[str] | None = None, config: dict | None = None) -> None:
    st.dataframe(pd.DataFrame(rows, columns=columns), hide_index=True, column_config=config or {})


def bullets(lines: list[str]) -> str:
    return "\n".join(f"- {line}" for line in lines)


@st.cache_data(show_spinner=False)
def load_scan(reports_dir: str, signature: tuple) -> ScanResult:
    # `signature` is unused in the body on purpose: a changed value forces a fresh scan.
    return scan_reports(reports_dir)


# ----------------------------- sidebar + empty states ----------------------------- #
st.sidebar.title("REGDET")
st.sidebar.caption("Regression detection for LLM features. New here? Start with the **Overview** tab.")
reports_dir = st.sidebar.text_input("Reports folder", value=DEFAULT_DIR, key="reports_dir",
                                    help="The folder the dashboard reads. It never writes anything.")
if st.sidebar.button("Reload files"):
    st.cache_data.clear()
    st.rerun()

st.title("REGDET: did my change make the LLM worse?")
st.caption("Compares a candidate system with a baseline on the same labelled examples and says whether "
           "the difference is a real regression or just noise.")

if not Path(reports_dir).is_dir():
    st.error(f"The folder `{reports_dir}` does not exist. Check the path in the sidebar.")
    st.stop()

scan = load_scan(reports_dir, reports_signature(reports_dir))

if scan.problems:
    with st.sidebar.expander(f"{len(scan.problems)} file(s) could not be read"):
        for problem in scan.problems:
            st.write(problem)

if not scan.runs and not scan.regressions:
    st.info(f"No saved reports found in `{reports_dir}`. Create some, then press Reload files:")
    st.code(COMMANDS, language="powershell")
    st.stop()

SETTINGS, SETTINGS_SAVED = detector_settings(scan.regressions)


# ----------------------------- explanations ----------------------------- #
def metric_help(key: str, k: int) -> str:
    return {
        "macro_f1": f"The headline score. F1 is calculated for each of the {k} intents, then averaged with "
                    f"every intent counting equally, so a weak rare intent cannot hide. "
                    f"F1 = 2 x precision x recall / (precision + recall). 1.0 is perfect.",
        "accuracy": "Correct answers divided by ALL examples. Examples with no valid answer count as wrong.",
        "weighted_f1": "Like macro-F1, but each intent is weighted by how many examples it has, so common "
                       "intents matter more.",
        "failed": "Examples where the system returned nothing usable (invalid output or provider error). "
                  "They count as wrong in every metric.",
    }[key]


def render_glossary() -> None:
    st.markdown("""
| Term | Plain meaning | How it is calculated |
|---|---|---|
| **Intent** | The category a customer message belongs to (BANKING77 has 77, e.g. `card_arrival`). | Fixed list of labels. |
| **Accuracy** | How often the system picked the right intent. | correct / all examples |
| **Precision** (per intent) | When the system says "this is X", how often is it right? | true X predicted as X / everything predicted as X |
| **Recall** (per intent) | Of all real X messages, how many did the system find? | true X predicted as X / all real X |
| **F1** (per intent) | One score balancing precision and recall. Low if either is low. | 2 x precision x recall / (precision + recall) |
| **Macro-F1** | Average F1 over all intents, every intent counting equally. **The primary metric.** | mean of the per-intent F1 values |
| **Weighted-F1** | Same, but intents with more examples count more. | sum of F1 x examples / total examples |
| **Support** | How many examples an intent has in the evaluation set. | count |
| **No valid answer** | The system returned nothing usable (broken JSON, unknown label, API failure). | counted as **wrong**, never silently dropped |
| **Confusion matrix** | Which intents get mistaken for which. | counts of (true intent, predicted intent) pairs |
| **Paired comparison** | Both systems answer the same examples, so differences are compared example by example. | matching example IDs |
| **Confidence interval** | The range the *true* macro-F1 change plausibly lies in. | resample the examples with replacement many times, recompute the change each time, take the middle 95% |
| **McNemar p-value** | Backup test: are the cases one system gets right and the other wrong lopsided? | exact binomial test on those cases |
| **Latency p50 / p95** | Typical response time (median) and slow-tail response time. | half / 95% of calls were faster |
| **Tokens** | The units LLMs read and write; they drive cost. | prompt tokens = text sent; completion tokens = text generated |
""")
    st.markdown("**Tiny worked example (made-up numbers).** The system predicts `card_arrival` 10 times and 8 are "
                "right, so precision = 0.80. There are 16 real `card_arrival` messages and it found 8, so "
                "recall = 0.50. F1 = 2 x 0.80 x 0.50 / (0.80 + 0.50) = **0.62**. It is lower than the "
                "average of the two because F1 punishes whichever one is weaker.")


def render_verdict_table() -> None:
    s = SETTINGS
    source = "the saved comparison results" if SETTINGS_SAVED else "the detector's default settings"
    st.markdown(f"""
| Verdict | When it is given |
|---|---|
| **PASS** | Macro-F1 did not drop by {s['warn_delta']} or more. |
| **WARNING** | It dropped by {s['warn_delta']} or more, but either the drop is under {s['fail_delta']} or the {s['confidence']:.0%} interval includes 0 (so it could be noise). |
| **FAILED** | It dropped by {s['fail_delta']} or more **and** the whole {s['confidence']:.0%} interval is below 0 (a clear, real drop). |
| **INCONCLUSIVE** | Fewer than {s['min_examples']} paired examples, or more than {s['max_failure_rate']:.0%} of answers unusable in either system. No verdict is claimed because the measurement cannot be trusted. |
""")
    st.caption(f"Thresholds come from {source}. The interval uses {s['n_bootstrap']} resamples.")


def render_overview() -> None:
    st.subheader("What problem does this solve?")
    st.write("When you change a prompt or swap a model, an LLM feature can quietly get worse. REGDET runs the "
             "same labelled examples through a **baseline** and a **candidate** system, compares them example "
             "by example, and gives a verdict that separates a real regression from random noise.")
    st.subheader("How it works")
    st.markdown("""
1. **Data.** BANKING77: short banking customer messages, each labelled with one of 77 intents. The test split is never touched; evaluation uses the development split.
2. **Systems.** A TF-IDF + logistic regression model (cheap, local) and an LLM classifier. Both produce one label per message through the same format.
3. **Scoring.** Accuracy, precision, recall, F1, macro-F1 and a confusion matrix. Unusable LLM answers count as wrong and are tracked separately.
4. **Paired comparison.** Same examples, same order. The change in macro-F1 comes with a bootstrap confidence interval so noise is not mistaken for a regression.
5. **Verdict.** PASS, WARNING, FAILED or INCONCLUSIVE, with the reason written out. Latency, tokens and estimated cost are recorded for every LLM run.
""")
    st.subheader("The four verdicts")
    render_verdict_table()
    with st.expander("Glossary: every metric on this dashboard"):
        render_glossary()
    with st.expander("How the detector was tested (see the Validation tab)"):
        st.markdown("""
- **Unchanged system must PASS.** Comparing a system with itself, or with a tiny amount of noise, must not raise an alarm.
- **Degraded system must be flagged.** Predictions were deliberately damaged by known amounts and the detector had to notice.
- **Real regressions.** The baseline was genuinely retrained with a worse setup (less data, label noise, heavy regularisation) and the detector had to notice.
- **Run-to-run noise.** The same LLM prompt was run twice to measure how much the score moves by itself.
""")
    with st.expander("Likely interview questions and short answers"):
        s = SETTINGS
        st.markdown(f"""
**Why macro-F1 and not accuracy?** Accuracy lets common intents dominate and can hide a rare intent that is completely broken. Macro-F1 gives each of the 77 intents equal weight.

**Why count invalid LLM outputs as wrong instead of dropping them?** Dropping them would make a flaky model look better. They are also tracked separately, so an outage is reported as INCONCLUSIVE rather than as a model regression.

**Why a confidence interval?** One drop can be noise. The LLM is not perfectly repeatable (see the run-to-run noise on the Validation tab). The paired bootstrap resamples the examples {s['n_bootstrap']} times to show the plausible range of the true change. FAILED needs a drop of at least {s['fail_delta']} **and** an interval entirely below 0.

**What does INCONCLUSIVE mean?** The measurement cannot be trusted: fewer than {s['min_examples']} paired examples, or more than {s['max_failure_rate']:.0%} unusable answers. The tool refuses to claim either a pass or a regression.

**Why a TF-IDF baseline?** It shows whether the LLM adds value over a cheap, fast model, so the project is a comparison rather than a demo.

**How do you control cost?** Latency percentiles, token counts and an estimated cost are recorded per run, with a call limit and a cost budget. Cost is an estimate from a configured price list, not a bill.

**What are the limits?** With few examples per intent, per-intent scores are noisy (check the support column). Results describe the evaluation set only, and the cost figures are estimates.
""")
    st.caption(f"This folder currently holds {len(scan.runs)} run(s) and {len(scan.regressions)} comparison(s).")


def render_operations(ops: dict | None, empty_message: str) -> None:
    if ops is None:
        st.caption(empty_message)
        return
    lat, tok, req, cost = (ops.get("latency_ms") or {}, ops.get("tokens") or {}, ops.get("requests") or {},
                           ops.get("cost"))
    st.caption("How fast, how big and how expensive the LLM calls were. Only LLM runs record this.")
    c = st.columns(4)
    c[0].metric("Latency p50", ms(lat.get("p50")),
                help="Median response time: half of the calls were faster than this.")
    c[1].metric("Latency p95", ms(lat.get("p95")),
                help="Slow-tail response time: 95% of calls were faster than this.")
    c[2].metric("Prompt tokens", num(tok.get("prompt_total")),
                help="Tokens sent to the model: instructions, the list of intents and the customer message.")
    c[3].metric("Completion tokens", num(tok.get("completion_total")),
                help="Tokens the model generated (for reasoning models this can include hidden reasoning).")
    c = st.columns(4)
    if cost:
        c[0].metric("Estimated cost", money(cost.get("estimated_total_usd")),
                    help="Tokens x the configured price per million tokens. An estimate, not a bill.")
        c[1].metric("Estimated cost per 100 examples", money(cost.get("estimated_per_100_examples_usd")))
    else:
        c[0].metric("Estimated cost", "not recorded",
                    help="This run was saved before cost tracking existed. Re-run the export to add it.")
    c[2].metric("Retries", num(req.get("retries")),
                help="Extra attempts after a temporary failure such as a rate limit or timeout.")
    c[3].metric("Calls without token data", num(tok.get("calls_missing_usage")),
                help="Calls where the provider reported no token counts; they are left out of cost.")
    table([{"Outcome": k.replace("_", " "), "Examples": req.get(k)}
           for k in ("total", "ok", "invalid_output", "api_error", "empty_input")])
    st.caption("ok = a valid intent came back · invalid output = the model answered but not with a usable "
               "intent · api error = the provider failed after retries · empty input = nothing to classify.")
    if ops.get("legacy"):
        st.caption("Saved before cost tracking was added: latency and token totals only. "
                   "Re-run `python scripts/export_predictions.py` (no new API calls are made when every "
                   "example is already done) to refresh it.")
    if cost:
        pricing = cost.get("pricing") or {}
        text = "Cost is an estimate"
        if pricing:
            text += (f" at {pricing.get('input_usd_per_1m')} / {pricing.get('output_usd_per_1m')} USD per 1M "
                     f"input / output tokens (pricing as of {pricing.get('as_of')})")
        if cost.get("partial"):
            text += "; partial, because some calls returned no token counts"
        st.caption(text + ".")
    if lat.get("basis"):
        st.caption(f"Latency basis: {lat['basis']}.")


def render_confusions(run: RunView) -> None:
    st.caption("Each row reads: when the true intent was X, the system answered Y this many times. "
               "Pairs of similar intents usually dominate this list.")
    pairs = top_confusions(run, 15)
    if not pairs:
        st.success("No misclassifications in this run.")
        return
    table([{"true intent": r["true_intent"], "predicted as": r["predicted_intent"], "count": r["count"],
            "% of true intent": None if r["share_of_true_intent"] is None
            else round(100 * r["share_of_true_intent"], 1)} for r in pairs],
          config={"% of true intent": st.column_config.NumberColumn(
              "% of true intent", help="Share of that intent's examples that went to the wrong intent.")})
    with st.expander("Confusion heatmap (misclassifications only)"):
        cells = pd.DataFrame(
            [{"true intent": run.labels[i], "predicted intent": run.labels[j], "count": v}
             for i, row in enumerate(run.matrix) for j, v in enumerate(row) if v and i != j])
        st.caption("Rows = true intent, columns = what the system answered. Darker = more mistakes. "
                   "Correct answers (the diagonal) are left out so the mistakes stand out.")
        st.altair_chart(
            alt.Chart(cells).mark_rect().encode(
                x=alt.X("predicted intent:N", sort=run.labels, axis=alt.Axis(labelFontSize=7)),
                y=alt.Y("true intent:N", sort=run.labels, axis=alt.Axis(labelFontSize=7)),
                color=alt.Color("count:Q", scale=alt.Scale(scheme="oranges")),
                tooltip=["true intent", "predicted intent", "count"],
            ).properties(height=620, width="container"))
    worst = sorted((c for c in run.per_class if c["support"] > 0), key=lambda c: c["f1"])
    pick = st.selectbox("Inspect one intent: what did the system answer for it?", [c["label"] for c in worst],
                        key=f"inspect_{run.key}")
    i = run.labels.index(pick)
    rows = [{"system answered": run.labels[j], "count": v} for j, v in enumerate(run.matrix[i]) if v]
    if run.unanswered_per_class[i]:
        rows.append({"system answered": "(no valid answer)", "count": run.unanswered_per_class[i]})
    rows.sort(key=lambda r: -r["count"])
    table(rows)


def render_run(run: RunView) -> None:
    st.subheader(run.run_id)
    for note in run.notes:
        st.warning(note)
    story = run_story(run)
    if story:
        st.markdown("**In plain English**")
        st.info(bullets(story))

    agg, counts = run.aggregate, run.counts
    total = counts.get("total") or 0
    c = st.columns(4)
    c[0].metric("Macro-F1", f4(agg.get("macro_f1")), help=metric_help("macro_f1", run.n_labels))
    c[1].metric("Accuracy", f4(agg.get("accuracy")), help=metric_help("accuracy", run.n_labels))
    c[2].metric("Weighted-F1", f4(agg.get("weighted_f1")), help=metric_help("weighted_f1", run.n_labels))
    c[3].metric("No valid answer", f"{counts.get('failed', 0)} of {total}",
                help=metric_help("failed", run.n_labels))

    left, right = st.columns(2)
    with left:
        st.markdown("**What was evaluated**")
        rows = [("Model", run.model), ("Prompt / system version", run.prompt_version),
                ("Provider", run.provider), ("Split", run.split),
                (f"Time ({run.timestamp_basis})", run.timestamp), ("Dataset hash", run.dataset_hash),
                ("Example-set fingerprint", run.set_fingerprint),
                ("Intent list fingerprint", (run.taxonomy_fingerprint or "")[:16] or None),
                ("Number of intents", str(run.n_labels)), ("Source file", f"{run.key} ({run.kind})")]
        table([{"Field": k, "Value": v} for k, v in rows if v])
        st.caption("Fingerprints are short hashes of the data: if two runs show the same one, they were scored "
                   "on exactly the same examples.")
    with right:
        st.markdown("**More numbers**")
        table([
            {"Metric": "Examples", "Value": num(total)},
            {"Metric": "Answered", "Value": num(counts.get("answered"))},
            {"Metric": "Correct", "Value": num(counts.get("correct"))},
            {"Metric": "Accuracy on answered only", "Value": f4(agg.get("accuracy_answered"))},
            {"Metric": "Macro precision", "Value": f4(agg.get("macro_precision"))},
            {"Metric": "Macro recall", "Value": f4(agg.get("macro_recall"))},
            {"Metric": "Weighted precision", "Value": f4(agg.get("weighted_precision"))},
            {"Metric": "Weighted recall", "Value": f4(agg.get("weighted_recall"))},
        ])
        st.caption("Accuracy on answered only ignores examples with no valid answer, to show quality "
                   "separately from reliability. Macro averages treat every intent equally.")
    with st.expander("What do these metrics mean?"):
        render_glossary()

    st.markdown("### Per-intent metrics")
    st.caption("One row per intent. Hover over a column title for its meaning. Click a title to sort.")
    df = pd.DataFrame(run.per_class)
    cols = [x for x in ("label", "precision", "recall", "f1", "support", "tp", "fp", "fn", "unanswered") if x in df]
    f1_max = st.slider("Show intents with F1 at or below", 0.0, 1.0, 1.0, 0.05, key=f"f1_max_{run.key}",
                       help="Drag left to see only the weakest intents.")
    shown = df[df["f1"] <= f1_max].sort_values("f1")[cols]
    ratio = {"min_value": 0.0, "max_value": 1.0, "format": "%.2f"}
    st.dataframe(shown, hide_index=True, column_config={
        "label": st.column_config.TextColumn("intent", help="The customer-intent category."),
        "precision": st.column_config.ProgressColumn(
            "precision", help="When the system answered this intent, how often was it right?", **ratio),
        "recall": st.column_config.ProgressColumn(
            "recall", help="Of the messages that truly belong to this intent, how many were found?", **ratio),
        "f1": st.column_config.ProgressColumn(
            "f1", help="Balance of precision and recall: 2PR / (P + R).", **ratio),
        "support": st.column_config.NumberColumn("support", help="Evaluation examples whose true intent is this one."),
        "tp": st.column_config.NumberColumn("tp", help="Correct: true intent and answer are both this intent."),
        "fp": st.column_config.NumberColumn("fp", help="False alarm: answered this intent, but it was another."),
        "fn": st.column_config.NumberColumn("fn", help="Miss: true intent was this one, but the system answered "
                                                       "something else or nothing valid."),
        "unanswered": st.column_config.NumberColumn(
            "unanswered", help="Of the misses, how many got no valid answer at all."),
    })
    lowest = df[df["support"] > 0].nsmallest(15, "f1")
    if not lowest.empty:
        st.markdown("**The 15 weakest intents by F1**")
        st.caption("Short or empty bars are intents the system handles badly. Few examples per intent means "
                   "a single mistake moves the score a lot, so treat this as a pointer, not proof.")
        base = alt.Chart(lowest).encode(
            y=alt.Y("label:N", sort="x", title=None, axis=alt.Axis(labelLimit=320)))
        bars = base.mark_bar(color=BLUE).encode(
            x=alt.X("f1:Q", scale=alt.Scale(domain=[0, 1]), title="F1 (higher is better)"),
            tooltip=["label", "precision", "recall", "f1", "support"])
        text = base.mark_text(align="left", dx=4).encode(x="f1:Q", text=alt.Text("f1:Q", format=".2f"))
        st.altair_chart(alt.layer(bars, text).properties(width="container"))

    st.markdown("### Most confused intents")
    render_confusions(run)

    st.markdown("### Latency, tokens and cost")
    render_operations(run.operations, "No latency, token or cost data was saved with this run "
                                      "(scripts/export_predictions.py writes it for LLM runs).")


def delta_chart(reg: dict) -> alt.Chart:
    cfg = {**SETTINGS, **(reg.get("config") or {})}
    lines = [{"x": 0.0, "threshold": "no change", "color": GREY},
             {"x": -cfg["warn_delta"], "threshold": f"warning line (-{cfg['warn_delta']})", "color": AMBER},
             {"x": -cfg["fail_delta"], "threshold": f"failed line (-{cfg['fail_delta']})", "color": RED}]
    xs = [reg["ci_low"], reg["ci_high"], reg["delta_macro_f1"], *(m["x"] for m in lines)]
    scale = alt.Scale(domain=[min(xs) - 0.01, max(xs) + 0.01])
    point = pd.DataFrame([{"change": reg["delta_macro_f1"], "low": reg["ci_low"], "high": reg["ci_high"]}])
    ci = alt.Chart(point).mark_rule(size=4, color=BLUE, opacity=0.55).encode(
        x=alt.X("low:Q", scale=scale, title="Change in macro-F1 (candidate minus baseline). Left = worse."),
        x2="high:Q")
    dot = alt.Chart(point).mark_point(filled=True, size=170, color=BLUE, opacity=1).encode(
        x=alt.X("change:Q", scale=scale), tooltip=["change", "low", "high"])
    rules = alt.Chart(pd.DataFrame(lines)).mark_rule(strokeDash=[5, 4], size=2).encode(
        x=alt.X("x:Q", scale=scale),
        color=alt.Color("threshold:N", scale=alt.Scale(domain=[m["threshold"] for m in lines],
                                                        range=[m["color"] for m in lines]),
                        legend=alt.Legend(title=None, orient="bottom")))
    return alt.layer(rules, ci, dot).properties(height=140, width="container")


STATUS_BOX = {"PASS": st.success, "WARNING": st.warning, "FAILED": st.error, "INCONCLUSIVE": st.info}
MEASURES = {
    "Macro-F1": "Average F1 over all intents. The primary metric.",
    "Accuracy": "Share of examples answered correctly (no valid answer counts as wrong).",
    "Weighted-F1": "Like macro-F1 but common intents count more.",
    "Macro precision": "Average of per-intent precision: how often an answer for an intent is right.",
    "Macro recall": "Average of per-intent recall: how many real examples of an intent are found.",
    "No-valid-answer rate": "Share of examples where the system returned nothing usable.",
}


def render_regression(reg: dict) -> None:
    STATUS_BOX[reg["status"]](f"**{reg['status']}**: {reg['reason']}")
    st.markdown("**Reading the result**")
    st.info(bullets(compare_story(reg)))

    st.markdown("### Why this verdict?")
    st.caption("The detector applies these rules in order and stops at the first one that decides the verdict.")
    walk = explain_decision(reg)
    table(walk["steps"])
    if walk["matches_saved"]:
        st.caption(f"Following the rules gives **{walk['derived_status']}**, the same as the saved result.")
    else:
        st.warning(f"Following the rules with the saved settings gives {walk['derived_status']}, but the saved "
                   f"result says {reg['status']}. The result may have been made with different settings.")

    base = match_run(scan.runs, reg["baseline_run"], reg["dataset_fingerprint"])
    cand = match_run(scan.runs, reg["candidate_run"], reg["dataset_fingerprint"])

    def both(key: str):
        return (base.aggregate.get(key), cand.aggregate.get(key)) if base and cand else (None, None)

    st.markdown("### Side by side")
    rows = [
        {"Metric": "Macro-F1", "Baseline": reg["baseline_macro_f1"], "Candidate": reg["candidate_macro_f1"],
         "Change": reg["delta_macro_f1"]},
        {"Metric": "Accuracy", "Baseline": reg["baseline_accuracy"], "Candidate": reg["candidate_accuracy"],
         "Change": reg["candidate_accuracy"] - reg["baseline_accuracy"]},
    ]
    for label, key in (("Weighted-F1", "weighted_f1"), ("Macro precision", "macro_precision"),
                       ("Macro recall", "macro_recall")):
        b, c = both(key)
        if b is not None and c is not None:
            rows.append({"Metric": label, "Baseline": b, "Candidate": c, "Change": c - b})
    rows.append({"Metric": "No-valid-answer rate", "Baseline": reg["baseline_failure_rate"],
                 "Candidate": reg["candidate_failure_rate"],
                 "Change": reg["candidate_failure_rate"] - reg["baseline_failure_rate"]})
    for r in rows:
        r["What it measures"] = MEASURES[r["Metric"]]
    table(rows, config={"Baseline": st.column_config.NumberColumn(format="%.4f"),
                        "Candidate": st.column_config.NumberColumn(format="%.4f"),
                        "Change": st.column_config.NumberColumn(format="%+.4f")})
    if not (base and cand):
        missing = [name for name, found in (("baseline", base), ("candidate", cand)) if not found]
        st.caption(
            f"Weighted-F1, precision and recall need the prediction file(s) that produced this result. "
            f"Not found: {' and '.join(missing)} (same run name and example-set fingerprint "
            f"`{reg['dataset_fingerprint']}` required, under `predictions/`). "
            f"Re-running `python scripts/export_predictions.py` rebuilds them without new API calls.")

    st.markdown(f"### Is the change real or noise? ({reg.get('confidence', 0.95):.0%} confidence interval)")
    st.altair_chart(delta_chart(reg))
    st.caption(
        "**Dot** = the change measured on these examples. **Blue bar** = the confidence interval: the range the "
        "true change plausibly lies in, found by resampling the examples with replacement "
        f"{SETTINGS['n_bootstrap']} times. **Dashed lines** = the warning and failed thresholds. "
        "If the bar crosses the grey line (0), the data cannot rule out that nothing changed. "
        "To be FAILED, the whole bar must sit left of 0 and the dot beyond the red line.")
    st.caption(f"{reg['n_examples']} paired examples · interval [{reg['ci_low']:+.4f}, {reg['ci_high']:+.4f}] · "
               f"McNemar p = {reg['mcnemar_p']:.4g} (a backup test on cases one system gets right and the "
               f"other wrong; small p suggests a real difference) · example-set fingerprint "
               f"{reg['dataset_fingerprint']}")

    st.markdown("### Intents with a notable F1 drop")
    st.caption(f"Intents whose F1 fell by at least {SETTINGS['per_class_drop']} and that have at least "
               f"{SETTINGS['per_class_min_support']} examples. With so few examples, one flipped answer moves "
               f"an intent's F1 a lot: use this list to know where to look, not as proof.")
    if reg["per_class_regressions"]:
        table(reg["per_class_regressions"], ["label", "baseline_f1", "candidate_f1", "delta", "support"], {
            "label": st.column_config.TextColumn("intent"),
            "baseline_f1": st.column_config.NumberColumn("baseline F1", format="%.2f"),
            "candidate_f1": st.column_config.NumberColumn("candidate F1", format="%.2f"),
            "delta": st.column_config.NumberColumn("change", format="%+.2f"),
            "support": st.column_config.NumberColumn("examples"),
        })
    else:
        st.caption("None above the configured threshold.")

    st.markdown("### Candidate: latency, tokens and cost")
    render_operations(cand.operations if cand else None,
                      "No operations summary is linked to this result's candidate run.")


def render_validation() -> None:
    val = scan.validation
    if not val:
        st.info("No validation evidence found. It is produced by `scripts/validate_detector.py`, "
                "`scripts/real_regressions.py` and `scripts/aa_llm_noise.py`.")
        return
    st.write("A regression detector is only useful if it stays quiet when nothing changed and speaks up when "
             "something did. These experiments test exactly that.")
    f4col = st.column_config.NumberColumn(format="%.4f")
    signed = st.column_config.NumberColumn(format="%+.4f")
    if "detector" in val:
        d = val["detector"]
        st.markdown("### 1. Controlled tests: does the detector flag known damage?")
        if d.get("synthetic"):
            st.warning("This file comes from a synthetic dry run, not a real result.")
        st.caption(f"Starting from the saved predictions of `{d.get('base_run')}`, each scenario was repeated "
                   f"{d.get('n_seeds')} times with different random seeds. **A/A** rows change nothing or add "
                   "tiny noise, so they should be PASS. **Degrade** rows flip a known share of correct answers "
                   "to wrong ones, so they should be flagged. **Targeted** breaks specific intents.")
        s = detector_summary(d)
        c = st.columns(3)
        c[0].metric("False alarms on unchanged systems", f"{s['false_alarms']} of {s['unchanged_runs']}",
                    help="A/A runs that were flagged WARNING or FAILED. Should be zero.")
        c[1].metric("Damaged systems flagged", f"{s['flagged']} of {s['changed_runs']}",
                    help="Degraded runs rated WARNING or FAILED.")
        c[2].metric("Rated FAILED", f"{s['failed']} of {s['changed_runs']}",
                    help="Degraded runs rated FAILED (the strongest verdict).")
        table(detector_rows(d), config={
            "Mean ΔF1": st.column_config.NumberColumn("Mean ΔF1", format="%+.4f",
                                                      help="Average change in macro-F1 across the runs."),
            "Worst ΔF1": st.column_config.NumberColumn("Worst ΔF1", format="%+.4f",
                                                       help="Largest drop seen in any run."),
            "Flagged (%)": st.column_config.NumberColumn("Flagged (%)", format="%d",
                                                         help="Share of runs rated WARNING or FAILED."),
        })
        st.caption("The count columns say how many of the runs got each verdict. Small damage (about 1%) can be "
                   "within noise, so it is flagged as a WARNING only some of the time. That is the intended "
                   "behaviour, not a miss.")
    if "real" in val:
        d = val["real"]
        st.markdown("### 2. Real retrained models: does it notice genuine regressions?")
        st.caption(f"Instead of editing predictions, the baseline (`{d.get('baseline')}`, "
                   f"{d.get('n_examples')} examples) was truly retrained with a worse setup: less training "
                   "data, noisy labels, heavy regularisation. The \"identical retrain\" row is the control and "
                   "should PASS; a better model (embeddings) should not be flagged as worse.")
        table(real_regression_rows(d), config={
            "Baseline F1": f4col, "Candidate F1": f4col, "ΔF1": signed, "CI low": signed, "CI high": signed,
            "Candidate accuracy": f4col})
    if "aa" in val:
        d = val["aa"]
        st.markdown("### 3. Run-to-run noise: how much does the same LLM move by itself?")
        st.caption("The same prompt and model were run twice on the same examples. Any difference is pure "
                   "randomness (provider variation and occasional unusable answers), so this is the noise "
                   "floor a real regression has to exceed.")
        c = st.columns(3)
        c[0].metric("Examples compared", num(d.get("n_examples")))
        c[1].metric("Identical predictions", pct(d.get("identical_rate")),
                    help="Share of examples where both runs gave exactly the same answer.")
        c[2].metric("Valid in only one run", num(d.get("valid_in_one_run_only")),
                    help="Examples where one run gave a usable answer and the other did not.")
        table(aa_rows(d), config={"ΔF1": signed, "CI low": signed, "CI high": signed})
        st.caption(f"`{d.get('run_a')}` vs `{d.get('run_b')}`. INCONCLUSIVE means too many unusable answers to "
                   "trust the metric; the second row removes those examples to isolate pure label noise.")


# ----------------------------- page ----------------------------- #
tab_over, tab_run, tab_cmp, tab_val = st.tabs(["Overview", "Run", "Compare", "Validation evidence"])

with tab_over:
    render_overview()

with tab_run:
    st.write("One system evaluated on one set of examples: its scores, where it is weak, and what it cost.")
    if not scan.runs:
        st.info("No evaluation reports or prediction files found yet.")
        st.code(COMMANDS, language="powershell")
    else:
        keys = [r.key for r in scan.runs]
        by_key = {r.key: r for r in scan.runs}
        chosen = st.selectbox("Run", keys, format_func=lambda k: by_key[k].label, key="run_select",
                              help="Evaluation reports come from scripts/run_tfidf_baseline.py; prediction "
                                   "files from scripts/export_predictions.py.")
        render_run(by_key[chosen])

with tab_cmp:
    st.write("Baseline versus candidate on the same examples: is the difference a real regression?")
    if not scan.regressions:
        st.info("No regression results found. Create one with:")
        st.code("python scripts/regdet_compare.py --baseline reports/predictions/tfidf_dev.json "
                "--candidate reports/predictions/llm_dev.json", language="powershell")
    else:
        regs = scan.regressions
        idx = st.selectbox(
            "Regression result", range(len(regs)), key="regression_select",
            format_func=lambda i: (f"{regs[i]['status']} · {regs[i]['baseline_run']} → "
                                   f"{regs[i]['candidate_run']} · n={regs[i]['n_examples']}"))
        render_regression(regs[idx])

with tab_val:
    render_validation()