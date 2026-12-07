"""Command line interface:  python -m regdet run --prompt prompts/v1.yaml

Exit codes:  0 = ok (pass or warning)   1 = CRITICAL regression   2 = configuration error
             3 = INCONCLUSIVE (too many cases got no usable answer, e.g. provider outage)
"""
import argparse
import asyncio
import os
import shutil
import sys
from datetime import UTC, datetime

from dotenv import load_dotenv

from .compare import check_drift, compare, worst_status
from .config import load_settings
from .io import dataset_hash, load_dataset, load_labels, load_prompt
from .models import RunRecord
from .providers import get_provider
from .report import (
    inconclusive_md,
    render_html,
    slack_inconclusive,
    slack_text,
    summary_md,
)
from .runner import run_eval
from .slack import send_slack
from .store import previous_run, recent_runs, save_run

EXIT_OK, EXIT_CRITICAL, EXIT_CONFIG, EXIT_INCONCLUSIVE = 0, 1, 2, 3

DEFAULT_DATASET = "data/banking77/dev.jsonl"  # development split; the test split is for final evaluation only


def _write(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _inconclusive(a, s, run: RunRecord) -> int:
    """Too many cases got no usable answer. We could not measure, so we make NO claim about quality.
    The run is NOT saved to history and does NOT overwrite latest.json."""
    run.status = "inconclusive"
    _write(os.path.join(a.out, f"run_{run.run_id}.json"), run.model_dump_json(indent=2))
    md = inconclusive_md(run, s.max_error_rate)
    _write(os.path.join(a.out, "summary.md"), md)
    print("\n" + md)
    if not a.no_slack:
        send_slack(s.slack_webhook, slack_inconclusive(run, s.report_url))
    return EXIT_INCONCLUSIVE


def cmd_run(a) -> int:
    s = load_settings()
    cfg = load_prompt(a.prompt)
    dataset_version, cases = load_dataset(a.dataset)
    labels = load_labels(a.dataset)
    fingerprint = dataset_hash(cases)  # fingerprint of the FULL dataset (before --limit)
    if a.limit:
        cases = cases[: a.limit]
    provider = get_provider(a.provider)
    print(f"Running {len(cases)} cases | prompt={cfg.version} model={cfg.model} provider={provider.name}")

    now = datetime.now(UTC)
    results = asyncio.run(run_eval(provider, cfg, cases, labels, s.concurrency))
    run = RunRecord(run_id=f"{now:%Y%m%d-%H%M%S}-{cfg.version}", prompt_version=cfg.version,
                    model=cfg.model, provider=provider.name, dataset_version=dataset_version,
                    timestamp=now.isoformat(timespec="seconds"), results=results,
                    dataset_hash=fingerprint, partial=bool(a.limit))
    os.makedirs(a.out, exist_ok=True)

    # Step 1: was this a valid measurement at all?
    if run.error_rate > s.max_error_rate:
        return _inconclusive(a, s, run)

    # Step 2: pick the baseline (explicit file for CI, else the previous full run in the local database)
    if a.baseline:
        with open(a.baseline, encoding="utf-8") as f:
            base = RunRecord.model_validate_json(f.read())
    else:
        base = previous_run(a.db, provider.name)
    if base and base.provider != provider.name:
        print(f"ERROR: baseline was made with provider '{base.provider}' but this run uses "
              f"'{provider.name}'. Regenerate the baseline with the same provider.")
        return EXIT_CONFIG

    # Step 3: compare (compare() itself excludes errored and relabelled cases)
    cmp = compare(run, base, s.warn, s.crit) if base else None
    if cmp is not None:
        if not base.dataset_hash:
            cmp.reasons.append("Baseline has no dataset fingerprint (made by an older version). "
                               "Promote a fresh baseline to enable full dataset checking.")
        elif base.dataset_hash != run.dataset_hash:
            cmp.reasons.append(f"Dataset content changed since the baseline "
                               f"(fingerprint {base.dataset_hash} -> {run.dataset_hash}). Re-create the baseline.")
            if cmp.status == "pass":
                cmp.status = "warning"

    # Step 4: history and drift. Partial (--limit) runs are never stored: they would distort both.
    if run.partial:
        hist = recent_runs(a.db, provider.name, 15)
        drift = {"warning": False, "avg": None, "window": s.drift_window, "floor": s.drift_floor,
                 "enough_data": False}
        print("NOTE: partial run (--limit): not saved to history, drift not checked, cannot be promoted.")
    else:
        save_run(a.db, run)
        hist = recent_runs(a.db, provider.name, 15)
        drift = check_drift([h[2] for h in hist], s.drift_window, s.drift_floor)
    run.status = worst_status(cmp.status if cmp else "pass", "warning" if drift["warning"] else "pass")
    if not run.partial:
        save_run(a.db, run)  # re-save with final status

    # Step 5: outputs
    json_path = os.path.join(a.out, f"run_{run.run_id}.json")
    _write(json_path, run.model_dump_json(indent=2))
    texts = {c.id: c.text for c in cases}
    html_path = os.path.join(a.out, f"report_{run.run_id}.html")
    _write(html_path, render_html(run, cmp, hist, drift, texts))
    md = summary_md(run, cmp, drift)
    _write(os.path.join(a.out, "summary.md"), md)
    _write(os.path.join(a.out, "latest.json"), run.model_dump_json(indent=2))

    print("\n" + md)
    print(f"Avg latency: {run.avg_latency_ms:.0f} ms | tokens: {run.total_tokens}")
    print(f"HTML report: {html_path}\nJSON: {json_path}")
    if not a.no_slack:
        send_slack(s.slack_webhook, slack_text(run, cmp, drift, s.report_url))
    return EXIT_CRITICAL if run.status == "critical" else EXIT_OK


def cmd_promote(a) -> int:
    """Approve a run as the new baseline (do this after a human reviewed the report).
    Refuses runs that are not a trustworthy reference unless --force is given."""
    with open(a.run_file, encoding="utf-8") as f:
        run = RunRecord.model_validate_json(f.read())
    problems = []
    if run.partial:
        problems.append("it is a partial run (--limit)")
    if run.errored:
        problems.append(f"{run.errored} case(s) got no usable answer")
    if run.status == "inconclusive":
        problems.append("its status is inconclusive")
    if problems and not a.force:
        print("ERROR: refusing to promote this run: " + "; ".join(problems) +
              ". Run the full evaluation again, or use --force if you are sure.")
        return EXIT_CONFIG
    os.makedirs(os.path.dirname(a.baseline) or ".", exist_ok=True)
    shutil.copyfile(a.run_file, a.baseline)
    print(f"Baseline updated: {a.baseline} <- {a.run_file}")
    return EXIT_OK


def main(argv=None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(prog="regdet", description="LLM regression detection")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="evaluate a prompt against a BANKING77 split")
    r.add_argument("--prompt", required=True)
    r.add_argument("--dataset", default=DEFAULT_DATASET)
    r.add_argument("--provider", choices=["mock", "openai"], default=os.getenv("PROVIDER", "mock"))
    r.add_argument("--baseline", default=None, help="baseline JSON (default: previous local run)")
    r.add_argument("--out", default="reports")
    r.add_argument("--db", default="data/history.db")
    r.add_argument("--limit", type=int, default=None, help="only run first N cases (cheap smoke test)")
    r.add_argument("--no-slack", action="store_true")
    r.set_defaults(fn=cmd_run)
    pr = sub.add_parser("promote", help="make a run the new baseline")
    pr.add_argument("run_file")
    pr.add_argument("--baseline", default="baselines/baseline.json")
    pr.add_argument("--force", action="store_true", help="promote even if the run is partial or has errors")
    pr.set_defaults(fn=cmd_promote)
    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}")
        return EXIT_CONFIG


if __name__ == "__main__":
    sys.exit(main())