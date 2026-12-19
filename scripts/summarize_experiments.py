"""Turn reports/experiments/experiment_*.json into the tables for docs/case-study.md.

  python scripts/summarize_experiments.py [reports/experiments]
"""
import json
import sys
from pathlib import Path


def load(folder: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("experiment_*.json"))]


def summary_table(runs: list[dict]) -> str:
    lines = ["| Prompt | Δ macro-F1 | 95% CI | Verdict | Invalid output | Mean prompt tokens |",
             "|---|---|---|---|---|---|"]
    for r in runs:
        tokens = r["usage"]["mean_prompt_tokens"]
        lines.append(
            f"| `{Path(r['prompt']).name}` | {r['delta_macro_f1']:+.4f} | [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] "
            f"| {r['status']} | {r['baseline_invalid_rate']:.1%} → {r['candidate_invalid_rate']:.1%} "
            f"| {'n/a' if tokens is None else tokens} |")
    return "\n".join(lines)


def intent_table(run: dict, top: int = 5) -> str:
    base, cand = run["per_intent_f1"]["baseline"], run["per_intent_f1"]["candidate"]
    moves = sorted(((cand[k] - base[k], k) for k in base), key=lambda x: x[0])
    lines = [f"Per-intent F1, `{Path(run['prompt']).name}` (5 examples per intent: leads, not conclusions)", "",
             "| Intent | Before | After | Change |", "|---|---|---|---|"]
    for delta, k in moves[:top] + moves[-top:]:
        lines.append(f"| {k} | {base[k]:.2f} | {cand[k]:.2f} | {delta:+.2f} |")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    folder = Path(argv[0] if argv else "reports/experiments")
    runs = load(folder)
    if not runs:
        print(f"no experiment_*.json in {folder}", file=sys.stderr)
        return 2
    print(summary_table(runs))
    for r in runs:
        print("\n" + intent_table(r))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
