"""Runs every example through the classifier, scores it, and collects results."""
import asyncio
import time

from .classifier import classify
from .models import CaseResult, Example, PromptConfig


async def _run_case(provider, cfg, case: Example, labels, sem) -> CaseResult:
    async with sem:  # limits parallel calls so we don't hit rate limits
        res = CaseResult(case_id=case.id, expected_category=case.label_name)
        t0 = time.perf_counter()
        try:
            out, tokens = await classify(provider, cfg, case.text, labels)
            res.latency_ms = (time.perf_counter() - t0) * 1000
            res.predicted_category, res.predicted_summary, res.tokens = out.category, out.summary, tokens
            res.passed = out.category == case.label_name  # exact match (binary)
        except Exception as e:  # noqa: BLE001 - any failure = an errored case, not a crashed run
            res.latency_ms = (time.perf_counter() - t0) * 1000
            res.error = f"{type(e).__name__}: {e}"
        return res


async def run_eval(provider, cfg: PromptConfig, cases: list[Example], labels: list[str],
                   concurrency: int = 5) -> list[CaseResult]:
    sem = asyncio.Semaphore(concurrency)
    total, done = len(cases), 0

    async def one(c):
        nonlocal done
        res = await _run_case(provider, cfg, c, labels, sem)
        done += 1
        print(f"\r  progress: {done}/{total} cases", end="", flush=True)  # live counter
        return res

    results = await asyncio.gather(*[one(c) for c in cases])
    print()  # move to a new line after the counter
    return list(results)