from .metrics import compute_metrics, failure_kind

__all__ = ["compute_metrics", "failure_kind", "build_report", "save_report"]


def __getattr__(name):
    # Lazy import: keeps `python -m regdet.evaluation.eval_report` free of runpy warnings.
    if name in ("build_report", "save_report"):
        from . import eval_report
        return getattr(eval_report, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")