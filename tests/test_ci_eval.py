import subprocess
import sys


def test_ci_eval_passes_unchanged_and_fails_degraded():
    run = subprocess.run([sys.executable, "scripts/ci_eval.py"], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "status=PASS" in run.stdout and "status=FAILED" in run.stdout
