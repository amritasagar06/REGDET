"""Scan a git repository for leaked secrets: the working tree AND the full commit history.

# Addresses: C-02 (IMP-14 area, DF-10). Part of WP-0 in GUIDELINES.md.

Never prints a secret. For every finding it shows only: the kind of secret, the commit, the file,
and a short fingerprint (a hash prefix) so you can tell findings apart.

Usage (from the repository root):
    python scripts/scan_secrets.py                 # working tree + history
    python scripts/scan_secrets.py --no-history    # working tree only (fast)
    python scripts/scan_secrets.py --path C:\\path\\to\\repo

Exit codes: 0 = nothing found, 1 = findings, 2 = error (for example not a git repository).
"""
import argparse
import hashlib
import os
import re
import subprocess
import sys

# kind -> regex. Chosen to avoid the placeholders used in documentation (for example "sk-..." or "gsk_...").
PATTERNS = {
    "groq-api-key": re.compile(r"\bgsk_[A-Za-z0-9]{20,}"),
    "openai-style-api-key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}"),
    "slack-webhook-url": re.compile(r"https://hooks\.slack\.com/services/T[A-Z0-9]{6,}/B[A-Z0-9]{6,}/[A-Za-z0-9]{16,}"),
    "github-token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    "aws-access-key-id": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private-key-block": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "database-url-with-password": re.compile(r"\bpostgres(?:ql)?://[^:\s/@]+:[^@\s]{3,}@"),
}
# Files that must never be committed at all.
FORBIDDEN_NAMES = {".env", "id_rsa", "id_ed25519"}
FORBIDDEN_SUFFIXES = (".pem", ".p12", ".pfx")
TEXT_LIMIT = 2_000_000  # skip files larger than 2 MB (not source code)


def _git(repo: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")


def _fingerprint(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]


def scan_line(line: str):
    """Yield (kind, fingerprint) for each secret-looking match in one line. Never yields the value."""
    for kind, rx in PATTERNS.items():
        for m in rx.finditer(line):
            yield kind, _fingerprint(m.group(0))


def scan_working_tree(repo: str) -> list[dict]:
    """Tracked files plus untracked files that are NOT git-ignored (so an ignored .env is not reported)."""
    r = _git(repo, "ls-files", "--cached", "--others", "--exclude-standard")
    findings = []
    for rel in r.stdout.splitlines():
        path = os.path.join(repo, rel)
        if not os.path.isfile(path) or os.path.getsize(path) > TEXT_LIMIT:
            continue
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                for n, line in enumerate(f, 1):
                    for kind, fp in scan_line(line):
                        findings.append(dict(where="working tree", commit="-", file=rel, line=n, kind=kind, fp=fp))
        except OSError:
            continue
    return findings


def scan_history(repo: str) -> list[dict]:
    """Every line ever ADDED in any commit on any branch (so a secret that was later deleted is still found)."""
    p = subprocess.Popen(["git", "-C", repo, "log", "--all", "-p", "--no-color", "--pretty=format:COMMIT %H"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
    findings, commit, current_file, seen = [], "", "", set()
    for raw in p.stdout:
        line = raw.rstrip("\n")
        if line.startswith("COMMIT "):
            commit = line[7:15]
        elif line.startswith("+++ "):
            current_file = line[6:] if line.startswith("+++ b/") else line[4:]
        elif line.startswith("+") and not line.startswith("+++"):
            for kind, fp in scan_line(line[1:]):
                key = (commit, current_file, kind, fp)
                if key not in seen:
                    seen.add(key)
                    findings.append(dict(where="history", commit=commit, file=current_file, line=0, kind=kind, fp=fp))
    p.wait()
    return findings


def forbidden_files_in_history(repo: str) -> list[dict]:
    r = _git(repo, "log", "--all", "--name-only", "--pretty=format:COMMIT %H")
    found, commit, seen = [], "", set()
    for line in r.stdout.splitlines():
        if line.startswith("COMMIT "):
            commit = line[7:15]
        elif line.strip():
            base = os.path.basename(line.strip())
            if (base in FORBIDDEN_NAMES or base.endswith(FORBIDDEN_SUFFIXES)) and line not in seen:
                seen.add(line)
                found.append(dict(where="history", commit=commit, file=line.strip(), line=0,
                                  kind="forbidden-file-committed", fp="-"))
    return found


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Scan a git repo for leaked secrets (never prints secret values).")
    ap.add_argument("--path", default=".", help="repository root (default: current folder)")
    ap.add_argument("--no-history", action="store_true", help="skip the commit-history scan")
    a = ap.parse_args(argv)

    top = _git(a.path, "rev-parse", "--show-toplevel")
    if top.returncode != 0:
        print(f"ERROR: {os.path.abspath(a.path)} is not a git repository (or git is not installed).")
        return 2
    # Refuse to scan a folder that merely sits INSIDE a bigger repository: git would silently scan the
    # whole parent repository (and its history) instead of what the user pointed at.
    top_dir = os.path.normcase(os.path.realpath(top.stdout.strip()))
    here = os.path.normcase(os.path.realpath(a.path))
    if top_dir != here:
        print(f"ERROR: {os.path.abspath(a.path)} is inside the git repository rooted at {top.stdout.strip()}.\n"
              f"Run the scan from that repository's root, or pass --path {top.stdout.strip()}.")
        return 2

    findings = scan_working_tree(a.path)
    if not a.no_history:
        findings += scan_history(a.path) + forbidden_files_in_history(a.path)

    if not findings:
        scope = "working tree" if a.no_history else "working tree and full history"
        print(f"OK: no secrets found in the {scope}.")
        return 0

    print(f"FOUND {len(findings)} possible secret(s). Values are never printed.\n")
    print(f"{'where':<13} {'commit':<9} {'kind':<28} {'fingerprint':<12} file")
    for x in findings:
        loc = f"{x['file']}:{x['line']}" if x["line"] else x["file"]
        print(f"{x['where']:<13} {x['commit']:<9} {x['kind']:<28} {x['fp']:<12} {loc}")
    print("\nWhat to do: treat every listed secret as compromised. Delete it at the provider, create a new one, and"
          "\nstore it only in .env (git-ignored) or in GitHub/Vercel secrets. Removing it from history needs a history"
          "\nrewrite and does NOT make an already-exposed key safe, so rotation always comes first.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
