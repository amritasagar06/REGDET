"""Tests for scripts/scan_secrets.py using throwaway git repositories (no network)."""
import importlib.util
import os
import subprocess

import pytest

_spec = importlib.util.spec_from_file_location("scan_secrets", os.path.join("scripts", "scan_secrets.py"))
scan = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scan)

# Built from parts so this test file itself never contains a secret-looking literal.
FAKE_GROQ = "gsk_" + "A1b2C3d4" * 6
FAKE_SLACK = "https://hooks.slack.com/services/" + "T0ABCDEFG/B0ABCDEFG/" + "x" * 24


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "t@example.com")
    git(tmp_path, "config", "user.name", "Test")
    return tmp_path


def commit(repo, name, text, msg="c"):
    (repo / name).write_text(text, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", msg)


def test_clean_repo_passes(repo, capsys):
    commit(repo, "a.py", "print('hello')\n")
    assert scan.main(["--path", str(repo)]) == 0
    assert "OK" in capsys.readouterr().out


def test_committed_key_is_found_and_never_printed(repo, capsys):
    commit(repo, "config.txt", f"KEY={FAKE_GROQ}\n")
    assert scan.main(["--path", str(repo)]) == 1
    out = capsys.readouterr().out
    assert "groq-api-key" in out and "config.txt" in out
    assert FAKE_GROQ not in out and FAKE_GROQ[:12] not in out      # the value is never shown


def test_key_removed_later_is_still_found_in_history(repo, capsys):
    commit(repo, "config.txt", f"KEY={FAKE_GROQ}\n", "add key")
    commit(repo, "config.txt", "KEY=\n", "remove key")
    assert scan.main(["--path", str(repo), "--no-history"]) == 0   # working tree is clean
    assert scan.main(["--path", str(repo)]) == 1                   # history still has it
    assert "history" in capsys.readouterr().out


def test_ignored_env_file_is_not_reported(repo):
    commit(repo, ".gitignore", ".env\n")
    (repo / ".env").write_text(f"OPENAI_API_KEY={FAKE_GROQ}\n", encoding="utf-8")
    assert scan.main(["--path", str(repo)]) == 0


def test_env_file_ever_committed_is_flagged(repo, capsys):
    commit(repo, ".env", "SOMETHING=harmless\n")
    assert scan.main(["--path", str(repo)]) == 1
    assert "forbidden-file-committed" in capsys.readouterr().out


def test_slack_webhook_found_but_placeholder_ignored(repo, capsys):
    commit(repo, "doc.md", "Use https://hooks.slack.com/services/... as the webhook\n")
    assert scan.main(["--path", str(repo)]) == 0
    commit(repo, "real.txt", f"{FAKE_SLACK}\n")
    assert scan.main(["--path", str(repo)]) == 1
    assert "slack-webhook-url" in capsys.readouterr().out


@pytest.mark.parametrize("placeholder", ["OPENAI_API_KEY=sk-your-key-pasted-here", "key: gsk_...", "sk-..."])
def test_documentation_placeholders_are_not_flagged(repo, placeholder):
    commit(repo, "README.md", placeholder + "\n")
    assert scan.main(["--path", str(repo)]) == 0


def test_not_a_git_repo_is_an_error(tmp_path, capsys, monkeypatch):
    # Simulate Git reporting that the directory is not a repository.
    # This keeps the test independent of the machine's Git configuration.
    def mock_git(repo, *args):
        return subprocess.CompletedProcess(
            args=["git", *args],
            returncode=128,
            stdout="",
            stderr="fatal: not a git repository",
        )

    monkeypatch.setattr(scan, "_git", mock_git)

    assert scan.main(["--path", str(tmp_path)]) == 2
    assert "not a git repository" in capsys.readouterr().out
    
def test_folder_inside_a_larger_repo_is_refused(repo, capsys):
    """Regression test: scanning a subfolder must not silently scan the parent repository."""
    commit(repo, "a.py", "print('x')\n")
    sub = repo / "sub"
    sub.mkdir()
    assert scan.main(["--path", str(sub)]) == 2
    assert "inside the git repository" in capsys.readouterr().out


def test_not_a_git_repo_inside_another_repo_is_still_an_error(repo):
    """Mirrors a Windows machine whose Temp folder lives inside a repository in the home folder."""
    commit(repo, "a.py", "print('x')\n")
    plain = repo / "not_a_repo_folder"
    plain.mkdir()
    assert scan.main(["--path", str(plain)]) == 2
