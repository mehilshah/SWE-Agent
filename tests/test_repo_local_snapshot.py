from __future__ import annotations

from pathlib import Path

from sweagent.environment.repo import LocalRepoConfig


def test_local_repo_config_allow_non_git_snapshot(tmp_path: Path):
    # No .git directory here
    (tmp_path / "a.txt").write_text("hello\n")

    cfg = LocalRepoConfig(path=tmp_path, require_git=False)
    cfg.check_valid_repo()  # should not raise
    assert cfg.get_reset_commands() == []

