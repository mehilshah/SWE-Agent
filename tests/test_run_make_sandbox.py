from __future__ import annotations

from pathlib import Path

from sweagent import CONFIG_DIR
from sweagent.run.common import BasicCLI
from sweagent.run.run_make_sandbox import MakeSandboxConfig


def test_make_sandbox_config_parses(tmp_path: Path):
    repro = tmp_path / "repro.py"
    repro.write_text("print('hello')\n")

    args = [
        "--agent.model.name=instant_empty_submit",
        "--bug_report.text=This is a test bug report",
        "--repro.script_path",
        str(repro),
    ]
    cfg = BasicCLI(MakeSandboxConfig, default_config_file=CONFIG_DIR / "repro_sandbox.yaml").get_config(args)
    assert isinstance(cfg, MakeSandboxConfig)
    assert cfg.repro.script_path == repro

