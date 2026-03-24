"""[cyan][bold]Generate a reproducible sandbox (Docker-based) for a bug reproduction script.[/bold][/cyan]

[cyan][bold]=== BASIC OPTIONS ===[/bold][/cyan]

  -h --help                   Show help text and exit
  --help_option               Print specific help text and exit
  --config CONFIG             Load additional config files (can be used multiple times)

[cyan][bold]=== EXAMPLE ===[/bold][/cyan]

[green]sweagent make-sandbox --config config/repro_sandbox.yaml --agent.model.name "gpt-4o" \\
  --env.repo.path /path/to/repo \\
  --bug_report.path /path/to/bug_report.md \\
  --repro.script_path /path/to/repro.py \\
  --repro.command "python /repro/repro.py"[/green]
"""

from __future__ import annotations

import getpass
import sys
from pathlib import Path, PurePosixPath
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from sweagent import CONFIG_DIR
from sweagent.agent.agents import AgentConfig, get_agent_from_config
from sweagent.agent.problem_statement import TextProblemStatement
from sweagent.environment.hooks.upload_files import UploadFilesHook, UploadSpec
from sweagent.environment.swe_env import EnvironmentConfig, SWEEnv
from sweagent.run.common import AutoCorrectSuggestion as ACS
from sweagent.run.common import BasicCLI, ConfigHelper, save_predictions
from sweagent.run.hooks.apply_patch import SaveApplyPatchHook
from sweagent.utils.config import load_environment_variables
from sweagent.utils.log import add_file_handler, get_logger


class BugReportConfig(BaseModel):
    path: Path | None = None
    text: str | None = None

    model_config = ConfigDict(extra="forbid")

    def read(self) -> str:
        if self.text is not None and self.text.strip():
            return self.text
        assert self.path is not None
        return self.path.read_text()


class ReproConfig(BaseModel):
    script_path: Path
    command: str | None = None
    container_path: PurePosixPath = PurePosixPath("/repro/repro")

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if not self.script_path.exists():
            msg = f"Reproduction script does not exist: {self.script_path}"
            raise FileNotFoundError(msg)
        if not self.script_path.is_file():
            msg = f"Reproduction script must be a file: {self.script_path}"
            raise ValueError(msg)
        return self

    def resolved_container_path(self) -> PurePosixPath:
        # Keep original suffix so the default command can be sensible.
        return PurePosixPath(str(self.container_path) + self.script_path.suffix)

    def default_command(self) -> str:
        path = self.resolved_container_path().as_posix()
        suffix = self.script_path.suffix.lower()
        if suffix == ".py":
            return f"python {path}"
        if suffix in {".sh", ".bash"}:
            return f"bash {path}"
        # Best-effort fallback: try executing directly
        return path


class MakeSandboxActionConfig(BaseModel):
    apply_patch_locally: bool = True
    model_config = ConfigDict(extra="forbid")


def _get_default_output_dir(output_dir: Path, instance_id: str) -> Path:
    if output_dir != Path("DEFAULT"):
        return output_dir
    user_id = getpass.getuser()
    return Path.cwd() / "trajectories" / user_id / f"make_sandbox___{instance_id}"


class MakeSandboxConfig(BaseSettings, cli_implicit_flags=False):
    env: EnvironmentConfig = Field(default_factory=EnvironmentConfig, description="Environment options.")
    agent: AgentConfig = Field(description="Agent options.")
    bug_report: BugReportConfig = Field(description="Bug report input.")
    repro: ReproConfig = Field(description="Reproduction script input.")

    sandbox_dir: str = Field(default=".repro_sandbox", description="Directory (in the repo) to write sandbox files to.")
    output_dir: Path = Field(default=Path("DEFAULT"), description="Output directory for trajectories/predictions.")
    actions: MakeSandboxActionConfig = Field(default_factory=MakeSandboxActionConfig)

    env_var_path: Path | None = None
    """Path to a .env file to load environment variables from."""

    model_config = SettingsConfigDict(extra="forbid", env_prefix="SWE_AGENT_")

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if self.bug_report.path is None and (self.bug_report.text is None or not self.bug_report.text.strip()):
            msg = "Provide either --bug_report.path or --bug_report.text"
            raise ValueError(msg)
        if self.bug_report.path is not None and not self.bug_report.path.exists():
            msg = f"Bug report file does not exist: {self.bug_report.path}"
            raise FileNotFoundError(msg)
        return self

    @classmethod
    def _get_auto_correct(cls) -> list[ACS]:
        return [
            ACS("model", "agent.model.name"),
            ACS("agent.model", "agent.model.name"),
            ACS("model.name", "agent.model.name"),
            ACS("repo.path", "env.repo.path"),
            ACS("repo.github_url", "env.repo.github_url"),
        ]


class MakeSandbox:
    def __init__(
        self,
        *,
        env: SWEEnv,
        agent,
        problem_statement: TextProblemStatement,
        output_dir: Path,
        actions,
        config_dump: dict,
    ):
        self.logger = get_logger("swea-make_sandbox", emoji="🏗️")
        self.env = env
        self.agent = agent
        self.problem_statement = problem_statement
        self.output_dir = output_dir
        self.actions = actions
        self._config_dump = config_dump

    @classmethod
    def from_config(cls, config: MakeSandboxConfig) -> Self:
        load_environment_variables(config.env_var_path)

        bug_report_text = config.bug_report.read()
        repro_container_path = config.repro.resolved_container_path()
        repro_command = config.repro.command or config.repro.default_command()

        ps_text = "\n".join(
            [
                "# Bug report",
                bug_report_text.strip(),
                "",
                "# Reproduction",
                f"- Script is available in the sandbox at: `{repro_container_path.as_posix()}`",
                f"- Run command (inside the sandbox): `{repro_command}`",
                "",
                "# Goal",
                "Create a reproducible, self-contained sandbox (preferably Docker-based) that reproduces the bug.",
                f"Write all sandbox artifacts under `{config.sandbox_dir}/` in the repo.",
            ]
        )
        problem_statement = TextProblemStatement(
            text=ps_text,
            extra_fields={
                "repro_script_path": repro_container_path.as_posix(),
                "repro_command": repro_command,
                "sandbox_dir": config.sandbox_dir,
            },
        )

        # Make sure the initial working directory is the repo root, so tool state reports
        # a meaningful `working_dir` for templates.
        env_config = config.env.model_copy(deep=True)
        if env_config.repo is not None:
            cd_repo = f"cd /{env_config.repo.repo_name}"
            if cd_repo not in env_config.post_startup_commands:
                env_config.post_startup_commands = [cd_repo, *env_config.post_startup_commands]
        env = SWEEnv.from_config(env_config)

        uploads = [
            UploadSpec(
                source_path=config.repro.script_path,
                target_path=repro_container_path,
                make_executable=config.repro.script_path.suffix.lower() in {".sh", ".bash"},
            )
        ]
        env.add_hook(UploadFilesHook(uploads=uploads))

        output_dir = _get_default_output_dir(config.output_dir, problem_statement.id)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / problem_statement.id).mkdir(parents=True, exist_ok=True)

        agent = get_agent_from_config(config.agent)

        # Log to per-instance files consistent with run_single.
        iid = problem_statement.id
        _log_filename_template = f"{iid}.{{level}}.log"
        for level in ["trace", "debug", "info"]:
            add_file_handler(
                output_dir / iid / _log_filename_template.format(level=level),
                level=level,
                id_=f"{iid}-{level}",
            )

        return cls(
            env=env,
            agent=agent,
            problem_statement=problem_statement,
            output_dir=output_dir,
            actions=config.actions,
            config_dump=config.model_dump(mode="json"),
        )

    def run(self) -> None:
        self.logger.info("Starting environment")
        started = False
        try:
            self.env.start()
            started = True
        except Exception:
            # Ensure we don't leave a running deployment behind when startup fails
            # (e.g., when the uploaded repo isn't a git repo and reset fails).
            try:
                self.env.close()
            except Exception:
                pass
            raise
        try:
            instance_dir = self.output_dir / self.problem_statement.id
            instance_dir.mkdir(parents=True, exist_ok=True)
            (instance_dir / "config.yaml").write_text(yaml.safe_dump(self._config_dump, sort_keys=False))

            self.logger.info("Running agent")
            result = self.agent.run(problem_statement=self.problem_statement, env=self.env, output_dir=instance_dir)

            # Save patch and optionally apply it locally (for local repos).
            sap = SaveApplyPatchHook(apply_patch_locally=self.actions.apply_patch_locally)
            sap.on_init(run=self)  # type: ignore[arg-type]
            sap.on_instance_start(index=0, env=self.env, problem_statement=self.problem_statement)  # type: ignore[arg-type]
            sap.on_instance_completed(result=result)
            save_predictions(self.output_dir, self.problem_statement.id, result)
        finally:
            if started:
                self.env.close()


def run_from_config(config: MakeSandboxConfig) -> None:
    MakeSandbox.from_config(config).run()


def run_from_cli(args: list[str] | None = None) -> None:
    if args is None:
        args = sys.argv[1:]
    assert __doc__ is not None
    help_text = (  # type: ignore
        __doc__ + "\n[cyan][bold]=== ALL THE OPTIONS ===[/bold][/cyan]\n\n" + ConfigHelper().get_help(MakeSandboxConfig)
    )
    run_from_config(
        BasicCLI(
            MakeSandboxConfig,
            help_text=help_text,
            default_config_file=CONFIG_DIR / "repro_sandbox.yaml",
        ).get_config(args)  # type: ignore[arg-type]
    )


if __name__ == "__main__":
    run_from_cli()
