from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from swerex.runtime.abstract import UploadRequest

from sweagent.environment.hooks.abstract import EnvHook
from sweagent.environment.swe_env import SWEEnv
from sweagent.utils.log import get_logger


@dataclass(frozen=True)
class UploadSpec:
    source_path: Path
    target_path: PurePosixPath
    make_executable: bool = False


class UploadFilesHook(EnvHook):
    """Upload local files into the running deployment after the environment starts.

    This is useful for tasks where the user provides a reproduction script that is
    not part of the repo (yet), but needs to be available in the sandbox/container.
    """

    def __init__(self, uploads: list[UploadSpec]):
        self._uploads = uploads
        self._env: SWEEnv | None = None
        self.logger = get_logger("swea-upload_files", emoji="📦")

    def on_init(self, *, env) -> None:
        assert isinstance(env, SWEEnv)
        self._env = env

    def on_environment_startup(self) -> None:
        if not self._uploads:
            return
        if self._env is None:
            msg = "UploadFilesHook used before initialization"
            raise RuntimeError(msg)

        for upload in self._uploads:
            if not upload.source_path.exists():
                msg = f"Upload source does not exist: {upload.source_path}"
                raise FileNotFoundError(msg)
            if not upload.source_path.is_file():
                msg = f"Upload source must be a file: {upload.source_path}"
                raise ValueError(msg)

            target_parent = upload.target_path.parent.as_posix()
            self._env.communicate(f"mkdir -p {target_parent}", check="raise")
            self.logger.info("Uploading %s -> %s", upload.source_path, upload.target_path)
            asyncio.run(
                self._env.deployment.runtime.upload(
                    UploadRequest(source_path=str(upload.source_path), target_path=upload.target_path.as_posix())
                )
            )
            if upload.make_executable:
                self._env.communicate(f"chmod +x {upload.target_path.as_posix()}", check="warn")

