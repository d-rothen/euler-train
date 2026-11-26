"""Where a run comes from: the format it is written in, and the launch that made it.

``meta.json`` carries this so the dataset → launch → run → predictions → eval
graph can be rebuilt from files alone, without euler-view's database:

* ``contract`` — the run format (``euler_train_run``) and its version;
* ``producer`` — the euler-train release that last wrote the file;
* ``launch`` — the euler-view launch whose process created the run;
* ``experiment`` — the euler-view experiment the launch belongs to.

The launch identity comes from euler-connector (the launch id, the process's
rank and attempt), so a run and the progress records of the same process
agree on who they are.
"""
from __future__ import annotations

import os
from typing import Any, Mapping

#: The format of a run directory (``meta.json`` and the files it points to).
RUN_CONTRACT_KIND = "euler_train_run"
RUN_CONTRACT_VERSION = "1.0"
#: The format of ``outputs/<snapshot>/manifest.json``.
OUTPUTS_CONTRACT_KIND = "euler_train_outputs"
OUTPUTS_CONTRACT_VERSION = "1.0"

PRODUCER_NAME = "euler-train"

#: The euler-view launch (a UUID), set on every launch.
LAUNCH_ID_ENV = "EULER_LAUNCH_ID"
#: The launch's session token; also ``pipeline.attach_id`` (see ``Run``).
SESSION_ID_ENV = "EULER_SESSION_ID"
#: The experiment (a group of launches) a launch belongs to.
EXPERIMENT_ID_ENV = "EULER_EXPERIMENT_ID"
#: ``1`` lets every rank create and write its own run (default: rank 0 only).
ALL_RANKS_ENV = "EULER_TRAIN_ALL_RANKS"

#: Every variable euler-train reads itself (euler-connector reads its own).
ENVIRONMENT_VARIABLES = (
    LAUNCH_ID_ENV,
    SESSION_ID_ENV,
    EXPERIMENT_ID_ENV,
    ALL_RANKS_ENV,
    "SLURM_JOB_ID",
    "SLURM_ARRAY_JOB_ID",
    "SLURM_ARRAY_TASK_ID",
    "ET_HOME",
    "SCRATCH",
)


def run_contract() -> dict[str, str]:
    return {"kind": RUN_CONTRACT_KIND, "version": RUN_CONTRACT_VERSION}


def outputs_contract() -> dict[str, str]:
    return {"kind": OUTPUTS_CONTRACT_KIND, "version": OUTPUTS_CONTRACT_VERSION}


def producer() -> dict[str, str]:
    from . import __version__

    return {"name": PRODUCER_NAME, "version": __version__}


def _text(environ: Mapping[str, str], name: str) -> str | None:
    value = (environ.get(name) or "").strip()
    return value or None


def launch_block(
    connector: Any,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """``meta.json["launch"]`` for this process, or ``None`` outside a launch.

    *connector* is the process's euler-connector connector: its launch id
    (``EULER_LAUNCH_ID``) and its identity's ``attempt`` are the ones the
    process's progress records carry.
    """
    env = os.environ if environ is None else environ
    launch_id = getattr(connector, "launch_id", None) or _text(env, LAUNCH_ID_ENV)
    if not launch_id:
        return None
    block: dict[str, Any] = {"id": launch_id}
    attempt = getattr(getattr(connector, "identity", None), "attempt", None)
    if attempt:
        block["attempt"] = attempt
    for key, name in (
        ("session_id", SESSION_ID_ENV),
        ("slurm_job_id", "SLURM_JOB_ID"),
        ("slurm_array_job_id", "SLURM_ARRAY_JOB_ID"),
        ("slurm_array_task_id", "SLURM_ARRAY_TASK_ID"),
    ):
        value = _text(env, name)
        if value is not None:
            block[key] = value
    return block


def experiment_block(environ: Mapping[str, str] | None = None) -> dict[str, Any] | None:
    """``meta.json["experiment"]``, from ``EULER_EXPERIMENT_ID``."""
    env = os.environ if environ is None else environ
    experiment_id = _text(env, EXPERIMENT_ID_ENV)
    return {"id": experiment_id} if experiment_id else None


def all_ranks(environ: Mapping[str, str] | None = None) -> bool:
    """Whether ``EULER_TRAIN_ALL_RANKS`` asks every rank to write its own run."""
    env = os.environ if environ is None else environ
    value = (env.get(ALL_RANKS_ENV) or "").strip().lower()
    if value in ("", "0", "false", "no"):
        return False
    if value in ("1", "true", "yes"):
        return True
    raise ValueError(f"{ALL_RANKS_ENV}={value!r}: use 1 (every rank writes a run) or 0")
