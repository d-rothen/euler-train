"""Every test starts outside a launch, as rank 0, with a fresh euler-connector."""
from __future__ import annotations

import pytest

import euler_connector

_LAUNCH_VARIABLES = (
    "EULER_LAUNCH_ID",
    "EULER_SESSION_ID",
    "EULER_EXPERIMENT_ID",
    "EULER_CONNECTOR_DIR",
    "EULER_VIEW_BASE_URL",
    "EULER_CONNECTOR_TOKEN",
    "EULER_CONNECTOR_TOKEN_FILE",
    "EULER_CONNECTOR_MODE",
    "EULER_TRAIN_ALL_RANKS",
    "RANK",
    "OMPI_COMM_WORLD_RANK",
    "PMI_RANK",
    "SLURM_PROCID",
    "SLURM_JOB_ID",
    "SLURM_ARRAY_JOB_ID",
    "SLURM_ARRAY_TASK_ID",
)


@pytest.fixture(autouse=True)
def _outside_a_launch(monkeypatch):
    for name in _LAUNCH_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    previous = euler_connector.set_current(None)
    yield
    euler_connector.set_current(previous)
