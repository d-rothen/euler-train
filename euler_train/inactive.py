"""The run handle of a rank that does not write: every rank but the global rank 0."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .run import (
    _normalize_mode,
    check_checkpoint_selection,
    check_log_call,
    check_validation_set_declaration,
)
from .serialization import normalize_config


class InactiveRun:
    """What :func:`euler_train.init` returns on a rank other than the global rank 0.

    A multi-process job (``torchrun``, ``srun`` with several tasks, MPI) runs
    the same script on every rank, and every rank calls ``init``. Only the
    global rank 0 creates and writes the run; the others get this handle, so
    the script needs no ``if rank == 0`` around its logging.

    It takes every call :class:`~euler_train.Run` takes and writes nothing.
    Arguments are checked as ``Run`` checks them, so a mistake fails on every
    rank rather than on rank 0 alone while the others wait for it. Methods
    that return a path return ``None``; ``run_id``, ``dir``, ``project_dir``
    and ``checkpoint_dir`` are ``None``; ``config`` is the normalized
    configuration, as on rank 0.

    ``EULER_TRAIN_ALL_RANKS=1`` makes every rank create its own run instead.
    """

    #: Whether this handle writes a run (``Run.active`` is True).
    active = False

    def __init__(
        self,
        *,
        rank: int,
        config: Any = None,
        run_name: str | None = None,
        mode: str | None = None,
    ) -> None:
        self.rank = rank
        self.run_id: str | None = None
        self.dir: Path | None = None
        self.project_dir: Path | None = None
        self.checkpoint_dir: Path | None = None
        self.run_name = run_name
        self.mode = _normalize_mode(mode)
        self.config: dict = normalize_config(config)
        self._finished = False

    # -- logging ---------------------------------------------------------------------------

    def log(self, metrics: dict[str, Any], *, step: int, epoch: int, mode: str = "train") -> None:
        check_log_call(metrics, mode)

    def declare_validation_set(self, key: str, document: Mapping[str, Any]) -> None:
        check_validation_set_declaration(key, document)
        return None

    def log_validation(self, key: str, record: Mapping[str, Any] | None = None, **fields: Any) -> None:
        return None

    def set_progress(self, **totals: Any) -> None:
        return None

    # -- evaluations -----------------------------------------------------------------------

    def add_evaluation(self, key: str, **entry: Any) -> None:
        return None

    def finish_evaluation(self, key: str, status: str = "completed") -> None:
        return None

    # -- outputs, checkpoints, architecture ------------------------------------------------

    def save_outputs(self, **kwargs: Any) -> None:
        return None

    def save_outputs_from_batch(self, **kwargs: Any) -> None:
        return None

    def init_checkpoint_dir(self, base: str | Path | None = None) -> None:
        return None

    def save_checkpoint(self, model: Any, *, epoch: int, step: int, **kwargs: Any) -> None:
        selection = kwargs.get("selection") or {}
        check_checkpoint_selection(selection.get("metric"), selection.get("direction"))
        return None

    def log_saved_checkpoint(
        self,
        path: str | Path,
        *,
        epoch: int,
        step: int,
        selection_metric: str | None = None,
        selection_direction: str | None = None,
        **kwargs: Any,
    ) -> None:
        check_checkpoint_selection(selection_metric, selection_direction)
        return None

    def log_architecture(self, model: Any, dummy_input: Any) -> None:
        return None

    # -- lifecycle -------------------------------------------------------------------------

    def finish(self, status: str = "completed") -> None:
        self._finished = True

    def detach(self) -> None:
        self._finished = True

    def __enter__(self) -> "InactiveRun":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self._finished = True
        return False

    def __repr__(self) -> str:
        return f"InactiveRun(rank={self.rank})"
