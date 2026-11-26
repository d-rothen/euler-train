"""Lightweight, file-based experiment logging for PyTorch."""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _distribution_version
from pathlib import Path
from typing import Any, Union

import euler_connector as _euler_connector

from . import _dataset_contract  # noqa: F401
from .naming import NamingError
from .run import RESERVED_RECORD_KEYS, Run
from .inactive import InactiveRun
from .lineage import ALL_RANKS_ENV, all_ranks
from .architecture import export_architecture
from .outputs_from_batch import (
    SAMPLE_ID_UNSAFE_PATTERN,
    build_save_kwargs,
    extract_sample_ids,
    make_named_slot,
    sanitize_sample_id,
    save_outputs_from_batch,
)
from .stream import (
    EulerViewStreamConfig,
    EulerViewStreamConsumer,
    OutputStream,
    OutputStreamConsumer,
    StreamContext,
    check_stream_handshake,
)

__all__ = [
    "EulerViewStreamConfig",
    "EulerViewStreamConsumer",
    "InactiveRun",
    "NamingError",
    "OutputStream",
    "OutputStreamConsumer",
    "RESERVED_RECORD_KEYS",
    "SAMPLE_ID_UNSAFE_PATTERN",
    "StreamContext",
    "build_save_kwargs",
    "check_stream_handshake",
    "extract_sample_ids",
    "init",
    "make_named_slot",
    "Run",
    "sanitize_sample_id",
    "save_outputs_from_batch",
    "export_architecture",
    "__version__",
]

try:
    __version__ = _distribution_version("euler-train")
except _PackageNotFoundError:
    # An unpacked source tree has no installed distribution metadata.
    __version__ = "0+unknown"


def init(
    dir: str | Path | None = None,
    config: Any = None,
    meta: dict | None = None,
    output_formats: dict[str, str] | None = None,
    output_visualization: dict[str, Any] | None = None,
    run_id: str | None = None,
    datasets: dict | None = None,
    run_name: str | None = None,
    evaluations: dict[str, dict] | None = None,
    mode: str | None = None,
    stream: Any = None,
    metric_naming: dict[str, Any] | None = None,
    pipeline: dict[str, Any] | None = None,
    modality_roles: dict[str, Any] | None = None,
    strict_naming: bool = False,
) -> Union[Run, InactiveRun]:
    """Create a new run — or resume an existing one — and return the handle.

    In a multi-process job only the **global rank 0** creates and writes the
    run. The rank is euler-connector's (``RANK``, ``OMPI_COMM_WORLD_RANK``,
    ``PMI_RANK``, then ``SLURM_PROCID``, else 0). Every other rank gets an
    :class:`InactiveRun`: it takes the same calls, checks their arguments
    and writes nothing, so one script serves every rank. Workers started by
    ``torch.multiprocessing.spawn`` set no rank variable and must set
    ``RANK`` before calling ``init``. ``EULER_TRAIN_ALL_RANKS=1`` makes every
    rank create its own run (each records its ``rank`` in ``meta.json``'s
    ``launch``).

    Parameters
    ----------
    dir:
        Project / output directory.  Each call creates a unique run
        under ``{dir}/runs/{timestamp_id}/``.  When *None* (the
        default), the directory is resolved as:

        1. ``$ET_HOME/<project>`` (if ``$ET_HOME`` is set),
        2. ``~/euler_train/<project>``,

        where ``<project>`` is the git repository name, or the current
        working directory name when not inside a git repo.

        **Run-directory shorthand:** if *dir* points to an existing run
        directory (i.e. it contains a ``meta.json`` file) and *run_id*
        is not provided, the run is automatically resumed — the
        ``run_id`` is read from ``meta.json`` and the project directory
        is derived from the path (``dir/../..``).
    config:
        Hyperparameters — accepts a *dict*, a path to a JSON / YAML file,
        an ``argparse.Namespace``, or a dataclass instance.
    meta:
        Extra user-defined fields merged into ``meta.json``
        (e.g. ``{"description": "baseline", "tags": ["v2"]}``). It cannot
        set ``contract``, ``producer``, ``launch`` or ``experiment``: inside
        an euler-view launch euler-train records the launch
        (``EULER_LAUNCH_ID``, the process's attempt and rank) and its
        experiment (``EULER_EXPERIMENT_ID``) itself.
    output_formats:
        Override auto-inferred save formats.  Keys can be an output type
        (``"depth"``), a slot / aux name (``"transmission"``), or a
        dotted combination (``"depth.pred"``).  Values are ``"png"``,
        ``"npy"``, or ``"npz"``.
    output_visualization:
        Optional PNG rendering policy overrides. Keys resolve the same way
        as *output_formats* (``"depth.pred"`` → ``"depth"`` → ``"pred"``).
        Values can be a string mode (for example ``"percentile"``) or a
        mapping such as ``{"mode": "fixed_range", "vmin": 0, "vmax": 80}``.
    run_id:
        If given, resume an existing run instead of creating a new one.
        The run directory ``{dir}/runs/{run_id}/`` must already exist.
        The existing ``config.json`` is loaded automatically (unless
        *config* is explicitly provided to override it).
    datasets:
        Optional mapping of split name to ``euler_loading.MultiModalDataset``
        instance (e.g. ``{"train": train_ds, "val": val_ds}``).  When
        provided, each split is logged into ``meta.json`` under
        ``datasets[split]`` with per-modality records:
        ``path`` and inferred metadata (``used_as``, ``slot``,
        ``modality_type``).  Hierarchical modalities also include
        ``hierarchy_scope`` and ``applies_to``.  If a dataset implements
        ``describe_for_runlog()``, that contract is used directly.
        Otherwise inference prefers
        ``ds-crawler`` config properties when available, then falls back to
        naming-based heuristics.
    run_name:
        Optional human-readable name for the run.  Stored in ``meta.json``.
    evaluations:
        Optional mapping of evaluation key to evaluation entry.  Each
        entry may contain ``datasets`` (same dataset objects accepted by
        *datasets*), ``name``, ``status``, ``checkpoint``, and
        ``metadata``.  Typically used when resuming a run (via *run_id*)
        for evaluation.  See also :meth:`Run.add_evaluation`.
    mode:
        Optional label for the current process context (for example
        ``"train"``, ``"val"``, or ``"eval"``).  When provided,
        lifecycle fields and crash details are mirrored into
        ``meta.json`` under ``modes[mode]``.
    stream:
        Optional output-stream consumer or config. Passing a mapping
        with ``base_url`` plus either ``stream_token`` or the pair
        ``model_id`` / ``api_token``
        enables best-effort dual-write streaming to the Euler View
        model-run ingest API.
    metric_naming:
        Optional structured metric naming declaration.  When provided,
        stored in ``meta.json`` under ``metric_naming`` and included
        in the stream init event so euler-view can resolve per-metric
        namespaces.  Typically generated by
        ``euler_metric_naming.MetricNamespace.training_naming_config()``.
        A training naming 2.0 declaration (``schema_version`` ``2.x``, from
        a namespace built with ``metrics=``) holds the run to it: every
        logged key is checked once through euler-metric-naming (the
        ``naming`` extra), problems are warned about once and counted in
        ``meta.json["naming_report"]``; values are never dropped.
    pipeline:
        Optional pipeline identity mapping.  When the run is launched by
        an automated pipeline, pass a dict with at least ``attach_id``
        (a non-empty string) so downstream processes can correlate
        file-based artifacts back to the originating pipeline stage.
        Stored in ``meta.json`` under ``pipeline``.  Additional keys
        (e.g. ``stage``, ``pipeline_id``) are preserved as-is.
    modality_roles:
        Optional experiment roles of the logged modalities, keyed by
        modality name: ``{"hazy": "input", "depth": "target"}``.  A value
        is a ``used_as`` string (``condition``, ``input``, ``output``,
        ``target``) or a mapping with ``used_as``, ``slot``, ``task`` (and
        ``hierarchy_scope``/``applies_to`` for conditions).  A key matches
        the full modality name or the part after its last ``.``, so
        ``"depth"`` also covers ``"urbansyn.depth"`` from a mixture.
        Roles are an experiment property, so datasets need not carry them.
        These fill only fields the dataset's ``describe_for_runlog()``
        leaves empty (euler-loading resolves ``Modality(used_as=...)``, the
        head's ``addons.euler_train``/``euler_loading`` roles and its own
        name hints first) and win over euler-train's name heuristics.
        Applies to *datasets*, *evaluations* and :meth:`Run.add_evaluation`.
    strict_naming:
        Raise :class:`NamingError` on the first naming problem instead of
        warning (for CI and smoke runs). Needs a training naming 2.0
        declaration and euler-metric-naming 0.4 or newer.
    """
    rank = _euler_connector.connect().identity.rank
    if rank != 0 and not all_ranks():
        return InactiveRun(rank=rank, config=config, run_name=run_name, mode=mode)
    return Run(
        dir=dir, config=config, meta=meta,
        output_formats=output_formats,
        output_visualization=output_visualization,
        run_id=run_id,
        datasets=datasets, run_name=run_name,
        evaluations=evaluations, mode=mode,
        stream=stream,
        metric_naming=metric_naming,
        pipeline=pipeline,
        modality_roles=modality_roles,
        strict_naming=strict_naming,
    )
