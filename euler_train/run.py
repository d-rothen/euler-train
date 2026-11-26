"""Core Run class – the single object a researcher interacts with."""
from __future__ import annotations

import atexit
import copy
import logging
import os
import re
import secrets
import signal
import sys
import time
import traceback
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import euler_connector

from .serialization import append_jsonl, normalize_config, read_json, write_json
from .lineage import (
    experiment_block,
    launch_block,
    outputs_contract,
    producer,
    run_contract,
)
from .outputs import save_output_tree
from .slurm import get_slurm_info
from .git_info import get_code_ref
from .environment import get_run_environment
from .naming import NamingGuard, require_strict
from .stream import OutputStream, StreamContext, coerce_output_stream
from euler_connector import progress as euler_progress
from ._dataset_contract import normalize_modality_roles

log = logging.getLogger("euler_train")

_DATASET_META_NAMESPACES = ("euler_loading", "euler_train")
#: Key of a validation set (docs/training.md of euler-metric-naming).
_VALIDATION_SET_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_VALIDATION_SET_KIND = "euler.validation_set"
_SELECTION_DIRECTIONS = ("lower", "higher")
#: ``log(mode=...)`` and the file each mode's records go to.
LOG_FILES = {"train": "train.jsonl", "val": "val.jsonl"}
#: GPU statistics ``log()`` adds (under ``sys.train.`` with a naming declaration).
GPU_STAT_KEYS = ("gpu_util_pct", "gpu_mem_util_pct", "gpu_mem_used_gb", "gpu_mem_total_gb")
#: Keys euler-train writes into every record itself; a metric must not use them.
RESERVED_RECORD_KEYS = (
    "step",
    "epoch",
    "wall_time",
    "elapsed_sec",
    *GPU_STAT_KEYS,
    *(f"sys.train.{key}" for key in GPU_STAT_KEYS),
)
#: ``meta.json`` fields euler-train owns; ``meta=`` cannot set them.
_LINEAGE_FIELDS = ("contract", "producer", "launch", "experiment")
_RUN_ID_ATTEMPTS = 100


class Run:
    """A single experiment run backed by a directory on disk.

    Typically created via :func:`euler_train.init` rather than directly:
    ``init`` creates a run on the global rank 0 only, ``Run(...)`` always
    creates one.
    """

    #: Whether this handle writes a run (see :class:`~euler_train.InactiveRun`).
    active = True

    def __init__(
        self,
        dir: str | Path | None = None,
        config: Any = None,
        meta: dict | None = None,
        output_formats: dict[str, str] | None = None,
        output_visualization: dict[str, Any] | None = None,
        gpu_stats_every: int = 100,
        run_id: str | None = None,
        datasets: dict[str, Any] | None = None,
        run_name: str | None = None,
        evaluations: dict[str, dict[str, Any]] | None = None,
        mode: str | None = None,
        stream: Any = None,
        metric_naming: dict[str, Any] | None = None,
        pipeline: dict[str, Any] | None = None,
        modality_roles: Mapping[str, Any] | None = None,
        strict_naming: bool = False,
    ) -> None:
        # Validate the trainer's roles and describe the datasets before
        # anything touches the disk: a dataset that cannot be logged must not
        # leave a half-created run directory behind.
        self._modality_roles = normalize_modality_roles(modality_roles)
        described_datasets = (
            _build_datasets_meta(
                datasets=datasets,
                existing=None,
                modality_roles=self._modality_roles,
            )
            if datasets is not None
            else None
        )
        # ── detect run-directory shorthand ────────────────────────
        # When `dir` points to an existing run directory (contains
        # meta.json) and no explicit `run_id` is provided, treat it
        # as a resume: extract run_id from meta.json and derive the
        # project directory from the path.
        if dir is not None and run_id is None:
            candidate = Path(dir)
            meta_file = candidate / "meta.json"
            if meta_file.is_file():
                existing_meta = read_json(meta_file)
                run_id = existing_meta.get("run_id", candidate.name)
                dir = candidate.parent.parent

        normalized_mode = _normalize_mode(mode)
        if meta:
            managed = sorted(set(meta) & set(_LINEAGE_FIELDS))
            if managed:
                raise ValueError(
                    f"meta= cannot set {managed}: euler-train writes them "
                    "(the run format and the launch that created the run)"
                )
        self.project_dir: Path = Path(dir) if dir is not None else _infer_dir()
        resuming = run_id is not None
        if strict_naming and not resuming:
            # Before anything touches the disk, like the dataset checks above.
            require_strict(metric_naming)
        self._resuming = resuming
        # The process's euler-connector: the launch, this process's rank and attempt.
        self._connector = euler_connector.connect()
        #: Global rank of this process (only rank 0 writes a run, see ``init``).
        self.rank: int = self._connector.identity.rank
        if resuming:
            self.run_id = run_id
            self.dir = self.project_dir / "runs" / self.run_id
            if not self.dir.is_dir():
                raise FileNotFoundError(
                    f"Cannot resume run {self.run_id!r}: "
                    f"directory {self.dir} does not exist"
                )
        else:
            self.run_id, self.dir = _create_run_dir(self.project_dir / "runs")

        self.checkpoint_dir: Path | None = None
        self._output_formats: dict[str, str] = output_formats or {}
        self._output_visualization: dict[str, Any] = output_visualization or {}
        self._start_time = time.time()
        self._finished = False
        self._gpu_handle: Any | None = None
        self._gpu_available: bool | None = None  # None = not yet probed
        self._gpu_stats_every: int = gpu_stats_every
        self.run_name: str | None = run_name
        self.mode: str | None = normalized_mode
        self._pending_updated_at: dict[str, dict[str, Any]] = {}
        self._stream: OutputStream | None = coerce_output_stream(stream)
        self._stream_event_counters: dict[str, int] = {}
        # Stream event ids are unique per run handle: a resumed run counts from
        # 0 again, and the ingest drops an id it has seen as a duplicate.
        self._stream_scope = secrets.token_hex(4)
        self._launch: dict[str, Any] | None = launch_block(self._connector)
        # euler-view progress of training (epoch e of E, steps within it), started
        # by the first training record; euler-connector carries it.
        self._progress: euler_progress.Progress | None = None
        self._progress_totals: dict[str, int | None] = {"epochs": None, "steps_per_epoch": None}
        self._progress_first_epoch = 0
        self._progress_epoch: int | None = None
        self._progress_epoch_first_step = 0

        # ── config ────────────────────────────────────────────────
        if resuming:
            config_path = self.dir / "config.json"
            self.config: dict = read_json(config_path) if config_path.exists() else {}
            if config is not None:
                self.config.update(normalize_config(config))
        else:
            self.config: dict = normalize_config(config)

        config_path = self.dir / "config.json"
        write_json(config_path, self.config)
        self._record_artifact_update(config_path)

        # ── code ref & run environment ───────────────────────────
        code_ref_path = self.dir / "code_ref.json"
        run_environment_path = self.dir / "run_environment.json"
        if resuming:
            self._code_ref_payload = (
                read_json(code_ref_path) if code_ref_path.exists() else None
            )
            self._run_environment_payload = (
                read_json(run_environment_path)
                if run_environment_path.exists()
                else None
            )
        else:
            self._code_ref_payload = get_code_ref()
            write_json(code_ref_path, self._code_ref_payload)
            self._record_artifact_update(code_ref_path)

            self._run_environment_payload = get_run_environment()
            write_json(run_environment_path, self._run_environment_payload)
            self._record_artifact_update(run_environment_path)

        # ── meta ──────────────────────────────────────────────────
        if resuming:
            meta_path = self.dir / "meta.json"
            previous = read_json(meta_path) if meta_path.exists() else {}
            # The launch and experiment that created the run stay; the format
            # and the producer are this writer's.
            self._meta: dict[str, Any] = {
                "contract": run_contract(),
                "producer": producer(),
                **{k: v for k, v in previous.items() if k not in ("contract", "producer")},
            }
            self._meta.update(
                status="running",
                pid=os.getpid(),
                python=sys.version.split()[0],
                command=sys.argv,
            )
            self._clear_terminal_fields(self._meta, status="running")
        else:
            self._meta: dict[str, Any] = {
                "contract": run_contract(),
                "producer": producer(),
                "run_id": self.run_id,
                "run_name": self.run_name,
                "status": "running",
                "start_time": self._start_time,
                "start_iso": _isotime(self._start_time),
                "end_time": None,
                "end_iso": None,
                "duration_sec": None,
                "pid": os.getpid(),
                "python": sys.version.split()[0],
                "command": sys.argv,
                "slurm": get_slurm_info(),
            }
            if self._launch is not None:
                self._meta["launch"] = {**self._launch, "rank": self.rank}
            experiment = experiment_block()
            if experiment is not None:
                self._meta["experiment"] = experiment
        if meta:
            self._meta.update(meta)

        meta_run_name = self._meta.get("run_name")
        if isinstance(meta_run_name, str) or meta_run_name is None:
            self.run_name = meta_run_name

        checkpoint_dir = self._meta.get("checkpoint_dir")
        if isinstance(checkpoint_dir, str) and checkpoint_dir.strip():
            self.checkpoint_dir = Path(checkpoint_dir)

        # ── datasets (optional euler_loading integration) ────────
        if described_datasets is not None:
            existing_datasets = self._meta.get("datasets")
            self._meta["datasets"] = {
                **(existing_datasets if isinstance(existing_datasets, dict) else {}),
                **described_datasets,
            }

        # ── evaluations (optional, typically on resume) ───────
        if evaluations is not None:
            self._meta["evaluations"] = _build_evaluations_meta(
                evaluations=evaluations,
                existing=self._meta.get("evaluations"),
                modality_roles=self._modality_roles,
            )

        # ── metric naming (optional structured naming declaration) ──
        if metric_naming is not None:
            _validate_metric_naming(metric_naming)
            self._meta["metric_naming"] = metric_naming
        # Training naming 2.0 runs are held to their declaration for every key
        # (warned once, counted in naming_report; strict_naming raises).
        self._naming_guard = NamingGuard(
            self._meta.get("metric_naming"),
            strict=strict_naming,
            report=self._meta.get("naming_report"),
        )
        self._validation_sets: dict[str, dict[str, Any]] = {}
        self._sync_naming_report()

        # ── pipeline identity (optional, for automated pipelines) ──
        if pipeline is None:
            pipeline = _pipeline_from_env()
        if pipeline is not None:
            _validate_pipeline(pipeline)
            self._meta["pipeline"] = pipeline

        self._mark_mode_running()
        self._flush_meta()
        self._bind_stream()
        self._emit_stream_init()
        self._setup_hooks()

        verb = "Resumed" if resuming else "Started"
        log.info("%s run %s", verb, self.run_id)
        log.info("  Run dir:     %s", self.dir)
        log.info("  Project dir: %s", self.project_dir)

    # ── evaluations ──────────────────────────────────────────────

    def add_evaluation(
        self,
        key: str,
        *,
        datasets: dict[str, Any] | None = None,
        name: str | None = None,
        status: str | None = None,
        checkpoint: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add or update a single evaluation entry in ``meta.json``.

        Processes *datasets* through the same modality-inference pipeline
        used for top-level ``datasets``.  Other fields are stored as-is.
        """
        entry: dict[str, Any] = {}
        if datasets is not None:
            entry["datasets"] = datasets
        if name is not None:
            entry["name"] = name
        if status is not None:
            entry["status"] = status
        if checkpoint is not None:
            entry["checkpoint"] = checkpoint
        if metadata is not None:
            entry["metadata"] = metadata

        self._meta["evaluations"] = _build_evaluations_meta(
            evaluations={key: entry},
            existing=self._meta.get("evaluations"),
            modality_roles=self._modality_roles,
        )
        self._flush_meta()
        evaluations = self._meta.get("evaluations", {})
        if isinstance(evaluations, dict) and key in evaluations:
            self._emit_stream_event(
                {
                    "type": "meta",
                    "eventId": self._make_stream_event_id("evaluation", key),
                    "patch": {
                        "evaluations": {
                            key: copy.deepcopy(evaluations[key]),
                        },
                    },
                },
            )

    def finish_evaluation(self, key: str, status: str = "completed") -> None:
        """Mark an existing evaluation as finished.

        Raises ``KeyError`` if *key* does not exist in evaluations.
        """
        evals = self._meta.get("evaluations")
        if not isinstance(evals, dict) or key not in evals:
            raise KeyError(
                f"Evaluation {key!r} not found — "
                f"available: {list(evals) if isinstance(evals, dict) else []}"
            )
        evals[key]["status"] = status
        self._flush_meta()
        self._emit_stream_event(
            {
                "type": "meta",
                "eventId": self._make_stream_event_id(
                    "evaluation_status",
                    key,
                    status,
                ),
                "patch": {
                    "evaluations": {
                        key: {
                            "status": status,
                        },
                    },
                },
            },
        )

    # ── logging ───────────────────────────────────────────────────

    def log(
        self,
        metrics: dict[str, Any],
        *,
        step: int,
        epoch: int,
        mode: str = "train",
    ) -> None:
        """Append one record to ``train.jsonl`` (``mode="train"``) or ``val.jsonl`` (``mode="val"``).

        *metrics* is an arbitrary dict of scalar values (losses, learning
        rate, gradient norm, evaluation scores, …).  ``step``, ``epoch``,
        and ``wall_time`` are prepended automatically; ``elapsed_sec`` is
        added for training records, GPU statistics every
        ``gpu_stats_every`` steps.

        Another *mode* raises ``ValueError`` (passes of a validation set go
        to :meth:`log_validation`; ``init(mode=...)`` labels a process). So
        does a metric named like a key euler-train writes itself
        (:data:`RESERVED_RECORD_KEYS`: ``step``, ``epoch``, ``wall_time``,
        ``elapsed_sec`` and the GPU statistics): it would overwrite, or be
        overwritten by, that key.

        A run that declares training naming 2.0 is held to it: every key
        must decompose under a declared namespace and have a definition, and
        every value must be a finite number. A key that does not is still
        written, warned about once and counted in ``naming_report`` (or
        raises with ``strict_naming=True``). Validation scores that an
        evaluator also computes belong in :meth:`log_validation`, never here.
        """
        filename = check_log_call(metrics, mode)
        record: dict[str, Any] = {
            "step": step,
            "epoch": epoch,
            "wall_time": time.time(),
        }
        if mode == "train":
            record["elapsed_sec"] = round(time.time() - self._start_time, 4)
        record.update(metrics)
        if step % self._gpu_stats_every == 0:
            record.update(self._get_gpu_stats())

        self._naming_guard.check_record(filename, record, step)
        self._sync_naming_report()
        log_path = self.dir / filename
        append_jsonl(log_path, record)
        self._record_artifact_update(log_path)
        self._flush_meta()
        self._emit_stream_event(
            {
                "type": "metric",
                "eventId": self._make_stream_event_id(mode, epoch, step),
                "split": mode,
                "records": [copy.deepcopy(record)],
            },
        )
        if mode == "train":
            self._report_progress(step=step, epoch=epoch)

    # ── validation sets ───────────────────────────────────────────

    def declare_validation_set(self, key: str, document: Mapping[str, Any]) -> Path:
        """Declare a validation set and write its document once.

        *document* is the set document of ``docs/training.md`` (§3.2) of
        euler-metric-naming, typically
        ``euler_eval.validation.DepthValidationSet.declaration()``: the
        metricSet and protocol of the evaluation the set's passes stand for.
        It is written to ``validation/<key>/set.json`` and pointed at from
        ``meta.json["validation_sets"][key]``. Declaring a key again (on
        resume) with the same document is a no-op; with a different document
        it raises ``ValueError``, because one set's curve must not mix two
        protocols.

        Returns the path of the set document.
        """
        check_validation_set_declaration(key, document)
        normalized = _json_roundtrip(document)
        set_dir = self.dir / "validation" / key
        set_path = set_dir / "set.json"
        if set_path.exists():
            existing = read_json(set_path)
            if existing != normalized:
                raise ValueError(
                    f"validation set {key!r} was declared with a different document; "
                    "declare a new key for a new protocol"
                )
            first = False
        else:
            self._naming_guard.check_set(key, normalized)
            write_json(set_path, normalized)
            self._record_artifact_update(set_path)
            first = True
        self._validation_sets[key] = normalized
        metric_set = normalized.get("metricSet")
        namespace = metric_set.get("metricNamespace") if isinstance(metric_set, Mapping) else None
        pointer: dict[str, Any] = {
            "schema_version": str(normalized.get("schemaVersion", "1.0")),
            "set": f"validation/{key}/set.json",
            "passes": f"validation/{key}/passes.jsonl",
            "metric_namespace": namespace,
        }
        if isinstance(normalized.get("label"), str):
            pointer["label"] = normalized["label"]
        sets = self._meta.get("validation_sets")
        self._meta["validation_sets"] = {**(sets if isinstance(sets, dict) else {}), key: pointer}
        self._sync_naming_report()
        self._flush_meta()
        if first:
            self._emit_stream_event(
                {
                    "type": "validation_set",
                    "eventId": self._make_stream_event_id("validation_set", key),
                    "key": key,
                    "document": copy.deepcopy(normalized),
                },
            )
        return set_path

    def log_validation(
        self,
        key: str,
        record: Mapping[str, Any] | None = None,
        *,
        step: int | None = None,
        epoch: int | None = None,
        **fields: Any,
    ) -> None:
        """Append one validation pass record to ``validation/<key>/passes.jsonl``.

        *record* is a pass record of ``docs/training.md`` (§3.3) of
        euler-metric-naming, typically
        ``euler_eval.validation.DepthValidationPass.record(...)``; *step*,
        *epoch* and other keyword fields (``metrics``, ``parameters``,
        ``observations``, ``population``, ``per_item``, ``series``) fill or
        override it. ``wall_time`` is added when missing. The set must have
        been declared with :meth:`declare_validation_set` (in this process
        or before a resume). Records are checked against the set document;
        problems are reported like naming problems. Nothing goes to
        ``val.jsonl``: several sets share their metric names.
        """
        document = self._validation_set(key)
        pass_record: dict[str, Any] = dict(record or {})
        if step is not None:
            pass_record["step"] = step
        if epoch is not None:
            pass_record["epoch"] = epoch
        pass_record.update(fields)
        pass_record.setdefault("wall_time", time.time())
        pass_record = _json_roundtrip(pass_record)
        self._naming_guard.check_pass(key, document, pass_record, pass_record.get("step"))
        self._sync_naming_report()
        path = self.dir / "validation" / key / "passes.jsonl"
        append_jsonl(path, pass_record)
        self._record_artifact_update(path)
        self._flush_meta()
        self._emit_stream_event(
            {
                "type": "validation",
                "eventId": self._make_stream_event_id(
                    "validation", key, pass_record.get("step")
                ),
                "key": key,
                "record": copy.deepcopy(pass_record),
            },
        )

    def _validation_set(self, key: str) -> dict[str, Any]:
        document = self._validation_sets.get(key)
        if document is not None:
            return document
        set_path = self.dir / "validation" / str(key) / "set.json"
        if not set_path.exists():
            raise KeyError(
                f"validation set {key!r} is not declared; call declare_validation_set first"
            )
        document = read_json(set_path)
        self._validation_sets[key] = document
        return document

    def _sync_naming_report(self) -> None:
        report = self._naming_guard.report()
        if report is not None:
            self._meta["naming_report"] = report

    # ── progress ──────────────────────────────────────────────────

    def set_progress(
        self,
        *,
        total_epochs: int | None = None,
        steps_per_epoch: int | None = None,
        first_epoch: int = 0,
    ) -> None:
        """Totals for euler-view's progress of this run (epoch e of E, step s of S).

        Without a call, the epochs come from the config (``epochs``,
        ``num_epochs``, ``max_epochs``, ``n_epochs``, ``trainer.max_epochs``,
        ``training.num_epochs``) and the steps per epoch stay unknown.
        *first_epoch* is the ``epoch`` value ``log()`` gets in the first epoch.
        """
        self._progress_totals = {"epochs": total_epochs, "steps_per_epoch": steps_per_epoch}
        self._progress_first_epoch = first_epoch

    def _report_progress(self, *, step: int, epoch: int) -> None:
        if self._progress is None:
            self._progress = euler_progress.start("train")
        if not self._progress.enabled:
            return
        if self._progress_epoch != epoch:
            self._progress_epoch = epoch
            self._progress_epoch_first_step = step
        total_epochs = self._progress_totals["epochs"] or _planned_epochs(self.config)
        self._progress.set_epoch(epoch - self._progress_first_epoch + 1, total_epochs)
        self._progress.update(
            step - self._progress_epoch_first_step + 1,
            self._progress_totals["steps_per_epoch"],
            scope="epoch",
            unit="step",
        )

    # ── GPU stats ─────────────────────────────────────────────────

    def _get_gpu_stats(self) -> dict[str, Any]:
        """Return GPU utilization & memory stats, or {} if unavailable.

        When the run has a ``metric_naming`` declaration, keys are
        namespaced under ``sys.train.*`` so Euler View can resolve them
        against the declared ``sys.train`` namespace. Runs without a
        declaration use the flat key names.
        """
        if self._gpu_available is None:
            try:
                import pynvml

                pynvml.nvmlInit()
                self._gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                self._gpu_available = True
            except Exception:
                self._gpu_available = False
        if not self._gpu_available:
            return {}
        import pynvml

        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(self._gpu_handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._gpu_handle)
            raw = dict(zip(GPU_STAT_KEYS, (
                util.gpu,
                util.memory,
                round(mem.used / 1e9, 3),
                round(mem.total / 1e9, 3),
            )))
        except Exception:
            return {}
        if self._meta.get("metric_naming") is not None:
            return {f"sys.train.{k}": v for k, v in raw.items()}
        return raw

    # ── visual / heavy outputs ────────────────────────────────────

    def save_outputs(
        self,
        *,
        epoch: int | None = None,
        step: int | None = None,
        metadata: dict[str, Any] | None = None,
        **output_types: dict[str, Any],
    ) -> Path:
        """Save prediction / ground-truth / auxiliary arrays to disk.

        Each keyword argument is an *output type* (e.g. ``rgb``, ``depth``)
        whose value is a dict of **slots**::

            run.save_outputs(
                epoch=1, step=500,
                rgb  = dict(pred=pred_img, gt=gt_img),
                depth= dict(pred=depth_map, gt=gt_depth,
                            aux=dict(transmission=t_map)),
            )

        Slot values can also be dicts mapping custom string IDs to
        items, producing named files instead of sequential indices::

            run.save_outputs(
                epoch=1, step=500,
                rgb=dict(pred={"scene_042": img_a, "scene_117": img_b}),
            )

        An optional *metadata* dict attaches source context (dataset,
        split, etc.) to the manifest.  The ``dataset`` key is required
        when *metadata* is provided::

            run.save_outputs(
                epoch=1, step=500,
                metadata={"dataset": "vkitti2", "split": "val"},
                rgb=dict(pred=pred_img),
            )

        Accepted slot keys: ``pred``, ``gt``, ``input``, ``aux``.
        ``aux`` expects a sub-dict of named arrays.

        Returns the directory that was written to.
        """
        if metadata is not None:
            if not isinstance(metadata.get("dataset"), str) or not metadata["dataset"].strip():
                raise ValueError(
                    "metadata must include a non-empty 'dataset' string"
                )
        parts: list[str] = []
        if epoch is not None:
            parts.append(f"epoch_{epoch}")
        if step is not None:
            parts.append(f"step_{step}")
        dirname = "_".join(parts) or "unspecified"
        base = self.dir / "outputs" / dirname

        manifest_types: dict[str, Any] = {}
        for output_type, slots in output_types.items():
            if slots is None:
                continue
            slot_manifest = save_output_tree(
                base / output_type,
                slots,
                self._output_formats,
                self._output_visualization,
                output_type,
            )
            if slot_manifest:
                manifest_types[output_type] = slot_manifest
        if manifest_types:
            manifest: dict[str, Any] = {
                "contract": outputs_contract(),
                "epoch": epoch,
                "step": step,
                "output_types": manifest_types,
                "format_overrides": dict(self._output_formats),
                "visualization_overrides": {
                    k: dict(v) if isinstance(v, Mapping) else v
                    for k, v in self._output_visualization.items()
                } if self._output_visualization else {},
            }
            if metadata is not None:
                manifest["metadata"] = metadata
            write_json(base / "manifest.json", manifest)
        if base.exists():
            self._record_artifact_update(base)
            self._flush_meta()
            if manifest_types and epoch is not None and step is not None:
                self._emit_stream_event(
                    {
                        "type": "output_snapshot",
                        "eventId": self._make_stream_event_id(
                            "outputs",
                            epoch,
                            step,
                        ),
                        "snapshot": {
                            "contract": outputs_contract(),
                            "epoch": epoch,
                            "step": step,
                            "output_types": manifest_types,
                            **({"metadata": metadata} if metadata is not None else {}),
                        },
                    },
                )
        return base

    def save_outputs_from_batch(
        self,
        *,
        batch: Mapping[str, Any],
        epoch: int | None = None,
        step: int | None = None,
        metadata: Mapping[str, Any] | None = None,
        dataset: Any = None,
        id_schema: Mapping[str, Any] | None = None,
        n: int | None = None,
        sample_ids: list[str] | None = None,
        include_id_schema: bool = True,
        **output_types: Mapping[str, Any] | None,
    ) -> Path:
        """Convenience wrapper around :meth:`save_outputs` for collated batches.

        Pulls per-sample ids from *batch* (preferring ``full_id`` over ``id``,
        as produced by ``euler_loading.MultiModalDataset``), wraps each
        per-slot tensor as a ``{sample_id: item}`` mapping so output files are
        named, and — when *dataset* or an explicit *id_schema* is supplied —
        merges the id-construction schema under ``metadata["id_schema"]`` so
        downstream tooling can match ids back to their ds-crawler origin.

        The *dataset* argument is duck-typed through ``describe_id_schema()``;
        there is no import-time dependency on euler-loading.

        Args:
            batch: Collated batch dict with ``full_id`` or ``id`` as
                   ``list[str]`` (PyTorch's default collate behavior).
            epoch: Forwarded to :meth:`save_outputs`.
            step: Forwarded to :meth:`save_outputs`.
            metadata: Base metadata. Existing keys take precedence over the
                      auto-injected ``id_schema``.
            dataset: Optional dataset exposing ``describe_id_schema()``.
            id_schema: Explicit id-schema override.
            n: Optional batch-prefix length; defaults to the full batch.
            sample_ids: Explicit id list overriding batch extraction.
            include_id_schema: When *False*, skip id-schema injection.
            **output_types: Per-output-type slot dicts (same shape as
                            :meth:`save_outputs`).

        Returns:
            The directory that was written to.
        """
        from .outputs_from_batch import save_outputs_from_batch as _impl

        return _impl(
            self,
            batch=batch,
            epoch=epoch,
            step=step,
            metadata=metadata,
            dataset=dataset,
            id_schema=id_schema,
            n=n,
            sample_ids=sample_ids,
            include_id_schema=include_id_schema,
            **output_types,
        )

    # ── checkpoints ───────────────────────────────────────────────

    def init_checkpoint_dir(self, base: str | Path | None = None) -> Path:
        """Set up an external checkpoint directory and record it in meta.

        Parameters
        ----------
        base:
            Explicit base path.  When *None*, the base is resolved as:

            1. ``$SCRATCH/euler_train/<project>/checkpoints``
            2. ``<project_dir>/checkpoints`` (same volume as logs).

        A subdirectory named after :attr:`run_name` (slugified) — or
        :attr:`run_id` when no name is set — is appended automatically.
        Fresh runs auto-disambiguate collisions by appending a suffix
        derived from :attr:`run_id`. Resumed runs reuse the recorded
        ``checkpoint_dir`` when available.

        Returns the created directory path.
        """
        if self.checkpoint_dir is not None:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            self._meta["checkpoint_dir"] = str(self.checkpoint_dir)
            self._record_artifact_update(self.checkpoint_dir)
            self._flush_meta()
            log.info("Checkpoint dir: %s", self.checkpoint_dir)
            return self.checkpoint_dir

        if base is not None:
            ckpt_base = Path(base)
        else:
            ckpt_base = _infer_checkpoint_base(self.project_dir)

        slug = _checkpoint_dir_slug(self.run_name, self.run_id)
        self.checkpoint_dir = ckpt_base / slug
        if not self._resuming:
            self.checkpoint_dir = _disambiguate_path(
                self.checkpoint_dir,
                suffix=_slugify(self.run_id),
            )
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._meta["checkpoint_dir"] = str(self.checkpoint_dir)
        self._record_artifact_update(self.checkpoint_dir)
        self._flush_meta()
        log.info("Checkpoint dir: %s", self.checkpoint_dir)
        return self.checkpoint_dir

    def save_checkpoint(
        self,
        model: Any,
        *,
        epoch: int,
        step: int,
        optimizer: Any = None,
        selection: Mapping[str, Any] | None = None,
        **extra: Any,
    ) -> Path:
        """Save a checkpoint to ``epoch_{N}.pt``.

        When :meth:`init_checkpoint_dir` has been called, checkpoints are
        written there.  Otherwise they fall back to
        ``<run_dir>/checkpoints/``.

        If *model* (or *optimizer*) exposes ``.state_dict()``, it is called
        automatically.  Extra keyword arguments are included in the saved
        dict. *selection* records how the checkpoint was selected (see
        :meth:`log_saved_checkpoint`): ``{"metric", "value", "direction",
        "validation_set", "is_best"}``.
        """
        import torch

        ckpt_dir = self.checkpoint_dir or self.dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / f"epoch_{epoch}.pt"

        state: dict[str, Any] = {"epoch": epoch, "step": step}
        state["model"] = (
            model.state_dict() if hasattr(model, "state_dict") else model
        )
        if optimizer is not None:
            state["optimizer"] = (
                optimizer.state_dict()
                if hasattr(optimizer, "state_dict")
                else optimizer
            )
        state.update(extra)
        torch.save(state, path)
        selection = dict(selection or {})
        self.log_saved_checkpoint(
            path,
            epoch=epoch,
            step=step,
            is_best=bool(selection.pop("is_best", False)),
            selection_metric=selection.pop("metric", None),
            selection_value=selection.pop("value", None),
            selection_direction=selection.pop("direction", None),
            validation_set=selection.pop("validation_set", None),
        )
        if selection:
            raise ValueError(f"unknown selection fields: {sorted(selection)}")
        return path

    def log_saved_checkpoint(
        self,
        path: str | Path,
        *,
        epoch: int,
        step: int,
        is_best: bool = False,
        selection_metric: str | None = None,
        selection_value: float | None = None,
        selection_direction: str | None = None,
        validation_set: str | None = None,
    ) -> None:
        """Record a saved checkpoint in ``meta.json``.

        Call this after saving a checkpoint yourself, or let
        :meth:`save_checkpoint` call it automatically.  When *is_best*
        is ``True``, any previous checkpoint marked as best is cleared.

        How the checkpoint was selected can be recorded with it:
        *selection_metric* (the full metric name the selection read, e.g. a
        validation set's ``sparsedepth.eval.metric.standard.image_mean.absrel``),
        *selection_value* (its value here), *selection_direction* (``lower``
        or ``higher``, best taken from the metric's definition) and
        *validation_set* (the set's key when the metric is one of its names).
        """
        check_checkpoint_selection(selection_metric, selection_direction)
        checkpoint_path = Path(path)
        checkpoints: list[dict[str, Any]] = self._meta.get("checkpoints", [])

        if is_best:
            for entry in checkpoints:
                entry.pop("is_best", None)

        record: dict[str, Any] = {
            "path": str(checkpoint_path),
            "epoch": epoch,
            "step": step,
        }
        if is_best:
            record["is_best"] = True
        selection = {
            "selection_metric": selection_metric,
            "selection_value": selection_value,
            "selection_direction": selection_direction,
            "validation_set": validation_set,
        }
        record.update({field: value for field, value in selection.items() if value is not None})

        checkpoints.append(record)
        self._meta["checkpoints"] = checkpoints
        self._record_artifact_update(checkpoint_path)
        self._flush_meta()
        self._emit_stream_event(
            {
                "type": "checkpoint",
                "eventId": self._make_stream_event_id(
                    "checkpoint",
                    epoch,
                    step,
                ),
                "checkpoint": copy.deepcopy(record),
            },
        )

    # ── architecture export ─────────────────────────────────────────

    def log_architecture(
        self,
        model: Any,
        dummy_input: Any,
    ) -> Path:
        """Export the model architecture to a lightweight ONNX file.

        The resulting ``architecture.onnx`` is optimized for Netron:
        redundant nodes are removed, operator fusions are applied, and
        weight tensors are stripped so only the graph topology remains.

        Requires the ``[architecture]`` optional dependencies
        (``onnx``, ``onnxruntime``, ``onnxsim``).

        Parameters
        ----------
        model:
            A PyTorch ``nn.Module``.
        dummy_input:
            Example input tensor(s) matching the model's forward signature.

        Returns
        -------
        Path
            Path to the saved ``architecture.onnx`` file.
        """
        from .architecture import export_architecture

        output_path = export_architecture(
            model, dummy_input, self.dir / "architecture.onnx"
        )
        self._meta["architecture"] = "architecture.onnx"
        self._record_artifact_update(output_path)
        self._flush_meta()
        return output_path

    # ── lifecycle ─────────────────────────────────────────────────

    def finish(self, status: str = "completed") -> None:
        """Mark the run as finished and write final metadata."""
        if self._finished:
            return
        self._finished = True
        self._teardown_hooks()
        if self._progress is not None:
            self._progress.close(done=status == "completed")
        end = time.time()
        duration = round(end - self._start_time, 3)
        self._meta.update(
            status=status,
            end_time=end,
            end_iso=_isotime(end),
            duration_sec=duration,
        )
        self._clear_terminal_fields(self._meta, status=status)
        self._finish_mode(status=status, end=end, duration=duration)
        self._flush_meta()
        self._emit_stream_event(
            {
                "type": "finish",
                "eventId": self._make_stream_event_id("finish", status),
                "status": status,
                "patch": self._build_finish_patch(),
            },
            flush=True,
        )
        self._close_stream()

    def detach(self) -> None:
        """Disconnect from the run without changing its status.

        Tears down process hooks (atexit, signals, excepthook) so this
        process can exit without marking the run as completed or crashed.
        Any pending meta changes (e.g. evaluation entries) are flushed
        first.  The run's ``status``, ``end_time``, and ``duration_sec``
        are left untouched.

        Use this instead of :meth:`finish` when the run was resumed
        solely to attach evaluations while training is still active
        elsewhere.
        """
        if self._finished:
            return
        self._finished = True
        self._teardown_hooks()
        self._flush_meta()
        self._close_stream()

    # ── context manager ───────────────────────────────────────────

    def __enter__(self) -> Run:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if not self._finished:
            if exc_type is not None:
                self._record_terminal_error(
                    error=f"{exc_type.__name__}: {exc_val}",
                    tb_text=traceback.format_exc(),
                )
                self.finish(status="crashed")
            else:
                self.finish()
        return False  # never suppress exceptions

    # ── process hooks (atexit / signals / excepthook) ────────────

    def _setup_hooks(self) -> None:
        """Install process-level hooks so meta.json is updated on any exit."""
        atexit.register(self._on_exit)
        self._original_excepthook = sys.excepthook
        sys.excepthook = self._on_exception
        self._prev_sigterm = None
        self._prev_sigint = None
        try:
            self._prev_sigterm = signal.signal(signal.SIGTERM, self._on_signal)
            self._prev_sigint = signal.signal(signal.SIGINT, self._on_signal)
        except ValueError:
            pass  # not on main thread

    def _teardown_hooks(self) -> None:
        atexit.unregister(self._on_exit)
        sys.excepthook = self._original_excepthook
        try:
            if self._prev_sigterm is not None:
                signal.signal(signal.SIGTERM, self._prev_sigterm)
            if self._prev_sigint is not None:
                signal.signal(signal.SIGINT, self._prev_sigint)
        except ValueError:
            pass

    def _on_exit(self) -> None:
        if not self._finished:
            self.finish()

    def _on_exception(self, exc_type, exc_value, exc_tb) -> None:
        if not self._finished:
            self._record_terminal_error(
                error=f"{exc_type.__name__}: {exc_value}",
                tb_text="".join(
                    traceback.format_exception(exc_type, exc_value, exc_tb)
                ),
            )
            self.finish(status="crashed")
        self._original_excepthook(exc_type, exc_value, exc_tb)

    def _on_signal(self, signum, frame) -> None:
        if not self._finished:
            sig_name = signal.Signals(signum).name
            self._record_terminal_error(error=f"Signal: {sig_name}")
            self.finish(status="interrupted")
        sys.exit(128 + signum)

    # ── internals ─────────────────────────────────────────────────

    def _mark_mode_running(self) -> None:
        if self.mode is None:
            return

        self._modes_meta()[self.mode] = {
            "status": "running",
            "start_time": self._start_time,
            "start_iso": _isotime(self._start_time),
            "end_time": None,
            "end_iso": None,
            "duration_sec": None,
            "pid": os.getpid(),
            "command": sys.argv,
        }
        if self._launch is not None:
            # The launch of the process in this mode (a resume may be another launch).
            self._modes_meta()[self.mode]["launch"] = {**self._launch, "rank": self.rank}

    def _finish_mode(self, *, status: str, end: float, duration: float) -> None:
        if self.mode is None:
            return

        mode_meta = self._modes_meta().get(self.mode)
        if not isinstance(mode_meta, dict):
            self._mark_mode_running()
            mode_meta = self._modes_meta()[self.mode]

        mode_meta.update(
            status=status,
            end_time=end,
            end_iso=_isotime(end),
            duration_sec=duration,
        )
        self._clear_terminal_fields(mode_meta, status=status)

    def _record_terminal_error(
        self,
        *,
        error: str,
        tb_text: str | None = None,
    ) -> None:
        self._meta["error"] = error
        if tb_text is None:
            self._meta.pop("traceback", None)
        else:
            self._meta["traceback"] = tb_text

        if self.mode is None:
            return

        mode_meta = self._modes_meta().get(self.mode)
        if not isinstance(mode_meta, dict):
            self._mark_mode_running()
            mode_meta = self._modes_meta()[self.mode]

        mode_meta["error"] = error
        if tb_text is None:
            mode_meta.pop("traceback", None)
        else:
            mode_meta["traceback"] = tb_text

    @staticmethod
    def _clear_terminal_fields(target: dict[str, Any], *, status: str) -> None:
        if status in {"running", "completed"}:
            target.pop("error", None)
            target.pop("traceback", None)
            return
        if status == "interrupted":
            target.pop("traceback", None)

    def _modes_meta(self) -> dict[str, Any]:
        modes = self._meta.get("modes")
        if isinstance(modes, dict):
            return modes

        modes = {}
        self._meta["modes"] = modes
        return modes

    def _updated_at_store(self) -> dict[str, Any]:
        if not hasattr(self, "_meta"):
            return self._pending_updated_at

        updated_at = self._meta.get("updated_at")
        if not isinstance(updated_at, dict):
            updated_at = {}
            self._meta["updated_at"] = updated_at

        if self._pending_updated_at:
            updated_at.update(self._pending_updated_at)
            self._pending_updated_at.clear()

        return updated_at

    def _record_artifact_update(
        self,
        path: str | Path,
        *,
        when: float | None = None,
    ) -> None:
        artifact_path = Path(path)
        ts = when if when is not None else _artifact_mtime(artifact_path)
        if ts is None:
            ts = time.time()
        self._updated_at_store()[self._artifact_key(artifact_path)] = (
            _updated_at_entry(ts)
        )

    def _artifact_key(self, path: Path) -> str:
        if path.is_absolute():
            try:
                return path.relative_to(self.dir).as_posix()
            except ValueError:
                return str(path)
        return path.as_posix()

    def _flush_meta(self) -> None:
        self._record_artifact_update(self.dir / "meta.json", when=time.time())
        write_json(self.dir / "meta.json", self._meta)

    def _bind_stream(self) -> None:
        if self._stream is None:
            return
        self._stream.bind(
            StreamContext(
                run_id=self.run_id,
                project_dir=self.project_dir,
                runs_dir=self.dir.parent,
                run_dir=self.dir,
                meta=copy.deepcopy(self._meta),
                config=copy.deepcopy(self.config),
                code_ref=copy.deepcopy(self._code_ref_payload),
                run_environment=copy.deepcopy(self._run_environment_payload),
            ),
        )

    def _emit_stream_init(self) -> None:
        tags = self._extract_stream_tags()
        self._emit_stream_event(
            {
                "type": "init",
                "eventId": self._make_stream_event_id("init"),
                "meta": copy.deepcopy(self._meta),
                "config": copy.deepcopy(self.config),
                "codeRef": copy.deepcopy(self._code_ref_payload),
                "runEnvironment": copy.deepcopy(self._run_environment_payload),
                "tags": tags,
            },
            flush=True,
        )

    def _emit_stream_event(
        self,
        event: dict[str, Any],
        *,
        flush: bool = False,
    ) -> None:
        if self._stream is None:
            return
        self._stream.emit(event)
        if flush:
            self._stream.flush()

    def _close_stream(self) -> None:
        if self._stream is None:
            return
        self._stream.close()

    def _extract_stream_tags(self) -> list[str] | None:
        raw_tags = self._meta.get("tags")
        if not isinstance(raw_tags, list):
            return None
        tags = [
            str(tag).strip()
            for tag in raw_tags
            if isinstance(tag, str) and str(tag).strip()
        ]
        return tags or None

    def _build_finish_patch(self) -> dict[str, Any]:
        patch = {
            "end_time": self._meta.get("end_time"),
            "end_iso": self._meta.get("end_iso"),
            "duration_sec": self._meta.get("duration_sec"),
        }

        if "error" in self._meta:
            patch["error"] = self._meta["error"]
        if "traceback" in self._meta:
            patch["traceback"] = self._meta["traceback"]

        if self.mode is not None:
            modes = self._meta.get("modes")
            if isinstance(modes, dict) and self.mode in modes:
                patch["modes"] = {
                    self.mode: copy.deepcopy(modes[self.mode]),
                }

        return patch

    def _make_stream_event_id(self, prefix: str, *parts: Any) -> str:
        counter = self._stream_event_counters.get(prefix, 0)
        self._stream_event_counters[prefix] = counter + 1
        tokens = [prefix]
        tokens.extend(
            str(part)
            for part in parts
            if part is not None and str(part).strip()
        )
        tokens.append(str(counter))
        return f"{':'.join(tokens)}@{self._stream_scope}"

    def __repr__(self) -> str:
        return f"Run(id={self.run_id!r}, dir={str(self.dir)!r}, status={self._meta['status']!r})"


def _infer_dir() -> Path:
    """Derive a default output directory from the git repo name or cwd.

    Returns ``<base>/<project_name>`` where *base* is resolved as:

    1. ``$ET_HOME`` environment variable (if set),
    2. ``~/euler_train`` (default).

    *project_name* is the git repository name, or the current working
    directory name when not inside a git repository.
    """
    et_home = os.environ.get("ET_HOME")
    base = Path(et_home) if et_home else Path.home() / "euler_train"

    from .git_info import _git

    toplevel = _git("rev-parse", "--show-toplevel")
    if toplevel is not None:
        project = Path(toplevel).name
    else:
        project = Path.cwd().name
    return base / project


def _infer_checkpoint_base(project_dir: Path) -> Path:
    """Derive a base directory for checkpoints.

    Resolution order:

    1. ``$SCRATCH/euler_train/<project>/checkpoints``
    2. ``<project_dir>/checkpoints`` (same volume as logs).
    """
    scratch = os.environ.get("SCRATCH")
    if scratch:
        project = project_dir.name
        return Path(scratch) / "euler_train" / project / "checkpoints"
    return project_dir / "checkpoints"


def _checkpoint_dir_slug(run_name: str | None, run_id: str) -> str:
    """Return the preferred leaf name for a checkpoint directory."""
    return _slugify(run_name) if run_name else run_id


def _disambiguate_path(path: Path, *, suffix: str) -> Path:
    """Return *path* or a collision-free sibling with *suffix* appended."""
    if not path.exists():
        return path

    candidate = path.with_name(f"{path.name}-{suffix}")
    counter = 2
    while candidate.exists():
        candidate = path.with_name(f"{path.name}-{suffix}-{counter}")
        counter += 1
    return candidate


def _slugify(text: str) -> str:
    """Turn *text* into a filesystem-safe slug."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return slug or "unnamed"


def _generate_run_id() -> str:
    ts = time.strftime("%Y-%m-%d_%H-%M-%S")
    suffix = secrets.token_hex(2)
    return f"{ts}_{suffix}"


def _create_run_dir(runs_dir: Path) -> tuple[str, Path]:
    """A new run id and its directory, created exclusively.

    Two processes starting in the same second (SLURM array tasks) may draw
    the same id; the one that loses the race draws again rather than
    writing into the other's run.
    """
    runs_dir.mkdir(parents=True, exist_ok=True)
    for _ in range(_RUN_ID_ATTEMPTS):
        run_id = _generate_run_id()
        run_dir = runs_dir / run_id
        try:
            run_dir.mkdir()
        except FileExistsError:
            continue
        return run_id, run_dir
    raise RuntimeError(f"could not create a new run directory below {runs_dir}")


def check_log_call(metrics: Any, mode: str) -> str:
    """The file ``Run.log`` appends to; raises for a call it must refuse."""
    filename = LOG_FILES.get(mode) if isinstance(mode, str) else None
    if filename is None:
        raise ValueError(
            f"log(mode={mode!r}): mode is 'train' (train.jsonl) or 'val' (val.jsonl). "
            "Passes of a validation set go to log_validation(); init(mode=...) "
            "labels the process"
        )
    if not isinstance(metrics, Mapping):
        raise TypeError(f"log() takes a mapping of metrics, not {type(metrics).__name__}")
    reserved = sorted(key for key in metrics if key in RESERVED_RECORD_KEYS)
    if reserved:
        raise ValueError(
            f"log(): {reserved} {'is a key' if len(reserved) == 1 else 'are keys'} "
            "euler-train writes into every record itself (step, epoch, wall_time, "
            "elapsed_sec, GPU statistics); pass step=/epoch= as arguments and "
            "rename other metrics"
        )
    return filename


def check_validation_set_declaration(key: Any, document: Any) -> None:
    if not (isinstance(key, str) and _VALIDATION_SET_KEY_RE.match(key)):
        raise ValueError("a validation set key must match [a-z0-9][a-z0-9_-]{0,63}")
    if not isinstance(document, Mapping) or document.get("kind") != _VALIDATION_SET_KIND:
        raise ValueError(f"a validation set document has kind {_VALIDATION_SET_KIND!r}")
    if document.get("key", key) != key:
        raise ValueError(
            f"the document declares key {document.get('key')!r}, not {key!r}"
        )


def check_checkpoint_selection(selection_metric: Any, selection_direction: Any) -> None:
    if selection_direction is not None and selection_direction not in _SELECTION_DIRECTIONS:
        raise ValueError("selection_direction must be 'lower' or 'higher'")
    if selection_metric is not None and not isinstance(selection_metric, str):
        raise TypeError("selection_metric must be a metric name")


def _isotime(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts))


def _updated_at_entry(ts: float) -> dict[str, Any]:
    return {
        "time": ts,
        "iso": _isotime(ts),
    }


def _artifact_mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _planned_epochs(config: Mapping[str, Any] | None) -> int | None:
    """Planned epochs from a trainer config (the keys euler-view reads, plus dehaze-baseline's)."""
    if not isinstance(config, Mapping):
        return None
    nested = [config.get(key) for key in ("trainer", "training")]
    candidates = [config.get(key) for key in ("epochs", "num_epochs", "max_epochs", "n_epochs")]
    candidates += [section.get(key) for section in nested if isinstance(section, Mapping) for key in ("max_epochs", "num_epochs")]
    for value in candidates:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def _normalize_mode(mode: str | None) -> str | None:
    if mode is None:
        return None

    normalized = str(mode).strip()
    if not normalized:
        raise ValueError("mode must be a non-empty string when provided")
    return normalized


def _json_roundtrip(value: Any) -> Any:
    """*value* as it reads back from a JSON file (tuples become lists, …)."""
    import json

    from .serialization import _json_default

    return json.loads(json.dumps(value, default=_json_default))


def _validate_metric_naming(value: Any) -> None:
    """Lightweight structural validation of a metric_naming payload."""
    if not isinstance(value, dict):
        raise TypeError("metric_naming must be a dict")
    namespaces = value.get("namespaces")
    if not isinstance(namespaces, dict):
        raise ValueError(
            "metric_naming must contain a 'namespaces' dict"
        )
    for ns_key, ns_decl in namespaces.items():
        if not isinstance(ns_key, str):
            raise ValueError(
                f"metric_naming namespace key must be a string, got {type(ns_key).__name__}"
            )
        if not isinstance(ns_decl, dict):
            raise ValueError(
                f"metric_naming namespace {ns_key!r} must be a dict"
            )


def _pipeline_from_env() -> dict[str, Any] | None:
    """Build a pipeline dict from ``$EULER_SESSION_ID`` when set."""
    session_id = os.environ.get("EULER_SESSION_ID", "").strip()
    if not session_id:
        return None
    return {"attach_id": session_id}


def _validate_pipeline(value: Any) -> None:
    """Validate the pipeline identity payload."""
    if not isinstance(value, dict):
        raise TypeError("pipeline must be a dict")
    attach_id = value.get("attach_id")
    if not isinstance(attach_id, str) or not attach_id.strip():
        raise ValueError(
            "pipeline must contain a non-empty 'attach_id' string"
        )


def _build_datasets_meta(
    datasets: Mapping[str, Any],
    existing: Any,
    *,
    modality_roles: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    merged: dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}
    modality_roles = normalize_modality_roles(modality_roles)  # idempotent

    # Describe every split before raising, so one error lists every modality
    # that lacks a role instead of one per training attempt.
    missing: list[_MissingField] = []
    for split, dataset in datasets.items():
        split_name = str(split)
        try:
            merged[split_name] = _describe_dataset(
                dataset, modality_roles=modality_roles,
            )
        except MissingModalityFieldsError as exc:
            missing.extend(item._replace(split=split_name) for item in exc.missing)
    if missing:
        raise MissingModalityFieldsError(missing)

    return merged


def _build_evaluations_meta(
    evaluations: Mapping[str, Mapping[str, Any]],
    existing: Any,
    *,
    modality_roles: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    merged: dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}
    for eval_key, eval_entry in evaluations.items():
        merged[str(eval_key)] = _build_single_evaluation(
            eval_entry, merged.get(str(eval_key)),
            modality_roles=modality_roles,
        )
    return merged


def _build_single_evaluation(
    entry: Mapping[str, Any],
    existing: Any,
    *,
    modality_roles: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}

    raw_datasets = entry.get("datasets")
    if raw_datasets is not None:
        result["datasets"] = _build_datasets_meta(
            datasets=raw_datasets,
            existing=result.get("datasets"),
            modality_roles=modality_roles,
        )

    for field in ("name", "status", "checkpoint", "metadata"):
        if field in entry:
            result[field] = entry[field]

    return result


_REQUIRED_MODALITY_FIELDS = ("used_as", "modality_type", "slot")


class _MissingField(NamedTuple):
    split: str | None
    name: str
    path: str
    metadata_scope: str | None
    fields: tuple[str, ...]


class MissingModalityFieldsError(ValueError):
    """Logged modalities lack ``used_as``/``modality_type``/``slot``.

    Lists every affected modality of every split at once.
    """

    def __init__(self, missing: list[_MissingField]) -> None:
        self.missing = list(missing)
        super().__init__(_format_missing_fields(self.missing))


def _root_missing_fields(entry: Mapping[str, Any]) -> tuple[str, ...]:
    """Fields to report: ``slot`` is derived from the other two."""
    roots = tuple(f for f in ("used_as", "modality_type") if not entry.get(f))
    if roots:
        return roots
    return ("slot",) if not entry.get("slot") else ()


def _collect_missing_fields(
    entries: dict[str, dict[str, Any]],
) -> list[_MissingField]:
    missing: list[_MissingField] = []
    for name, entry in entries.items():
        fields = _root_missing_fields(entry)
        if fields:
            missing.append(
                _MissingField(
                    split=None,
                    name=name,
                    path=str(entry.get("path", "<unknown>")),
                    metadata_scope=_as_non_empty_str(entry.get("metadata_scope")),
                    fields=fields,
                )
            )
    return missing


def _format_missing_fields(missing: list[_MissingField]) -> str:
    count = len(missing)
    lines = [
        f"euler-train cannot log {count} modalit{'y' if count == 1 else 'ies'}: "
        "each logged modality needs 'used_as', 'modality_type' and 'slot'."
    ]
    role_keys: list[str] = []
    for item in missing:
        where = f"path: {item.path}"
        if item.metadata_scope:
            where += f", scope: {item.metadata_scope}"
        split = f"{item.split}: " if item.split else ""
        noun = "field" if len(item.fields) == 1 else "fields"
        fields = ", ".join(repr(f) for f in item.fields)
        lines.append(
            f"  - {split}Modality {item.name!r} ({where}): "
            f"missing required {noun} {fields}"
        )
        if "used_as" in item.fields or item.fields == ("slot",):
            key = _role_key_hint(item.name)
            if key not in role_keys:
                role_keys.append(key)
    if role_keys:
        example = ", ".join(f'"{key}": "<role>"' for key in role_keys)
        lines += [
            "No role was found: neither the euler-loading Modality (used_as=...), "
            "the dataset head (addons.euler_train / addons.euler_loading) nor "
            "the modality name provides one. Declare the role each modality "
            "plays in this experiment, once per run:",
            f"    euler_train.init(..., modality_roles={{{example}}})",
            "<role> is one of condition, input, output, target, or a mapping "
            "with used_as, slot and task. A key matches the full modality name "
            "or the part after its last '.' ('depth' matches 'urbansyn.depth'). "
            "Roles from the Modality or the head take precedence.",
        ]
    if any("modality_type" in item.fields for item in missing):
        lines.append(
            "'modality_type' comes from Modality(modality_type=...) or the "
            "dataset head's modality.key."
        )
    return "\n".join(lines)


def _role_key_hint(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def _role_layers(
    name: str,
    modality_roles: Mapping[str, Mapping[str, Any]] | None,
) -> list[Mapping[str, Any]]:
    """Trainer-declared roles for *name*: exact name first, then its leaf.

    ``MixedDataset``-style wrappers log modalities as ``<source>.<modality>``,
    so ``{"depth": "target"}`` covers ``urbansyn.depth`` and ``rds.depth``
    alike, while ``{"urbansyn.depth": ...}`` targets one source.
    """
    if not modality_roles:
        return []
    role = modality_roles.get(name)
    if role is None and "." in name:
        role = modality_roles.get(name.rsplit(".", 1)[-1])
    return [role] if role else []


def _enrich_contract_entries(
    entries: dict[str, dict[str, Any]],
    ds_crawler_cache: dict[str, dict[str, Any]],
    *,
    is_hierarchical: bool,
    modality_roles: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    """Fill missing required fields of contract entries.

    Values already in an entry are never replaced. Gaps are filled from the
    ds-crawler head properties, then from the trainer's *modality_roles*,
    then from naming heuristics.
    """
    for name, entry in entries.items():
        missing = [f for f in _REQUIRED_MODALITY_FIELDS if not entry.get(f)]
        if not missing:
            continue

        path = entry.get("path")
        if not path:
            continue

        descriptor = _get_ds_crawler_descriptor(path, ds_crawler_cache)
        properties = _properties_with_namespaces(descriptor.get("properties"))
        properties += _role_layers(name, modality_roles)

        if "used_as" in missing:
            used_as, _ = _infer_used_as(
                name=name,
                properties=properties,
                is_hierarchical=is_hierarchical,
            )
            if used_as:
                entry["used_as"] = used_as

        if "modality_type" in missing:
            modality_type, _ = _infer_modality_type(
                name=name,
                path=path,
                descriptor=descriptor,
                properties=properties,
            )
            if modality_type:
                entry["modality_type"] = modality_type

        if "slot" in missing:
            used_as_val = entry.get("used_as")
            modality_type_val = entry.get("modality_type")
            if used_as_val and modality_type_val:
                slot = _infer_slot(
                    name=name,
                    used_as=used_as_val,
                    modality_type=modality_type_val,
                    properties=properties,
                )
                if slot:
                    entry["slot"] = slot


def _describe_dataset(
    dataset: Any,
    *,
    modality_roles: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    described = _describe_dataset_via_contract(dataset)
    if described is not None:
        ds_crawler_cache: dict[str, dict[str, Any]] = {}
        _enrich_contract_entries(
            described.get("modalities", {}), ds_crawler_cache,
            is_hierarchical=False,
            modality_roles=modality_roles,
        )
        _enrich_contract_entries(
            described.get("hierarchical_modalities", {}), ds_crawler_cache,
            is_hierarchical=True,
            modality_roles=modality_roles,
        )
        missing = _collect_missing_fields(described.get("modalities", {}))
        missing += _collect_missing_fields(
            described.get("hierarchical_modalities", {})
        )
        if missing:
            raise MissingModalityFieldsError(missing)
        return described

    modality_paths = _extract_modality_paths(
        dataset=dataset,
        method_name="modality_paths",
        attr_name="_modalities",
    )
    hierarchical_paths = _extract_modality_paths(
        dataset=dataset,
        method_name="hierarchical_modality_paths",
        attr_name="_hierarchical_modalities",
    )
    hierarchical_levels = _extract_hierarchical_levels(dataset)

    regular_names = list(modality_paths.keys())
    ds_crawler_meta_cache: dict[str, dict[str, Any]] = {}

    modalities: dict[str, dict[str, Any]] = {}
    for name, path in modality_paths.items():
        descriptor = _get_ds_crawler_descriptor(path, ds_crawler_meta_cache)
        modalities[name] = _build_modality_entry(
            name=name,
            path=path,
            descriptor=descriptor,
            is_hierarchical=False,
            regular_modality_names=regular_names,
            hierarchy_levels=None,
            modality_roles=modality_roles,
        )

    hierarchical_modalities: dict[str, dict[str, Any]] = {}
    for name, path in hierarchical_paths.items():
        descriptor = _get_ds_crawler_descriptor(path, ds_crawler_meta_cache)
        hierarchical_modalities[name] = _build_modality_entry(
            name=name,
            path=path,
            descriptor=descriptor,
            is_hierarchical=True,
            regular_modality_names=regular_names,
            hierarchy_levels=hierarchical_levels.get(name),
            modality_roles=modality_roles,
        )

    return {
        "modalities": modalities,
        "hierarchical_modalities": hierarchical_modalities,
    }


def _describe_dataset_via_contract(dataset: Any) -> dict[str, Any] | None:
    describe = getattr(dataset, "describe_for_runlog", None)
    if not callable(describe):
        return None

    try:
        raw = describe()
    except Exception:
        return None

    if not isinstance(raw, Mapping):
        return None

    modality_paths = _extract_modality_paths(
        dataset=dataset,
        method_name="modality_paths",
        attr_name="_modalities",
    )
    hierarchical_paths = _extract_modality_paths(
        dataset=dataset,
        method_name="hierarchical_modality_paths",
        attr_name="_hierarchical_modalities",
    )

    modalities = _normalize_contract_entries(
        raw_entries=raw.get("modalities"),
        fallback_paths=modality_paths,
    )
    hierarchical_modalities = _normalize_contract_entries(
        raw_entries=raw.get("hierarchical_modalities"),
        fallback_paths=hierarchical_paths,
    )
    return {
        "modalities": modalities,
        "hierarchical_modalities": hierarchical_modalities,
    }


def _normalize_contract_entries(
    *,
    raw_entries: Any,
    fallback_paths: dict[str, str],
) -> dict[str, dict[str, Any]]:
    if not isinstance(raw_entries, Mapping):
        raw_entries = {}

    normalized: dict[str, dict[str, Any]] = {}
    for name, raw_entry in raw_entries.items():
        key = str(name)
        if not isinstance(raw_entry, Mapping):
            path = fallback_paths.get(key)
            normalized[key] = {"path": path} if path is not None else {}
            continue

        entry: dict[str, Any] = {
            str(k): v
            for k, v in raw_entry.items()
            if v is not None
        }
        if "path" in entry:
            entry["path"] = str(entry["path"])
        elif key in fallback_paths:
            entry["path"] = fallback_paths[key]
        normalized[key] = entry

    for name, path in fallback_paths.items():
        normalized.setdefault(name, {"path": path})

    return normalized


def _extract_modality_paths(
    dataset: Any,
    method_name: str,
    attr_name: str,
) -> dict[str, str]:
    method = getattr(dataset, method_name, None)
    if callable(method):
        raw = method()
        if isinstance(raw, Mapping):
            return {
                str(name): str(path)
                for name, path in raw.items()
                if path is not None
            }

    raw_attr = getattr(dataset, attr_name, None)
    if isinstance(raw_attr, Mapping):
        result: dict[str, str] = {}
        for name, modality in raw_attr.items():
            path = getattr(modality, "origin_path", None) or getattr(modality, "path", None)
            if path is not None:
                result[str(name)] = str(path)
        return result

    return {}


def _extract_hierarchical_levels(
    dataset: Any,
) -> dict[str, list[tuple[str, ...]]]:
    raw = getattr(dataset, "_hierarchical_lookups", None)
    if not isinstance(raw, Mapping):
        return {}

    result: dict[str, list[tuple[str, ...]]] = {}
    for name, levels in raw.items():
        if not isinstance(levels, Mapping):
            continue
        cleaned_levels: list[tuple[str, ...]] = []
        for level in levels.keys():
            if isinstance(level, tuple):
                cleaned_levels.append(tuple(str(part) for part in level))
        result[str(name)] = cleaned_levels
    return result


def _get_ds_crawler_descriptor(
    path: str,
    cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if path not in cache:
        cache[path] = _read_ds_crawler_descriptor(path)
    return cache[path]


def _read_ds_crawler_descriptor(path: str) -> dict[str, Any]:
    try:
        from ds_crawler import get_dataset_contract, load_dataset_config
    except Exception:
        return {}

    try:
        cfg = load_dataset_config({"path": path})
    except Exception:
        descriptor = _read_output_json_descriptor(path)
        if descriptor:
            return descriptor
        try:
            contract = get_dataset_contract(path)
        except Exception:
            return {}
        return {
            "properties": contract.to_properties_dict(),
            "modality_key": contract.modality_key,
        }

    descriptor: dict[str, Any] = {}
    try:
        contract = get_dataset_contract(path)
    except Exception:
        contract = None
    if contract is not None:
        descriptor["properties"] = contract.to_properties_dict()
        descriptor["modality_key"] = contract.modality_key
    else:
        properties = cfg.properties if isinstance(cfg.properties, dict) else {}
        descriptor["properties"] = dict(properties)

    cfg_type = _as_non_empty_str(getattr(cfg, "type", None))
    if cfg_type is not None:
        descriptor["modality_key"] = cfg_type

    hierarchy_regex = _as_non_empty_str(getattr(cfg, "hierarchy_regex", None))
    if hierarchy_regex is not None:
        descriptor["hierarchy_regex"] = hierarchy_regex

    return descriptor


def _read_output_json_descriptor(path: str) -> dict[str, Any]:
    try:
        from ds_crawler import zip_utils
    except Exception:
        return {}

    try:
        raw = zip_utils.read_metadata_json(Path(path), "output.json")
    except Exception:
        return {}

    return _descriptor_from_output_json(raw, path)


def _descriptor_from_output_json(raw: Any, path: str) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        candidates: list[Any]
        modalities = raw.get("modalities")
        if isinstance(modalities, list):
            candidates = modalities
        else:
            candidates = [raw]
    elif isinstance(raw, list):
        candidates = raw
    else:
        return {}

    selected: Mapping[str, Any] | None = None
    path_name = Path(path).name
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            continue
        if _as_non_empty_str(candidate.get("name")) == path_name:
            selected = candidate
            break
        if selected is None:
            selected = candidate

    if selected is None:
        return {}

    descriptor: dict[str, Any] = {}
    properties = selected.get("properties")
    merged_properties = dict(properties) if isinstance(properties, Mapping) else {}

    euler_train_props = selected.get("euler_train")
    if isinstance(euler_train_props, Mapping):
        merged_properties["euler_train"] = dict(euler_train_props)

    if merged_properties:
        descriptor["properties"] = merged_properties

    modality_key = _as_non_empty_str(selected.get("type"))
    if modality_key is not None:
        descriptor["modality_key"] = modality_key

    hierarchy_regex = _as_non_empty_str(selected.get("hierarchy_regex"))
    if hierarchy_regex is not None:
        descriptor["hierarchy_regex"] = hierarchy_regex

    return descriptor


def _build_modality_entry(
    name: str,
    path: str,
    descriptor: Mapping[str, Any],
    *,
    is_hierarchical: bool,
    regular_modality_names: list[str],
    hierarchy_levels: list[tuple[str, ...]] | None,
    modality_roles: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    properties = _properties_with_namespaces(descriptor.get("properties"))
    properties += _role_layers(name, modality_roles)
    used_as, used_as_explicit = _infer_used_as(
        name=name,
        properties=properties,
        is_hierarchical=is_hierarchical,
    )
    modality_type, modality_type_explicit = _infer_modality_type(
        name=name,
        path=path,
        descriptor=descriptor,
        properties=properties,
    )

    if used_as is None:
        raise ValueError(
            f"Modality {name!r} (path: {path}): could not determine 'used_as'. "
            f"Pass euler_train.init(modality_roles={{{_role_key_hint(name)!r}: "
            f"'<condition|input|output|target>'}}) or set "
            f"'properties.euler_train.used_as' explicitly."
        )
    if modality_type is None:
        raise ValueError(
            f"Modality {name!r} (path: {path}): could not determine 'modality_type'. "
            f"Set 'properties.euler_train.modality_type' explicitly."
        )

    if not used_as_explicit:
        warnings.warn(
            f"Modality {name!r} (path: {path}): 'used_as' was inferred as "
            f"{used_as!r} from the modality name. "
            f"Pass modality_roles to euler_train.init or set "
            f"'properties.euler_train.used_as' explicitly to suppress this warning.",
            stacklevel=2,
        )
    if not modality_type_explicit:
        warnings.warn(
            f"Modality {name!r} (path: {path}): 'modality_type' was inferred as "
            f"{modality_type!r} from the modality name/path. "
            f"Set 'properties.euler_train.modality_type' explicitly to suppress this warning.",
            stacklevel=2,
        )

    slot = _infer_slot(
        name=name,
        used_as=used_as,
        modality_type=modality_type,
        properties=properties,
    )
    if slot is None:
        raise ValueError(
            f"Modality {name!r} (path: {path}): could not determine 'slot'. "
            f"Set 'properties.euler_train.slot' explicitly."
        )

    entry: dict[str, Any] = {
        "path": path,
        "used_as": used_as,
        "slot": slot,
        "modality_type": modality_type,
    }

    if is_hierarchical:
        hierarchy_scope = _infer_hierarchy_scope(
            descriptor=descriptor,
            properties=properties,
            hierarchy_levels=hierarchy_levels,
        )
        if hierarchy_scope is not None:
            entry["hierarchy_scope"] = hierarchy_scope

        applies_to = _infer_applies_to(properties, regular_modality_names)
        entry["applies_to"] = applies_to

    return entry


def _properties_with_namespaces(value: Any) -> list[Mapping[str, Any]]:
    if not isinstance(value, Mapping):
        return []

    # Only consume explicit, namespaced metadata blocks.
    layers: list[Mapping[str, Any]] = []
    for namespaced_key in _DATASET_META_NAMESPACES:
        namespaced = value.get(namespaced_key)
        if isinstance(namespaced, Mapping):
            layers.append(namespaced)
    return layers


def _resolve_property(
    properties: list[Mapping[str, Any]],
    *keys: str,
) -> Any:
    for layer in properties:
        for key in keys:
            value = layer.get(key)
            if value is not None:
                return value
    return None


def _infer_used_as(
    *,
    name: str,
    properties: list[Mapping[str, Any]],
    is_hierarchical: bool,
) -> tuple[str | None, bool]:
    """Return ``(value, is_explicit)``."""
    explicit = _as_non_empty_str(
        _resolve_property(properties, "used_as")
    )
    if explicit is not None:
        return explicit, True

    lowered = name.lower()
    if any(
        token in lowered
        for token in ("condition", "cond", "camera", "intrinsics", "extrinsics", "pose")
    ):
        return "condition", False
    if any(token in lowered for token in ("target", "gt", "label", "clear", "clean")):
        return "target", False
    if any(token in lowered for token in ("input", "source", "src", "hazy", "noisy", "raw")):
        return "input", False
    if is_hierarchical:
        return "condition", False
    return None, False


def _infer_modality_type(
    *,
    name: str,
    path: str,
    descriptor: Mapping[str, Any],
    properties: list[Mapping[str, Any]],
) -> tuple[str | None, bool]:
    """Return ``(value, is_explicit)``."""
    explicit = _as_non_empty_str(descriptor.get("modality_key"))
    if explicit is not None:
        return explicit, True

    explicit = _as_non_empty_str(descriptor.get("modality_type"))
    if explicit is not None:
        return explicit, True

    explicit = _as_non_empty_str(
        _resolve_property(properties, "modality_type")
    )
    if explicit is not None:
        return explicit, True

    lowered = f"{name} {path}".lower()
    if any(token in lowered for token in ("rgb", "image", "img", "color", "colour")):
        return "rgb", False
    if any(token in lowered for token in ("depth", "disparity")):
        return "depth", False
    if any(token in lowered for token in ("segmentation", "segment", "mask", "semantic")):
        return "segmentation", False
    return None, False


def _infer_slot(
    *,
    name: str,
    used_as: str | None,
    modality_type: str | None,
    properties: list[Mapping[str, Any]],
) -> str | None:
    explicit = _as_non_empty_str(
        _resolve_property(properties, "slot")
    )
    if explicit is not None:
        return explicit
    if used_as is None:
        return None

    task = _as_non_empty_str(
        _resolve_property(properties, "task")
    )
    leaf = modality_type or name
    if task is not None:
        return f"{task}.{used_as}.{leaf}"
    return f"{used_as}.{leaf}"


def _infer_hierarchy_scope(
    *,
    descriptor: Mapping[str, Any],
    properties: list[Mapping[str, Any]],
    hierarchy_levels: list[tuple[str, ...]] | None,
) -> str | None:
    explicit = _as_non_empty_str(
        _resolve_property(properties, "hierarchy_scope")
    )
    if explicit is not None:
        return explicit

    regex_scope = _infer_hierarchy_scope_from_regex(descriptor.get("hierarchy_regex"))
    if regex_scope is not None:
        return regex_scope

    return _infer_hierarchy_scope_from_levels(hierarchy_levels)


def _infer_hierarchy_scope_from_regex(value: Any) -> str | None:
    regex = _as_non_empty_str(value)
    if regex is None:
        return None
    try:
        pattern = re.compile(regex)
    except re.error:
        return None

    if not pattern.groupindex:
        return None

    ordered_names = [
        name for name, _ in sorted(pattern.groupindex.items(), key=lambda item: item[1])
    ]
    if not ordered_names:
        return None
    return "_".join(ordered_names)


def _infer_hierarchy_scope_from_levels(
    levels: list[tuple[str, ...]] | None,
) -> str | None:
    if not levels:
        return None

    non_root_levels = [level for level in levels if level]
    if not non_root_levels:
        return "root"

    max_depth = max(len(level) for level in non_root_levels)
    deepest_levels = [level for level in non_root_levels if len(level) == max_depth]

    tokens: list[str] = []
    for idx in range(max_depth):
        candidates = {
            token
            for token in (_extract_hierarchy_token(level[idx]) for level in deepest_levels)
            if token is not None
        }
        if len(candidates) != 1:
            return f"level_{max_depth}"
        tokens.append(next(iter(candidates)))

    if not tokens:
        return f"level_{max_depth}"
    return "_".join(tokens)


def _extract_hierarchy_token(value: str) -> str | None:
    for separator in (":", "=", "__", "_", "-"):
        if separator not in value:
            continue
        prefix = value.split(separator, 1)[0].strip().lower()
        if prefix and any(ch.isalpha() for ch in prefix):
            return prefix
    return None


def _infer_applies_to(
    properties: list[Mapping[str, Any]],
    regular_modality_names: list[str],
) -> list[str]:
    explicit = _as_string_list(
        _resolve_property(
            properties,
            "applies_to",
        )
    )
    if explicit is not None:
        return explicit
    return list(regular_modality_names)


def _as_non_empty_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _as_string_list(value: Any) -> list[str] | None:
    if value is None:
        return None

    if isinstance(value, (list, tuple, set)):
        parsed = [_as_non_empty_str(item) for item in value]
        return [item for item in parsed if item is not None]

    single = _as_non_empty_str(value)
    if single is None:
        return []
    return [single]
