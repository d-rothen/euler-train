"""What euler-train writes and how: its ``euler.capabilities`` report.

``euler-suite report`` (euler-dataset-contract) collects it from the
``euler.capabilities`` entry point ``euler-train``; euler-view reads it per
cluster environment to know which run format, outputs manifest, stream events
and validation-set schema the installed euler-train speaks.
"""
from __future__ import annotations

import importlib.util
from typing import Any

from .lineage import (
    ALL_RANKS_ENV,
    ENVIRONMENT_VARIABLES,
    outputs_contract,
    producer,
    run_contract,
)

REPORT_KIND = "run_format_report"
REPORT_VERSION = "1.0"

#: The set documents ``declare_validation_set`` takes (euler-metric-naming, training.md §3).
VALIDATION_SET_KIND = "euler.validation_set"
VALIDATION_SET_SCHEMA_VERSION = "1.0"

#: Stream event types, in the order a run emits them.
STREAM_EVENT_TYPES = (
    "init",
    "metric",
    "meta",
    "checkpoint",
    "output_snapshot",
    "validation_set",
    "validation",
    "finish",
)


def capability_report() -> dict[str, Any]:
    """The ``run_format_report`` (1.0) of the installed euler-train."""
    from euler_connector.identity import RANK_VARIABLES

    from .run import GPU_STAT_KEYS, LOG_FILES, RESERVED_RECORD_KEYS
    from .stream import CAPABILITY_EVENTS

    return {
        "contract": {"kind": REPORT_KIND, "version": REPORT_VERSION},
        "package": producer(),
        "run": {
            "contract": run_contract(),
            "layout": "<project>/runs/<run_id>/",
            "meta_schema": "meta-schema.json",
            "files": [
                "meta.json",
                "config.json",
                "code_ref.json",
                "run_environment.json",
                "train.jsonl",
                "val.jsonl",
                "validation/<key>/set.json",
                "validation/<key>/passes.jsonl",
                "outputs/<snapshot>/manifest.json",
                "architecture.onnx",
                "checkpoints/epoch_<N>.pt",
            ],
            "lineage_fields": ["contract", "producer", "launch", "experiment"],
            "atomic_json_writes": True,
            "record_modes": dict(LOG_FILES),
            "reserved_record_keys": list(RESERVED_RECORD_KEYS),
            "gpu_stat_keys": list(GPU_STAT_KEYS),
        },
        "outputs_manifest": {
            "contract": outputs_contract(),
            "formats": ["png", "npy", "npz"],
            "slots": ["pred", "gt", "input", "aux/<name>"],
        },
        "validation_sets": {
            "kind": VALIDATION_SET_KIND,
            "schema_version": VALIDATION_SET_SCHEMA_VERSION,
            "naming_checks": importlib.util.find_spec("euler_metric_naming") is not None,
        },
        "stream": {
            "event_types": list(STREAM_EVENT_TYPES),
            "capability_events": dict(CAPABILITY_EVENTS),
            "event_ids": "unique per run handle (resumes do not repeat ids)",
            "endpoints": [
                "/api/model-run-stream/session",
                "/api/model-run-stream/ingest",
                "/api/model-run-stream/check",
            ],
        },
        "ranks": {
            "writer": "global rank 0",
            "rank_variables": list(RANK_VARIABLES),
            "all_ranks_env": ALL_RANKS_ENV,
        },
        "environment": list(ENVIRONMENT_VARIABLES),
    }
