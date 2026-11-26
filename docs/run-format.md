# Run file format

A run directory is the source of truth. Its core records are JSON or JSONL;
large tensors and images live in ordinary model/data formats. Consumers do not
need to import euler-train to inspect a completed run.

## Layout

```text
<project>/
└── runs/
    └── <run_id>/
        ├── meta.json
        ├── config.json
        ├── code_ref.json
        ├── run_environment.json
        ├── train.jsonl                 # after the first training log
        ├── val.jsonl                   # after the first validation log
        ├── validation/                 # optional: validation sets
        │   └── <key>/
        │       ├── set.json            # the set document, written once
        │       └── passes.jsonl        # one record per validation pass
        ├── architecture.onnx            # optional
        ├── checkpoints/                 # optional; may be external instead
        │   └── epoch_<N>.pt
        └── outputs/                     # optional
            └── epoch_<N>_step_<M>/
                ├── manifest.json
                └── <output_type>/
                    ├── pred/
                    ├── gt/
                    ├── input/
                    └── aux/
                        └── <aux_name>/
```

A run ID has the form `YYYY-MM-DD_HH-MM-SS_<hex>`, using the local clock and a
random suffix. The directory is created exclusively: a process that draws an
ID another process just took draws again. Code should use the `run_id` value
from `meta.json`, not infer identity by parsing the directory name.

Only the global rank 0 of a multi-process job creates a run (see
[Ranks](#ranks)).

## Writes

Every JSON file of a run (`meta.json`, `config.json`, `code_ref.json`,
`run_environment.json`, `validation/<key>/set.json`,
`outputs/<snapshot>/manifest.json`) is replaced atomically: written to a
temporary file in the same directory (`.<name>.<pid>.<hex>.tmp`), which then
replaces the file (`os.replace`). A reader sees the previous document or the
new one, never part of one, also on NFS, Lustre and GPFS. `meta.json` is
replaced on every `log()`.

JSONL files (`train.jsonl`, `val.jsonl`, `validation/<key>/passes.jsonl`) are
appended one line per write. A reader tailing a growing file may see an
incomplete last line; it skips it and reads it on its next pass.

## `meta.json`

This is the mutable run index. euler-train rewrites it as lifecycle state or
artifact metadata changes.

| Field | Meaning |
|---|---|
| `contract` | The run format: `{"kind": "euler_train_run", "version": "1.0"}`. Always first. |
| `producer` | The euler-train release that last wrote the file: `{"name": "euler-train", "version": "2.17.0"}`. |
| `launch` | The euler-view launch whose process created the run; absent outside euler-view. See [Lineage](#lineage). |
| `experiment` | The euler-view experiment of that launch, `{"id": ...}`; absent when there is none. |
| `run_id` | Stable generated identifier. |
| `run_name` | Optional human-readable label. |
| `status` | `running`, `completed`, `crashed` or `interrupted`. |
| `start_time`, `end_time` | Unix timestamps; end is `null` while running. |
| `start_iso`, `end_iso` | Local-time ISO-like representations of the same timestamps. |
| `duration_sec` | Process duration, or `null` while running. |
| `pid`, `python`, `command` | Process ID, Python version and `sys.argv`. |
| `slurm` | Selected SLURM allocation fields, or `null` outside a job. |
| `datasets` | Optional split-to-dataset contract. |
| `evaluations` | Optional named evaluation records. |
| `modes` | Optional lifecycle records keyed by process mode; each names the `launch` of its process. |
| `checkpoints` | Checkpoint records in registration order. |
| `checkpoint_dir` | Optional external checkpoint directory. |
| `architecture` | Relative ONNX architecture path when exported. |
| `metric_naming` | Optional structured metric naming declaration; with `schema_version` `2.x` (training naming 2.0) every logged key is held to it. |
| `validation_sets` | Optional validation sets by key: paths of `set.json` and `passes.jsonl`, schema version, metric namespace, label. |
| `naming_report` | Naming problems of a training naming 2.0 run and of its validation sets, each counted once per key and code. |
| `pipeline` | Optional pipeline attachment identity. |
| `updated_at` | Last observed write time for tracked artifacts. |
| `error`, `traceback` | Terminal failure details when applicable. |

User fields passed with `meta={...}` are retained alongside managed fields.
Consumers should therefore ignore unknown keys. `meta=` cannot set
`contract`, `producer`, `launch` or `experiment`.

The complete machine-readable contract is
[`meta-schema.json`](../meta-schema.json).

### Lineage

The run records where it comes from, so the graph dataset → launch → run →
predictions → evaluation can be rebuilt from files alone:

```json
{
  "contract": {"kind": "euler_train_run", "version": "1.0"},
  "producer": {"name": "euler-train", "version": "2.17.0"},
  "launch": {
    "id": "08cf710c-98ea-474a-ad15-e07c1b1151e6",
    "attempt": "4242.0.0",
    "rank": 0,
    "session_id": "a1b2c3",
    "slurm_job_id": "4242",
    "slurm_array_job_id": "4240",
    "slurm_array_task_id": "2"
  },
  "experiment": {"id": "exp-17"},
  "run_id": "2026-11-26_10-04-55_9f3e",
  "datasets": {"train": {"modalities": {"rgb": {"path": "/data/vkitti2/rgb", "...": "..."}}}}
}
```

| Field | From | Meaning |
|---|---|---|
| `launch.id` | `EULER_LAUNCH_ID` | The euler-view launch. Without it there is no `launch` block. |
| `launch.attempt` | euler-connector | One run of the process: `<SLURM_JOB_ID>.<SLURM_STEP_ID>.<SLURM_RESTART_COUNT>` under SLURM, else `<host>.<pid>.<start>`. The same value as the `attempt` of the process's euler-connector records (progress). A requeued job that starts over creates a new run with a new attempt. |
| `launch.rank` | euler-connector | Global rank of the process: 0, unless `EULER_TRAIN_ALL_RANKS=1`. |
| `launch.session_id` | `EULER_SESSION_ID` | When set. (It also becomes `pipeline.attach_id` when no `pipeline=` is passed.) |
| `launch.slurm_job_id` | `SLURM_JOB_ID` | When set. |
| `launch.slurm_array_job_id`, `launch.slurm_array_task_id` | `SLURM_ARRAY_JOB_ID`, `SLURM_ARRAY_TASK_ID` | For an array task. |
| `experiment.id` | `EULER_EXPERIMENT_ID` | When the launch belongs to an experiment. |

`launch` and `experiment` describe the process that **created** the run; a
resume never changes them. Each `modes.<mode>` entry carries the `launch` of
the process that last entered that mode, so a run resumed by another launch
(an evaluation, say) names it there. `contract` and `producer` are rewritten
by every writer: a resumed run is in the format of the euler-train that
resumed it.

### Ranks

`euler_train.init()` creates and writes a run only on the **global rank 0**.
The rank is euler-connector's: `RANK` (torchrun, accelerate),
`OMPI_COMM_WORLD_RANK`, `PMI_RANK`, then `SLURM_PROCID`, else 0. On any other
rank `init()` returns an `InactiveRun`: it takes every call a `Run` takes,
checks the arguments the same way and writes nothing (methods that return a
path return `None`; `run_id` and `dir` are `None`). Workers started by
`torch.multiprocessing.spawn` set no rank variable and must set `RANK` before
`init()`, or each one creates a run.

`EULER_TRAIN_ALL_RANKS=1` makes every rank create its own run, each with its
`launch.rank`. `Run(...)` (instead of `init()`) always creates a run.

### Dataset entries

Datasets are keyed by caller-defined split names:

```json
{
  "datasets": {
    "train": {
      "modalities": {
        "hazy_rgb": {
          "path": "/data/vkitti2/hazy",
          "used_as": "input",
          "slot": "dehaze.input.rgb",
          "modality_type": "rgb"
        }
      },
      "hierarchical_modalities": {
        "camera_intrinsics": {
          "path": "/data/vkitti2/intrinsics",
          "used_as": "condition",
          "slot": "dehaze.condition.camera_intrinsics",
          "modality_type": "camera_intrinsics",
          "hierarchy_scope": "scene_camera",
          "applies_to": ["hazy_rgb"]
        }
      }
    }
  }
}
```

`used_as`, `slot` and `modality_type` are required for each modality captured
through the dataset integration. Additional contract fields are preserved.

### Evaluation entries

Evaluations are keyed so repeated resumes update the same logical record:

```json
{
  "evaluations": {
    "vkitti2-test": {
      "name": "Virtual KITTI 2 test",
      "status": "completed",
      "checkpoint": {"epoch": 12, "step": 4800},
      "metadata": {"runner": "eval-v2"},
      "datasets": {
        "test": {
          "modalities": {
            "rgb_input": {
              "path": "/data/vkitti2/test/rgb",
              "used_as": "input",
              "slot": "dehaze.input.rgb",
              "modality_type": "rgb"
            }
          },
          "hierarchical_modalities": {}
        }
      }
    }
  }
}
```

Evaluation status is caller-defined. Its datasets use the same shape as the
top-level dataset map.

### Mode lifecycle

Supplying `mode="eval"` mirrors lifecycle details below `modes.eval`:

```json
{
  "modes": {
    "eval": {
      "status": "crashed",
      "start_time": 1785853962.0,
      "start_iso": "2026-08-04T14:32:42",
      "end_time": 1785854062.0,
      "end_iso": "2026-08-04T14:34:22",
      "duration_sec": 100.0,
      "pid": 12399,
      "command": ["evaluate.py", "--checkpoint", "epoch_12.pt"],
      "error": "RuntimeError: CUDA out of memory",
      "traceback": "Traceback (most recent call last):\n..."
    }
  }
}
```

### Artifact timestamps

`updated_at` maps an artifact to its most recently observed filesystem write:

```json
{
  "updated_at": {
    "train.jsonl": {
      "time": 1785854040.5,
      "iso": "2026-08-04T14:34:00"
    },
    "outputs/epoch_12_step_4800": {
      "time": 1785854050.0,
      "iso": "2026-08-04T14:34:10"
    }
  }
}
```

Artifacts inside the run use run-relative keys. External checkpoint paths use
absolute or caller-supplied paths.

## `config.json`

The normalized training configuration is stored as one JSON object. A resumed
run loads this file; an explicitly supplied config is merged over its existing
keys.

NumPy/PyTorch scalar-like values, arrays, `Path` objects and dataclass values
are converted to JSON-compatible representations when written.

## `code_ref.json`

Captured once for a fresh run:

```json
{
  "repo_url": "git@github.com:owner/project.git",
  "branch": "main",
  "commit_sha": "abc123def456...",
  "is_dirty": true,
  "dirty_diff": "diff --git a/train.py ...",
  "commit_message": "Tune the learning-rate schedule",
  "committed_at": "2026-08-04T14:20:00+00:00"
}
```

`dirty_diff` contains the tracked `git diff HEAD`; untracked file contents are
not embedded. Git fields are `null` when the process is outside a repository or
Git cannot be queried.

## `run_environment.json`

Also captured once for a fresh run:

```json
{
  "name": "gpu-node-01",
  "python_version": "3.11.9",
  "cuda_version": "12.4",
  "gpu_type": "NVIDIA A100-SXM4-80GB",
  "gpu_count": 4,
  "packages_snapshot": {
    "numpy": "2.2.6",
    "torch": "2.7.1"
  },
  "docker_image": null,
  "docker_digest": null,
  "metadata": null
}
```

CUDA and GPU information is detected from the available PyTorch, NVML, NVIDIA
command-line and environment interfaces. Package versions come from `uv pip
freeze` or `pip freeze`. Unavailable values remain `null`.

## Metric JSONL

Every line in `train.jsonl` (`log(..., mode="train")`) or `val.jsonl`
(`mode="val"`) is an independent JSON object:

```json
{"step": 100, "epoch": 1, "wall_time": 1785854040.5, "elapsed_sec": 93.2, "loss": 0.42, "lr": 0.00003}
```

This makes metric writes append-only and allows standard streaming tools to
read a file while training continues. Validation records omit `elapsed_sec`.

`step`, `epoch`, `wall_time`, `elapsed_sec` and the GPU statistics
(`gpu_util_pct`, `gpu_mem_util_pct`, `gpu_mem_used_gb`, `gpu_mem_total_gb`,
or the same under `sys.train.` with a naming declaration) are written by
euler-train: `log()` raises for a metric of one of these names
(`euler_train.RESERVED_RECORD_KEYS`). Any mode but `train` and `val` raises
too.

Under training naming 2.0 every key of these records decomposes under a
declared `<scope>.train` namespace and has a definition in `meta.json`
(`metric_naming`); evaluation names (`depth.eval.…`) never appear here.

## Validation sets

A validation set is an evaluation of the live model on a fixed population
([training.md](https://github.com/d-rothen/euler-metric-naming/blob/main/docs/training.md)
§3 of euler-metric-naming). `validation/<key>/set.json` holds its document,
written once: the metricSet envelope and the contract-v2 `protocol` of that
evaluation (references, configured parameters, population, definitions).
`validation/<key>/passes.jsonl` holds one record per pass:

```json
{"step": 7554, "epoch": 5, "wall_time": 1794651078.2,
 "metrics": {"sparsedepth.eval.metric.standard.image_mean.absrel": 0.4307},
 "parameters": {"spatial.method": "pointcloud_projection", "depth.alignment.applied": false},
 "observations": {"domain.grid": [768, 1536], "depth.cap.clipped": 0.0},
 "per_item": {"sparsedepth.eval.metric.standard.absrel": [0.41, 0.45]},
 "series": {"sparsedepth.eval.metric.standard.count": [18120, 17604]}}
```

A consumer turns a set and a pass into the evaluation it stands for
(`euler_metric_naming.contract.load_validation_pass`) and compares it with any
evaluation, or with another pass, using the contract's verdicts.

## Output manifests

Each output snapshot describes its files in a colocated `manifest.json`,
format `{"kind": "euler_train_outputs", "version": "1.0"}` (its `contract`).
See [Saving model outputs](outputs.md#manifest) for its shape and format rules.

## Capability report

euler-train describes what it writes in the `euler.capabilities` entry point
`euler-train` (`euler_train.capabilities:capability_report`), a
`run_format_report` 1.0: the run contract, the outputs manifest contract, the
record modes and reserved keys, the stream event types and the capabilities
they need, the validation-set schema version, the rank policy and the
environment variables euler-train reads. `euler-suite report`
(euler-dataset-contract) collects it; euler-view reads it per cluster
environment.

## Sensitive information

Run directories are experiment records, not sanitized publication bundles.
Configuration values, command arguments, repository URLs, tracked Git diffs,
package inventories and cluster paths can contain private information. Review a
run before sharing it or configuring an external stream destination. Never put
API tokens in `config` or `meta`; pass streaming credentials only in the
`stream` configuration or environment.
