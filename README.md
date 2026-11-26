<!-- euler header — shared across the euler packages.
     Per package, change only: the <h1>, the tagline, and the badge URLs. -->
<p align="center">
  <img src="https://files.chronodle.com/icons/euler.svg" alt="euler" width="96" height="96">
</p>

<h1 align="center">euler-train</h1>

<p align="center">
  <em>Local-first experiment tracking for PyTorch — structured metrics, outputs and provenance, without a tracking server.</em>
</p>

<p align="center">
  <a href="https://pypi.org/project/euler-train/"><img alt="PyPI" src="https://img.shields.io/pypi/v/euler-train.svg"></a>
  <a href="https://pypi.org/project/euler-train/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/euler-train.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <a href="https://github.com/d-rothen/euler-train/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/d-rothen/euler-train/actions/workflows/ci.yml/badge.svg"></a>
</p>

---

Experiment trackers are useful until the network is unavailable, a cluster job
cannot reach the service, or the service itself changes. euler-train keeps the
durable record where the work happened: ordinary JSON, JSONL, NumPy and image
files in the run directory.

One `Run` records the training configuration, source revision, environment,
metrics, model outputs, checkpoints and lifecycle state. The directory remains
readable with standard tools, and can optionally be streamed to Euler View as a
best-effort secondary destination.

```mermaid
flowchart LR
    T["training loop"] --> R(["euler_train.Run"])
    R --> P["provenance<br/>meta · config · git · environment"]
    R --> M["metrics<br/>train.jsonl · val.jsonl"]
    R --> O["outputs<br/>arrays · images · manifests"]
    R --> C["checkpoints"]
    R -. "optional" .-> V["Euler View"]
```

## Install

```bash
pip install "euler-train[images]"
```

Requires Python 3.9+. PyTorch is deliberately not a core dependency: the
package is intended to live inside an existing training environment. The
`[images]` extra supports the PNG outputs used below; for metrics and checkpoint
bookkeeping alone, `pip install euler-train` is enough.

Install only the integrations you use:

```bash
pip install "euler-train[images,gpu]"          # PNG output + NVIDIA metrics
pip install "euler-train[architecture]"        # weightless ONNX export
pip install "euler-train[datasets]"            # ds-crawler metadata fallback
pip install "euler-train[yaml]"                # YAML config files
pip install "euler-train[naming]"              # structured metric naming
```

## Quick start

```python
import euler_train

epochs = 50
global_step = 0

with euler_train.init(
    dir="experiments/dehazing",
    run_name="unet-baseline",
    config={"lr": 1e-4, "architecture": "unet", "epochs": epochs},
) as run:
    for epoch in range(epochs):
        for batch in train_loader:
            loss = train_step(model, batch)
            global_step += 1
            run.log(
                {"loss": loss.item(), "lr": optimizer.param_groups[0]["lr"]},
                step=global_step,
                epoch=epoch,
            )

        metrics, prediction, target = evaluate(model, val_loader)
        run.log(metrics, step=global_step, epoch=epoch, mode="val")
        run.save_outputs(
            epoch=epoch,
            step=global_step,
            rgb={"pred": prediction, "gt": target},
        )
        run.save_checkpoint(
            model,
            epoch=epoch,
            step=global_step,
            optimizer=optimizer,
        )
```

The context manager marks clean exits as `completed`, records uncaught
exceptions as `crashed`, and records `SIGINT`/`SIGTERM` as `interrupted` before
re-raising or forwarding the event.

## What you get

| | |
|---|---|
| **Local-first** | Files are always written before optional stream events; logging does not depend on a service or account. |
| **Reproducibility snapshot** | Every fresh run captures config, Git revision and dirty diff, Python/packages, CUDA/GPU details and SLURM allocation. |
| **Append-only metrics** | Training and validation records are JSONL, with step, epoch, wall time and optional GPU utilization added automatically. |
| **Structured outputs** | Predictions, targets, inputs and auxiliary arrays are saved as PNG/NPY/NPZ with a manifest for every snapshot. |
| **Dataset-aware IDs** | Batches from [euler-loading](https://github.com/d-rothen/euler-loading) retain stable sample IDs and dataset provenance. |
| **Checkpoint bookkeeping** | Save checkpoints directly or register files written by another framework; paths, best-checkpoint state and how it was selected land in `meta.json`. |
| **Comparable validation** | With euler-metric-naming's training naming 2.0, every logged key is defined (direction, unit) and checked; validation sets record in-training validation as evaluations a viewer can judge against the final evaluation. See [API](docs/api.md#training-naming-20) and the [cross-repo plan](https://github.com/d-rothen/euler-metric-naming/blob/main/docs/training-alignment-plan.md). |
| **Resume and evaluation** | Reopen a run by ID or path, preserve its history, and attach named evaluation records and per-mode lifecycle state. |
| **Lineage on disk** | Every `meta.json` declares its format (`euler_train_run` 1.0) and, inside an euler-view launch, the launch, attempt and experiment that created it, so dataset → launch → run links survive without a database. See [Lineage](docs/run-format.md#lineage). |
| **Safe to read while running** | Every JSON file is replaced atomically, so a reader never sees half of `meta.json`. |
| **Multi-process aware** | Under torchrun, srun or MPI only the global rank 0 writes the run; the other ranks get a handle that accepts every call and writes nothing. See [Several processes](docs/api.md#several-processes). |
| **Optional live view** | Best-effort event consumers can mirror a run to Euler View without weakening the on-disk source of truth. |

## On disk

Each call creates a timestamped run under `<project>/runs/`:

```text
experiments/dehazing/
└── runs/
    └── 2026-08-04_14-32-10_a3f2/
        ├── meta.json
        ├── config.json
        ├── code_ref.json
        ├── run_environment.json
        ├── train.jsonl
        ├── val.jsonl
        ├── checkpoints/
        │   └── epoch_4.pt
        └── outputs/
            └── epoch_4_step_2500/
                ├── manifest.json
                └── rgb/
                    ├── pred/
                    └── gt/
```

`run.run_id` is the generated identifier and `run.dir` is the concrete run
directory. See [Run file format](docs/run-format.md) for the complete layout
and schemas.

## Named outputs from a batch

`save_outputs_from_batch()` turns the `full_id` or `id` values in a collated
batch into stable filenames. When the dataset exposes `describe_id_schema()`,
the helper can also add that schema to the output manifest:

```python
run.save_outputs_from_batch(
    batch=batch,
    dataset=val_dataset,
    epoch=epoch,
    step=global_step,
    metadata={"dataset": "vkitti2", "split": "val"},
    rgb={"pred": prediction, "gt": batch["rgb"]},
    depth={"pred": depth_prediction},
)
```

## Suite capability report

euler-train registers an `euler.capabilities` entry point (`euler-train`) that
describes what it writes: a `run_format_report` 1.0 with the run and outputs
manifest contracts, the record modes, the stream event types and the
validation-set schema. `euler-suite report` from euler-dataset-contract
collects it.

## Optional streaming

Local files remain authoritative when streaming is enabled:

```python
import os

run = euler_train.init(
    dir="experiments/dehazing",
    config=config,
    stream={
        "base_url": os.environ["EULER_VIEW_BASE_URL"],
        "api_token": os.environ["EULER_VIEW_API_TOKEN"],
        "stream_attach_token": os.environ["EULER_VIEW_STREAM_ATTACH_TOKEN"],
    },
)
```

Network failures are warned about and buffered within configured limits; they
do not stop the training loop. See [Euler View streaming](docs/streaming.md)
for session modes, SLURM matching, connectivity checks and custom consumers.

## Documentation

| Guide | Covers |
|---|---|
| [API and workflows](docs/api.md) | Initialization, metrics, checkpoints, resume, datasets, evaluations, modes and lifecycle |
| [Saving model outputs](docs/outputs.md) | Slot structure, batch-aware naming, manifests, format inference and PNG visualization |
| [Run file format](docs/run-format.md) | Directory layout and the `meta.json`, provenance, environment and metric records |
| [Euler View streaming](docs/streaming.md) | Authentication, attachment, dry-run checks, buffering and custom stream consumers |
| [`meta.json` JSON Schema](meta-schema.json) | Machine-readable run metadata contract |

## Development

```bash
git clone https://github.com/d-rothen/euler-train.git
cd euler-train
pip install -e ".[dev]"
pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for project conventions and the release
workflow.

## License

[MIT](LICENSE) © Daniel Rothenpieler
