# Changelog

## 2.17.0 — unreleased

A run says, on disk, which format it is written in and where it comes from,
and only one process writes it.

On-disk format changes (euler-view reads these):

- `meta.json` starts with `"contract": {"kind": "euler_train_run", "version": "1.0"}`
  and `"producer": {"name": "euler-train", "version": "<release>"}`. Both are
  required by `meta-schema.json` and rewritten by every writer, including one
  that resumes an older run.
- `meta.json["launch"]` (inside an euler-view launch, from `EULER_LAUNCH_ID`):
  `{"id", "attempt", "rank", "session_id"?, "slurm_job_id"?, "slurm_array_job_id"?, "slurm_array_task_id"?}`.
  `attempt` is euler-connector's attempt, the one the process's progress
  records carry. It names the launch that created the run; a resume keeps it.
- `meta.json["experiment"]`: `{"id"}` from `EULER_EXPERIMENT_ID`, when set.
- `meta.json["modes"][<mode>]["launch"]`: the launch of the process that last
  entered the mode (same shape), so a resume by another launch is recorded.
- `outputs/<snapshot>/manifest.json`: `"version": 1` is replaced by
  `"contract": {"kind": "euler_train_outputs", "version": "1.0"}`. The
  `output_snapshot` stream event's `snapshot` changes the same way.
- Stream `eventId`s end in `@<8 hex>`, unique per run handle
  (`train:1:500:0@3f9a1c02`). A resumed run counted from 0 again and repeated
  `init:0` and `finish:completed:0`, which euler-view's ingest dropped as
  duplicates: it never saw the resumed run's metadata or its end.

Behaviour:

- Only the global rank 0 creates and writes a run (rank from euler-connector:
  `RANK`, `OMPI_COMM_WORLD_RANK`, `PMI_RANK`, `SLURM_PROCID`). `init()` returns
  an `InactiveRun` on every other rank: it accepts every `Run` call, checks the
  arguments and writes nothing. Before, every DDP rank created its own run.
  `EULER_TRAIN_ALL_RANKS=1` restores one run per rank.
- `meta.json` and every other JSON file of a run are replaced atomically
  (temporary file in the same directory, then `os.replace`). `meta.json` was
  rewritten in place on every `log()`, so a reader (euler-view over SSH) could
  read half of it.
- `log()` raises `ValueError` for a mode other than `train` or `val`. Any
  other mode went to `val.jsonl` silently.
- `log()` raises `ValueError` for a metric named like a key it writes itself
  (`step`, `epoch`, `wall_time`, `elapsed_sec`, the GPU statistics; now
  `euler_train.RESERVED_RECORD_KEYS`). A metric `step` overwrote the record's
  step; a metric `gpu_util_pct` was overwritten by the GPU statistics.
- A new run's directory is created exclusively. Two processes that drew the
  same run id in the same second wrote into one directory; the second now
  draws again.
- `meta=` cannot set `contract`, `producer`, `launch` or `experiment`.

Suite:

- `euler.capabilities` entry point `euler-train`
  (`euler_train.capabilities:capability_report`): a `run_format_report` 1.0
  with the run and outputs contracts, record modes and reserved keys, stream
  event types and the capabilities they need, the validation-set schema
  version, the rank policy and the environment variables read.

## 2.16.0

Training naming 2.0, validation sets, checkpoint selection and stream
capabilities. Earlier releases are described in the git history.
