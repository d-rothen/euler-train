"""The run format's contract, its lineage on disk, atomic writes, ranks and log() misuse."""
from __future__ import annotations

import importlib.metadata
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

import euler_connector
import euler_train
import euler_train.run as run_mod
from euler_train.capabilities import capability_report
from euler_train.serialization import write_json

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "meta-schema.json"
LAUNCH_ID = "08cf710c-98ea-474a-ad15-e07c1b1151e6"


def _meta(run) -> dict:
    return json.loads((run.dir / "meta.json").read_text())


def _launch_env(monkeypatch, **extra: str) -> None:
    monkeypatch.setenv("EULER_LAUNCH_ID", LAUNCH_ID)
    for name, value in extra.items():
        monkeypatch.setenv(name, value)


class _Recorder:
    def __init__(self) -> None:
        self.events: list[dict] = []

    def bind(self, context) -> None:
        pass

    def emit(self, event) -> None:
        self.events.append(event)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


# ── contract and producer ──────────────────────────────────────────────────


class TestContract:
    def test_fresh_run_declares_format_and_producer(self, tmp_path):
        run = euler_train.init(dir=tmp_path, config={})
        meta = _meta(run)
        run.finish()
        assert list(meta)[:2] == ["contract", "producer"]
        assert meta["contract"] == {"kind": "euler_train_run", "version": "1.0"}
        assert meta["producer"] == {"name": "euler-train", "version": euler_train.__version__}

    def test_resume_writes_the_current_format(self, tmp_path):
        run = euler_train.init(dir=tmp_path, config={})
        run.finish()
        meta_path = run.dir / "meta.json"
        old = json.loads(meta_path.read_text())
        del old["contract"]
        old["producer"] = {"name": "euler-train", "version": "2.16.0"}
        meta_path.write_text(json.dumps(old))

        resumed = euler_train.init(dir=run.dir)
        meta = _meta(resumed)
        resumed.finish()
        assert list(meta)[0] == "contract"
        assert meta["contract"]["kind"] == "euler_train_run"
        assert meta["producer"]["version"] == euler_train.__version__

    @pytest.mark.parametrize("field", ["contract", "producer", "launch", "experiment"])
    def test_meta_argument_cannot_set_lineage(self, tmp_path, field):
        with pytest.raises(ValueError, match=field):
            euler_train.init(dir=tmp_path, meta={field: {"id": "x"}})
        assert not (tmp_path / "runs").exists()

    def test_meta_validates_against_the_schema(self, tmp_path, monkeypatch):
        jsonschema = pytest.importorskip("jsonschema")
        _launch_env(
            monkeypatch,
            EULER_SESSION_ID="session-7",
            EULER_EXPERIMENT_ID="exp-3",
            SLURM_JOB_ID="4242",
        )
        run = euler_train.init(dir=tmp_path, config={}, mode="train")
        run.log({"loss": 1.0}, step=0, epoch=0)
        run.finish()
        schema = json.loads(SCHEMA_PATH.read_text())
        jsonschema.validate(_meta(run), schema)

    def test_schema_requires_the_contract(self):
        schema = json.loads(SCHEMA_PATH.read_text())
        assert "contract" in schema["required"]
        assert schema["properties"]["contract"]["properties"]["kind"]["const"] == "euler_train_run"


# ── launch and experiment ──────────────────────────────────────────────────


class TestLaunch:
    def test_no_launch_outside_euler_view(self, tmp_path):
        run = euler_train.init(dir=tmp_path, config={})
        meta = _meta(run)
        run.finish()
        assert "launch" not in meta
        assert "experiment" not in meta

    def test_launch_block_from_the_environment(self, tmp_path, monkeypatch):
        _launch_env(
            monkeypatch,
            EULER_SESSION_ID="session-7",
            SLURM_JOB_ID="4242",
            SLURM_ARRAY_JOB_ID="4240",
            SLURM_ARRAY_TASK_ID="2",
        )
        run = euler_train.init(dir=tmp_path, config={})
        meta = _meta(run)
        run.finish()
        attempt = euler_connector.connect().identity.attempt
        assert meta["launch"] == {
            "id": LAUNCH_ID,
            "attempt": attempt,
            "session_id": "session-7",
            "slurm_job_id": "4242",
            "slurm_array_job_id": "4240",
            "slurm_array_task_id": "2",
            "rank": 0,
        }
        # The attempt is the one euler-connector's progress records carry.
        assert attempt.startswith("4242.")

    def test_launch_block_with_only_the_launch_id(self, tmp_path, monkeypatch):
        _launch_env(monkeypatch)
        run = euler_train.init(dir=tmp_path, config={})
        meta = _meta(run)
        run.finish()
        assert set(meta["launch"]) == {"id", "attempt", "rank"}

    def test_experiment_from_the_environment(self, tmp_path, monkeypatch):
        monkeypatch.setenv("EULER_EXPERIMENT_ID", " exp-3 ")
        run = euler_train.init(dir=tmp_path, config={})
        meta = _meta(run)
        run.finish()
        assert meta["experiment"] == {"id": "exp-3"}

    def test_resume_keeps_the_creating_launch(self, tmp_path, monkeypatch):
        _launch_env(monkeypatch, EULER_EXPERIMENT_ID="exp-3")
        run = euler_train.init(dir=tmp_path, config={}, mode="train")
        run.finish()

        other = "1d6c2b6e-0000-4000-8000-000000000001"
        monkeypatch.setenv("EULER_LAUNCH_ID", other)
        monkeypatch.setenv("EULER_EXPERIMENT_ID", "exp-9")
        euler_connector.set_current(None)
        resumed = euler_train.init(dir=run.dir, mode="eval")
        meta = _meta(resumed)
        resumed.finish()
        assert meta["launch"]["id"] == LAUNCH_ID
        assert meta["experiment"] == {"id": "exp-3"}
        # Each mode names the launch of the process that entered it.
        assert meta["modes"]["train"]["launch"]["id"] == LAUNCH_ID
        assert meta["modes"]["eval"]["launch"]["id"] == other

    def test_launch_in_stream_init_event(self, tmp_path, monkeypatch):
        _launch_env(monkeypatch)
        consumer = _Recorder()
        run = euler_train.init(dir=tmp_path, config={}, stream=consumer)
        run.finish()
        assert consumer.events[0]["meta"]["launch"]["id"] == LAUNCH_ID
        assert consumer.events[0]["meta"]["contract"]["kind"] == "euler_train_run"


# ── atomic writes, unique run directories ─────────────────────────────────


class TestAtomicWrites:
    def test_write_json_leaves_no_temporary_file(self, tmp_path):
        path = tmp_path / "doc.json"
        write_json(path, {"a": 1})
        write_json(path, {"a": 2})
        assert json.loads(path.read_text()) == {"a": 2}
        assert [p.name for p in tmp_path.iterdir()] == ["doc.json"]

    def test_unserializable_document_keeps_the_previous_one(self, tmp_path):
        path = tmp_path / "doc.json"
        write_json(path, {"a": 1})
        with pytest.raises(TypeError):
            write_json(path, {"a": object()})
        assert json.loads(path.read_text()) == {"a": 1}
        assert [p.name for p in tmp_path.iterdir()] == ["doc.json"]

    def test_meta_is_replaced_not_rewritten_in_place(self, tmp_path, monkeypatch):
        run = euler_train.init(dir=tmp_path, config={})
        import euler_train.serialization as serialization

        replaced: list[str] = []
        real_replace = serialization.os.replace

        def spy(src, dst):
            replaced.append(Path(dst).name)
            return real_replace(src, dst)

        monkeypatch.setattr(serialization.os, "replace", spy)
        run.log({"loss": 1.0}, step=0, epoch=0)
        run.finish()
        assert "meta.json" in replaced
        assert not [p for p in run.dir.iterdir() if p.name.endswith(".tmp")]

    def test_run_id_collision_draws_again(self, tmp_path, monkeypatch):
        ids = iter(["2026-01-01_00-00-00_aaaa", "2026-01-01_00-00-00_aaaa", "2026-01-01_00-00-00_bbbb"])
        monkeypatch.setattr(run_mod, "_generate_run_id", lambda: next(ids))
        first = euler_train.init(dir=tmp_path, config={"n": 1})
        second = euler_train.init(dir=tmp_path, config={"n": 2})
        first.finish()
        second.finish()
        assert first.run_id == "2026-01-01_00-00-00_aaaa"
        assert second.run_id == "2026-01-01_00-00-00_bbbb"
        assert json.loads((first.dir / "config.json").read_text()) == {"n": 1}


# ── ranks ──────────────────────────────────────────────────────────────────


class TestRanks:
    def test_non_zero_rank_writes_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RANK", "1")
        run = euler_train.init(dir=tmp_path / "proj", config={"lr": 0.1}, run_name="r", mode="train")
        assert isinstance(run, euler_train.InactiveRun)
        assert run.active is False
        assert run.rank == 1
        assert run.run_id is None and run.dir is None and run.checkpoint_dir is None
        assert run.config == {"lr": 0.1}
        with run:
            run.set_progress(total_epochs=2)
            run.log({"loss": 1.0}, step=0, epoch=0)
            run.log({"psnr": 30.0}, step=0, epoch=0, mode="val")
            assert run.save_outputs(epoch=0, step=0, rgb={"pred": np.zeros((2, 2, 3), np.uint8)}) is None
            assert run.init_checkpoint_dir() is None
            assert run.save_checkpoint({"w": 1}, epoch=0, step=0) is None
            run.log_saved_checkpoint("/x.pt", epoch=0, step=0, is_best=True)
            run.add_evaluation("e", name="eval")
            run.finish_evaluation("e")
            run.declare_validation_set("val", {"kind": "euler.validation_set"})
            run.log_validation("val", {"metrics": {}}, step=0)
        assert not (tmp_path / "proj").exists()

    def test_slurm_procid_is_a_rank(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SLURM_PROCID", "3")
        assert isinstance(euler_train.init(dir=tmp_path), euler_train.InactiveRun)

    def test_rank_zero_writes(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RANK", "0")
        run = euler_train.init(dir=tmp_path, config={})
        assert isinstance(run, euler_train.Run) and run.active
        run.finish()

    def test_inactive_run_checks_arguments_like_rank_zero(self, monkeypatch):
        monkeypatch.setenv("RANK", "2")
        run = euler_train.init()
        with pytest.raises(ValueError, match="mode"):
            run.log({"loss": 1.0}, step=0, epoch=0, mode="eval")
        with pytest.raises(ValueError, match="step"):
            run.log({"step": 3}, step=0, epoch=0)
        with pytest.raises(ValueError, match="kind"):
            run.declare_validation_set("val", {"kind": "other"})
        with pytest.raises(ValueError, match="selection_direction"):
            run.log_saved_checkpoint("/x.pt", epoch=0, step=0, selection_direction="up")

    def test_all_ranks_opt_out(self, tmp_path, monkeypatch):
        _launch_env(monkeypatch)
        monkeypatch.setenv("RANK", "1")
        monkeypatch.setenv("EULER_TRAIN_ALL_RANKS", "1")
        run = euler_train.init(dir=tmp_path, config={})
        meta = _meta(run)
        run.finish()
        assert isinstance(run, euler_train.Run)
        assert meta["launch"]["rank"] == 1

    def test_all_ranks_rejects_an_unclear_value(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RANK", "1")
        monkeypatch.setenv("EULER_TRAIN_ALL_RANKS", "maybe")
        with pytest.raises(ValueError, match="EULER_TRAIN_ALL_RANKS"):
            euler_train.init(dir=tmp_path)

    def test_inactive_run_has_every_public_method_of_run(self):
        def public(cls):
            return {
                name
                for name, member in inspect.getmembers(cls, callable)
                if not name.startswith("_")
            }

        assert public(euler_train.Run) <= public(euler_train.InactiveRun)


# ── log() misuse ───────────────────────────────────────────────────────────


class TestLogChecks:
    @pytest.mark.parametrize("key", ["step", "epoch", "wall_time", "elapsed_sec", "gpu_util_pct", "sys.train.gpu_mem_used_gb"])
    def test_reserved_keys_raise(self, tmp_path, key):
        run = euler_train.init(dir=tmp_path, config={})
        with pytest.raises(ValueError, match=key):
            run.log({key: 7, "loss": 1.0}, step=1, epoch=0)
        run.finish()
        assert not (run.dir / "train.jsonl").exists()

    @pytest.mark.parametrize("mode", ["eval", "test", "validation", "Train", None])
    def test_unknown_modes_raise(self, tmp_path, mode):
        run = euler_train.init(dir=tmp_path, config={})
        with pytest.raises(ValueError, match="mode"):
            run.log({"loss": 1.0}, step=1, epoch=0, mode=mode)
        run.finish()
        assert not (run.dir / "val.jsonl").exists()
        assert not (run.dir / "train.jsonl").exists()

    def test_metrics_must_be_a_mapping(self, tmp_path):
        run = euler_train.init(dir=tmp_path, config={})
        with pytest.raises(TypeError):
            run.log([("loss", 1.0)], step=1, epoch=0)
        run.finish()


# ── stream event ids ───────────────────────────────────────────────────────


def test_stream_event_ids_do_not_repeat_on_resume(tmp_path):
    first, second = _Recorder(), _Recorder()
    run = euler_train.init(dir=tmp_path, config={}, stream=first)
    run.log({"loss": 1.0}, step=0, epoch=0)
    run.finish()
    resumed = euler_train.init(dir=run.dir, stream=second)
    resumed.log({"loss": 1.0}, step=0, epoch=0)
    resumed.finish()
    ids = [event["eventId"] for event in first.events + second.events]
    assert len(ids) == len(set(ids))
    assert ids[0].startswith("init:0@")


# ── capability report ──────────────────────────────────────────────────────


class TestCapabilityReport:
    def test_report_shape(self):
        report = capability_report()
        json.dumps(report)
        assert report["contract"] == {"kind": "run_format_report", "version": "1.0"}
        assert report["package"] == {"name": "euler-train", "version": euler_train.__version__}
        assert report["run"]["contract"] == {"kind": "euler_train_run", "version": "1.0"}
        assert report["outputs_manifest"]["contract"] == {"kind": "euler_train_outputs", "version": "1.0"}
        assert report["run"]["record_modes"] == {"train": "train.jsonl", "val": "val.jsonl"}
        assert set(report["stream"]["capability_events"]) == {"validation_set", "validation"}
        assert report["validation_sets"]["schema_version"] == "1.0"
        assert report["ranks"]["all_ranks_env"] == "EULER_TRAIN_ALL_RANKS"
        assert "EULER_EXPERIMENT_ID" in report["environment"]

    def test_registered_under_the_distribution_name(self):
        eps = importlib.metadata.entry_points()
        group = eps.select(group="euler.capabilities") if hasattr(eps, "select") else eps["euler.capabilities"]
        targets = {ep.name: ep.value for ep in group}
        assert targets.get("euler-train") == "euler_train.capabilities:capability_report"

    def test_suite_report_reads_it(self):
        suite = pytest.importorskip("euler_dataset_contract.suite")
        if not hasattr(suite, "collect_capabilities"):
            pytest.skip("euler-dataset-contract without the suite report")
        capabilities, _findings = suite.collect_capabilities(only=["euler-train"])
        assert capabilities["euler-train"]["status"] == "ok"
        assert capabilities["euler-train"]["report"]["contract"]["kind"] == "run_format_report"
