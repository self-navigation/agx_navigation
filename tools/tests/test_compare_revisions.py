"""The collector preserves paired attempts, source isolation and child cleanup."""

from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import zipfile

import pytest


REPO = Path(__file__).resolve().parents[2]


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


collector = load_script("collector_under_test", REPO / "tools/compare_revisions.py")
audit = load_script("collector_audit_under_test", REPO / "tools/revision_compare/audit.py")


def suites():
    return [{"suite": "fields", "experiment": "field", "directory": "fields",
             "profile_sha256": "profile", "snapshots": [
                 {"case_id": "route", "snapshot_id": "base", "map_sha256": "base-map", "input_sha256": "base-input"},
                 {"case_id": "route", "snapshot_id": "edit", "map_sha256": "edited-map", "input_sha256": "edited-input"}]},
            {"suite": "plans", "experiment": "planner", "directory": "plans",
             "profile_sha256": "profile", "snapshots": [
                 {"case_id": "route", "snapshot_id": "base", "map_sha256": "base-map", "input_sha256": "base-input"},
                 {"case_id": "route", "snapshot_id": "edit", "map_sha256": "edited-map", "input_sha256": "edited-input"},
                 {"case_id": "route", "snapshot_id": "again", "map_sha256": "edited-map", "input_sha256": "edited-input"}]}]


def test_planned_rows_have_exact_counts_unique_attempts_and_matched_pairs():
    blocks, rows = collector.build_plan(suites(), {"before": "old", "after": "new"},
                                        repeat=2, warmups=1)
    assert len(blocks) == 15
    assert len(rows) == 60
    assert len({block["block_id"] for block in blocks}) == len(blocks)
    identities = {(row["block_id"], row["phase"], row["warmup_index"], row["snapshot_index"])
                  for row in rows}
    assert len(identities) == len(rows)
    paired = defaultdict(list)
    for row in rows:
        paired[row["pair_id"]].append(row)
    for group in paired.values():
        expected = {"before_full", "after_full"}
        if group[0]["experiment"] == "field":
            expected.add("after_incremental")
        assert {row["arm"] for row in group} == expected
        assert len(group) == len(expected)
        assert len({row["map_sha256"] for row in group}) == 1
        assert len({row["profile_sha256"] for row in group}) == 1
        assert len({row["phase"] for row in group}) == 1
    assert sum(row["phase"] == "verify" for row in rows) == 12
    assert sum(row["phase"] == "warmup" for row in rows) == 24
    assert sum(row["phase"] == "measure" for row in rows) == 24


def test_two_arm_measurements_do_not_always_run_the_baseline_first():
    blocks, _ = collector.build_plan(suites()[1:], {"before": "old", "after": "new"},
                                     repeat=2, warmups=0)
    first = {}
    for block in blocks:
        if block["phase"] == "measure":
            first.setdefault(block["repetition"], block["arm"])
    assert Counter(first.values()) == {"before_full": 1, "after_full": 1}


def test_complete_counterbalance_cycle_covers_every_position_equally():
    blocks, _ = collector.build_plan(suites(), {"before": "old", "after": "new"},
                                     repeat=6, warmups=0)
    orders = defaultdict(list)
    for block in blocks:
        if block["phase"] == "measure":
            orders[block["suite"], block["repetition"]].append(block["arm"])
    for suite, arms in (("fields", {"before_full", "after_full", "after_incremental"}),
                        ("plans", {"before_full", "after_full"})):
        for position in range(len(arms)):
            counts = Counter(orders[suite, repetition][position] for repetition in range(6))
            assert set(counts) == arms
            assert len(set(counts.values())) == 1


def test_no_incremental_option_keeps_complete_full_pairs():
    blocks, rows = collector.build_plan(suites(), {"before": "old", "after": "new"},
                                        repeat=1, warmups=0, incremental=False)
    assert {block["backend"] for block in blocks} == {"full"}
    assert len(blocks) == 8
    assert len(rows) == 20
    assert set(Counter(row["pair_id"] for row in rows).values()) == {2}


def test_repair_pairs_use_only_the_selected_head_and_preserve_outcomes(tmp_path):
    checkout = tmp_path / "work/after"
    assert collector.plan_repairs(tmp_path, checkout, "new", 2) == []
    config = checkout / "config/replanning/repair/door.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("schema_version: 1\n")
    rows = collector.plan_repairs(tmp_path, checkout, "new", 2)
    directory = tmp_path / "features/repair"
    assert json.loads((directory / "index.json").read_text()) == rows
    assert [(r["repetition"], r["arm"]) for r in rows] == [(0, "R1"), (0, "R2"), (1, "R2"), (1, "R1")]
    assert all(not r["recorded"] for r in rows)

    class Runner:
        def run(self, name, cmd, *, cwd, env, timeout):
            assert cwd == checkout and cmd[cmd.index("--config") + 1] == config
            assert cmd[cmd.index("--threads") + 1] == env["OMP_NUM_THREADS"] == "1"
            out = cmd[cmd.index("--out") + 1]
            arm = cmd[cmd.index("--arm") + 1]
            assert arm == out.name
            out.mkdir(parents=True)
            for file in ("COMPLETE", "inputs.npz", "execution.npz"):
                (out / file).touch()
            manifest = {"environment": {"git_head": "new"}, "options": {"arm": arm}, "scenario": {},
                        "profile_sha256": "profile", "base_map_sha256": "base", "true_map_sha256": "true"}
            collector.write_json(out / "manifest.json", manifest)
            failed = name.endswith("-001")
            status = ("goal_miss" if arm == "R1" else "unreachable") if failed else "success"
            result = {"status": status, "arm": arm + "_test", "execution_s": 5,
                      "stopped_compute_s": 1, "brake_s": .4, "plan_count": 2}
            events = []
            if arm == "R2":
                result.update(repairs=0, keeps=0, fallbacks=0, moving_compute_s=0)
                if failed:
                    result.update(plan_count=0, execution_s=0, brake_s=0, stopped_compute_s=0)
                else:
                    result.update(fallbacks=1, moving_compute_s=.3)
                    events.append({"kind": "repair_search", "decision": "STOP_REPLAN",
                                   "select_s": .02, "trials": [{"status": "late"}]})
            for index in range(result["plan_count"]):
                plan_id = f"plan_{index:03d}"
                events.append({"kind": "plan_activated", "plan_id": plan_id})
                (out / f"{plan_id}.npz").write_bytes(b"plan data")
                collector.write_json(out / f"{plan_id}.json",
                                     {"plan_id": plan_id,
                                      "arrays_sha256": hashlib.sha256(b"plan data").hexdigest()})
            events.append({"kind": "finished", "status": status})
            collector.write_json(out / "result.json", result)
            (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            return {"returncode": int(failed), "timed_out": False, "log": name, "wall_s": .5}

    collector.run_repairs(tmp_path, checkout, Path(sys.executable), rows, Runner(),
                          SimpleNamespace(threads=1, timeout=10))
    assert all(r["recorded"] for r in rows)
    assert rows[1]["search_decisions"] == "STOP_REPLAN" and rows[1]["status"] == "success"
    assert rows[2]["search_decisions"] == "" and rows[2]["status"] == "unreachable"
    assert rows[3]["status"] == "goal_miss" and rows[3]["returncode"] == 1
    collector.archive_collection(tmp_path)
    with zipfile.ZipFile(tmp_path / "raw-data.zip") as archive:
        assert archive.read("features/repair/configs/door.yaml") == config.read_bytes()
        metrics = list(csv.DictReader(archive.read("features/repair/metrics.csv").decode().splitlines()))
        assert len(metrics) == 4
        assert metrics[0]["fallbacks"] == "" and metrics[1]["fallbacks"] == "1"
        assert metrics[1]["moving_compute_s"] == "0.3"
        searches = list(csv.DictReader(archive.read("features/repair/searches.csv").decode().splitlines()))
        assert len(searches) == 1 and searches[0]["select_s"] == "0.02"
        assert searches[0]["arm"] == "R2" and searches[0]["decision"] == "STOP_REPLAN"
        assert "trials" not in searches[0]
        assert all(r["out"] + "/events.jsonl" in archive.namelist() for r in rows)
    with pytest.raises(ValueError, match="map, scenario or profile"):
        collector.read_repair(tmp_path, rows[0], {"door": {"base_map_sha256": "different"}})
    (tmp_path / rows[0]["out"] / "plan_001.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        collector.read_repair(tmp_path, rows[0], {})


def test_repair_timeout_and_missing_output_remain_unrecorded(tmp_path):
    checkout = tmp_path / "work/after"
    config = checkout / "config/replanning/repair/door.yaml"
    config.parent.mkdir(parents=True)
    config.touch()
    rows = collector.plan_repairs(tmp_path, checkout, "new", 1)

    class Runner:
        def run(self, name, cmd, **kwargs):
            timeout = "R1" in cmd
            return {"returncode": 124 if timeout else 0, "timed_out": timeout, "log": name, "wall_s": 2}

    collector.run_repairs(tmp_path, checkout, Path(sys.executable), rows, Runner(),
                          SimpleNamespace(threads=1, timeout=2))
    assert all(not r["recorded"] and "execution_s" not in r for r in rows)
    assert "124" in rows[0]["error"] and "COMPLETE" in rows[1]["error"]
    assert json.loads((tmp_path / "features/repair/index.json").read_text()) == rows


def test_environment_discards_foreign_python_pip_and_pytest_configuration(monkeypatch, tmp_path):
    removed = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE", "VIRTUAL_ENV",
               "PIP_TARGET", "PIP_PREFIX", "PIP_USER", "PYTEST_ADDOPTS", "PYTEST_PLUGINS")
    for name in removed:
        monkeypatch.setenv(name, "foreign-value")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "64")
    python = tmp_path / "work/envs/after/bin/python"
    checkout = tmp_path / "work/checkouts/after"
    env = collector.clean_environment(tmp_path, 2, python=python, repo=checkout)
    for name in removed:
        if name not in ("PYTHONPATH", "VIRTUAL_ENV"):
            assert name not in env
    assert env["VIRTUAL_ENV"] == str(python.parent.parent)
    assert env["PATH"].split(os.pathsep)[0] == str(python.parent)
    assert all(Path(path).is_relative_to(checkout) for path in env["PYTHONPATH"].split(os.pathsep))
    assert all(env[name] == "2" for name in collector.THREADS)
    assert env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == env["PYTHONNOUSERSITE"] == "1"
    assert env["PYTHONHASHSEED"] == "0"


def test_collect_cannot_overwrite_an_existing_directory(monkeypatch, tmp_path):
    existing = tmp_path / "data"
    existing.mkdir()
    sentinel = existing / "protocol.json"
    sentinel.write_text("retained\n")
    monkeypatch.setattr(collector, "git", lambda *_args: str(REPO))
    monkeypatch.setattr(collector, "resolve_revision", lambda _repo, value: value)
    args = SimpleNamespace(before="old", after="new", out=str(existing))
    with pytest.raises(FileExistsError):
        collector.collect(args)
    assert sentinel.read_text() == "retained\n"
    assert list(existing.iterdir()) == [sentinel]


def _running(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    status = Path(f"/proc/{pid}/stat")
    return not status.exists() or status.read_text().split()[2] != "Z"


@pytest.mark.skipif(os.name != "posix", reason="collector supports Linux/WSL process groups")
def test_timeout_kills_a_child_even_after_its_parent_exits_on_term(tmp_path):
    pid_file = tmp_path / "child.pid"
    child = ("import signal,sys,time; from pathlib import Path; "
             "signal.signal(signal.SIGTERM,signal.SIG_IGN); "
             "Path(sys.argv[1]).write_text(str(__import__('os').getpid())); time.sleep(60)")
    parent = ("import subprocess,sys,time; "
              "subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]]); time.sleep(60)")
    commands = collector.Commands(tmp_path)
    child_pid = None
    try:
        record = commands.run("timeout", [sys.executable, "-c", parent, child, str(pid_file)],
                              cwd=tmp_path, env=os.environ.copy(), timeout=.6)
        assert record["returncode"] == 124 and record["timed_out"]
        assert pid_file.exists(), "child did not initialize before the timeout"
        child_pid = int(pid_file.read_text())
        for _ in range(20):
            if not _running(child_pid):
                break
            time.sleep(.025)
        assert not _running(child_pid), "timed-out child survived after the parent exited"
        recorded = json.loads((tmp_path / "commands.json").read_text())
        assert len(recorded) == 1 and recorded[0]["returncode"] == 124
        assert len((tmp_path / "observations.jsonl").read_text().splitlines()) == 1
    finally:
        if child_pid is None and pid_file.exists():
            child_pid = int(pid_file.read_text())
        if child_pid is not None and _running(child_pid):
            os.kill(child_pid, signal.SIGKILL)


def test_archive_keeps_raw_data_and_hashes_but_excludes_build_work(tmp_path):
    (tmp_path / "work/checkouts/after").mkdir(parents=True)
    (tmp_path / "work/envs/after").mkdir(parents=True)
    (tmp_path / "work/wheels").mkdir(parents=True)
    for name in ("work/checkouts/after/source.py", "work/envs/after/native.so", "work/wheels/cache.whl"):
        (tmp_path / name).write_bytes(b"reproducible work")
    (tmp_path / "runs").mkdir()
    (tmp_path / "protocol.json").write_text('{"schema_version":1}\n')
    (tmp_path / "runs/results.jsonl").write_text('{"status":"failed"}\n')
    collector.archive_collection(tmp_path)
    collector.archive_collection(tmp_path)
    with zipfile.ZipFile(tmp_path / "raw-data.zip") as archive:
        assert set(archive.namelist()) == {"protocol.json", "runs/results.jsonl", "SHA256SUMS"}
        assert archive.testzip() is None
        for line in archive.read("SHA256SUMS").decode().splitlines():
            digest, name = line.split("  ", 1)
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest


def test_missing_rows_after_timeout_are_retained_as_unmeasured_attempts(tmp_path):
    blocks, rows = collector.build_plan(suites()[:1], {"before": "old", "after": "new"},
                                        repeat=1, warmups=0, incremental=False)
    block = {**blocks[0], "returncode": 124, "timed_out": True}
    planned = [row for row in rows if row["block_id"] == block["block_id"]]
    collector.save_plan(tmp_path, [block], planned)
    result = audit.audit_collection(tmp_path)
    assert result["expected"] == result["missing"] == 2
    assert result["recorded"] == 0
    assert not result["data_complete"]
    recorded = [json.loads(line) for line in (tmp_path / "runs.jsonl").read_text().splitlines()]
    assert len(recorded) == 2
    assert all(row["status"] == "timeout" and not row["measured"] for row in recorded)
    assert {row["pair_id"] for row in recorded} == {row["pair_id"] for row in planned}


@pytest.mark.parametrize("failed", [0, 3])
def test_native_test_command_accepts_the_historical_integer_result(monkeypatch, tmp_path, failed):
    class Recorder:
        calls = []

        def run(self, name, command, **_options):
            self.calls.append((name, command))
            return {"returncode": 0, "command": list(map(str, command))}

    recorder = Recorder()
    collector.run_tests(tmp_path, tmp_path / "harness", {"before": (tmp_path, Path(sys.executable))},
                        recorder, SimpleNamespace(threads=1, timeout=10))
    native = next(command for name, command in recorder.calls if name.endswith("native-doctests"))
    monkeypatch.setitem(sys.modules, "skfmm", SimpleNamespace(test=lambda: failed))
    with pytest.raises(SystemExit) as terminal:
        exec(native[-1], {})
    assert bool(terminal.value.code) == bool(failed)


def test_preparation_freezes_identical_inputs_for_both_experiments(tmp_path):
    import numpy as np
    output = tmp_path / "frozen"
    script = REPO / "tools/revision_compare/prepare.py"
    scenario = "config/replanning/synthetic.yaml"
    result = subprocess.run([sys.executable, str(script), "--repo", str(REPO), "--out", str(output),
                             "--field-config", scenario, "--planner-config", scenario],
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    index = json.loads((output / "index.json").read_text())
    assert len(index) == 2
    assert [entry["experiment"] for entry in index] == ["field", "planner"]
    assert index[0]["profile_sha256"] == index[1]["profile_sha256"]
    assert index[0]["snapshots"] == index[1]["snapshots"]
    all_arrays = []
    for entry in index:
        directory = output / entry["directory"]
        assert hashlib.sha256((directory / "inputs.npz").read_bytes()).hexdigest() == entry["input_file_sha256"]
        assert (directory / "scenario.yaml").read_bytes() == (REPO / scenario).read_bytes()
        manifest = json.loads((directory / "manifest.json").read_text())
        assert manifest["profile"]["field_path"] == "packed_float32"
        assert not manifest["profile"]["field"]["early_exit_enable"]
        with np.load(directory / "inputs.npz", allow_pickle=False) as arrays:
            assert len(arrays.files) == len(entry["snapshots"])
            all_arrays.append({name: arrays[name] for name in arrays.files})
    assert all_arrays[0].keys() == all_arrays[1].keys()
    for name in all_arrays[0]:
        np.testing.assert_array_equal(all_arrays[0][name], all_arrays[1][name])


def test_preparation_rejects_config_paths_outside_the_selected_head(tmp_path):
    # Some CI environments put pytest's tmp_path inside the checkout.
    with tempfile.TemporaryDirectory(prefix="compare-outside-", dir=REPO.parent) as directory:
        external = Path(directory) / "outside.yaml"
        external.write_text("schema_version: 1\n")
        result = subprocess.run([sys.executable, str(REPO / "tools/revision_compare/prepare.py"),
                                 "--repo", str(REPO), "--out", str(tmp_path / "frozen"),
                                 "--field-config", str(external)], text=True, capture_output=True)
    assert result.returncode != 0
    assert "config must be a committed path inside the selected head" in result.stderr
    assert not (tmp_path / "frozen/index.json").exists()
