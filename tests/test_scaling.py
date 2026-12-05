"""Ranks pinned to cores in a confined SLURM job, where the ranks ran (placement), each run's pace and the jobs beside
it, and the machine's scaling calibration (scaling.py): its cases, profile, rates, warnings and the estimates that
use them (2026.12.05.1)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest

from cfd_translator import api, bench, executor, foam, scaling, transient
from cfd_translator.format import validate_study


def test_ranks_pinned_only_in_a_confined_job(monkeypatch):
    monkeypatch.delenv("CFDT_MPIRUN", raising=False)
    monkeypatch.setenv("SLURM_JOB_ID", "7")
    monkeypatch.setattr(foam, "physical_cores", lambda: 18)
    monkeypatch.setattr(foam, "confined", lambda: True)
    assert foam.mpirun_command(18) == "mpirun --map-by core --bind-to core"
    assert foam.mpirun_command(36) == "mpirun --map-by hwthread"                 # fewer cores than ranks
    monkeypatch.setattr(foam, "confined", lambda: False)
    assert foam.mpirun_command(18) == "mpirun"                                   # every job sees every CPU
    monkeypatch.delenv("SLURM_JOB_ID")
    assert foam.mpirun_command(18) == "mpirun"                                   # local runs: never pinned


def test_confined(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 80)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(36)))
    assert foam.confined()
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(80)))
    monkeypatch.delenv("SLURM_CPUS_ON_NODE", raising=False)
    assert not foam.confined()
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "80")                               # the whole node
    assert foam.confined()


@pytest.mark.skipif(not os.path.isdir("/proc"), reason="needs /proc")
def test_placement_of_a_session():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"], start_new_session=True)
    try:
        time.sleep(0.3)
        pl = foam.placement(p.pid)
        assert pl["ranks"] == 1 and pl["cores_used"] == 1 and pl["ranks_sharing_a_core"] == 0
        assert sum(pl["per_package"].values()) == 1
    finally:
        p.kill()


def test_placement_notes():
    from cfd_translator.runner import placement_notes
    ex = {"mpi": {"binding": "default", "confined": False,
                  "placement": {"ranks": 18, "cores_used": 12, "ranks_sharing_a_core": 12,
                                "basis": "the CPU each rank last ran on (not pinned: it can move)"}}}
    n = placement_notes(ex)
    assert "12 of the solver's 18 MPI ranks shared a physical core" in n[0] and "ConstrainCores" in n[1]
    assert placement_notes({"mpi": {"binding": "core", "confined": True, "placement": {"ranks_sharing_a_core": 0}}}) == []


def test_throughput_from_the_log():
    log = "".join(f"Time = {i * 0.1:g}s\nExecutionTime = {2 * i} s  ClockTime = {2 * i + 1} s\n\n" for i in range(1, 51))
    tp = transient.throughput(log, cells=1_000_000, procs=16)
    assert tp["s_per_step"] == pytest.approx(2.0) and tp["cell_steps_per_s"] == pytest.approx(5e5)
    assert tp["cell_steps_per_s_per_rank"] == pytest.approx(31250)
    assert transient.throughput("Time = 1s\n", 10) is None


def test_node_jobs(monkeypatch):
    rows = [{"id": "1", "name": "cfdt:run_a:x", "state": "RUNNING", "cpus": 36, "node": "mochi", "user": "n"},
            {"id": "2", "name": "cfdt:run_a:y", "state": "RUNNING", "cpus": 36, "node": "mochi", "user": "n"},
            {"id": "3", "name": "other", "state": "PENDING", "cpus": 8, "node": "", "user": "n"},
            {"id": "4", "name": "vllm", "state": "RUNNING", "cpus": 4, "node": "spark", "user": "n"}]
    nj = executor.node_jobs("mochi", "1", rows)
    assert [j["job"] for j in nj["jobs"]] == ["2"] and nj["cpus"] == 36 and nj["cfdt_jobs"] == 1
    monkeypatch.setattr(os, "cpu_count", lambda: 80)
    monkeypatch.setattr(scaling, "machine_cores", lambda: 40)
    assert scaling.running_cfdt_ranks(nj) == 18


def test_the_calibration_plan():
    pl = scaling.plan(40)
    singles = [n for n in pl if "pair" not in n]
    assert singles == ["scaling_p01", "scaling_p02", "scaling_p04", "scaling_p08", "scaling_p16", "scaling_p32",
                       "scaling_p40"]
    assert pl["scaling_p02"]["run"]["after"] == ["scaling_p01"]
    assert pl["scaling_pair16_a"]["run"]["after"] == ["scaling_p40"] == pl["scaling_pair16_b"]["run"]["after"]
    assert pl["scaling_pair18_a"]["run"]["after"] == ["scaling_pair16_a", "scaling_pair16_b"]
    assert {n[:-2] for n in pl if "pair" in n} == {"scaling_pair16", "scaling_pair18", "scaling_pair20"}
    assert scaling.pair_sizes(6) == [2, 3] and scaling.pair_sizes(2) == []
    st = scaling.study(4)
    v = validate_study(st)
    assert v["ok"], v["errors"]
    assert executor.cell_estimate(st) == 972000


def test_bench_knows_the_calibration_cases(monkeypatch):
    C = bench._cases(["scaling_p08", "scaling_pair18_b"])
    assert C["scaling_p08"]["study"]["solve"]["procs"] == 8 and C["scaling_pair18_b"]["scaling"]
    monkeypatch.setattr(scaling, "machine_cores", lambda: 6)
    assert scaling.expand(["scaling"]) == ["scaling_p01", "scaling_p02", "scaling_p04", "scaling_p06",
                                           "scaling_pair02_a", "scaling_pair02_b", "scaling_pair03_a",
                                           "scaling_pair03_b"]
    assert scaling.expand(["couette_2d"]) == ["couette_2d"]


def _fake_results(req, rates, others=None):
    """rates: {name: cell_steps_per_s} for finished calibration cases."""
    for n, r in rates.items():
        d = req / n
        d.mkdir(parents=True)
        res = {"ok": True, "mesh": {"cells": 972000}, "results": {},
               "solve": {"throughput": {"s_per_step": 972000 / r, "cell_steps_per_s": r,
                                        "node_jobs_at_end": {"cpus": 0, "jobs": (others or {}).get(n, [])}}},
               "execution": {"procs_used": 1, "mpi": {"binding": "core",
                                                      "placement": {"ranks_sharing_a_core": 0, "per_package": {"0": 1}}}}}
        (d / f"{n}.json").write_text(json.dumps(res))


def test_profile(tmp_path):
    req = tmp_path / "req"
    rates = {"scaling_p01": 1e5, "scaling_p02": 1.9e5, "scaling_p04": 3.5e5, "scaling_p08": 6e5, "scaling_p16": 8e5,
             "scaling_p32": 8.5e5, "scaling_p40": 8.4e5,
             "scaling_pair16_a": 5e5, "scaling_pair16_b": 5e5, "scaling_pair18_a": 2.9e5, "scaling_pair18_b": 2.9e5}
    _fake_results(req, rates, {"scaling_pair16_a": [{"job": "9", "cpus": 32, "name": "cfdt:req:scaling_pair16_b"}]})
    prof = scaling.profile(req, list(rates))
    assert prof["single_best"]["ranks"] == 32 and prof["single_knee"]["ranks"] == 16
    assert prof["pair_best"] == {"ranks_per_job": 16, "total_cell_steps_per_s": 1e6}
    assert prof["efficient_total_ranks"]["ranks"] == 32 and prof["efficient_total_ranks"]["max_cell_steps_per_s"] == 1e6
    assert prof["over"][0]["ranks_per_job"] == 18 and prof["over"][0]["of_max"] == 0.58
    assert "disturbed" not in prof                         # the partner of a pair is not 'another job'
    p16 = next(s for s in prof["setups"] if s["jobs"] == 2 and s["ranks_per_job"] == 16)
    assert p16["speedup"] == 10.0 and p16["efficiency"] == pytest.approx(10 / 32, rel=1e-2)
    _fake_results(tmp_path / "r2", {"scaling_p01": 1e5}, {"scaling_p01": [{"job": "5", "cpus": 4, "name": "vllm"}]})
    assert scaling.profile(tmp_path / "r2", ["scaling_p01"])["disturbed"][0]["case"] == "scaling_p01"


def test_rate_busy_note_and_estimates(tmp_path, monkeypatch):
    monkeypatch.setenv("CFDT_OUT", str(tmp_path))
    prof = {"measured": "2026-12-05T10:00:00", "setups": [
        {"ranks_per_job": 1, "jobs": 1, "total_cell_steps_per_s": 1e5},
        {"ranks_per_job": 16, "jobs": 1, "total_cell_steps_per_s": 8e5},
        {"ranks_per_job": 32, "jobs": 1, "total_cell_steps_per_s": 8.5e5}],
        "efficient_total_ranks": {"ranks": 32}, "over": [{"ranks_per_job": 18, "of_max": 0.58}]}
    scaling.save(prof)
    assert scaling.rate(16) == pytest.approx(8e5) and scaling.rate(64) == pytest.approx(8.5e5)
    assert 1e5 < scaling.rate(4) < 8e5
    assert scaling.busy_note(18, 18) and "2 x 18 ranks did 58%" in scaling.busy_note(18, 18)
    assert scaling.busy_note(16, 16) is None and scaling.busy_note(18, 0) is None
    st = {"model": "kOmegaSST"}
    assert executor.step_seconds(st, 1.2e6, 16) == pytest.approx(1.5)              # 1.2M cells at 8e5 a second
    # finished runs that ran alone at twice the predicted pace: the estimates follow them
    snappy = {"model": "kOmegaSST", "mesh": {"mesher": "snappy"}, "solve": {"transient": {"end_time": 1}}}
    for _ in range(3):
        scaling.record_pace(snappy, {"mesh": {"cells": 1_200_000}, "execution": {"procs_used": 16},
                                     "solve": {"throughput": {"s_per_step": 3.0, "node_jobs_at_end": {"cpus": 0}}}})
    scaling.record_pace(snappy, {"mesh": {"cells": 1_200_000}, "execution": {"procs_used": 16},
                                 "solve": {"throughput": {"s_per_step": 9.0, "node_jobs_at_end": {"cpus": 36}}}})
    assert scaling.correction("snappy/transient") == pytest.approx(2.0)            # the run beside others left out
    assert executor.step_seconds(snappy, 1.2e6, 16) == pytest.approx(3.0)
    assert scaling.correction("other/steady") == 1.0
    assert executor.profile_summary()["machine_profile"]["efficient_total_ranks"] == {"ranks": 32}


def test_bench_status_writes_the_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("CFDT_OUT", str(tmp_path / "out"))
    req = tmp_path / "out" / "run_x"
    _fake_results(req, {"scaling_p01": 1e5, "scaling_p02": 1.8e5})
    folder = tmp_path / "out" / "bench_x"
    folder.mkdir(parents=True)
    (folder / "bench_request.json").write_text(json.dumps({"request": str(req), "skipped": {}}))
    monkeypatch.setattr(api, "status", lambda r, w=45: {"done": True, "studies": {
        n: json.loads((req / n / f"{n}.json").read_text()) for n in ("scaling_p01", "scaling_p02")}})
    out = api.bench_status(str(folder), 0)
    assert out["passed"] == ["scaling_p01", "scaling_p02"]
    assert out["machine_profile"]["single_best"]["ranks"] == 2
    assert json.loads((tmp_path / "out" / "machine_profile.json").read_text())["setups"][1]["speedup"] == 1.8


def test_cli_bench_expands_and_orders_the_calibration(monkeypatch, tmp_path):
    """`cfdt bench scaling` on the machine: the cases in order (run.after) as one request, the profile at the end."""
    monkeypatch.setattr(scaling, "machine_cores", lambda: 4)
    monkeypatch.setattr(executor, "kind", lambda: "slurm")
    got = {}

    def start(jobs, solver):
        got.update(jobs)
        return tmp_path / "req"
    monkeypatch.setattr(api, "start", start)
    monkeypatch.setattr(bench, "_wait_for_jobs", lambda req: {})
    monkeypatch.setattr(bench, "_available", lambda m: True)
    out = bench.run("foam", ["scaling"], tmp_path)
    assert list(got) == ["scaling_p01", "scaling_p02", "scaling_p04", "scaling_pair02_a", "scaling_pair02_b"]
    assert got["scaling_p04"]["run"]["after"] == ["scaling_p02"]
    assert got["scaling_pair02_b"]["run"]["after"] == ["scaling_p04"] and got["scaling_p04"]["run"]["timeout_s"] == 5400
    assert set(out) == set(got) and bench.RUN_REQUEST[0] == tmp_path / "req"
