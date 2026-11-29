"""SLURM execution (llm-translators docs/EXECUTION.md) against llmt-runtime's fake SLURM
(llmt_runtime.testing.fake_slurm; cfdt's own tests/fake_slurm.py until 2026.11.09.3).
Version: 2026.11.09.4
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from llmt_runtime import slurm as S
from llmt_runtime.testing import fake_slurm

from cfd_translator import api, executor

REPO = Path(__file__).resolve().parents[1]
FAKE_KNOBS = ("FAKE_SBATCH_FAIL", "FAKE_SBATCH_PENDING", "FAKE_PENDING", "FAKE_SBATCH_DELAY", "FAKE_SBATCH_SLEEP",
              "FAKE_SBATCH_SLOW_AFTER", "FAKE_MIN_JOB_AGE", "FAKE_PRIORITY", "FAKE_RUN_NODE", "FAKE_START",
              "FAKE_SACCT_FAIL", "FAKE_SQUEUE_FAIL", "FAKE_SCONTROL_NODES", "FAKE_SCONTROL_FAIL", "FAKE_SCONTROL_DENY",
              "FAKE_SINFO_FAIL", "FAKE_SINFO_PARTITIONS", "FAKE_SINFO_CPUS", "FAKE_TIME_LEFT")
COUETTE = {"geometry": {"box": [400, 100, 10]}, "2d": True, "fluid": {"rho": 1.0, "mu": 1e-3},
           "bcs": [{"kind": "wall", "name": "lid", "faces": {"ny": 1}, "velocity": [0.01, 0, 0]},
                   {"kind": "wall", "name": "bottom", "faces": {"ny": -1}},
                   {"kind": "opening", "name": "left", "faces": {"nx": -1}},
                   {"kind": "opening", "name": "right", "faces": {"nx": 1}}],
           "mesh": {"cells": [20, 10, 1]}}


@pytest.fixture
def slurm(tmp_path, monkeypatch):
    """llmt-runtime's fake SLURM on PATH (one node fake1: 40 CPUs, 2 threads per core, 64000 MB); returns its state
    folder (job records in <state>/jobs/<id>.json)."""
    monkeypatch.setenv("CFDT_EXECUTOR", "slurm")
    monkeypatch.setenv("CFDT_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("CFDT_TIMEOUT", "600")
    monkeypatch.setenv("PYTHONPATH", f"{REPO}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    for k in FAKE_KNOBS + ("CFDT_SLURM_MIN_MINUTES", "CFDT_PROCS", "CFDT_SLURM_ARGS", "CFDT_MPIRUN", "CFDT_WORKERS",
                           "SLURM_JOB_ID", "SLURM_NTASKS"):
        monkeypatch.delenv(k, raising=False)
    return fake_slurm(tmp_path, monkeypatch)


def _job(state: Path, i) -> dict:
    return json.loads((state / "jobs" / f"{i}.json").read_text())


def _set(state_dir: Path, i, **kw):
    """Changes a job's record in the fake: state=None takes it out of PENDING (with final=...: it left the queue in
    that state, as squeue and sacct then say), pid=999999 a job that ran (sacct names its node) and has ended.
    (state_dir: the fake's folder; a record's own 'state' is one of the keywords.)"""
    r = _job(state_dir, i)
    r.update(kw)
    (state_dir / "jobs" / f"{i}.json").write_text(json.dumps(r))


def _script(rec: dict) -> Path:
    """The job.sh a fake job record was submitted with (the last argument of its sbatch)."""
    return Path([a for a in rec["args"] if not a.startswith("-")][-1])


def _nodes(tmp_path: Path, monkeypatch, spec: str) -> None:
    """cfdt's former FAKE_NODES ('name host cpus threads [addr];...') as llmt-runtime's fake takes nodes: `scontrol -o
    show node` lines in a file (FAKE_SCONTROL_NODES); then the cluster is asked again."""
    lines = []
    for item in spec.split(";"):
        f = item.split()
        addr = f[4] if len(f) > 4 else f[1]
        lines.append(f"NodeName={f[0]} Arch=x86_64 CPUTot={f[2]} NodeAddr={addr} NodeHostName={f[1]} State=IDLE "
                     f"ThreadsPerCore={f[3]}")
    p = tmp_path / f"nodes_{len(list(tmp_path.glob('nodes_*.txt')))}.txt"
    p.write_text("\n".join(lines) + "\n")
    monkeypatch.setenv("FAKE_SCONTROL_NODES", str(p))
    executor._NODES.clear()


def _cli(*args, timeout=60):
    r = subprocess.run([sys.executable, "-m", "cfd_translator.cli", *args], capture_output=True, text=True,
                       timeout=timeout, env=os.environ.copy(), cwd=str(REPO))
    return r


def test_submit_then_collected_by_a_new_process(slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SBATCH_DELAY", "1")
    st = dict(COUETTE, queue=True)                     # the reference solver would otherwise run locally
    r = api.run({"couette": st}, "ref", wait=0)
    req = Path(r["request"])
    assert r["pending"] == ["couette"] and r["progress"]["couette"]["state"] in ("queued", "running")
    assert "SLURM jobs" in r["next"] and "1001" in r["next"]
    job = json.loads((req / "couette" / "job.json").read_text())
    assert job["executor"] == "slurm" and job["job_id"] == "1001" and job["time_min"] == 20 and job["procs"] == 1
    sh = (req / "couette" / "job.sh").read_text()
    assert f"#SBATCH --job-name=cfdt:{req.name}:couette" in sh and "#SBATCH --ntasks=1" in sh
    assert "#SBATCH --export=ALL" in sh and f"run-study {req} couette" in sh
    # another process (a new MCP server) collects it
    for _ in range(60):
        out = json.loads(_cli("status", str(req)).stdout)
        if out["done"]:
            break
        time.sleep(1)
    s = out["studies"]["couette"]
    assert out["done"] and s["ok"] and s["reliable"], s
    assert s["executor"] == {"kind": "slurm", "job_id": "1001", "procs": 1}           # the former shape, kept
    ex = s["execution"]
    assert ex["executor"] == "slurm" and ex["slurm_job"] == "1001" and ex["procs_requested"] == 1
    assert ex["procs_used"] == 1 and ex["mpi"] is None                               # the reference solver is serial
    assert "1001" in (req / "couette" / "job.log").read_text() or (req / "couette" / "job.log").exists()


def test_queued_then_cancelled(slurm, monkeypatch):
    monkeypatch.setenv("FAKE_PENDING", "1")
    r = api.run({"a": dict(COUETTE, queue=True), "b": dict(COUETTE, queue=True)}, "ref", wait=0)
    req = r["request"]
    pa, pb = r["progress"]["a"], r["progress"]["b"]
    # SLURM's reason as the fake gives it: llmt-runtime's says Priority (cfdt's own fake said Resources)
    assert pa["state"] == pb["state"] == "queued" and pa["reason"] == "Priority"
    assert pa["ahead"] == 0 and pb["ahead"] == 1                        # same priority: the older id first
    j = api.jobs()
    assert j["queue"]["queued"] == 2 and j["machine"] == {"cpus": 8, "cpus_allocated": 2, "cpus_idle": 6}
    assert j["starts_now"] is False and j["pending_for_node"] == 2 and "cluster_queue" not in j
    assert j["requests"][0]["studies"]["a"]["state"] == "queued"
    c = api.cancel(req, ["a"])
    assert c["cancelled_jobs"] == ["1001"] and c["states"]["a"] == "cancelled"
    s = api.status(req)
    assert s["studies"]["a"]["state"] == "cancelled" and s["pending"] == ["b"]
    assert api.jobs(active=True)["requests"][0]["studies"]["a"]["state"] == "cancelled"


def test_running_then_cancelled_kills_the_job(slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SBATCH_DELAY", "60")       # the job sits in 'sleep' before running the study
    r = api.run({"c": dict(COUETTE, queue=True)}, "ref", wait=0)
    assert r["progress"]["c"]["state"] == "running" and r["progress"]["c"]["job_elapsed_min"] is not None
    pid = _job(slurm, 1001)["pid"]
    t0 = time.time()
    c = api.cancel(r["request"])
    assert c["states"]["c"] == "cancelled" and time.time() - t0 < 15
    assert not Path(f"/proc/{pid}").exists() or "Z" in Path(f"/proc/{pid}/stat").read_text().split(")")[1][:3]
    assert "CANCELLED" in (Path(r["request"]) / "c" / "job.log").read_text()


@pytest.mark.parametrize("acct, state, words", [("TIMEOUT", "timed_out", "CFDT_TIMEOUT"),
                                                ("OUT_OF_MEMORY", "out_of_memory", "--mem"),
                                                ("CANCELLED by 1000", "cancelled", "1000"),
                                                ("FAILED", "failed", "job.log"),
                                                ("NODE_FAIL", "failed", "NODE_FAIL")])
def test_final_states_from_sacct(slurm, monkeypatch, acct, state, words):
    monkeypatch.setenv("FAKE_PENDING", "1")
    r = api.run({"s": dict(COUETTE, queue=True)}, "ref", wait=0)
    _set(slurm, 1001, state=None, final=acct)           # it left the queue without a result
    out = api.status(r["request"])
    s = out["studies"]["s"]
    assert out["done"] and s["ok"] is False and s["state"] == state and words in s["why"], s
    assert s["execution"] == {"executor": "slurm", "slurm_job": "1001"}
    assert json.loads((Path(r["request"]) / "s" / "s.json").read_text())["state"] == state   # final: kept


@pytest.mark.parametrize("log, state", [("slurmstepd: error: *** JOB 1001 ON n CANCELLED AT 2026-10-18T12:00:00 DUE TO TIME LIMIT ***", "timed_out"),
                                        ("slurmstepd: error: *** JOB 1001 ON n CANCELLED AT 2026-10-18T12:00:00 ***", "cancelled"),
                                        ("Traceback (most recent call last):\nValueError: boom", "failed")])
def test_final_states_from_job_log_without_accounting(slurm, monkeypatch, log, state):
    monkeypatch.setenv("FAKE_PENDING", "1")
    monkeypatch.setenv("FAKE_SACCT_FAIL", "1")
    r = api.run({"s": dict(COUETTE, queue=True)}, "ref", wait=0)
    (Path(r["request"]) / "s" / "job.log").write_text(log + "\n")
    _set(slurm, 1001, state=None, final="GONE")         # not in squeue; sacct fails
    s = api.status(r["request"])["studies"]["s"]
    assert s["state"] == state, s
    if state == "failed":
        assert "boom" in s["why"]


def test_sbatch_failure_is_a_result_not_a_local_run(slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SBATCH_FAIL", "Unable to contact slurm controller")
    r = api.run({"s": dict(COUETTE, queue=True)}, "ref", wait=0)
    s = r["studies"]["s"]
    assert r["done"] and s["ok"] is False and s["why"].startswith("could not submit:") and "controller" in s["why"]
    assert not (Path(r["request"]) / "s" / "case").exists()


def test_routing_queue_key_minimum_and_status(slurm, monkeypatch):
    assert api.tool_status()["executor"]["kind"] == "slurm"
    ex = executor.status()
    assert ex["sbatch"].endswith("sbatch") and ex["time_limit_min"] == 20 and ex["min_minutes"] == 0
    assert executor.use_slurm({}, "foam") is True                       # no estimate: SLURM
    assert executor.use_slurm({}, "ref") is True                        # 0.1 min >= 0
    monkeypatch.setenv("CFDT_SLURM_MIN_MINUTES", "1")
    assert executor.use_slurm({}, "ref") is False and executor.use_slurm({"queue": True}, "ref") is True
    assert executor.use_slurm({"queue": False}, "foam") is False
    r = api.run({"loc": dict(COUETTE, queue=False)}, "ref", wait=60)     # runs in this process's pool
    assert r["done"] and r["studies"]["loc"]["ok"] and not (Path(r["request"]) / "loc" / "job.json").exists()
    assert r["studies"]["loc"]["execution"]["executor"] == "local" and r["studies"]["loc"]["execution"]["slurm_job"] is None
    monkeypatch.setenv("CFDT_EXECUTOR", "local")
    assert executor.use_slurm({"queue": True}, "foam") is False and api.tool_status()["executor"]["kind"] == "local"


def test_run_study_by_hand_and_procs(slurm, monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_PENDING", "1")
    r = api.run({"h": dict(COUETTE, queue=True, solve={"procs": 3})}, "ref", wait=0)
    req = Path(r["request"])
    assert "#SBATCH --ntasks=1" in (req / "h" / "job.sh").read_text()    # 200 cells: one rank's worth
    p = _cli("run-study", str(req), "h")
    assert p.returncode == 0, p.stderr
    res = json.loads((req / "h" / "h.json").read_text())
    assert res["ok"] and res["executor"]["kind"] == "by hand" and res["executor"]["procs"] == 3
    assert res["execution"]["executor"] == "by hand" and res["execution"]["procs_requested"] == 3
    assert res["execution"]["procs_used"] == 1 and res["execution"]["slurm_job"] is None
    assert res["execution"]["limits"]["timeout_s"] == 600 and res["execution"]["limits"]["from_study"] == []
    assert not list((req / "h").glob(".h.json.*.tmp"))                  # atomic write left nothing behind


def test_local_cancel_flag_kills_the_process_group(tmp_path):
    from cfd_translator.foam import Cancelled, _bash
    flag = tmp_path / "cancel"
    threading.Timer(1.0, flag.write_text, args=("x",)).start()
    t0 = time.time()
    # a sleep length no other process on the machine uses: other test suites (feat, lmpt) run 'sleep 30' too,
    # and a parallel run of theirs made pgrep find one (2026.10.22, a new installation)
    nap = f"{30 + (os.getpid() % 997) / 1000:.3f}"
    with pytest.raises(Cancelled):
        _bash({}, f"sleep {nap} & sleep {nap}; wait", tmp_path, timeout=60, cancel_file=flag)
    assert time.time() - t0 < 10
    for _ in range(20):                                                # killed processes may take a moment to go
        out = subprocess.run(["pgrep", "-f", f"sleep {nap}"], capture_output=True, text=True).stdout.split()
        if not out:
            break
        time.sleep(0.1)
    assert not out                                                     # the whole group is gone


def test_bench_runs_as_slurm_jobs(slurm, tmp_path):
    from cfd_translator import bench
    r = bench.run("ref", ["couette_2d"], tmp_path / "bench")
    assert r["couette_2d"]["passed"], r
    jj = list((tmp_path / "out").glob("run_*/couette_2d/job.json"))
    assert len(jj) == 1 and json.loads(jj[0].read_text())["job_id"] == "1001"


def test_mpirun_maps_by_hwthread_when_the_job_has_fewer_cores(monkeypatch):
    from cfd_translator import foam
    monkeypatch.delenv("CFDT_MPIRUN", raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert foam.mpirun_command(64) == "mpirun"                         # outside SLURM: as before
    monkeypatch.setenv("SLURM_JOB_ID", "7")
    monkeypatch.setattr(foam, "physical_cores", lambda: 5)
    assert foam.mpirun_command(9) == "mpirun --map-by hwthread" and foam.mpirun_command(4) == "mpirun"
    monkeypatch.setenv("CFDT_MPIRUN", "mpirun.openmpi")
    assert foam.mpirun_command(9) == "mpirun.openmpi"


def test_job_asks_a_core_per_rank(slurm, monkeypatch):
    monkeypatch.setenv("FAKE_PENDING", "1")
    monkeypatch.setenv("CFDT_PROCS", "9")
    monkeypatch.setenv("CFDT_CELLS_PER_RANK", "10")                  # 200 cells: enough for 9 ranks here
    r = api.run({"m": dict(COUETTE, queue=True)}, "ref", wait=0)
    sh = (Path(r["request"]) / "m" / "job.sh").read_text()
    assert "#SBATCH --ntasks=9" in sh and "#SBATCH --ntasks-per-core=1" in sh


def test_run_record_for_an_mpi_run(monkeypatch):
    from cfd_translator.runner import execution_record
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    r = execution_record(9, 4, "mpirun --map-by hwthread -np 4", "hwthread")
    assert r["executor"] == "slurm" and r["slurm_job"] == "77" and (r["procs_requested"], r["procs_used"]) == (9, 4)
    assert r["mpi"]["launch"] == "mpirun --map-by hwthread -np 4" and r["mpi"]["binding"] == "hwthread"
    assert r["mpi"]["cores"] >= 1 and r["mpi"]["hwthreads"] >= r["mpi"]["cores"]
    monkeypatch.delenv("SLURM_JOB_ID")
    assert execution_record(1, 1)["executor"] == "local" and execution_record(1, 1)["mpi"] is None


def test_a_job_that_never_started_counts_as_cancelled():
    from cfd_translator.executor import final_state
    st, why = final_state(None, "(no job.log)")
    assert st == "cancelled" and "without starting" in why
    assert final_state(None, "Traceback ...")[0] == "failed"


def test_benchmarks_from_the_mcp_tool_return_at_once_and_are_collected(slurm, monkeypatch):
    monkeypatch.setenv("FAKE_PENDING", "1")
    out = api.bench(["couette_2d", "chain_plate", "nope"], "ref", wait_s=0)
    assert out["done"] is False and out["pending"] == ["couette_2d"] and "bench_status" in out["next"]
    assert "chain_plate" in out["skipped"]
    meta = json.loads((Path(out["bench"]) / "bench_request.json").read_text())
    assert meta["unknown"] == ["nope"] and meta["cases"] == ["couette_2d"]
    monkeypatch.delenv("FAKE_PENDING")
    for i in [p.stem for p in (slurm / "jobs").glob("*.json")]:    # the queued jobs start now (as SLURM would)
        r = _job(slurm, i)
        _set(slurm, i, state=None, final=None)
        with open(r["log"], "a") as log:
            subprocess.Popen(["bash", str(_script(r))], cwd=str(_script(r).parent),
                             env=dict(os.environ, SLURM_JOB_ID=str(i), SLURM_NTASKS="1"),
                             stdout=log, stderr=subprocess.STDOUT).wait(timeout=120)
    res = api.bench_status(out["bench"], 1)
    assert res["done"] and res["passed"] == ["couette_2d"], res
    assert (Path(out["bench"]) / "bench.json").exists()


def test_jobs_ask_only_for_the_ranks_their_mesh_can_use(monkeypatch):
    from cfd_translator import bench
    monkeypatch.setenv("CFDT_PROCS", "9")
    monkeypatch.delenv("CFDT_CELLS_PER_RANK", raising=False)
    C = bench._cases()
    assert executor.cell_estimate(C["porous_channel_1d"]["study"]) == 1600
    assert executor.procs_for_job(C["porous_channel_1d"]["study"]) == 1
    est = executor.cell_estimate(C["pipe_poiseuille"]["study"])          # swept disk: an upper estimate
    assert est and executor.procs_for_job(C["pipe_poiseuille"]["study"]) == min(9, int(-(-est // 5000)))
    big = dict(C["porous_channel_1d"]["study"], mesh={"cells": [400, 400, 1]})
    assert executor.procs_for_job(big) == 9                              # 160k cells: the study's 9
    assert executor.procs_for_job(dict(big, solve={"procs": 4})) == 4
    assert executor.cell_estimate({"geometry": {"step": "x.step"}, "mesh": {"size": 1}}) is None


def test_cell_estimate_for_every_refine_shape():
    """2026.10.28.4 raised KeyError 'r' for box and cylinder refinement (the estimate took every region for a
    sphere): validate_studies and run_studies failed on such studies."""
    from cfd_translator import api, bench
    st = bench._cases()["porous_slab_external"]["study"]                 # 2D, external, a refine box
    base = executor.cell_estimate(dict(st, mesh={"size": 10}))
    box = executor.cell_estimate(st)
    assert base and box == pytest.approx(base + 90 * 200 / 2.5 ** 2 * 1.3)     # the box's section at its size
    cyl = dict(st, mesh={"size": 10, "refine": [{"cylinder": {"center": [0, 0, 0], "axis": [0, 0, 1], "radius": 20},
                                                  "size": 2}]})
    assert executor.cell_estimate(cyl) == pytest.approx(base + math.pi * 400 / 4 * 1.3)
    band = dict(st, mesh={"size": 10, "refine": [{"distance": 3, "size": 1}]})
    assert executor.cell_estimate(band) > base
    v = api.validate({"slab": st, "cyl": cyl, "band": band})
    assert v["ok"], v
    assert all(v["studies"][n]["estimate"]["cells"] > 0 for n in ("slab", "cyl", "band"))
    # 3D: a box larger than the domain counts only its part inside
    ext = {"geometry": {"box": [10, 10, 10]}, "domain": {"kind": "external", "box": [-50, -50, 0, 100, 50, 50]},
           "mesh": {"size": 10, "refine": [{"box": [-1000, -1000, -1000, 1000, 1000, 1000], "size": 5}]}}
    assert executor.cell_estimate(ext) == pytest.approx(150 * 100 * 50 / 1000 * 10 + 150 * 100 * 50 / 125 * 10)


def test_study_run_overrides_within_the_machine_caps(slurm, monkeypatch):
    from cfd_translator.format import validate_study
    monkeypatch.setenv("FAKE_PENDING", "1")
    monkeypatch.setenv("CFDT_SLURM_ARGS", "--mem=16G --nice=10")
    monkeypatch.setenv("CFDT_MAX_TIMEOUT", "86400")
    monkeypatch.setenv("CFDT_MAX_MEM", "32G")
    monkeypatch.setenv("CFDT_MAX_PROCS", "19")
    monkeypatch.setenv("CFDT_CELLS_PER_RANK", "10")
    st = dict(COUETTE, run={"timeout_s": 30000, "mem": "12G", "procs": 4, "queue": True})
    assert validate_study(st)["ok"], validate_study(st)
    e = " ".join(validate_study(dict(COUETTE, run={"timeout_s": 1e6, "mem": "64G", "procs": 40, "x": 1}))["errors"])
    for w in ("CFDT_MAX_TIMEOUT", "CFDT_MAX_MEM", "CFDT_MAX_PROCS", "unknown keys"):
        assert w in e, w
    assert not validate_study(dict(COUETTE, run={"procs": 4}, solve={"procs": 2}))["ok"]
    assert not validate_study(dict(COUETTE, run={"mem": "lots"}))["ok"]
    r = api.run({"o": st, "d": dict(COUETTE, queue=True)}, "ref", wait=0)
    req = Path(r["request"])
    sh = (req / "o" / "job.sh").read_text()
    assert "#SBATCH --time=510" in sh and "#SBATCH --ntasks=4" in sh             # 30000 s + 10 min; run.procs
    job = json.loads((req / "o" / "job.json").read_text())
    # llmt-runtime's fix (2026.11.09.4): --mem goes in job.sh, not on sbatch's command line (`sbatch job.sh` lost it)
    assert job["command"][2:-1] == ["--nice=10"] and "#SBATCH --mem=12G" in sh and job["run"]["mem"] == "12G"
    assert job["time_min"] == 510
    d = json.loads((req / "d" / "job.json").read_text())                         # defaults for the other study
    assert d["command"][2:-1] == ["--mem=16G", "--nice=10"] and d["time_min"] == 20          # CFDT_TIMEOUT 600 s + 10 min
    assert executor.status()["caps"] == {"timeout_s": "86400", "mem": "32G", "procs": "19", "mem_mb": 32768}
    assert executor.mem_mb("8G") == 8192 and executor.mem_mb("500M") == 500 and executor.mem_mb("x") is None


def test_job_memory_settings(monkeypatch):
    """docs/EXECUTION.md: CFDT_SLURM_MEM auto (from the cell estimate) | a size | none; a --mem in CFDT_SLURM_ARGS
    wins over it; the study's run.mem wins over both; within CFDT_MAX_MEM. llmt-runtime's fix (2026.11.09.4): the
    job's --mem is in job.sh (job_mem), no longer appended to sbatch's arguments (sbatch_args)."""
    monkeypatch.delenv("CFDT_MAX_MEM", raising=False)
    big = dict(COUETTE, mesh={"cells": [2000, 2000, 1]})                     # 4M cells: 2 + 4 x 4 = 18 GB
    unknown = {"geometry": {"step": "x.step"}, "mesh": {"size": 1}}          # no cell estimate
    est = executor.cell_estimate(big)
    monkeypatch.setenv("CFDT_SLURM_ARGS", "--nice=5")
    assert executor.sbatch_args(big, est) == (["--nice=5"], "estimate") and executor.job_mem(big) == "18G"  # auto
    assert executor.job_mem(unknown) == "8G"                                                    # no estimate
    monkeypatch.setenv("CFDT_MAX_MEM", "16G")
    assert executor.job_mem(big) == "16G"                                                       # the cap
    monkeypatch.delenv("CFDT_MAX_MEM")
    monkeypatch.setenv("CFDT_SLURM_MEM", "12G")
    assert executor.sbatch_args(big, est) == (["--nice=5"], "CFDT_SLURM_MEM") and executor.job_mem(big) == "12G"
    monkeypatch.setenv("CFDT_SLURM_MEM", "none")
    assert executor.sbatch_args(big, est) == (["--nice=5"], "none") and executor.job_mem(big) is None
    # a --mem in CFDT_SLURM_ARGS wins over CFDT_SLURM_MEM; run.mem wins over both; run.mem auto: the estimate
    monkeypatch.setenv("CFDT_SLURM_ARGS", "--mem=8G --nice=5")
    monkeypatch.setenv("CFDT_SLURM_MEM", "auto")
    assert executor.sbatch_args(big, est) == (["--mem=8G", "--nice=5"], "CFDT_SLURM_ARGS")
    assert executor.job_mem(big) is None                                     # sbatch takes CFDT_SLURM_ARGS's
    assert executor.mem_needed_mb(big, est) == 8192
    r20 = dict(big, run={"mem": "20G"})
    assert executor.sbatch_args(r20, est) == (["--nice=5"], "study") and executor.job_mem(r20) == "20G"
    ra = dict(big, run={"mem": "auto"})
    assert executor.sbatch_args(ra, est) == (["--nice=5"], "estimate") and executor.job_mem(ra) == "18G"


def test_several_options_in_one_slurm_args_value(slurm, tmp_path, monkeypatch):
    """CFDT_SLURM_ARGS="--mem=8G --nodelist=spark-5da5": split as a shell does (shlex), each option where it
    belongs: the memory as the job's --mem, the node list over CFDT_SLURM_NODE, in the status and the rank cap."""
    import socket
    _nodes(tmp_path, monkeypatch, f"spark-5da5 {socket.gethostname().split('.')[0]} 20 1;spark-0808 far 40 1")
    monkeypatch.setenv("CFDT_SLURM_ARGS", "--mem=8G --nodelist=spark-0808")
    monkeypatch.setenv("CFDT_SLURM_NODE", "local")
    args, src = executor.sbatch_args(COUETTE, 1e3)
    assert args == ["--mem=8G", "--nodelist=spark-0808"] and src == "CFDT_SLURM_ARGS"
    assert executor.args_nodelist() == "spark-0808" and executor.node_list() is None
    assert executor.effective_nodelist() == "spark-0808" and executor.node_cores() == 40
    js = executor.job_script(tmp_path, "s", 4, COUETTE)
    assert js.count("nodelist") == 0                                     # sbatch gets it from the args
    assert executor.status()["node"] == {"setting": "local", "nodelist": "spark-0808", "cluster_nodes": 2}
    monkeypatch.setenv("CFDT_SLURM_ARGS", "--nice=5 -w 'spark-5da5'")
    assert executor.args_nodelist() == "spark-5da5" and executor.node_cores() == 20
    monkeypatch.setenv("CFDT_SLURM_ARGS", "--nice=5 -wspark-0808")
    assert executor.args_nodelist() == "spark-0808"


def test_validation_returns_the_job_estimate(monkeypatch):
    """docs/EXECUTION.md 'Estimates in validation': {minutes, procs, mem_mb} from the job sizing."""
    from cfd_translator import bench
    monkeypatch.setenv("CFDT_SOLVER", "foam")
    monkeypatch.setenv("CFDT_PROCS", "19")
    C = bench._cases()
    pipe = C["pipe_poiseuille"]["study"]                 # 2D section swept: ~41k cells
    e = api.validate({"p": pipe})["studies"]["p"]["estimate"]
    assert set(e) >= {"minutes", "procs", "mem_mb"} and e["procs"] == 9          # 41k cells / 5000 per rank
    assert 0.5 < e["minutes"] < 60 and e["mem_mb"] >= 2048
    e2 = api.validate({"p": dict(pipe, run={"mem": "12G", "procs": 4})})["studies"]["p"]["estimate"]
    assert e2["mem_mb"] == 12288 and e2["procs"] == 4 and e2["minutes"] > e["minutes"]
    # transient: steps from the Courant limit on the finest cells
    cyl = C["cylinder_2d2"]["study"]
    assert executor.transient_steps(cyl) == pytest.approx(8.0 / (0.3 * 0.5 * 2.5e-3 / 1.5), rel=1e-6)
    # the reference solver's 2D boxes take seconds; a study it cannot run is estimated as an OpenFOAM run
    monkeypatch.setenv("CFDT_SOLVER", "ref")
    assert api.validate({"c": COUETTE})["studies"]["c"]["estimate"]["minutes"] == 0.1
    assert api.validate({"p": pipe})["studies"]["p"]["estimate"]["minutes"] > 0.1


def test_ranks_are_capped_at_a_nodes_cores_and_jobs_stay_on_this_node(slurm, tmp_path, monkeypatch):
    """mochi: 40 CPUs, 2 threads per core: a 36-rank job was 'Requested node configuration is not available'.
    The sparks (one cluster, two nodes, no shared home): jobs went to the other node and vanished without a log.
    CFDT_SLURM_NODE (llm-translators docs/EXECUTION.md): local (default) | any | a node list."""
    import socket
    host = socket.gethostname().split(".")[0]
    _nodes(tmp_path, monkeypatch, f"spark-5da5 {host} 40 2;spark-0808 otherhost 64 1")
    # default local: this machine's node only
    assert executor.local_node() == "spark-5da5" and executor.node_list() == "spark-5da5"
    assert executor.node_cores() == 20 and executor.caps()["procs"] == "20"
    errs = executor.run_errors(dict(COUETTE, run={"procs": 36}))
    assert errs and "at most 20" in errs[0] and "cores" in errs[0]
    monkeypatch.setenv("CFDT_PROCS", "36")
    assert executor.procs_for_job(COUETTE, 1e6) == 20
    js = executor.job_script(tmp_path, "s", 20, COUETTE)
    assert "#SBATCH --nodelist=spark-5da5" in js and "#SBATCH --nodes=1" in js
    node = executor.status()["node"]
    assert node == {"setting": "local", "nodelist": "spark-5da5", "cluster_nodes": 2}
    # any: SLURM chooses; a node list: those; a --nodelist in CFDT_SLURM_ARGS wins
    monkeypatch.setenv("CFDT_SLURM_NODE", "any")
    assert executor.node_list() is None and executor.node_cores() == 64
    monkeypatch.setenv("CFDT_SLURM_NODE", "spark-0808")
    assert executor.node_list() == "spark-0808"
    monkeypatch.setenv("CFDT_SLURM_ARGS", "--mem=16G -w spark-5da5")
    assert executor.node_list() is None and "--nodelist" not in executor.job_script(tmp_path, "s", 4, COUETTE)
    # found by address when the host name is not the node's
    monkeypatch.delenv("CFDT_SLURM_ARGS")
    monkeypatch.delenv("CFDT_SLURM_NODE")
    _nodes(tmp_path, monkeypatch, "n1 elsewhere 8 1 127.0.0.1;n2 far 8 1 10.9.9.9")
    monkeypatch.setattr(S, "addresses", lambda: {"127.0.0.1"})     # llmt-runtime's this_node asks it
    assert executor.local_node() == "n1"
    # a one-node cluster: no --nodelist
    _nodes(tmp_path, monkeypatch, f"mochi {host} 40 2")
    assert executor.node_list() is None and executor.node_cores() == 20


def test_a_job_lost_on_another_node_says_so(slurm, tmp_path, monkeypatch):
    import socket
    monkeypatch.setenv("FAKE_PENDING", "1")
    monkeypatch.setenv("CFDT_SLURM_NODE", "any")
    _nodes(tmp_path, monkeypatch, f"here {socket.gethostname().split('.')[0]} 8 1;far farhost 8 1")
    req = tmp_path / "req"
    (req / "s").mkdir(parents=True)
    info = executor.submit(req, "s", COUETTE)
    # it ran (pid: sacct names its node), on node far, and left neither a result nor job.log
    _set(slurm, info["job_id"], final="FAILED", node="far", state=None, pid=999999)
    st = executor.slurm_states(req, ["s"], {"s": COUETTE})        # llmt-runtime's lost-node diagnosis
    assert st["s"]["state"] == "failed" and "node far" in st["s"]["why"] and "CFDT_SLURM_NODE=local" in st["s"]["why"]


def test_a_failed_sinfo_is_asked_again(slurm, tmp_path, monkeypatch):
    """omct 2026.10.25.2: a failing sinfo / scontrol must not be remembered as 'no nodes'. The nodes come from
    llmt-runtime's `scontrol -o show node` (FAKE_SCONTROL_FAIL); it asks again after NODES_RETRY_S (5 s), 0 here."""
    import socket
    _nodes(tmp_path, monkeypatch, f"a {socket.gethostname().split('.')[0]} 16 2;b far 16 2")
    monkeypatch.setattr(S, "NODES_RETRY_S", 0.0)
    monkeypatch.setenv("FAKE_SCONTROL_FAIL", "1")
    assert executor.node_cores() is None and executor.local_node() is None and executor.node_list() is None
    monkeypatch.delenv("FAKE_SCONTROL_FAIL")
    assert executor.node_cores() == 8 and executor.local_node() == "a" and executor.node_list() == "a"


def test_validation_warns_when_slurm_args_memory_is_too_small(slurm, monkeypatch):
    monkeypatch.setenv("CFDT_SOLVER", "foam")
    monkeypatch.setenv("CFDT_SLURM_ARGS", "--mem=8G")
    big = dict(COUETTE, mesh={"cells": [2000, 2000, 1]})
    rec = api.validate({"b": big})["studies"]["b"]
    assert rec["estimate"]["mem_mb"] == 8192 and any("CFDT_SLURM_MEM=auto" in w for w in rec["warnings"])
    assert not any("memory" in w for w in api.validate({"c": COUETTE})["studies"]["c"]["warnings"])


def test_core_accounting_says_when_slurm_shares_cores(slurm, monkeypatch):
    """spark1, 2026.10.30: an 18-rank job ran at 36 s per iteration next to another run. status says when SLURM's
    configuration lets two jobs have the same cores. llmt-runtime's fake SLURM has no `scontrol show config` or
    `show partition`: the test answers them (cfdt's own fake did, with FAKE_SELECT and FAKE_OVERSUBSCRIBE), through
    llmt-runtime's slurm.run, which cfdt's commands go through."""
    real = S.run
    conf = {"select": "select/cons_tres CR_Core_Memory", "over": "NO", "fail": False}

    def run(cmd, timeout=15):
        if cmd[:3] == ["scontrol", "show", "config"] or cmd[:4] == ["scontrol", "-o", "show", "partition"]:
            if conf["fail"]:
                return subprocess.CompletedProcess(cmd, 1, "", "Unable to contact slurm controller")
            sel, par = conf["select"].split()
            out = (f"Configuration data as of 2026-10-31T00:00:00\nSelectType              = {sel}\n"
                   f"SelectTypeParameters    = {par}\nSlurmctldPort           = 6817\n" if cmd[1] == "show" else
                   f"PartitionName=main Nodes=fake1 OverSubscribe={conf['over']} State=UP\n")
            return subprocess.CompletedProcess(cmd, 0, out, "")
        return real(cmd, timeout)
    monkeypatch.setattr(S, "run", run)
    assert executor.core_accounting()["shared"] is False and "cores_shared" not in executor.status()
    for sel, over, frag in (("select/cons_tres CR_Memory", "NO", "do not count cores"),
                            ("select/linear CR_Memory", "NO", "whole nodes"),
                            ("select/cons_tres CR_Core_Memory", "FORCE:4", "OverSubscribe=FORCE")):
        executor._NODES.clear()
        conf.update(select=sel, over=over)
        ca = executor.core_accounting()
        assert ca["shared"] and any(frag in w for w in ca["why"]), (sel, over, ca)
        assert executor.status()["cores_shared"] == ca["why"]
    executor._NODES.clear()
    conf["fail"] = True
    assert executor.core_accounting() is None and "accounting" not in executor._NODES     # asked again next time


def test_cpu_share_counts_other_processes_on_the_jobs_cpus(tmp_path):
    from cfd_translator import cpushare
    # synthetic /proc snapshots: pid -> (ppid, last cpu, cpu seconds, command)
    before = {100: (1, 0, 0.0, "python"), 101: (100, 1, 0.0, "foamRun"), 200: (1, 3, 0.0, "lmp_mpi"),
              300: (1, 9, 0.0, "other")}
    after = {100: (1, 0, 1.0, "python"), 101: (100, 1, 60.0, "foamRun"), 200: (1, 3, 45.0, "lmp_mpi"),
             300: (1, 9, 60.0, "other")}
    taken, who = cpushare.competitors({0, 1, 2, 3}, 100, before, after, 60.0)
    assert taken == pytest.approx(0.75) and [w["cmd"] for w in who] == ["lmp_mpi"]      # its own ranks and cpu 9 not
    w = cpushare.Watcher(tmp_path, root=100)
    w.cpus = {0, 1, 2, 3}
    w.sample(before, after, 60.0)
    w.sample(after, after, 60.0)
    s = w.stop()
    assert s["max_cores_taken"] == 0.75 and s["samples"] == 2 and s["samples_shared"] == 1
    assert json.loads((tmp_path / "cpu_share.json").read_text())["by"][0]["cmd"] == "lmp_mpi"
    assert "lmp_mpi" in cpushare.warning(s) and "CR_Core" in cpushare.warning(s)
    assert cpushare.Watcher(tmp_path).stop() is None                                       # nothing seen, nothing said


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="Linux /proc")
def test_cpu_share_on_the_real_proc(tmp_path):
    """This test process, busy for a second, seen from a 'job' rooted at a sleeping process (so it is not one of
    the job's own): about a core taken."""
    from cfd_translator import cpushare
    sl = subprocess.Popen(["sleep", "30"])
    try:
        before, t0 = cpushare.snapshot(), time.time()
        while time.time() - t0 < 1.0:
            pass
        after = cpushare.snapshot()
        dt = time.time() - t0
        taken, who = cpushare.competitors(set(os.sched_getaffinity(0)), sl.pid, before, after, dt)
        assert taken > 0.5
        # competitors lists the top 5: on a busy machine (a Spark during deploy --test, 2026.11.09: 19 cores taken by
        # others) this process may be crowded out, but then each one listed took at least as much as it did
        mine = (after[os.getpid()][2] - before[os.getpid()][2]) / dt
        assert any(w["pid"] == os.getpid() for w in who) or (len(who) == 5 and all(w["cores"] >= mine - 0.05
                                                                                   for w in who)), (mine, who)
    finally:
        sl.kill()


@pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="Linux /proc")
def test_leftovers_of_ended_jobs_are_reaped(tmp_path):
    """spark1/spark2 (2026.10.31): cancelled jobs left foamRun ranks running (load 14-16, no job). A new job first
    stops this user's OpenFOAM processes whose SLURM job has ended; a running job's are left alone."""
    from cfd_translator import cpushare
    env = {k: v for k, v in os.environ.items() if k != "SLURM_JOB_ID"}
    old = subprocess.Popen(["sleep", "60"], env=dict(env, SLURM_JOB_ID="991", CFDT_STUDY=str(tmp_path)))
    live = subprocess.Popen(["sleep", "60"], env=dict(env, SLURM_JOB_ID="992", CFDT_STUDY=str(tmp_path)))
    plain = subprocess.Popen(["sleep", "60"], env=dict(env, SLURM_JOB_ID="991"))   # not OpenFOAM, not marked
    other = subprocess.Popen(["sleep", "60"])                                       # stands for 'this job's python'
    try:
        got = cpushare.reap(lambda j: j == "992", me=other.pid)
        assert [g["pid"] for g in got] == [old.pid] and got[0]["job"] == "991"
        assert old.wait(timeout=10) is not None and live.poll() is None and plain.poll() is None
        # squeue that cannot answer: nothing is touched
        def broken(j):
            raise RuntimeError("no controller")
        assert cpushare.reap(broken, me=other.pid) == []
    finally:
        for p in (old, live, plain, other):
            p.kill()


def test_job_active_from_squeue(slurm):
    assert executor.job_active("123456") is False            # unknown to squeue: ended


def test_scancel_takes_the_openfoam_group_down():
    from cfd_translator import foam
    p = subprocess.Popen(["sleep", "60"], start_new_session=True)
    foam._ACTIVE.add(p)
    try:
        with pytest.raises(SystemExit):
            foam._on_signal(15, None)
        assert p.wait(timeout=20) is not None
    finally:
        foam._ACTIVE.discard(p)
        p.kill()


def test_init_from_in_the_same_request_waits_for_its_source(slurm, monkeypatch):
    """solve.init_from '<study>' of the same request: submitted after its source, with afterany on its job."""
    monkeypatch.setenv("FAKE_PENDING", "1")
    b = dict(COUETTE, queue=True, solve={"init_from": "a"})
    r = api.run({"b": b, "a": dict(COUETTE, queue=True)}, "ref", wait=0)
    req = Path(r["request"])
    ja, jb = (json.loads((req / n / "job.json").read_text()) for n in ("a", "b"))
    assert ja["job_id"] == "1001" and jb["job_id"] == "1002"            # the source went first
    assert "--dependency=afterany:1001" in jb["command"]
    bad = api.validate({"x": dict(COUETTE, solve={"init_from": "nope"})})
    assert not bad["ok"] and "not a study of this request" in bad["studies"]["x"]["errors"][0]


def test_cpu_share_leaves_out_the_jobs_own_srun_ranks(tmp_path, monkeypatch):
    """Perlmutter: srun starts the ranks under slurmstepd, outside the batch script's tree; the job's own 128 foamRun
    ranks were reported as 'other processes using this job's CPUs' (128 of 256 hardware threads)."""
    from cfd_translator import cpushare
    before = {100: (1, 0, 0.0, "python"), 500: (2, 1, 0.0, "foamRun"), 200: (1, 3, 0.0, "lmp_mpi")}
    after = {100: (1, 0, 1.0, "python"), 500: (2, 1, 60.0, "foamRun"), 200: (1, 3, 45.0, "lmp_mpi")}
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    jobs = {500: "/system.slice/slurmstepd.scope/job_4242/step_0/user/task_0\n", 200: "/user.slice/x\n"}
    monkeypatch.setattr(cpushare, "_environ", lambda pid: {})
    real = cpushare.Path

    class P(type(real())):
        def read_text(self, *a, **k):
            parts = str(self).split("/")
            if len(parts) > 3 and parts[1] == "proc" and parts[3] == "cgroup":
                return jobs.get(int(parts[2]), "")
            return super().read_text(*a, **k)
    monkeypatch.setattr(cpushare, "Path", P)
    w = cpushare.Watcher(tmp_path, root=100)
    w.cpus, w.cores = {0, 1, 2, 3}, 2
    w.sample(before, after, 60.0)
    sh = json.loads((tmp_path / "cpu_share.json").read_text())
    assert [b["cmd"] for b in sh["by"]] == ["lmp_mpi"] and sh["cores_taken"] == 0.75
    assert sh["of"] == 2 and sh["hw_threads"] == 4                        # physical cores, threads apart
    # the study's marker (CFDT_STUDY) also counts as the job's own
    monkeypatch.setattr(cpushare, "_environ", lambda pid: {"CFDT_STUDY": w.study} if pid == 200 else {})
    w2 = cpushare.Watcher(tmp_path, root=100)
    w2.cpus = {0, 1, 2, 3}
    assert cpushare.competitors(w2.cpus, 100, before, after, 60.0, w2.ours)[0] == 0
