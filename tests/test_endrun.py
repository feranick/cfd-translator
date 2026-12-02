"""The end of a multi-job transient run (2026.12.02.1): endTime written whatever OpenFOAM counts its write grid from
(beginTime), a solver that ran to endTime unwritten taken as finished, no next job after a job that wrote nothing new,
each job's end recorded (and one that ended abnormally found by the next), the time going back, the write interval in
the progress, a finish-only continuation, and the memory of the finishing steps."""
from __future__ import annotations

import json
import time

import pytest

from cfd_translator import api, executor, foam, runner, runtime

from test_chain import _stub_solver, _transient_case, fake_submit, slurm_job  # noqa: F401 (fixture)


def _cd(case, text):
    (case / "system").mkdir(parents=True, exist_ok=True)
    (case / "system" / "controlDict").write_text(text)


def test_align_writes_sets_begin_time(tmp_path):
    """mochi, Rogue v4c-EL, 2026-12-02: OpenFOAM.org counted the write grid from uniform/time's beginTime (0): resumed
    at 2.9083 s with the interval 0.0917 s it wrote 2.9343 s (32 x 0.0917) and ended at 3.0 s unwritten."""
    case = tmp_path / "c"
    (case / "processor0" / "2.90830147").mkdir(parents=True)
    _cd(case, "startFrom       latestTime;\n\nendTime         3;\n\ndeltaT          4e-05;\n\nadjustTimeStep  yes;\n\n"
              "writeControl    adjustableRunTime;\n\nwriteInterval   0.1;\n")
    w = foam.align_writes(case)
    cd = (case / "system" / "controlDict").read_text()
    assert "beginTime       2.90830147;" in cd and abs(2.90830147 + w - 3.0) < 1e-12
    (case / "processor0" / "2.95").mkdir()
    foam.align_writes(case)
    cd = (case / "system" / "controlDict").read_text()
    assert cd.count("beginTime") == 1 and "beginTime       2.95;" in cd


def test_solver_end_from_the_log():
    cd = "endTime 3;\nadjustTimeStep yes;\n"
    log = "Time = 2.99s\n...\nTime = 3.00000584s\nsmoothSolver: ...\nExecutionTime = 7839 s\n\nEnd\n\nFinalising parallel run\n"
    assert foam.solver_end(log, 3.0, cd) == pytest.approx(3.00000584)
    assert foam.solver_end(log.replace("\nEnd\n", "\n"), 3.0, cd) is None          # killed: no End
    assert foam.solver_end("Time = 2.997s\n\nEnd\n", 3.0, cd) is None               # stopped early (writeNow)
    assert foam.solver_end("Time = 2.99999396\nEnd\n", 3.0, cd + "deltaT 4e-5;\nadjustTimeStep no;\n") is not None


def test_no_progress_stops_the_chain(tmp_path, monkeypatch, slurm_job):
    m, st, folder, case, plan = _transient_case(tmp_path)
    from cfd_translator import sliding
    (case / "processor0" / "2.9").mkdir(parents=True)
    monkeypatch.setattr(foam, "run", lambda c, *a, **k: {"log": {"iterations": 3}, "checkMesh": {"ok": True},
                                                          "time": 2.9, "reached_end": False})
    monkeypatch.setattr(foam, "_step", lambda *a, **k: 0)
    monkeypatch.setattr(foam, "find_foam", lambda: {"version": "14"})
    monkeypatch.setattr(foam, "decomposed", lambda c: {"procs": 1})
    monkeypatch.setattr(sliding, "to_sliding", lambda *a, **k: [])
    calls = []
    monkeypatch.setattr(executor, "submit", fake_submit(calls))
    monkeypatch.setattr(executor, "estimate_minutes", lambda *a, **k: 1e4)
    state = {"prepared": True, "segments": 9, "init_done": True, "started": True, "time_steps": 0,
             "sliding_done": True}
    warns = []
    out = runner._solve_transient(case, st, plan, 3600, 1, folder, state, time.time(), warns, m)
    assert not out.get("continued")
    assert [c for c in calls if c["segment"] != 11] == []            # no hand-over (the presubmitted one is dropped)
    assert "wrote nothing past t = 2.9" in state["stopped"]
    assert state["jobs"][-1]["ended"] == "no progress: stopped" and state["jobs"][-1]["t_start"] == 2.9
    assert any("solve the same stretch again" in w for w in warns)


def test_each_job_records_its_end(tmp_path, monkeypatch, slurm_job):
    m, st, folder, case, plan = _transient_case(tmp_path)
    _stub_solver(monkeypatch)
    monkeypatch.setattr(executor, "submit", fake_submit([]))
    monkeypatch.setattr(executor, "estimate_minutes", lambda *a, **k: 1e4)
    state = {"prepared": True, "segments": 0, "init_done": False, "started": False, "time_steps": 0}
    out = runner._solve_transient(case, st, plan, 3600, 1, folder, state, time.time(), [], m)
    assert out["continued"]
    rec = state["jobs"][-1]
    assert rec["job"] == "100" and rec["segment"] == 1 and rec["ended"].startswith("time budget")
    assert state["job"]["records"]


def test_a_job_that_died_is_recorded_by_the_next(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    folder = tmp_path / "s"
    case = folder / "case"
    (case / "processor0" / "2.98").mkdir(parents=True)
    (case / "log.foamRun").write_text("Time = 2.98s\nTime = 2.997s\n")
    (folder / "job.log").write_text("[2026-12-02T20:00:00] error: Detected 1 oom_kill event in StepId=99.batch\n")
    (folder / "job.json").write_text(json.dumps({"job_id": "99", "mem": "28G", "procs": 16}))
    state = {"job": {"id": "99", "segment": 10, "records": True, "t_start": 2.95}, "jobs": []}
    rec = runner.previous_job_end(folder, state, case)
    assert rec["job"] == "99" and rec["ended"] == "abnormally: out_of_memory"
    assert rec["t_reached"] == pytest.approx(2.997) and rec["t_written"] == pytest.approx(2.98)
    assert "oom_kill" in rec["log_tail"][-1] and "28G" in rec["why"]
    state["jobs"].append(rec)
    assert runner.previous_job_end(folder, state, case) is None                     # once
    assert runner.previous_job_end(folder, {"job": {"id": "99"}}, case) is None     # an older run: no records


def test_time_went_back_and_previous_jobs():
    tst = {"job": {"id": "14", "t_start": 2.9885},
           "jobs": [{"job": "13", "segment": 13, "ended": "abnormally: out_of_memory", "why": "killed",
                     "t_start": 2.9885, "t_written": 2.9885, "t_reached": 2.997}]}
    h = api.job_history(tst)
    assert h["previous_jobs"][0]["job"] == "13" and "2.997" in h["time_went_back"]
    assert "0.0085" in h["time_went_back"]
    assert "time_went_back" not in api.job_history({"job": {"t_start": 3.0}, "jobs": tst["jobs"]})


def test_write_info(tmp_path):
    case = tmp_path / "c"
    _cd(case, "endTime 3;\nbeginTime       2.9;\nwriteControl    adjustableRunTime;\nwriteInterval   0.02;\n")
    wi = api.write_info(case, 2.93, 0.045 / 3600)            # 0.045 s simulated per hour
    assert wi["interval_s"] == 0.02 and wi["wall_min_per_write"] == pytest.approx(26.7, abs=0.1)
    assert wi["next_at_s"] == pytest.approx(2.94) and wi["next_in_min"] == pytest.approx(13.3, abs=0.1)
    _cd(case, "writeControl    timeStep;\nwriteInterval   10;\n")
    assert api.write_info(case, 1.0, 1.0) is None


def test_continue_with_the_same_end_time_is_finish_only(tmp_path, monkeypatch):
    from cfd_translator import transient
    src = tmp_path / "out" / "req" / "s"
    (src / "case" / "processor0" / "3").mkdir(parents=True)
    (src / "prepared.pkl").write_bytes(b"x")
    (src / "transient.json").write_text("{}")
    monkeypatch.setattr(transient, "source_folder", lambda ref: src)

    def st(end):
        return {"solve": {"transient": {"continue": "req/s", "end_time": end}}}
    assert transient.continue_problems(st(3.0)) == []
    assert transient.continue_problems(st(3.5)) == []
    assert "must not be before" in transient.continue_problems(st(2.5))[0]


def test_ended_job_detail_and_oom_advice(tmp_path):
    req = tmp_path / "req"
    d = req / "s"
    (d / "case" / "processor0" / "3").mkdir(parents=True)
    (d / "case" / "log.foamRun").write_text("Time = 3s\nEnd\n")
    (d / "job.log").write_text("line\n[x] error: Detected 1 oom_kill event\n")
    (d / "transient.json").write_text(json.dumps({"job": {"segment": 14}, "jobs": [{"job": "13"}]}))
    (d / "finishing.json").write_text(json.dumps({"stage": "images", "state": "running", "peak_mb": 31200.0}))
    (d / "job.json").write_text(json.dumps({"job_id": "14", "mem": "28G", "procs": 16}))
    (req / "request.json").write_text(json.dumps({"studies": {"s": {"solve": {"transient": {"end_time": 3.0}}}}}))
    det = executor.ended_job_detail(d)
    assert "oom_kill" in det["log_tail"][-1] and det["solver_log_tail"][-1] == "End"
    assert det["transient"]["t_written"] == 3.0 and det["job_records"] == [{"job": "13"}]
    assert det["finishing_step"]["stage"] == "images"
    adv = runtime.oom_advice(d)
    assert "in the finishing step 'images' (peak 31,200 MB so far)" in adv
    assert "only redoes the finishing" in adv and "'req/s'" in adv


def test_finish_stage_records_the_peak(tmp_path):
    foam.PEAK_MB.clear()
    foam.FINISH_FILE[0] = tmp_path / "finishing.json"
    try:
        with foam.finish_stage("images"):
            blob = bytearray(50 * 2 ** 20)                    # 50 MB held during the step
            time.sleep(1.2)
            del blob
        assert foam.PEAK_MB["finish:images"] > 0
        f = json.loads((tmp_path / "finishing.json").read_text())
        assert f["stage"] == "images" and f["state"] == "done"
        with pytest.raises(ValueError):
            with foam.finish_stage("averages"):
                raise ValueError("x")
        assert json.loads((tmp_path / "finishing.json").read_text())["state"] == "failed (ValueError)"
    finally:
        foam.FINISH_FILE[0] = None
