"""scaling.py — a machine's scaling calibration: how much CFD work it does at each rank count, alone and with two
jobs side by side, kept as its profile (machine_profile.json in CFDT_OUT) for estimates and warnings (2026.12.05.1).

Why: OpenFOAM is limited by memory bandwidth more than by cores, so past some rank count a job (or two jobs together)
gets little or nothing more done, or less when ranks share cores. mochi (2 x 20 cores), Rogue DES at 1.1-1.2M cells,
2026-12: 1 job x 16 ranks 0.50 steps/s; 2 x 16: 0.65 in total; 2 x 18: 0.38, less than one job alone. A memory
bandwidth benchmark (STREAM) only approximates this; the calibration measures the solver itself.

The case: a 3D channel of 972,000 hexahedra (120 x 90 x 90), air at 10 m/s, kOmegaSST, a fixed time step, 60 steps
from a uniform start (the first 10 % are left out of the pace). Run with run_benchmarks(['scaling']) on the machine
to calibrate; the setups run one after the other (run.after), each pair's two jobs together:
    scaling_p01, p02, p04, ... up to the machine's cores (and the cores themselves)   one job alone
    scaling_pair<n>_a / _b                                                            two jobs of n ranks at once
for n at 40 %, 45 % and 50 % of the cores. bench_status, once they are done, writes the profile: cell-steps per second
for each setup, the rank count past which one job gains less than 10 % (single_knee), the best total for two jobs
side by side, and efficient_total_ranks: the fewest ranks in all that do 95 % of the most work measured.

Nothing here runs when the machine is busy with other work: each case records the jobs that ran beside it, and the
profile says 'disturbed' with the cases that had company.
"""
from __future__ import annotations

import json
import math
import os
import re
import socket
import time
from pathlib import Path

CELLS = (120, 90, 90)
STEPS = 60
DT = 8e-4                      # 10 m/s over 16.7 mm cells: Courant 0.48
PREFIX = "scaling_"
GROUP = "scaling"
NAME_RE = re.compile(r"^scaling_(?:p(\d+)|pair(\d+)_([ab]))$")
PROFILE = "machine_profile.json"


def study(procs: int) -> dict:
    """The calibration case on procs ranks (one SLURM job)."""
    return {"geometry": {"box": [2000, 700, 700]}, "fluid": "air", "model": "kOmegaSST",
            "bcs": [{"kind": "inlet", "name": "inlet", "faces": {"nx": -1}, "velocity": 10.0},
                    {"kind": "outlet", "name": "outlet", "faces": {"nx": 1}}],
            "mesh": {"cells": list(CELLS)},
            "solve": {"procs": int(procs),
                      "transient": {"end_time": float(f"{STEPS * DT:.6g}"), "average_from": float(f"{STEPS * DT / 2:.6g}"),
                                    "dt": DT, "max_co": None, "init": 0, "write_interval": float(f"{STEPS * DT:.6g}"),
                                    "max_jobs": 1}},
            "run": {"procs": int(procs), "timeout_s": 5400, "queue": True}}


def singles(cores: int) -> list[int]:
    out, p = [], 1
    while p < cores:
        out.append(p)
        p *= 2
    return sorted(set(out + [int(cores)]))


def pair_sizes(cores: int) -> list[int]:
    if cores < 4:
        return []
    return sorted({max(1, round(cores * f)) for f in (0.4, 0.45)} | {cores // 2})


def plan(cores: int) -> dict:
    """{name: study} of the whole calibration for a machine of `cores` physical cores (a node's), each setup after
    the one before (run.after), a pair's two jobs together."""
    out, prev = {}, None
    for p in singles(cores):
        n = f"{PREFIX}p{p:02d}"
        st = study(p)
        if prev:
            st["run"]["after"] = prev
        out[n] = st
        prev = [n]
    for p in pair_sizes(cores):
        names = [f"{PREFIX}pair{p:02d}_a", f"{PREFIX}pair{p:02d}_b"]
        for n in names:
            st = study(p)
            if prev:
                st["run"]["after"] = list(prev)
            out[n] = st
        prev = names
    return out


def case_of(name: str) -> dict | None:
    """The bench case for a calibration name (bench._cases), whatever the machine: its ranks are in the name."""
    m = NAME_RE.match(name)
    if not m:
        return None
    p = int(m.group(1) or m.group(2))
    return {"study": study(p), "checks": lambda r: [], "ref": False, "needs": [], "slow": True, "scaling": True}


def machine_cores() -> int:
    """A node's physical cores (SLURM's view, else this machine's)."""
    try:
        from .executor import node_cores
        n = node_cores()
        if n:
            return int(n)
    except Exception:  # noqa: BLE001
        pass
    from .foam import cpu_topology
    topo = cpu_topology(set(range(os.cpu_count() or 1)))
    return len({v[:2] for v in topo.values()}) or (os.cpu_count() or 1)


def expand(names: list | None) -> list | None:
    """'scaling' in a bench's names becomes this machine's calibration cases."""
    if not names or GROUP not in names:
        return names
    rest = [n for n in names if n != GROUP]
    return rest + list(plan(machine_cores()))


def _result(request: Path, name: str) -> dict | None:
    try:
        return json.loads((Path(request) / name / f"{name}.json").read_text())
    except (OSError, ValueError):
        return None


def profile(request: Path, names: list[str]) -> dict | None:
    """The machine's profile from a finished calibration request: per setup (ranks per job, jobs) each job's
    s_per_step and cell-steps per second, the total, the efficiency against 1 rank, where the ranks ran; then
    single_knee, single_best, pair_best and efficient_total_ranks. None when no calibration case finished."""
    rows, disturbed = {}, []
    for n in names:
        m = NAME_RE.match(n)
        r = _result(request, n)
        if not m or not r or not r.get("ok"):
            continue
        tp = (r.get("solve") or {}).get("throughput") or {}
        if not tp.get("cell_steps_per_s"):
            continue
        p = int(m.group(1) or m.group(2))
        key = (p, 2 if m.group(2) else 1)
        nj = tp.get("node_jobs_at_end") or {}
        partners = {x for x in names if x.startswith(f"{PREFIX}pair{p:02d}_")} if m.group(2) else set()
        others = [j for j in nj.get("jobs") or [] if not (j.get("name", "").split(":")[-1] in partners)]
        if others:
            disturbed.append({"case": n, "beside": [{k: j.get(k) for k in ("job", "cpus", "name")} for j in others]})
        pl = ((r.get("execution") or {}).get("mpi") or {}).get("placement") or {}
        rows.setdefault(key, []).append({"case": n, "s_per_step": tp["s_per_step"], "rate": tp["cell_steps_per_s"],
                                         "binding": ((r.get("execution") or {}).get("mpi") or {}).get("binding"),
                                         "ranks_sharing_a_core": pl.get("ranks_sharing_a_core"),
                                         "per_package": pl.get("per_package")})
    if not rows:
        return None
    base = next((v[0]["rate"] for (p, j), v in rows.items() if p == 1 and j == 1), None)
    setups = []
    for (p, j), v in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        total = sum(x["rate"] for x in v) if len(v) == j else None
        row = {"ranks_per_job": p, "jobs": j, "total_ranks": p * j, "cases": [x["case"] for x in v],
               "s_per_step": [x["s_per_step"] for x in v], "cell_steps_per_s": [x["rate"] for x in v],
               **({"total_cell_steps_per_s": float(f"{total:.4g}")} if total else {}),
               "binding": sorted({str(x["binding"]) for x in v}),
               "ranks_sharing_a_core": sum(int(x["ranks_sharing_a_core"] or 0) for x in v)}
        if total and base:
            row["speedup"] = float(f"{total / base:.3g}")
            row["efficiency"] = float(f"{total / base / (p * j):.3g}")
        setups.append(row)
    single = [s for s in setups if s["jobs"] == 1 and s.get("total_cell_steps_per_s")]
    pairs = [s for s in setups if s["jobs"] == 2 and s.get("total_cell_steps_per_s")]
    out = {"machine": socket.gethostname().split(".")[0], "measured": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "request": str(request), "cores": machine_cores(), "hwthreads": os.cpu_count(),
           "case": {"cells": math.prod(CELLS), "model": "kOmegaSST", "steps": STEPS,
                    "note": "a 3D channel, fixed time step; the pace leaves out the first 10 % of the steps"},
           "setups": setups}
    try:
        from . import __version__
        out["translator"] = __version__
    except ImportError:
        pass
    if single:
        best = max(single, key=lambda s: s["total_cell_steps_per_s"])
        knee = min((s for s in single if s["total_cell_steps_per_s"] >= 0.9 * best["total_cell_steps_per_s"]),
                   key=lambda s: s["ranks_per_job"])
        out["single_best"] = {"ranks": best["ranks_per_job"], "cell_steps_per_s": best["total_cell_steps_per_s"]}
        out["single_knee"] = {"ranks": knee["ranks_per_job"], "cell_steps_per_s": knee["total_cell_steps_per_s"],
                              "note": "the fewest ranks doing 90 % of the most one job did"}
    if pairs:
        pb = max(pairs, key=lambda s: s["total_cell_steps_per_s"])
        out["pair_best"] = {"ranks_per_job": pb["ranks_per_job"], "total_cell_steps_per_s": pb["total_cell_steps_per_s"]}
    allr = [s for s in setups if s.get("total_cell_steps_per_s")]
    if allr:
        top = max(s["total_cell_steps_per_s"] for s in allr)
        eff = min((s for s in allr if s["total_cell_steps_per_s"] >= 0.95 * top), key=lambda s: s["total_ranks"])
        out["efficient_total_ranks"] = {"ranks": eff["total_ranks"], "cell_steps_per_s": eff["total_cell_steps_per_s"],
                                        "max_cell_steps_per_s": top,
                                        "note": "the fewest ranks in all (one job or two) doing 95 % of the most work "
                                                "measured: more ranks at once on this machine add little or slow "
                                                "every job down"}
        worse = [s for s in pairs if s["total_cell_steps_per_s"] < 0.8 * top]
        if worse:
            out["over"] = [{"jobs": 2, "ranks_per_job": s["ranks_per_job"],
                            "total_cell_steps_per_s": s["total_cell_steps_per_s"],
                            "of_max": float(f"{s['total_cell_steps_per_s'] / top:.2f}")} for s in worse]
    if disturbed:
        out["disturbed"] = disturbed
        out["note"] = "other jobs ran beside these cases: run the calibration again on an idle machine"
    if any(s["ranks_sharing_a_core"] for s in setups):
        out["sharing"] = "some ranks shared physical cores (see setups): the numbers include that slowdown"
    return out


def profile_path() -> Path:
    from .api import out_root
    return out_root() / PROFILE


def save(prof: dict) -> Path:
    f = profile_path()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(prof, indent=1))
    tmp.replace(f)
    return f


def load() -> dict | None:
    """This machine's profile (machine_profile.json in CFDT_OUT), or None."""
    try:
        return json.loads(profile_path().read_text())
    except (OSError, ValueError):
        return None


def rate(p: int, prof: dict | None = None) -> float | None:
    """Measured cell-steps per second of one job alone on p ranks (log-log between the setups measured; flat past the
    last), or None without a profile."""
    prof = load() if prof is None else prof
    pts = sorted((s["ranks_per_job"], s["total_cell_steps_per_s"]) for s in (prof or {}).get("setups", [])
                 if s.get("jobs") == 1 and s.get("total_cell_steps_per_s"))
    if not pts:
        return None
    p = max(1, int(p))
    if p <= pts[0][0]:
        return pts[0][1] * (p / pts[0][0])
    for (p0, r0), (p1, r1) in zip(pts, pts[1:]):
        if p0 <= p <= p1:
            w = (math.log(p) - math.log(p0)) / (math.log(p1) - math.log(p0))
            return math.exp(math.log(r0) + w * (math.log(r1) - math.log(r0)))
    return max(r for _, r in pts)


HISTORY = "pace_history.jsonl"
HISTORY_KEEP = 30              # the last runs of a kind that a correction uses


def kind_of(study: dict) -> str:
    """What a run's pace is compared within: the mesher (snappy, gmsh/box) and transient or steady."""
    snappy = (study.get("mesh") or {}).get("mesher") == "snappy"
    tr = bool((study.get("solve") or {}).get("transient"))
    return f"{'snappy' if snappy else 'other'}/{'transient' if tr else 'steady'}"


def record_pace(study: dict, result: dict) -> None:
    """After a run: its measured pace beside the pace predicted for it alone (executor.step_seconds, uncorrected,
    both bases), into pace_history.jsonl in CFDT_OUT, with the CPUs other jobs held on its node at its end. The
    corrections learn from the runs that ran alone."""
    sv = result.get("solve") or {}
    tp = sv.get("throughput") or {}
    cells = (result.get("mesh") or {}).get("cells")
    procs = ((result.get("execution") or {}).get("procs_used")) or sv.get("procs")
    if not (tp.get("s_per_step") and cells and procs):
        return
    from .executor import SEC_PER_CELL_ITER, rank_speedup
    model = study.get("model", "laminar")
    per_model = (0.7 if model == "laminar" else 1.0) * (1.6 if study.get("energy") else 1.0) * \
        (1.3 if (study.get("scalars") or study.get("age")) else 1.0)
    r = rate(int(procs))
    rec = {"at": round(time.time(), 1), "kind": kind_of(study), "cells": int(cells), "procs": int(procs),
           "model": model, "s_per_step": tp["s_per_step"],
           "predicted_generic": float(f"{SEC_PER_CELL_ITER * per_model * cells / rank_speedup(int(procs)):.4g}"),
           **({"predicted_profile": float(f"{per_model * cells / r:.4g}")} if r else {}),
           "others_cpus": (tp.get("node_jobs_at_end") or {}).get("cpus", 0)}
    from .api import out_root
    f = out_root() / HISTORY
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "a") as h:
            h.write(json.dumps(rec) + "\n")
    except OSError:
        pass


def correction(kind: str, basis: str = "profile") -> float:
    """The median ratio of measured to predicted pace (basis 'profile' or 'generic') of this machine's last runs of
    this kind that ran alone (no other job's CPUs on the node), between 0.25 and 4; 1 with fewer than 3 such runs."""
    from .api import out_root
    try:
        lines = (out_root() / HISTORY).read_text().splitlines()[-500:]
    except OSError:
        return 1.0
    key = f"predicted_{basis}"
    ratios = []
    for ln in reversed(lines):
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if r.get("kind") != kind or r.get("others_cpus") or not r.get(key):
            continue
        ratios.append(float(r["s_per_step"]) / float(r[key]))
        if len(ratios) >= HISTORY_KEEP:
            break
    if len(ratios) < 3:
        return 1.0
    ratios.sort()
    return float(min(4.0, max(0.25, ratios[len(ratios) // 2])))


def running_cfdt_ranks(nj: dict | None = None) -> int:
    """Ranks of the other cfdt jobs running on this node now: their SLURM CPUs over the hardware threads per core
    (a job of n ranks holds n whole cores: 2n CPUs where cores have two threads)."""
    if nj is None:
        from .executor import node_jobs
        nj = node_jobs()
    if not nj:
        return 0
    tpc = max(1, round((os.cpu_count() or 1) / max(1, machine_cores())))
    return sum(int(j.get("cpus") or 0) for j in nj.get("jobs") or [] if str(j.get("name", "")).startswith("cfdt:")) \
        // tpc


def busy_note(procs: int, running_ranks: int, prof: dict | None = None) -> str | None:
    """A warning when this job's ranks with those of the cfdt jobs already running on the node pass the machine's
    efficient total (profile)."""
    prof = load() if prof is None else prof
    eff = (prof or {}).get("efficient_total_ranks")
    if not eff or running_ranks <= 0:
        return None
    total = int(procs) + int(running_ranks)
    if total <= int(eff["ranks"]):
        return None
    over = "; ".join(f"2 x {o['ranks_per_job']} ranks did {o['of_max']:.0%} of it" for o in prof.get("over") or [])
    return (f"with the {running_ranks} cfdt ranks already running on this machine, this job's {procs} make {total}: "
            f"past the {eff['ranks']} ranks at which it does 95 % of its most work (machine profile of "
            f"{str(prof.get('measured', ''))[:10]}{'; ' + over if over else ''}). Each job runs slower; fewer ranks "
            "per job, or one after the other (run.after), get more done")
