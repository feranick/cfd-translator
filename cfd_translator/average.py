"""average.py — per-iteration monitors, window averages and the 'settled' criterion.
Version: 2026.11.25.1

Steady RANS of a machine with a rotating zone (MRF, frozen rotor) rarely reaches the residual target: the
blade-volute interaction keeps the residuals at 1e-3..1e-2 while the integral quantities only wobble around a
mean. The final iteration is then one snapshot of that wobble. Here OpenFOAM function objects record, every
iteration, the torque on the rotating walls and the flow-weighted (total) pressure on every inlet and outlet;
the last part of the run (the window) gives means, scatter and drift, and a study whose monitored quantities
neither drift nor scatter is 'settled' (an alternative to residual convergence in the reliability verdict).

    monitor_functions(study, plan, patches) -> (controlDict entries, monitors)   (case.py; plan["monitors"])
    read_monitor(case, name) -> (iterations, header, rows)                        (postProcessing/<name>/*/*.dat)
    window_stats(values, cfg) -> {mean, std, min, max, drift, scatter, n, ...}
    average_results(case, plan, res, study) -> (averaged block, warnings)         (updates res in place)

Settings (study.solve.average): true / false / {window: 0.25 (last fraction of the iterations), min_iterations:
500 (at least this many in the window), drift: 0.01, scatter: 0.02}. Default: on with a rotating zone, off
otherwise. drift = |mean of the window's second half - mean of its first half| / |mean|; scatter = std / |mean|.
Every monitored quantity must meet both for 'settled'.

Each series is checked against the final-iteration value computed from the fields (post.results): the monitor's
last value must agree within 5 % (after a units factor of 1 or rho, since function objects may or may not scale
kinematic pressure). A series that does not agree is dropped with a warning, so a monitor that OpenFOAM wrote
differently from what is assumed here cannot change the results silently.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

G0 = 9.80665
DEFAULTS = {"window": 0.25, "min_iterations": 500, "drift": 0.01, "scatter": 0.02, "stderr": 0.005}
AGREE = 0.05


def _r(x, n=6):
    x = float(x)
    return float(f"{x:.{n}g}") if np.isfinite(x) else x


def settings(study: dict, plan: dict | None = None) -> dict | None:
    """The averaging settings, or None when off. Transient runs (solve.transient) always average, in time, from
    average_from on."""
    tr = (study.get("solve") or {}).get("transient")
    if tr:
        T = float(tr["end_time"])
        ptr = (plan or {}).get("transient") or {}
        cfg = {"transient": True, "from": float(ptr.get("average_from", tr.get("average_from", T / 3))), "drift": 0.02,
               "stderr": 0.01, "min_samples": 20}
        if ptr.get("period"):                 # sliding mesh: whole revolutions
            cfg["period"] = float(ptr["period"])
        return cfg
    a = (study.get("solve") or {}).get("average")
    if a is False:
        return None
    if a is None:
        has_zones = bool((plan or {}).get("zones")) if plan is not None else bool(study.get("rotating"))
        has_zones = has_zones or bool(study.get("cavitation"))      # pseudo-steady VoF: judged by settling
        # turbulent external flow with a reference (drag and lift coefficients): the forces wobble the same way
        ext = (study.get("domain") or {}).get("kind") == "external" and study.get("model", "laminar") != "laminar" \
            and bool((study.get("reference") or {}).get("velocity")) and bool((study.get("reference") or {}).get("area"))
        # snappyHexMesh meshes: residuals often stop at a floor while nothing changes (pipe_snappy: p 4.5e-5 at
        # iteration 2000 and 4000 alike); 'settled' tells a converged run from one still moving
        snappy = (study.get("mesh") or {}).get("mesher") == "snappy"
        if not (has_zones or ext or snappy):
            return None
        a = True
    cfg = dict(DEFAULTS)
    if isinstance(a, dict):
        cfg.update({k: a[k] for k in DEFAULTS if k in a})
        if a.get("until") is not None:
            cfg["until"] = float(a["until"])
    return cfg


# ---- controlDict entries ----------------------------------------------------------------------------
def _fo(name: str, body: str) -> str:
    lines = "\n".join("        " + l for l in body.strip().splitlines())
    return f"    {name}\n    {{\n{lines}\n    }}"


def monitor_functions(study: dict, plan: dict, rho: float) -> tuple[list, dict]:
    """controlDict function objects that write every iteration: total pressure on every inlet and outlet
    (flow-weighted, with the static pressure beside it) and the moment on each rotating zone's walls."""
    cfg = settings(study, plan)
    if cfg is None:
        return [], {}
    kinds = {n: v["kind"] for n, v in plan["patches"].items()}
    vof = plan.get("vof")
    # cavitation (incompressibleVoF): p in Pa, absolute; the mixture's density field 'rho' (OpenFOAM's pressure
    # function object looks rho up as a field when p is in Pa), forces against the inlet's total pressure
    rho_key = "rho             rho;" if vof else f"rho             rhoInf;\nrhoInf          {rho:.12g};"
    p_ref = float(vof["p_ref_Pa"]) if vof else 0.0
    ends = [n for n, k in kinds.items() if k in ("inlet", "outlet", "opening")]
    funcs, mon = [], {"pressure": {}, "torque": {}, "settings": cfg}
    if any(k == "inlet" for k in kinds.values()) and any(k in ("outlet", "opening") for k in kinds.values()):
        # total pressure as a field (OpenFOAM's pressure function object), evaluated every iteration. OpenFOAM 14
        # keys (pressure.H): calcTotal/calcCoeff, rho rhoInf (no rho field when incompressible), result; the
        # result is in Pa, p rhoInf + 0.5 rhoInf |U|^2 (the calibration below allows a factor rho)
        funcs.append(_fo("cfdtTotalP", f"""
type            pressure;
libs            ("libfieldFunctionObjects.so");
calcTotal       yes;
calcCoeff       no;
{rho_key}
pRef            0;
result          total(p);
executeControl  timeStep;
executeInterval 1;
writeControl    writeTime;"""))
        for n in ends:
            fo = f"cfdtP_{n}"
            # OpenFOAM 14 (surfaceFieldValue.C): the selection follows from the key given (patch); there is no
            # weightedAverage: 'average' with weightField phi is sum(phi v) / sum(phi), the flow-weighted mean
            # (phi's sign cancels on one inlet or outlet). Any bad key here is fatal at startup (2026.10.18.15).
            funcs.append(_fo(fo, f"""
type            surfaceFieldValue;
libs            ("libfieldFunctionObjects.so");
writeControl    timeStep;
writeInterval   1;
log             false;
writeFields     false;
surfaceFormat   none;
patch           {n};
operation       average;
weightField     phi;
fields          (p total(p));"""))
            mon["pressure"][n] = fo
    if cfg.get("transient"):
        # the inlet's flow every time step (free_flow: how the flow follows the inlet's total pressure, per revolution)
        for n, k in kinds.items():
            if k == "inlet":
                fo = f"cfdtQ_{n}"
                funcs.append(_fo(fo, f"""
type            surfaceFieldValue;
libs            ("libfieldFunctionObjects.so");
writeControl    timeStep;
writeInterval   1;
log             false;
writeFields     false;
surfaceFormat   none;
patch           {n};
operation       sum;
fields          (phi);"""))
                mon.setdefault("flow", {})[n] = fo
        pts = [pr for pr in study.get("probes") or [] if isinstance(pr, dict) and "at" in pr]
        if pts:
            # the probes' pressure every time step (per-revolution min, max and rms)
            locs = " ".join(f"({pr['at'][0] * 1e-3:.10g} {pr['at'][1] * 1e-3:.10g} {pr['at'][2] * 1e-3:.10g})"
                            for pr in pts)
            funcs.append(_fo("cfdtProbes", f"""
type            probes;
libs            ("libsampling.so");
writeControl    timeStep;
writeInterval   1;
fields          (p);
probeLocations  ({locs});"""))
            mon["probes"] = [pr.get("name") or f"probe{i}" for i, pr in enumerate(pts)]
    body = plan.get("body_walls") or []
    ref = study.get("reference") or {}
    if body and ref.get("velocity") and ref.get("area"):
        c = np.asarray(ref.get("cofr", [0, 0, 0]), float) * 1e-3
        # porous zones held by the part (external flow): OpenFOAM adds their force on the media per step
        # (forcesBase.C, porosity yes). It sums every zone, so only when all of them count on the part; otherwise
        # average_results adds the included ones' reaction from the mean fields as a constant
        pz = plan.get("porous") or {}
        external = (study.get("domain") or {}).get("kind") == "external"
        por = bool(pz) and external and all(z.get("on_part", True) for z in pz.values())
        funcs.append(_fo("cfdtF_body", f"""
type            forces;
libs            ("libforces.so");
writeControl    timeStep;
writeInterval   1;
log             false;
patches         ({' '.join(body)});
{rho_key}
pRef            {p_ref:.12g};{chr(10) + "porosity        yes;" if por else ""}
CofR            ({c[0]:.12g} {c[1]:.12g} {c[2]:.12g});"""))
        mon["forces"] = {"fo": "cfdtF_body", "patches": list(body), "porosity": por}
        if cfg.get("transient") and len(body) > 1:
            # the force on each wall bc too, every step: averages per patch over any window (window_average)
            mon["patch_forces"] = {}
            for b in body:
                fo = f"cfdtFp_{b}"
                funcs.append(_fo(fo, f"""
type            forces;
libs            ("libforces.so");
writeControl    timeStep;
writeInterval   1;
log             false;
patches         ({b});
{rho_key}
pRef            {p_ref:.12g};
CofR            ({c[0]:.12g} {c[1]:.12g} {c[2]:.12g});"""))
                mon["patch_forces"][b] = fo
    for zn, zp in (plan.get("zones") or {}).items():
        if not zp.get("rotating_walls"):
            continue
        c = np.asarray(zp["center_mm"], float) * 1e-3
        fo = f"cfdtM_{zn}"
        funcs.append(_fo(fo, f"""
type            forces;
libs            ("libforces.so");
writeControl    timeStep;
writeInterval   1;
log             false;
patches         ({' '.join(zp['rotating_walls'])});
{rho_key}
pRef            {p_ref:.12g};
CofR            ({c[0]:.12g} {c[1]:.12g} {c[2]:.12g});"""))
        mon["torque"][zn] = fo
    if not mon["pressure"] and not mon["torque"] and not mon.get("forces"):
        return [], {}
    return funcs, mon


# ---- reading postProcessing ---------------------------------------------------------------------------
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:nan|inf)", re.I)


def _read_dat(path: Path) -> tuple[list, list]:
    """(header names, rows of floats) of an OpenFOAM .dat file; vectors '(x y z)' become three numbers."""
    header, rows = [], []
    for line in path.read_text(errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            h = [t for t in re.split(r"\s+", s.lstrip("#").strip()) if t]
            if h and h[0].lower() == "time":
                header = h
            continue
        vals = [float(v) for v in _NUM.findall(s.replace("(", " ").replace(")", " "))]
        if vals:
            rows.append(vals)
    return header, rows


def read_monitor(case: Path, name: str, prefer: str | None = None) -> tuple[np.ndarray, list, np.ndarray] | None:
    """Iterations, header and values of postProcessing/<name>/<start time>/<file>.dat (all start times, later
    ones replacing earlier iterations: a restarted run). prefer: a file name prefix to pick (e.g. 'moment')."""
    root = Path(case) / "postProcessing" / name
    if not root.is_dir():
        return None
    data: dict[float, list] = {}
    header: list = []
    width = None
    starts = []
    for d in root.iterdir():
        try:
            starts.append((float(d.name), d))
        except ValueError:
            continue
    for _, d in sorted(starts):
        files = sorted(d.glob("*.dat"))
        if prefer:
            pf = [f for f in files if f.name.lower().startswith(prefer)]
            files = pf or files
        if not files:
            continue
        h, rows = _read_dat(files[0])
        header = h or header
        for r in rows:
            if width is None:
                width = len(r)
            if len(r) == width:
                data[r[0]] = r[1:]
    if not data:
        return None
    its = np.array(sorted(data))
    return its, header, np.array([data[t] for t in its], float)


def _moment_series(case: Path, fo: str):
    """Total moment (x, y, z) per iteration from a forces function object, whichever layout it wrote:
    moments.dat with total first (OpenFOAM.org 10+), moment.dat with pressure/viscous(/porous) parts, or one
    forces.dat with forces then moments (older)."""
    got = read_monitor(case, fo, "moment")
    if got is None:
        return None
    its, header, vals = got
    root = Path(case) / "postProcessing" / fo
    has_moment_file = any(f.name.lower().startswith("moment") for f in root.glob("*/*.dat"))
    if has_moment_file:
        if any("total" in h.lower() for h in header) or vals.shape[1] == 3:
            return its, vals[:, :3]
        nv = vals.shape[1] // 3
        return its, sum(vals[:, 3 * k:3 * k + 3] for k in range(nv))
    if vals.shape[1] >= 18:                       # forces(pressure viscous porous) moment(pressure viscous porous)
        return its, vals[:, 9:12] + vals[:, 12:15] + vals[:, 15:18]
    if vals.shape[1] >= 12:                       # forces(pressure viscous) moment(pressure viscous)
        return its, vals[:, 6:9] + vals[:, 9:12]
    return None


def _force_series(case: Path, fo: str, porous_scale: float = 1.0):
    """Total force (x, y, z) per iteration from a forces function object (force.dat/forces.dat: total first,
    or pressure + viscous (+ porous) parts). porous_scale multiplies the porous part: OpenFOAM writes it with the
    porosity model's rhoRef, 1 in an incompressible case, so there it is kinematic (scale rho)."""
    got = read_monitor(case, fo, "force")
    if got is None:
        return None
    its, header, vals = got
    if any("total" in h.lower() for h in header) or vals.shape[1] == 3:
        return its, vals[:, :3]
    if vals.shape[1] == 6:                         # pressure, viscous
        return its, vals[:, 0:3] + vals[:, 3:6]
    if vals.shape[1] == 9:                         # pressure, viscous, porous
        return its, vals[:, 0:3] + vals[:, 3:6] + porous_scale * vals[:, 6:9]
    if vals.shape[1] >= 18:                        # forces(p v porous) moments(p v porous) in one file
        return its, vals[:, 0:3] + vals[:, 3:6] + porous_scale * vals[:, 6:9]
    if vals.shape[1] >= 12:
        return its, vals[:, 0:3] + vals[:, 3:6]
    return None


def _pressure_columns(header: list, ncol: int) -> tuple[int | None, int | None]:
    """(static, total) column indices (after the time column) of a surfaceFieldValue file."""
    names = header[1:] if header and header[0].lower() == "time" else []
    st = tt = None
    for i, h in enumerate(names):
        if "total(p)" in h:
            tt = i
        elif re.search(r"\(p\)$", h):
            st = i
    if not names:                                  # no header: the order the fields were asked for
        st, tt = (0, 1) if ncol >= 2 else (0, None)
    return st, tt


# ---- statistics ---------------------------------------------------------------------------------------
def window_stats(its: np.ndarray, v: np.ndarray, cfg: dict, scale: float | None = None) -> dict | None:
    """Mean, scatter and drift of the last part of a series; None when too short. scale: what drift and
    scatter are relative to (default |mean|; a lift coefficient near zero is judged against the drag's)."""
    if cfg.get("until") is not None:            # a window ending at that iteration (compare runs of other lengths)
        keep = np.asarray(its) <= float(cfg["until"])
        its, v = np.asarray(its)[keep], np.asarray(v)[keep]
    n = len(v)
    m = int(cfg.get("min_iterations", DEFAULTS["min_iterations"]))
    w = max(int(round(float(cfg.get("window", DEFAULTS["window"])) * n)), m)
    if n < m or w < 4:
        return None
    w = min(w, n)
    x = np.asarray(v[-w:], float)
    mean = float(x.mean())
    std = float(x.std())
    h = w // 2
    d = float(x[h:].mean() - x[:h].mean())
    scale = abs(mean) if scale is None else max(abs(mean), float(scale))
    se, tau = mean_stderr(x)
    return {"mean": _r(mean), "std": _r(std), "min": _r(x.min()), "max": _r(x.max()), "last": _r(x[-1]),
            "drift": _r(abs(d) / scale) if scale > 0 else float("inf"),
            "scatter": _r(std / scale) if scale > 0 else float("inf"),
            "stderr": _r(se / scale) if scale > 0 else float("inf"), "stderr_abs": _r(se),
            "tau_iterations": _r(tau, 3), "n_eff": _r(w / max(tau, 1.0), 3),
            # the halves' difference against its own noise (each half's mean has about twice the variance)
            "drift_sigma": _r(abs(d) / (2.0 * se), 3) if se > 0 else (0.0 if d == 0 else float("inf")),
            "window": [int(its[-w]), int(its[-1])], "n": int(w)}


def mean_stderr(x: np.ndarray) -> tuple[float, float]:
    """(standard error of the mean, integrated autocorrelation time in samples) of a correlated series: the
    autocorrelation summed in pairs while the pairs stay positive (Geyer's initial positive sequence), and never less
    than ten batch means give, both of the series less its straight-line trend. A frozen-rotor run's head oscillates over hundreds of iterations, so the plain
    std / sqrt(n) understates the mean's error many times (S50 variants, 2026.11.13)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 4:
        return float("inf"), 1.0
    # the fluctuation about a straight line: a trend is drift (drift_sigma), not a long correlation time
    t = np.arange(n, dtype=float)
    y = x - np.polyval(np.polyfit(t, x, 1), t)
    var = float(y.var())
    if var <= 0:
        return 0.0, 1.0
    f = np.fft.rfft(y, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n] / (var * n)
    tau = -1.0
    for k in range(0, n // 2 - 1):
        pair = acf[2 * k] + acf[2 * k + 1]
        if pair <= 0:
            break
        tau += 2.0 * pair
    tau = max(tau, 1.0)
    se = float(np.sqrt(var * tau / n))
    nb = 10
    if n >= 2 * nb:
        bm = [b.mean() for b in np.array_split(y, nb)]
        se = max(se, float(np.std(bm, ddof=1) / np.sqrt(nb)))
    return se, tau


def _calibrate(last: float, ref: float, rho: float, tol: float = AGREE) -> float | None:
    """The units factor (1, rho or 1/rho) that makes the monitor's last value match the field value, or None.
    Transient runs compare the window's mean with the mean fields, more loosely (tol 0.3: the factors differ by
    rho, a thousand for water)."""
    if ref is None or not np.isfinite(last):
        return None
    if abs(ref) < 1e-12:
        return 1.0 if abs(last) < 1e-9 else None
    best = min((1.0, rho, 1.0 / rho), key=lambda s: abs(s * last - ref))
    return best if abs(best * last - ref) <= tol * abs(ref) else None


def time_window_stats(t: np.ndarray, v: np.ndarray, cfg: dict, scale: float | None = None,
                      period: float | None = None) -> dict | None:
    """Transient: time-weighted mean, std, min, max, drift (second half of the window against the first) and the
    standard error of the mean from batch means (ten, or whole numbers of periods when the signal has a period,
    so a few vortex-shedding cycles do not look like drift), over t >= cfg['from']; None with too few samples."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    m = t >= cfg["from"]
    if m.sum() < int(cfg.get("min_samples", 20)):
        return None
    tt, x = t[m], v[m]
    w = np.gradient(tt) if len(tt) > 1 else np.ones(1)
    w = np.maximum(w, 0)
    if w.sum() <= 0:
        return None

    def wmean(sel):
        return float((w[sel] * x[sel]).sum() / max(w[sel].sum(), 1e-300))
    span = tt[-1] - tt[0]
    if period and span >= 4 * period:
        # whole periods only: the mean over the last k periods, drift between the two halves of them, and
        # batches of whole periods
        k = int(span // period)
        t0 = tt[-1] - k * period
        sel = tt >= t0 - 1e-12
        tt, x, w = tt[sel], x[sel], np.maximum(np.gradient(tt[sel]), 0)
        h = k // 2
        first = (tt < t0 + h * period)
        second = (tt >= tt[-1] - h * period)
        nb = min(10, k)
        per = k // nb
        edges = [t0 + i * per * period for i in range(nb + 1)]
    else:
        mid = 0.5 * (tt[0] + tt[-1])
        first, second = tt < mid, tt >= mid
        edges = list(np.linspace(tt[0], tt[-1], 11))
    mean = wmean(np.ones(len(x), bool))
    std = float(np.sqrt((w * (x - mean) ** 2).sum() / w.sum()))
    d = wmean(second) - wmean(first) if first.any() and second.any() else 0.0
    bm = [wmean((tt >= a) & (tt < b)) for a, b in zip(edges[:-1], edges[1:]) if ((tt >= a) & (tt < b)).any()]
    se = float(np.std(bm, ddof=1) / np.sqrt(len(bm))) if len(bm) > 2 else float("inf")
    sc = abs(mean) if scale is None else max(abs(mean), float(scale))
    return {"mean": _r(mean), "std": _r(std), "min": _r(x.min()), "max": _r(x.max()), "last": _r(x[-1]),
            "drift": _r(abs(d) / sc) if sc > 0 else float("inf"),
            "scatter": _r(std / sc) if sc > 0 else float("inf"),
            "stderr": _r(se / sc) if sc > 0 else float("inf"),
            "window": [_r(tt[0]), _r(tt[-1])], "n": int(len(tt))}


def dominant_frequency(t: np.ndarray, v: np.ndarray, t0: float) -> dict | None:
    """The strongest frequency (Hz) of v(t) for t >= t0 (resampled uniformly, Hann window, parabolic peak),
    and how many periods the window holds."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    m = t >= t0
    if m.sum() < 32:
        return None
    tt, x = t[m], v[m]
    n = int(min(8192, max(256, 2 * len(tt))))
    tu = np.linspace(tt[0], tt[-1], n)
    xu = np.interp(tu, tt, x)
    xu = (xu - xu.mean()) * np.hanning(n)
    spec = np.abs(np.fft.rfft(xu))
    f = np.fft.rfftfreq(n, d=(tu[-1] - tu[0]) / (n - 1))
    if len(spec) < 4 or spec[1:].max() <= 0:
        return None
    k = int(np.argmax(spec[1:])) + 1
    if 1 <= k < len(spec) - 1:
        a, b, c = spec[k - 1], spec[k], spec[k + 1]
        den = a - 2 * b + c
        dk = 0.5 * (a - c) / den if den != 0 else 0.0
    else:
        dk = 0.0
    fr = float((k + dk) * (f[1] - f[0]))
    return {"frequency_Hz": _r(fr), "periods": _r(fr * (tt[-1] - tt[0]))}


# ---- the averaged results -----------------------------------------------------------------------------
def body_force_series(case: Path, plan: dict, res: dict, cal, tr: bool):
    """The part's force per step (N) from its forces monitor, as average_results and window_average both use it: the
    porous part of OpenFOAM's force (written with rhoRef 1 in an incompressible case) times rho, zones' reactions
    added as a constant when the monitor held the walls only, units matched to the result's cd by cal(its, cd, ref).
    Returns ((its, F, drag_dir, lift_dir, q*A, units factor) or None, porous_note, warnings)."""
    mon = plan.get("monitors") or {}
    fm = mon.get("forces")
    co = res.get("coefficients") or {}
    if not (fm and co.get("q_Pa") and co.get("area_m2")):
        return None, None, []
    rho = float(plan["rho"])
    got = _force_series(case, fm["fo"], 1.0 if plan.get("energy") or plan.get("vof") else rho)
    if got is None:
        return None, None, [f"averaging: no force history (postProcessing/{fm['fo']}); final-iteration coefficients kept"]
    its, Fh = got
    porous_note = None
    inc = ((res.get("forces") or {}).get("part") or {}).get("porous_included") or []
    if inc and fm.get("porosity"):
        porous_note = "per step (OpenFOAM's forces with porosity)"
    elif inc:
        # the monitor holds the walls only (a zone left off the part, or a run from before 2026.10.28.2):
        # add the reaction of the zones on the part from the (mean) fields, as a constant
        pz = res["forces"]["porous"]
        Fh = Fh + sum(np.array([pz[zn]["fx"], pz[zn]["fy"], pz[zn]["fz"]], float) for zn in inc)
        porous_note = ("added as a constant: the reaction from the " + ("mean " if tr else "") +
                       "fields (the force monitor held the walls only), so its own fluctuation is not in "
                       "min, max, std or the standard error")
    d, l = np.asarray(co["drag_dir"], float), np.asarray(co["lift_dir"], float)
    qa = float(co["q_Pa"]) * float(co["area_m2"])
    cd_ref = co.get("cd")
    s = cal(its, np.sum(Fh * d, axis=-1) / qa, cd_ref)
    if s is None:
        return None, porous_note, [f"averaging: the monitored drag at the last iteration ({float(np.sum(Fh[-1] * d)) / qa:.6g}) "
                                   f"does not match the fields' cd ({cd_ref}); its history is not used"]
    return (its, s * Fh, d, l, qa, s), porous_note, []


def run_period(series: dict, cfg: dict) -> tuple[float | None, dict | None]:
    """The period whole-period averages use, as average_results finds it: a sliding mesh's revolution, else the
    dominant frequency of cl (or cd) from cfg['from'] to the end when the run holds at least 4 of its periods."""
    if cfg.get("period"):
        return float(cfg["period"]), None
    sig = series.get("cl") or series.get("cd")
    fq = dominant_frequency(sig[0], sig[1], cfg["from"]) if sig is not None else None
    if fq and fq["periods"] >= 4:
        return 1.0 / fq["frequency_Hz"], fq
    return None, fq


def average_results(case: Path, plan: dict, res: dict) -> tuple[dict | None, list]:
    """Window statistics of the monitored quantities; when they agree with the final fields, the means
    replace the final-iteration values in res (rotating.<zone>.torque_Nm, power_W; pump.head_m, power_W,
    efficiency; total_pressure_drop, head_loss_m), which move to *_last."""
    mon = plan.get("monitors") or {}
    if not mon:
        return None, []
    cfg = mon.get("settings") or dict(DEFAULTS)
    rho = float(plan["rho"])
    warns, series = [], {}
    tr = bool(cfg.get("transient"))

    def cal(its, raw, ref):
        """Units factor from the last value (steady) or the window's mean against the mean fields (transient)."""
        if tr:
            mm = np.asarray(its) >= cfg["from"]
            x = float(np.asarray(raw)[mm].mean()) if mm.any() else float(raw[-1])
            return _calibrate(x, ref, rho, 0.3)
        return _calibrate(float(raw[-1]), ref, rho)
    # torque per rotating zone
    for zn, fo in mon.get("torque", {}).items():
        got = _moment_series(case, fo)
        if got is None:
            warns.append(f"averaging: no moment history from {fo} (postProcessing/{fo}); final-iteration values kept")
            continue
        its, M = got
        zp = plan["zones"][zn]
        a = np.asarray(zp["axis"], float)
        T = np.sum(M * a, axis=-1)
        ref = (res.get("rotating") or {}).get(zn, {}).get("torque_Nm")
        # walls the monitor did not hold (runs before 2026.11.03.5: own-rotation walls at the zone's speed, such
        # as an impeller's back shroud): their torque from the final fields, added as a constant
        by_wall = (res.get("rotating") or {}).get(zn, {}).get("torque_by_wall_Nm") or {}
        extra = [w for w in zp.get("rotating_walls", []) if w not in zp.get("monitor_walls", zp.get("rotating_walls", []))]
        if extra and all(w in by_wall for w in extra):
            T = T + sum(float(by_wall[w]) for w in extra)
            warns.append(f"averaging: zone {zn}: the torque monitor held {', '.join(zp.get('monitor_walls', []))} only; "
                         f"the torque of {', '.join(extra)} ({sum(float(by_wall[w]) for w in extra):.4g} N m, final "
                         "fields) is added to its history as a constant")
        s = cal(its, T, ref)
        if s is None:
            warns.append(f"averaging: zone {zn}: the monitored torque at the last iteration ({T[-1]:.6g}) does not "
                         f"match the fields' ({ref}); its history is not used")
            continue
        series[f"torque_Nm.{zn}"] = (its, s * T)
    # total pressure drop, inlets minus outlets, each side weighted by its flow
    ins = [n for n in mon.get("pressure", {}) if plan["patches"][n]["kind"] == "inlet"]
    outs = [n for n in mon.get("pressure", {}) if plan["patches"][n]["kind"] in ("outlet", "opening")]
    if ins and outs:
        cols, ok = {}, True
        for n in ins + outs:
            got = read_monitor(case, mon["pressure"][n])
            if got is None:
                warns.append(f"averaging: no pressure history for {n} (postProcessing/{mon['pressure'][n]})")
                ok = False
                break
            its, header, vals = got
            st, tt = _pressure_columns(header, vals.shape[1])
            cols[n] = (its, vals[:, st] if st is not None and st < vals.shape[1] else None,
                       vals[:, tt] if tt is not None and tt < vals.shape[1] else None)
        if ok:
            common = cols[ins[0]][0]
            for n in cols:
                common = np.intersect1d(common, cols[n][0])
            if len(common):
                wq = {n: abs(float(res.get("flow", {}).get(n, {}).get("Q", 1.0))) or 1.0 for n in cols}

                def side(names, j):
                    num = 0.0
                    for n in names:
                        its, *c = cols[n]
                        idx = np.searchsorted(its, common)
                        num = num + wq[n] * c[j][idx]
                    return num / sum(wq[n] for n in names)
                ref = res.get("total_pressure_drop")
                tp = None
                if all(cols[n][2] is not None for n in cols):
                    d = side(ins, 1) - side(outs, 1)
                    s = cal(common, d, ref)
                    if s is not None:
                        tp, method = s * d, "flow-weighted total pressure"
                if tp is None and all(cols[n][1] is not None for n in cols) and ref is not None:
                    # static pressure history plus the final iteration's dynamic-pressure difference
                    d = side(ins, 0) - side(outs, 0)
                    sp = res.get("pressure_drop")
                    s = cal(common, d, sp) if sp is not None else None
                    if s is not None:
                        tp, method = s * d + (ref - sp), "static pressure + final dynamic-pressure difference"
                if tp is None:
                    warns.append("averaging: the monitored inlet/outlet pressures do not match the fields at the last "
                                 "iteration; their history is not used")
                else:
                    series["total_pressure_drop"] = (common, tp)
    # drag and lift coefficients from the forces on the body
    porous_note = None
    got, porous_note, w_ = body_force_series(case, plan, res, cal, tr)
    warns += w_
    if got is not None:
        its, F, d, l, qa, _ = got
        series["cd"] = (its, np.sum(F * d, axis=-1) / qa)
        series["cl"] = (its, np.sum(F * l, axis=-1) / qa)
    if not series:
        return None, warns
    # derived: power, head, efficiency
    zones = [k.split(".", 1)[1] for k in series if k.startswith("torque_Nm.")]
    if zones:
        its = series[f"torque_Nm.{zones[0]}"][0]
        for z in zones[1:]:
            its = np.intersect1d(its, series[f"torque_Nm.{z}"][0])
        P = sum(-series[f"torque_Nm.{z}"][1][np.searchsorted(series[f"torque_Nm.{z}"][0], its)]
                * plan["zones"][z]["omega_rad_s"] for z in zones)
        series["power_W"] = (its, P)
    if "total_pressure_drop" in series:
        its, tp = series["total_pressure_drop"]
        series["head_m"] = (its, -tp / (rho * G0))
        if "power_W" in series and res.get("pump"):
            Q = float(res["pump"]["flow_m3h"]) / 3600.0
            com = np.intersect1d(its, series["power_W"][0])
            H = series["head_m"][1][np.searchsorted(its, com)]
            P = series["power_W"][1][np.searchsorted(series["power_W"][0], com)]
            with np.errstate(divide="ignore", invalid="ignore"):
                series["efficiency"] = (com, np.where(P > 0, rho * G0 * Q * H / P, np.nan))
    stats = {}
    fq, period = None, None
    if tr:            # sliding mesh: whole revolutions; else whole periods of the dominant frequency when resolved
        period, fq = run_period(series, cfg)
    for k, (its, v) in series.items():
        # cl is judged against the drag's size (its own mean can be near zero)
        sc = float(np.abs(series["cd"][1][-len(v):]).mean()) if k == "cl" and "cd" in series else None
        st = time_window_stats(its, v, cfg, sc, period) if tr else window_stats(its, v, cfg, sc)
        if st is not None:
            stats[k] = st
    total = max(len(v) for _, v in series.values())
    if not stats and tr:
        warns.append(f"averaging: fewer than {cfg['min_samples']} time steps after average_from ({cfg['from']:g} s); "
                     "last-time values kept")
        return {"settings": cfg, "time_steps_recorded": total, "settled": False,
                "why": ["too few time steps to average"]}, warns
    if not stats:
        warns.append(f"averaging: {total} iterations recorded, fewer than min_iterations ({cfg['min_iterations']}); "
                     "final-iteration values kept")
        return {"settings": cfg, "iterations_recorded": total, "settled": False,
                "why": "too few iterations to average"}, warns
    # the quantities judged: pump head and power, else the pressure drop and the torques
    judged = [k for k in ("head_m", "power_W") if k in stats] or \
             [k for k in stats if k == "total_pressure_drop" or k.startswith("torque_Nm.")]
    judged += [k for k in ("cd", "cl") if k in stats]
    bad = []
    for k in judged:
        st = stats[k]
        if tr:
            if st["drift"] > cfg["drift"]:
                bad.append(f"{k} drifts {st['drift']:.2%} (> {cfg['drift']:.0%})")
            if st["stderr"] > cfg["stderr"]:
                bad.append(f"{k}: the mean's standard error is {st['stderr']:.2%} (> {cfg['stderr']:.0%}): run longer")
            continue
        # steady (frozen rotor): a quantity that oscillates but whose window mean is known (its standard error, with
        # the autocorrelation, within stderr) and whose halves do not differ beyond their noise is settled too
        se_ok = st.get("stderr", float("inf")) <= cfg.get("stderr", DEFAULTS["stderr"])
        if st["drift"] > cfg["drift"] and not (se_ok and st.get("drift_sigma", float("inf")) <= 2.0):
            bad.append(f"{k} drifts {st['drift']:.2%} (> {cfg['drift']:.0%}; {st.get('drift_sigma', float('nan')):.2g} "
                       "times its noise)")
        if st["scatter"] > cfg["scatter"] and not se_ok:
            bad.append(f"{k} scatters {st['scatter']:.2%} (> {cfg['scatter']:.0%}) and its mean's standard error is "
                       f"{st.get('stderr', float('nan')):.2%} (> {cfg.get('stderr', DEFAULTS['stderr']):.1%}): a longer "
                       "window (solve.average.window) or more iterations")
    if tr:
        block = {"basis": f"time averages from {cfg['from']:g} s to the end (time-weighted); *_last: the last time step",
                 "settings": cfg, "judged": judged, "settled": not bad, **({"why": bad} if bad else {}),
                 "quantities": stats, "time_steps_recorded": total}
        if fq:
            L, U = (plan.get("transient") or {}).get("length_m"), (plan.get("transient") or {}).get("velocity")
            if L and U:
                fq["strouhal"] = _r(fq["frequency_Hz"] * L / U)
            fq["of"] = "cl" if "cl" in series else "cd"
            block["frequency"] = fq
    else:
        block = {"basis": "mean over the window (the last iterations); *_last in the results are the final iteration",
                 "settings": cfg, "judged": judged, "settled": not bad, **({"why": bad} if bad else {}),
                 "quantities": stats, "iterations_recorded": total}
    if porous_note:
        block["porous_zones"] = porous_note
    if "cd" in series:                               # coefficient history, at most 200 points, for plots
        its, cd = series["cd"]
        k = max(1, len(its) // 200)
        xk = "time" if tr else "iteration"
        block["history"] = {xk: [(_r(i) if tr else int(i)) for i in its[::k]], "cd": [_r(x) for x in cd[::k]],
                            "cl": [_r(x) for x in series["cl"][1][::k]]}
    _apply_means(res, stats, plan)
    if res.get("pump") is not None:
        res["pump"]["settled"] = block["settled"]
    co = res.get("coefficients")
    if tr and co is not None:
        for k in ("cd", "cl"):
            if k in stats:
                co[f"{k}_min"], co[f"{k}_max"] = stats[k]["min"], stats[k]["max"]
        if block.get("frequency"):
            co["frequency_Hz"] = block["frequency"]["frequency_Hz"]
            if "strouhal" in block["frequency"]:
                co["strouhal"] = block["frequency"]["strouhal"]
    return block, warns


def _apply_means(res: dict, stats: dict, plan: dict) -> None:
    rho = float(plan["rho"])
    co = res.get("coefficients")
    if co is not None:
        for k in ("cd", "cl"):
            if k in stats:
                co[f"{k}_last"] = co.get(k)
                co[k] = stats[k]["mean"]
                co[f"{k}_std"] = stats[k]["std"]
        if "cd" in stats:
            co["averaged_over"] = stats["cd"]["window"]
    for k, st in stats.items():
        if k.startswith("torque_Nm."):
            zn = k.split(".", 1)[1]
            z = res.get("rotating", {}).get(zn)
            if z is not None:
                z["torque_Nm_last"], z["power_W_last"] = z["torque_Nm"], z["power_W"]
                z["torque_Nm"] = st["mean"]
                z["power_W"] = _r(-st["mean"] * plan["zones"][zn]["omega_rad_s"])
                z["averaged_over"] = st["window"]
    if "total_pressure_drop" in stats and "total_pressure_drop" in res:
        res["total_pressure_drop_last"] = res["total_pressure_drop"]
        res["total_pressure_drop"] = stats["total_pressure_drop"]["mean"]
        if "head_loss_m" in res:
            res["head_loss_m_last"] = res["head_loss_m"]
            res["head_loss_m"] = _r(stats["total_pressure_drop"]["mean"] / (rho * G0))
    pump = res.get("pump")
    if pump:
        for k in ("head_m", "power_W", "efficiency"):
            if k in stats and np.isfinite(stats[k]["mean"]):
                pump[f"{k}_last"] = pump.get(k)
                pump[k] = stats[k]["mean"]
                pump[f"{k}_std"] = stats[k]["std"]
                if "stderr_abs" in stats[k]:
                    pump[f"{k}_stderr"] = stats[k]["stderr_abs"]
                    for x in ("n_eff", "drift", "drift_sigma", "tau_iterations"):
                        if x in stats[k]:
                            pump[f"{k}_{x}"] = stats[k][x]
        if "head_m" in stats:
            pump["averaged_over"] = stats["head_m"]["window"]
            # efficiency of the means (rho g Q mean(H) / mean(P)) is steadier than the mean of the ratio
            if "power_W" in stats and stats["power_W"]["mean"] > 0:
                Q = float(pump["flow_m3h"]) / 3600.0
                pump["efficiency"] = _r(rho * G0 * Q * stats["head_m"]["mean"] / stats["power_W"]["mean"])
        pump["note"] = (pump.get("note", "") + "; window means over iterations "
                        f"{pump.get('averaged_over', '')} (see averaged)").lstrip("; ")


# ---- averages over any window of a finished transient run ----------------------------------------------------------
def window_average(folder: Path, name: str, study: dict, t0: float, t1: float | None = None) -> dict:
    """Mean, std, standard error and drift of cd, cl and the part's force over [t0, t1] from the run's force
    history, built exactly as the run's own averages (body_force_series: porous part in N, zones' constant; the
    time-weighted time_window_stats; the run's period from run_period), so [average_from, end] gives
    results.averaged.quantities again. Each wall bc's force too when the run recorded it (cfdtFp_<bc>, from
    2026.11.06.1). No fields are read and nothing is written."""
    folder = Path(folder)
    try:
        res = json.loads((folder / f"{name}.json").read_text())
        plan = json.loads((folder / "state.json").read_text())["plan"]
    except (OSError, ValueError, KeyError):
        return {"error": "no result or saved plan (state.json) yet"}
    r = res.get("results") or {}
    av = r.get("averaged") or {}
    cfg = dict(av.get("settings") or {})
    if not cfg.get("transient"):
        return {"error": "window averages are for transient runs (solve.transient)"}
    if not plan.get("monitors"):
        return {"error": "the run has no force monitor"}
    case = folder / "case"
    rho = float(plan["rho"])

    def cal(its, raw, ref):                      # as average_results, transient
        mm = np.asarray(its) >= cfg["from"]
        x = float(np.asarray(raw)[mm].mean()) if mm.any() else float(raw[-1])
        return _calibrate(x, ref, rho, 0.3)
    got, porous_note, w = body_force_series(case, plan, r, cal, True)
    if got is None:
        return {"error": "; ".join(w) or "no force coefficients in this result (reference velocity and area)"}
    t, F, d, l, qa, sc = got
    cd_all, cl_all = np.sum(F * d, axis=-1) / qa, np.sum(F * l, axis=-1) / qa
    period, fq_run = run_period({"cd": (t, cd_all), "cl": (t, cl_all)}, cfg)
    t1 = float(t[-1]) if t1 is None else float(t1)
    m = (t >= float(t0)) & (t <= t1)
    if m.sum() < 5:
        return {"error": f"fewer than 5 time steps in [{t0}, {t1}] s (the run has {float(t[0]):.4g} to "
                         f"{float(t[-1]):.4g} s)", "available_s": [_r(t[0]), _r(t[-1])]}
    tt = t[m]
    wcfg = {"from": float(t0), "min_samples": 5}
    cd_scale = float(np.abs(cd_all).mean())         # as the run's own: cl judged against the whole run's drag
    st_cd = time_window_stats(tt, cd_all[m], wcfg, None, period)
    st_cl = time_window_stats(tt, cl_all[m], wcfg, cd_scale, period)
    fd = float(np.abs(np.sum(F * d, axis=-1)).mean())
    out = {"window_s": [float(t0), t1], "samples_s": [_r(tt[0]), _r(tt[-1])], "available_s": [_r(t[0]), _r(t[-1])],
           "time_steps": int(m.sum()), "cd": st_cd, "cl": st_cl,
           "force_N": {k: time_window_stats(tt, F[m][:, i], wcfg, fd, period) for i, k in enumerate(("fx", "fy", "fz"))},
           "weighting": "time-weighted (each step by its time step: adaptive dt)",
           "note": "drift, scatter and stderr are relative (cl's and the forces' against the drag); stderr from batch "
                   "means"}
    if porous_note:
        out["porous_zones"] = porous_note
    used = st_cd["window"] if st_cd else None
    if period and used and used[0] > float(tt[0]) + 1e-12:
        out["note"] += (f"; averaged over whole periods of the run's {1 / period:.4g} Hz (as the run's own averages): "
                        f"from {used[0]} s, the last {int(round((used[1] - used[0]) / period))} periods of the window")
    else:
        out["note"] += "; averaged over the whole window" + (
            f" (it holds fewer than 4 periods of the run's {1 / period:.4g} Hz)" if period else
            " (the run's averages use no whole-period cut: its dominant frequency has fewer than 4 periods after "
            "average_from)" if fq_run else "")
    if fq_run:
        out["frequency_Hz"] = fq_run["frequency_Hz"]
        out["frequency_note"] = ("the run's dominant frequency of cl from average_from to the end (as "
                                 "results.averaged.frequency)")
    fw = dominant_frequency(tt, cl_all[m], float(t0))
    if fw:
        out["frequency_in_window"] = dict(fw, note="the same detection on this window alone: a window shorter than a "
                                                   "few periods of the run's frequency finds a faster one")
    pf = {}
    pp = case / "postProcessing"
    for p in sorted(pp.glob("cfdtFp_*")) if pp.is_dir() else []:
        g2 = _force_series(case, p.name)
        if g2 is None:
            continue
        tp, Fp = g2
        mp = (tp >= float(t0)) & (tp <= t1)
        if mp.sum() < 5:
            continue
        Fp = sc * Fp[mp]
        tpm = tp[mp]
        pf[p.name[len("cfdtFp_"):]] = {
            "cd": time_window_stats(tpm, np.sum(Fp * d, axis=-1) / qa, wcfg, cd_scale, period),
            "cl": time_window_stats(tpm, np.sum(Fp * l, axis=-1) / qa, wcfg, cd_scale, period),
            "force_N": {k: (time_window_stats(tpm, Fp[:, i], wcfg, fd, period) or {}).get("mean")
                        for i, k in enumerate(("fx", "fy", "fz"))}}
    if pf:
        out["patches"] = pf
    else:
        out["patches_note"] = ("no per-bc force histories in this run (recorded from 2026.11.06.1 when the part has "
                               "several wall bcs)")
    return out
