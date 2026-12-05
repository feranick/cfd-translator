"""runner.py — one study end to end: mesh, patches, case, solve, results, checks.

    run_study(name, study, folder, solver="foam" | "ref", timeout) -> result dict (also <folder>/<name>.json)
    prepare(study, folder) -> (mesh, patches, selection, plan, warnings)   (no solve)
    reprocess_study(folder, name) -> summary   results again from a finished case, without solving
"""
from __future__ import annotations

import json
import os
import re
import tarfile
import time
import traceback
from pathlib import Path

import numpy as np

from . import __version__
from .format import validate_study


# what decides the mesh and the patches: two studies that agree on these mesh the same way (an NPSH sweep's points)
MESH_KEYS = ("geometry", "domain", "mesh", "bcs", "rotating", "porous", "2d")
MESHED = "meshed.pkl"


def mesh_key(study: dict) -> str:
    import hashlib
    d = {k: study.get(k) for k in MESH_KEYS}
    d["version"] = __version__
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def _request_studies(folder: Path) -> dict:
    try:
        return json.loads((Path(folder).parent / "request.json").read_text()).get("studies") or {}
    except (OSError, ValueError):
        return {}


def _mesh_dependents(study: dict, folder: Path) -> list[str]:
    """Studies of the same request that start from this one (init_from '<this study>') with the same mesh key: they
    take this study's mesh instead of meshing again."""
    from .transient import init_ref
    key, me = mesh_key(study), Path(folder).name
    return [n for n, st in _request_studies(folder).items()
            if n != me and isinstance(st, dict) and init_ref(st)[0] == me and mesh_key(st) == key]


def _reused_mesh(study: dict, folder: Path):
    """The mesh of the run this study starts from (init_from), when it was meshed from the same geometry, mesh
    settings and bcs (mesh_key) and saved for it (meshed.pkl): (mesh, patches, selection, warns, source) or None.
    A source of the same request still meshing is waited for (its SLURM job ran first; a local one runs alongside)."""
    import pickle

    from .transient import init_ref, init_source
    ref, _ = init_ref(study)
    if not ref:
        return None
    folder = Path(folder)
    src = init_source(ref, folder.parent).resolve()
    key = mesh_key(study)
    pf = src / MESHED
    if not pf.is_file() and src.parent == folder.resolve().parent:
        sst = _request_studies(folder).get(src.name)
        if not (isinstance(sst, dict) and mesh_key(sst) == key):
            return None
        t_end = time.time() + float(os.environ.get("CFDT_MESH_WAIT_S", "86400"))
        while not pf.is_file() and time.time() < t_end and not (src / f"{src.name}.json").is_file():
            if (folder / "cancel").exists():
                return None
            time.sleep(10.0)
    if not pf.is_file():
        return None
    try:
        with open(pf, "rb") as f:
            rec = pickle.load(f)
    except Exception:  # noqa: BLE001
        return None
    if rec.get("key") != key:
        return None
    others = [n for n, st in _request_studies(src).items()
              if n not in (src.name, folder.name) and isinstance(st, dict) and init_ref(st)[0] == src.name]
    if not others:                            # the next point saves its own: keep one copy at a time
        try:
            pf.unlink()
        except OSError:
            pass
    return rec["mesh"], rec["patches"], rec["selection"], list(rec["warns"]), src


def prepare(study: dict, folder: Path):
    from .case import write_case
    from .mesher import mesh_study
    from .select import assign_bcs, mesh_groups

    external = study.get("domain", {}).get("kind") == "external"
    reused = _reused_mesh(study, folder)
    if reused is not None:
        mesh, patches, selection, warns, src = reused
        warns = [w for w in warns if not w.startswith("mesh reused from")] + [
            f"mesh reused from {src} (same geometry, mesh settings and bcs): not meshed again"]
        mesh.info["reused_from"] = str(src)
    else:
        mesh = mesh_study(study, folder)
        if "assigned" in mesh.info:            # snappyHexMesh: the bcs were chosen on the part's surface before meshing
            patches, selection, warns = mesh.info.pop("assigned")
        else:
            groups = mesh_groups(mesh, external)
            patches, selection, warns = assign_bcs(groups, study, mesh.info.get("empty_tags", []))
    if _mesh_dependents(study, folder):
        # the next study of a chain (an NPSH sweep's next point) takes this mesh as it is before the case is written
        import pickle
        try:
            tmp = Path(folder) / (MESHED + ".tmp")
            with open(tmp, "wb") as f:
                pickle.dump({"key": mesh_key(study), "mesh": mesh, "patches": patches, "selection": selection,
                             "warns": list(warns)}, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, Path(folder) / MESHED)
        except Exception as exc:  # noqa: BLE001
            warns = list(warns) + [f"could not save the mesh for the next study of the chain ({exc}): it meshes again"]
    try:
        plan = write_case(study, mesh, patches, Path(folder) / "case")
    except Exception as exc:
        # what meshing found (unmeshed CAD faces, retried surfaces, narrow gaps) belongs in the failed result too:
        # S50 (2026.11.01.5) stopped in the wall-leak check and its mesh notes were lost
        exc.notes = list(getattr(exc, "notes", [])) + [w for w in list(warns) + mesh.info.get("mesh_notes", [])
                                                       if w not in getattr(exc, "notes", [])]
        raise
    return mesh, patches, selection, plan, list(warns) + mesh.info.pop("mesh_notes", []) + plan.pop("notes", [])


def run_study(name: str, study: dict, folder: Path, solver: str = "foam", timeout: float = 3600) -> dict:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    out = {"name": name, "translator": __version__, "solver": solver}
    from .sliding import with_interface_regions
    study = with_interface_regions(study)        # rotating[].interface_refine (already there when api prepared it)
    v = validate_study(study)
    if not v["ok"]:
        out.update(ok=False, why="invalid study", errors=v["errors"])
        return _save(out, folder, name)
    warns = list(v["warnings"])
    from .executor import procs_of
    procs_req = procs_of(study)
    # what bounded this run, and which of it the study set (study.run) rather than config/env
    mem = os.environ.get("SLURM_MEM_PER_NODE")
    run_over = study.get("run") or {}
    limits = {"timeout_s": float(timeout), "mem": f"{int(mem)}M" if mem and mem.isdigit() else None,
              "from_study": sorted(k for k in run_over if k in ("timeout_s", "mem", "procs", "queue"))}

    from . import foam as _foam
    _foam.PEAK_MB.clear()                     # this study's steps only (a worker runs several studies)
    _foam.PLACEMENT.clear()
    _foam.FINISH_FILE[0] = Path(folder) / "finishing.json"     # the finishing step under way (a job killed in it)
    from .esi import select as _esi_select
    _esi_select(study)                        # the ESI OpenFOAM version this study's ESI steps use (solve.esi_version)

    def record(*a, **k):
        return {**execution_record(*a, **k), "limits": limits,
                **({"memory_peak_mb": dict(_foam.PEAK_MB)} if _foam.PEAK_MB else {})}
    out["execution"] = record(procs_req)
    if os.environ.get("SLURM_JOB_ID") and procs_req > 1:     # past the machine's efficient total (scaling profile)
        try:
            from .scaling import busy_note, running_cfdt_ranks
            bn = busy_note(procs_req, running_cfdt_ranks())
        except Exception:  # noqa: BLE001
            bn = None
        if bn:
            warns.append(bn)
    if (folder / "cancel").exists():
        out.update(ok=False, state="cancelled", why="cancelled before it started")
        return _save(out, folder, name)
    if study.get("bubbles") is not None:      # bubble tracking through another run's fields (bubbles.py): no solve
        from . import bubbles
        fm = _foam.find_foam()

        def run_foam(c, cmd, log):
            return _foam._step(fm, cmd, log, c, timeout)
        try:
            r = bubbles.run(name, study, folder, run_foam if fm and "error" not in fm else None)
        except Exception as exc:  # noqa: BLE001
            r = {"ok": False, "why": f"bubble tracking failed: {type(exc).__name__}: {exc}"}
        out.update(r)
        out["warnings"] = warns + list(r.get("warnings", []))
        out["execution"] = record(procs_req)
        return _save(out, folder, name)
    transient = solver != "ref" and bool((study.get("solve") or {}).get("transient"))
    t_job = time.time()
    watcher = None
    if os.environ.get("SLURM_JOB_ID") and solver != "ref":       # anything else on this job's CPUs? (cpushare.py)
        from .cpushare import Watcher
        watcher = Watcher(folder, float(os.environ.get("CFDT_CPU_WATCH_S", "60"))).start()
    try:
        init_src = _init_source(study, folder)
        if init_src is not None:              # the case writer and the transient run see where the start comes from
            study = _with_init(study, str(init_src))
        if transient:
            mesh, patches, selection, plan, w, tstate = _prepare_transient(study, folder)
        else:
            mesh, patches, selection, plan, w = prepare(study, folder)
        warns += w
        t1 = time.perf_counter()
        case = folder / "case"
        out["selection"] = selection
        out["mesh"] = {k: v for k, v in plan["quality"].items()}
        out["mesh"].update({k: mesh.info[k] for k in ("kind", "size", "layers", "cells_2d", "quads_2d",
                                                       "boundary_layers_on", "cells_xyz", "snappy", "regions_removed", "reused_from") if k in mesh.info})
        try:                                   # for the progress of a running study (api._progress)
            from .executor import write_atomic
            write_atomic(folder / "mesh.json", json.dumps({**out["mesh"], "warnings": list(warns)}, default=float))
        except (OSError, TypeError, ValueError):
            pass
        q = plan["quality"]
        if q.get("max_non_orthogonality", 0) > 80 and q.get("worst_non_ortho"):
            gaps = ((mesh.info.get("snappy") or {}).get("narrow_gaps") or [])
            warns.append(f"{q['non_ortho_over_70']} faces are more than 70 degrees non-orthogonal (worst "
                         f"{q['max_non_orthogonality']:.1f}): " + "; ".join(f"{w['deg']} at {w['at']}" for w in q["worst_non_ortho"][:3])
                         + " mm. The pressure solver crawls on such cells (three correctors, lower relaxation)"
                         + (f"; the narrow gaps found are at {', '.join(str(g['at']) for g in gaps[:3])}" if gaps else "")
                         + ". Refine or widen the gap there, or leave layers out of it (mesh.layers.on)")
        if q.get("max_skewness", 0) > 4 and q.get("worst_skewness"):
            def what(w):
                kind = (f"{w.get('face')} face" + (f" of {w['patch']}" if w.get("patch") else "")) if w.get("face") else ""
                th = w.get("cell_thickness_mm")
                th = f", cell {'/'.join(f'{x:g}' for x in th if x is not None)} mm thick" if th else ""
                return f"{w['skewness']} at {w['at']}" + (f" ({kind}{th})" if kind else "")
            bnd = any(w.get("face") == "boundary" for w in q["worst_skewness"][:4])
            warns.append(f"{q['skewness_over_4']} faces have skewness above 4 (worst {q['max_skewness']:.3g}, as "
                         "checkMesh computes it, on the mesh as solved): " + "; ".join(what(w) for w in q["worst_skewness"][:4])
                         + " mm. Usually a refinement-level jump or a snapped cell squeezed against a wall: move the "
                         "refinement region's edge away from there, or refine around it"
                         + ("; a boundary face's skewness is its cell centre's offset from the face over twice its "
                            "distance to it: a large value is a cell thin against that wall (one such face shifts the "
                            "wall's gradient there, not the solution's balance)" if bnd else ""))
        out["case"] = {"inlets": plan["inlets"], "schemes": plan["schemes"], "iterations": plan["iterations"],
                       "residual": plan["residual"], "relax": plan["relax"]}
        if solver == "ref":
            from .refsolver import solve_case
            fields = solve_case(case)
            out["solve"] = {"solver": "reference (2D MAC, Picard)", "iterations": fields["iterations"],
                            "converged": fields["converged"], "change": fields["change"]}
            if not fields["converged"]:
                warns.append("reference solver did not converge")
            out["execution"] = record(procs_req, 1)
        else:
            from . import foam
            procs = procs_of(study)
            if not os.environ.get("SLURM_JOB_ID"):          # a local run: this machine's cores (foam.local_procs)
                procs, cap_note = foam.local_procs(procs)
                if cap_note:
                    warns.append(cap_note)
            per = int(os.environ.get("CFDT_CELLS_PER_RANK", "5000"))
            use = max(1, min(procs, mesh.ncells // max(per, 1)))
            if use < procs:
                warns.append(f"ran on {use} MPI rank{'s' if use > 1 else ''} instead of {procs}: {mesh.ncells} cells "
                             f"(at least {per} per rank, CFDT_CELLS_PER_RANK)")
            if plan.get("euler"):                 # water + air with slip (twophase.py): its own monitors and results
                from .twophase import run_and_results
                if init_src is not None:
                    out["init_from"] = _init_euler(case, study, init_src, folder, t_job, timeout, warns)
                ex = run_and_results(case, study, plan, timeout, use, warns, t_job)
                info = ex["info"]
                out["execution"] = record(procs_req, use, info.get("launch"), info.get("binding", "default"))
                out.update(solve=ex["solve"], results=ex["results"], warnings=warns, reliable=not ex["unreliable_because"],
                           ok=True)
                if ex["unreliable_because"]:
                    out["unreliable_because"] = ex["unreliable_because"]
                t2 = time.perf_counter()
                out["files"] = {"case": str(case), "archive": _archive(case, folder / f"{name}_case.tgz"),
                                "paraview": str(case / "case.foam")}
                out["seconds"] = {"mesh_case": round(t1 - t0, 3), "solve_and_results": round(t2 - t1, 3)}
                if watcher is not None:
                    _cpu_note(watcher.stop(), out)
                return _save(out, folder, name)
            if transient:
                info = _solve_transient(case, study, plan, timeout, use, folder, tstate, t_job, warns, mesh)
                if info.get("continued"):
                    if watcher is not None:
                        _cpu_note(watcher.stop(), info)
                    return {"name": name, "continued": True, **info}      # the next SLURM job carries on
            else:
                if init_src is not None:
                    out["init_from"] = _init_steady(case, study, plan, init_src, folder, t_job, timeout, warns)
                info = foam.run(case, timeout, use)
            out["execution"] = record(procs_req, use, info.get("launch"), info.get("binding", "default"))
            warns += placement_notes(out["execution"])
            with foam.finish_stage("read_fields"):
                fields = foam.read_fields(case, mesh, plan, mean=transient, internal_flux=bool(study.get("sections")))
            lg = info["log"]
            out["solve"] = {"openfoam": info.get("openfoam"), **({"openfoam_build": info["openfoam_build"]}
                                                                if info.get("openfoam_build") else {}),
                            "procs": info.get("procs"), "iterations": lg["iterations"],
                            "converged": lg["converged"], "residuals": lg["residuals"],
                            "first_residuals": lg["first_residuals"], "time": fields["time"],
                            "checkMesh": info["checkMesh"]}
            tp = run_pace(case, mesh, info.get("procs") or use)
            if tp:
                out["solve"]["throughput"] = tp
            if transient:
                tr = plan["transient"]
                out["solve"].update(converged=False, transient=True, model=tr["model"], end_time=tr["end_time"],
                                    reached_time=info.get("time"), time_steps=tstate.get("time_steps"),
                                    jobs=tstate.get("segments", 0) + 1, init_iterations=tstate.get("init_iterations"),
                                    averaged_fields=bool(fields.get("averaged")),
                                    **({"stopped": tstate["stopped"]} if tstate.get("stopped") else {}),
                                    **({"end_not_written": info["end_not_written"]} if info.get("end_not_written")
                                       else {}),
                                    **({"job_records": tstate["jobs"]} if tstate.get("jobs") else {}))
                out["solve"].pop("first_residuals", None)
                from .transient import courant_stats
                co = courant_stats(case / "log.foamRun")
                segs = tstate.get("courant") or []
                out["solve"]["time_step"] = {"fixed": bool(tr.get("fixed_step")), "dt": tr.get("dt"),
                                             **({"max_co": tr["max_co"]} if tr.get("max_co") else {}),
                                             **({"courant": co} if co else {}),
                                             **({"courant_by_segment": segs} if segs else {})}
                if tr.get("fixed_step") and co and co["max_median"] > 50:
                    warns.append(f"fixed time step: the largest Courant number is {co['max_median']:.3g} most steps "
                                 f"(mean {co['mean_last']:.3g}): watch the results for noise from those cells, or "
                                 "lower degrees_per_step / dt")
                if plan.get("sliding"):
                    sl = plan["sliding"]
                    out["solve"]["sliding"] = {
                        "zone": sl["zone"], "revolutions": tr.get("revolutions"),
                        "averaged_revolutions": tr.get("average_revolutions"), "revolution_s": tr.get("period"),
                        "degrees_per_step": tr.get("degrees_per_step"), "interface_faces": sl["interface_faces"],
                        "interface_lean_deg": sl["interface_lean_deg"], "rotor_walls": sl["moving_walls"],
                        "spinning_walls": sl.get("spinning_walls", []), "interface_cells": sl.get("interface_cells"),
                        **({} if plan.get("backend") == "esi" else {"correct_mesh_phi": tr.get("correct_mesh_phi", True)}),
                        **({"ncc_owner": sl["ncc_owner"], "ncc_owner_by": sl.get("ncc_owner_by")}
                           if sl.get("ncc_owner") else {})}
                    from .sliding import BALANCE_WARN, interface_balance
                    esi_run = plan.get("backend") == "esi"
                    if esi_run:
                        out["solve"]["sliding"]["coupling"] = "cyclicAMI (ESI OpenFOAM)"
                        out["solve"]["backend"] = "esi"
                        for k_ in ("esi_version", "ami_cache"):
                            if sl.get(k_):
                                out["solve"]["sliding"][k_] = sl[k_]
                    try:
                        qin = sum(float(v.get("Q") or 0.0) for v in (plan.get("inlets") or {}).values()) or None
                        if esi_run:
                            from .esi import ami_balance
                            ib = ami_balance(case, sl, qin)
                        else:
                            ib = interface_balance(case, sl, qin)
                    except Exception as exc:  # noqa: BLE001
                        ib = {"note": f"not read ({type(exc).__name__}: {exc})"}
                    if ib:
                        out["solve"]["sliding"]["interface_balance"] = ib
                        if ib.get("error", 0) > BALANCE_WARN:
                            warns.append(f"sliding interface: the flux through it does not balance: rotor side "
                                         f"{ib['rotor_side_m3s']:.4g}, stator side {ib['stator_side_m3s']:.4g}, error "
                                         f"patches {ib['error_patches_m3s']:.3g} m3/s, {ib['error']:.2%} of the "
                                         f"through-flow ({ib['through_flow_m3s']:.4g} m3/s) at t = {ib['time']:g} s")
                    from . import locator as _loc
                    lc = _loc.settings((study.get("solve") or {}).get("transient") or {})
                    if lc:
                        try:
                            lr = _loc.read(case, sl["axis"], sl["center_mm"], steps=lc["steps"])
                        except Exception as exc:  # noqa: BLE001
                            lr = {"note": f"not read ({type(exc).__name__}: {exc})"}
                        if lr:
                            out["solve"]["sliding"]["locator"] = lr
                    from .sliding import NCC_UNDER_INVESTIGATION
                    if NCC_UNDER_INVESTIGATION:
                        warns.append(NCC_UNDER_INVESTIGATION)
                    thin = (sl.get("interface_cells") or {}).get("thin_wall_cells") or {}
                    if thin.get("unreliable"):
                        warns.append(f"sliding interface: snapped cells at walls within {thin['layers']} cells of the "
                                     f"interface down to {thin['worst_fraction']:g} of its cells' thickness (see "
                                     "solve.sliding.interface_cells.thin_wall_cells)")
                    from .transient import stitcher_stats
                    sst = None if esi_run else stitcher_stats(case / "log.foamRun")
                    if esi_run:
                        from .esi import ami_notes, ami_stats_file
                        ams = ami_stats_file(case / "log.foamRun")
                        if ams:
                            out["solve"]["sliding"]["ami"] = ams
                            warns += ami_notes(ams)
                    if sst:
                        out["solve"]["sliding"]["stitcher"] = sst
                        pv = (sl.get("interface_cells") or {}).get("projected_volume_fraction") or {}
                        side = "zone_owner" if sl.get("ncc_owner") == sl.get("rotor") else "other_owner"
                        est = (pv.get(side) or {}).get("max")
                        sst["estimated_before_run"] = est
                        if sst["projected_volume_fraction_max"] > 0.3:
                            warns.append(f"sliding interface: OpenFOAM's projected volume fraction reached "
                                         f"{sst['projected_volume_fraction_max']:g} ({sst['over_0.3']} of the last "
                                         f"{sst['seen']} steps above 0.3; estimated before the run: {est}): the "
                                         "stitched cells are distorted; results there may be noisy")
                try:
                    from .transient import step_profile
                    sp = step_profile((case / "log.foamRun").read_text(errors="replace")[-400000:])
                    if sp:
                        out["solve"]["step_profile"] = sp
                except OSError:
                    pass
                lg = dict(lg, converged=True)            # residual convergence is not the question in time
            if "continuity" in lg:
                out["solve"]["continuity"] = lg["continuity"]
            if not lg["converged"]:
                zero = zero_fields(fields, plan)
                rest = {f: r for f, r in velocity_scaled(lg["residuals"], fields).items() if f not in zero}
                if rest and max(rest.values()) <= plan["residual"] and (zero or rest != lg["residuals"]):
                    lg["converged"] = True
                    out["solve"]["converged"] = True
                    why = []
                    if any(z in lg["residuals"] for z in zero):
                        why.append(f"ignoring {', '.join(z for z in zero if z in lg['residuals'])} (zero or uniform "
                                   "everywhere: their residuals are round-off)")
                    small = [f for f in rest if rest[f] != lg["residuals"][f]]
                    if small:
                        why.append(f"{', '.join(small)} scaled by their size relative to the peak speed")
                    out["solve"]["converged_by"] = "residuals, " + "; ".join(why)
                    out["solve"]["residuals_scaled"] = {f: float(f"{r:.3g}") for f, r in rest.items()}
            if not lg["converged"]:
                worst = max(lg["residuals"].items(), key=lambda kv: kv[1]) if lg["residuals"] else ("?", float("nan"))
                warns.append(f"not converged in {lg['iterations']} iterations (largest last residual: {worst[0]} "
                             f"{worst[1]:.3g}); raise solve.iterations, lower relax, or refine the mesh")
            if not info["checkMesh"].get("ok"):
                warns.append(f"checkMesh: {info['checkMesh'].get('errors') or 'failed checks'}")
            warns += fields.get("notes", [])
        t2 = time.perf_counter()
        from .post import check_expect, results
        from .foam import finish_stage
        with finish_stage("results"):
            res, w = results(study, mesh, plan, fields)
        warns += w
        if plan.get("swirl_snap") and not transient:
            from .swirl import attach_window
            attach_window(case, study, plan, res)
        if transient:                             # p rms and the time below pressure thresholds (p_below)
            from .transient import pressure_statistics
            ff_block = _free_flow_report(case, study, plan, folder, tstate, warns)
            if ff_block:
                res["free_flow"] = ff_block
            ps = pressure_statistics(study, mesh, plan, fields)
            if ps:
                res["pressure_statistics"] = ps
        if plan.get("vof"):                       # cavitation: vapour volume and where, NPSH at the inlet
            from .cavitation import results as _cav
            res["cavitation"], w = _cav(study, mesh, plan, fields, res)
            warns += w
        warns += _onset_into(study, mesh, plan, fields, res)
        warns += _sections_into(study, mesh, plan, fields, res)
        if solver != "ref" and plan.get("monitors"):
            from .average import average_results
            try:
                with finish_stage("averages"):
                    avg, w = average_results(case, plan, res)
            except Exception as exc:  # noqa: BLE001
                avg, w = None, [f"averaging failed ({type(exc).__name__}: {exc}); final-iteration values kept"]
            warns += w
            if avg:
                res["averaged"] = avg
                out["solve"]["settled"] = bool(avg.get("settled"))
                if avg.get("settled"):
                    q = avg["quantities"]
                    if transient:
                        out["solve"]["settled_by"] = "; ".join(
                            f"{k}: drift {q[k]['drift']:.2%}, standard error {q[k]['stderr']:.2%}" for k in avg["judged"]) + \
                            f" over t = {q[avg['judged'][0]]['window'][0]}..{q[avg['judged'][0]]['window'][1]} s"
                    else:
                        out["solve"]["settled_by"] = "; ".join(
                            f"{k}: drift {q[k]['drift']:.2%}, scatter {q[k]['scatter']:.2%}" for k in avg["judged"]) + \
                            f" over iterations {q[avg['judged'][0]]['window'][0]}..{q[avg['judged'][0]]['window'][1]}"
        if transient:
            for k in ("momentum_balance", "angular_momentum_balance"):
                if k in res.get("checks", {}):
                    res["checks"][k]["note"] = ("from the time-averaged fields: the Reynolds stresses and the time "
                                                "derivative are not in it, so it is not judged")
        out["results"] = res
        from .render import default_images, render, save_state
        try:
            with finish_stage("save_state"):
                save_state(folder, mesh, plan, fields, study)
        except Exception as exc:  # noqa: BLE001
            warns.append(f"could not save the state for re-rendering: {exc}")
        if study.get("images"):
            specs = default_images(study, mesh) if study["images"] is True else study["images"]
            with finish_stage("images"):
                imgs, w = render(study, mesh, plan, fields, folder / "images", specs, name)
            warns += w
            out["images"] = imgs
        if study.get("expect"):
            out["expect"] = check_expect(res, study["expect"])
            out["passed"] = all(e["passed"] for e in out["expect"])
        out["warnings"] = warns
        out["reliable"], why = _verdict(out, res)
        if why:
            out["unreliable_because"] = why
        out["ok"] = True
        try:                                   # ParaView opens a case through an empty <name>.foam file
            (case / "case.foam").touch()
        except OSError:
            pass
        out["files"] = {"case": str(case), "archive": _archive(case, folder / f"{name}_case.tgz")}
        if (case / "case.foam").is_file():
            out["files"]["paraview"] = str(case / "case.foam")
        out["seconds"] = {"mesh_case": round(t1 - t0, 3), "solve": round(t2 - t1, 3),
                          "results": round(time.perf_counter() - t2, 3)}
        if _foam.PEAK_MB and isinstance(out.get("execution"), dict):
            out["execution"]["memory_peak_mb"] = dict(_foam.PEAK_MB)     # the solver's and each finishing step's
        try:                                   # this run's pace for the machine's estimates (scaling.correction)
            from .scaling import record_pace
            record_pace(study, out)
        except Exception:  # noqa: BLE001
            pass
    except Exception as exc:  # noqa: BLE001
        from .foam import Cancelled
        if _foam.PEAK_MB and isinstance(out.get("execution"), dict):
            out["execution"]["memory_peak_mb"] = dict(_foam.PEAK_MB)     # where it stood when it stopped
        if isinstance(exc, Cancelled):
            out.update(ok=False, state="cancelled", why="cancelled while running", warnings=warns)
            return _save(out, folder, name)
        out.update(ok=False, why=type(exc).__name__, error=str(exc)[:3000],
                   warnings=warns + [n for n in getattr(exc, "notes", []) if n not in warns])
        if getattr(exc, "report", None):           # a divergence: its worst cells (diverge.py)
            out["diverged"] = exc.report
        from .foam import Killed
        if isinstance(exc, Killed):     # an OpenFOAM program killed for memory: said as such (it read 'failed')
            out["state"] = "out_of_memory"
        out["trace"] = traceback.format_exc()[-2000:]
    if watcher is not None:
        _cpu_note(watcher.stop(), out)
    return _save(out, folder, name)


def _init_source(study: dict, folder: Path) -> Path | None:
    """The study folder that solve.init_from / solve.transient.init_from names (same request: '<study>')."""
    from .transient import init_ref, init_source
    ref, _ = init_ref(study)
    return init_source(ref, Path(folder).parent).resolve() if ref else None


def _with_init(study: dict, src: str) -> dict:
    """The study with its init_from as an absolute folder (cavitation.write_vof reads the source's inlet pressure)."""
    s = dict(study.get("solve") or {})
    if (s.get("transient") or {}).get("init_from"):
        s["transient"] = dict(s["transient"], init_from=src)
    else:
        s["init_from"] = src
    return dict(study, solve=s)


def _source_ready(src: Path, folder: Path, t_job: float, timeout: float, warns: list) -> bool:
    """Wait for a source study of the same request (it runs before this one: a SLURM dependency, or this server's
    worker queue) and say whether it left fields to start from; a failed or missing one is warned about and the run
    starts from the uniform fields."""
    from .transient import source_times, wait_for
    src = Path(src)
    if not source_times(src):
        left = max(60.0, timeout - (time.time() - t_job) - 600)
        res = wait_for(src, left, Path(folder) / "cancel") if src.resolve().parent == Path(folder).resolve().parent else None
        if res is not None and not res.get("ok"):
            warns.append(f"init_from: {src.name} did not finish ({res.get('why') or res.get('state')}): this run starts "
                         "from the uniform fields")
            return False
    if not source_times(src):
        warns.append(f"init_from: {src} has no fields to start from: this run starts from the uniform fields")
        return False
    return True


def _init_steady(case: Path, study: dict, plan: dict, src: Path, folder: Path, t_job: float, timeout: float,
                 warns: list) -> dict | None:
    """solve.init_from on a steady run (MRF, cavitation): the source's fields in 0/ before the solve. Cavitation
    runs then start from the source's inlet pressure and at their full flow (cavitation.restart_tables)."""
    from . import foam
    from .transient import init_ref, map_from, map_timeout
    if not _source_ready(src, folder, t_job, timeout, warns):
        return {"from": str(src), "used": False}
    fm = foam.find_foam()
    try:
        notes, info = map_from(case, src, init_ref(study)[1],
                               lambda cmd, log: foam._step(fm, cmd, log, case, map_timeout()))
    except Exception as exc:  # noqa: BLE001
        warns.append(f"init_from: could not take the fields of {src} ({type(exc).__name__}: {exc}): this run starts "
                     "from the uniform fields")
        return {"from": str(src), "used": False}
    warns += notes
    if plan.get("vof"):
        from .cavitation import restart_tables
        warns += restart_tables(case, plan, src)
    return {"from": str(src), "used": True, **info}


def _init_euler(case: Path, study: dict, src: Path, folder: Path, t_job: float, timeout: float,
                warns: list) -> dict:
    """solve.init_from on a two-fluid run: the source's (single-phase) velocity and turbulence as both phases' start
    (twophase.init_from_single)."""
    from . import foam
    from .transient import init_ref, map_timeout
    from .twophase import init_from_single
    if not _source_ready(src, folder, t_job, timeout, warns):
        return {"from": str(src), "used": False}
    fm = foam.find_foam()
    try:
        notes, info = init_from_single(case, src, init_ref(study)[1],
                                       lambda cmd, log: foam._step(fm, cmd, log, case, map_timeout()))
    except Exception as exc:  # noqa: BLE001
        warns.append(f"init_from: could not take the fields of {src} ({type(exc).__name__}: {exc}): this run starts "
                     "from the uniform fields")
        return {"from": str(src), "used": False}
    warns += notes
    return {"from": str(src), "used": True, **info}


def _cpu_note(summary: dict | None, out: dict) -> None:
    """Other processes on this job's CPUs: execution.cpu_sharing and a warning."""
    if not summary:
        return
    from .cpushare import warning
    out.setdefault("execution", {})["cpu_sharing"] = summary
    out.setdefault("warnings", []).append(warning(summary))


_KEEP = object()


def _average_errors(av) -> list[str]:
    from .format import AVERAGE_KEYS, _num
    if isinstance(av, bool):
        return []
    if not isinstance(av, dict) or set(av) - AVERAGE_KEYS:
        return [f"average: true, false or {{{', '.join(sorted(AVERAGE_KEYS))}}}"]
    errs = []
    if "window" in av and (not _num(av["window"]) or not 0 < av["window"] <= 0.9):
        errs.append("average.window: fraction of the iterations at the end of the run (0 < w <= 0.9)")
    if "min_iterations" in av and (not isinstance(av["min_iterations"], int) or av["min_iterations"] < 20):
        errs.append("average.min_iterations: integer >= 20")
    for k in ("drift", "scatter", "stderr"):
        if k in av and (not _num(av[k]) or not 0 < av[k] < 1):
            errs.append(f"average.{k}: relative tolerance between 0 and 1")
    sw = av.get("snapshot_windows")
    if sw is not None and not (isinstance(sw, list) and all(
            isinstance(w, list) and len(w) == 2 and all(isinstance(v, int) and v >= 1 for v in w) and w[0] < w[1]
            for w in sw)):
        errs.append("average.snapshot_windows: [[first, last], ...] iterations: the regions' swirl (mean, standard "
                    "error) over each of these windows too (results.swirl_windows), e.g. to compare with a shorter run")
    if "keep_snapshots" in av and not isinstance(av["keep_snapshots"], bool):
        errs.append("average.keep_snapshots: true keeps the window's U snapshots in the case (a later field "
                    "sensitivity, e.g. bubble tracking against the window mean)")
    if "until" in av and (not _num(av["until"]) or av["until"] <= 0):
        errs.append("average.until: the iteration the window ends at (a run's earlier stretch, e.g. to compare with a "
                    "shorter run: window is then a fraction of the iterations up to it)")
    return errs


def reprocess_study(folder: Path, name: str, onset=_KEEP, average=_KEEP, sections=_KEEP) -> dict:
    """The results of a finished study again, from its case (the last time directory; transient: the mean fields)
    or its saved state, with the current post-processing and averaging, without solving. The old result is kept
    as <name>.json.<its version>.bak; the new one records reprocessed: {by, at, from, changes}."""
    from datetime import datetime

    from .post import check_expect, results
    from .render import load_state
    folder = Path(folder)
    f = folder / f"{name}.json"
    if not f.is_file():
        return {"name": name, "ok": False, "why": "no result yet (still running, or never started)"}
    old = json.loads(f.read_text())
    if not old.get("ok") or "results" not in old:
        return {"name": name, "ok": False, "why": "not a finished study with results"}
    from .twophase import PLAN_FILE
    if (folder / PLAN_FILE).is_file():           # a two-phase run: its monitors read again (twophase.reprocess)
        from datetime import datetime as _dt

        from .twophase import reprocess as _tp_reprocess
        try:
            meta = json.loads((folder.parent / "request.json").read_text())
            study_ = (meta.get("studies") or {})[name]
        except (OSError, ValueError, KeyError):
            return {"name": name, "ok": False, "why": "the request's study is not readable (request.json)"}
        new = _tp_reprocess(folder, study_, old)
        new["reprocessed"] = {"by": __version__, "at": _dt.now().isoformat(timespec="seconds"), "from": "the monitors"}
        (folder / f"{name}.json.{old.get('translator', 'old')}.bak").write_text(json.dumps(old, default=float))
        return _save(new, folder, name)
    if not (folder / "state.npz").is_file():
        return {"name": name, "ok": False, "why": "no saved mesh (state.npz)"}
    mesh, plan, fields, study = load_state(folder)
    if not study:
        return {"name": name, "ok": False, "why": "the saved state does not hold the study"}
    if average is not _KEEP:
        # other averaging settings (a longer window) from the saved monitor histories, without solving: the seven
        # S50 variants on spark1 (2026.11.13) ran 4000 iterations with the default 25 % window
        if ((study.get("solve") or {}).get("transient")):
            return {"name": name, "ok": False, "why": "average: steady runs only (a transient run's averages over any "
                                                      "window: study_status(request, window=[t0, t1]))"}
        bad = _average_errors(average)
        if bad:
            return {"name": name, "ok": False, "why": "invalid average", "errors": bad}
        study = dict(study, solve=dict(study.get("solve") or {}, average=average))
        from .average import settings as _avg_settings
        cfg = _avg_settings(study, plan)
        if cfg is not None and plan.get("monitors"):
            plan["monitors"]["settings"] = cfg
    if sections is not _KEEP:
        # flows through internal surfaces (sections.py) on finished runs: the S50 air sweep's wear-plate holes
        study = dict(study)
        if sections in (None, False, []):
            study.pop("sections", None)
        else:
            study["sections"] = sections
            from .sections import errors as _se
            bad = _se(study)
            if bad:
                return {"name": name, "ok": False, "why": "invalid sections", "errors": bad}
    replaced = onset is not _KEEP or average is not _KEEP or sections is not _KEEP
    if onset is not _KEEP:
        # a changed onset block (regions, thresholds, c): screened again without solving (S50 impeller variants,
        # 2026.11.13: a wrong hole_jets box, new robust statistics). The saved state keeps the new block
        study = dict(study)
        if onset in (None, False):
            study.pop("onset", None)
        else:
            study["onset"] = onset
            from .onset import errors as _oe
            bad = _oe(study)
            if bad:
                return {"name": name, "ok": False, "why": "invalid onset", "errors": bad}
    case = folder / "case"
    transient = bool((old.get("solve") or {}).get("transient"))
    source = "the saved state"
    from_case = False
    old_scalars = set((fields.get("scalars") or {}))
    if old.get("solver") != "ref" and case.is_dir():
        from .foam import read_fields
        try:
            fields = read_fields(case, mesh, plan, mean=transient, internal_flux=bool(study.get("sections")))
            source = "the case" + (" (mean fields)" if fields.get("averaged") else "")
            from_case = True
        except Exception as exc:  # noqa: BLE001
            source = f"the saved state (the case could not be read: {exc})"
    upgraded = upgrade_plan(plan, study)
    res, w = results(study, mesh, plan, fields)
    if from_case and plan.get("swirl_snap") and not transient:
        from .swirl import attach_window
        attach_window(case, study, plan, res, cleanup=False)
    if transient:
        from .transient import pressure_statistics
        ps = pressure_statistics(study, mesh, plan, fields)
        if ps:
            res["pressure_statistics"] = ps
    w = list(w) + _onset_into(study, mesh, plan, fields, res)
    if plan.get("vof"):
        if fields.get("alpha") is not None:
            from .cavitation import results as _cav
            res["cavitation"], w3 = _cav(study, mesh, plan, fields, res)
            w = list(w) + w3
        elif (old.get("results") or {}).get("cavitation"):
            res["cavitation"] = old["results"]["cavitation"]
    w = list(w) + _sections_into(study, mesh, plan, fields, res)
    if not res.get("sections") and (old.get("results") or {}).get("sections") and sections is _KEEP:
        res["sections"] = old["results"]["sections"]
    if transient:                       # free_flow from the case's monitors and probes again (it was dropped before)
        ff = None
        if old.get("solver") != "ref" and case.is_dir():
            tf = folder / "transient.json"
            tstate = json.loads(tf.read_text()) if tf.is_file() else {}
            w = list(w)
            ff = _free_flow_report(case, study, plan, folder, tstate, w)
        if ff:
            res["free_flow"] = ff
        elif (old.get("results") or {}).get("free_flow"):
            res["free_flow"] = old["results"]["free_flow"]
    out = dict(old)
    solve = dict(old.get("solve") or {})
    if old.get("solver") != "ref" and plan.get("monitors") and case.is_dir():
        from .average import average_results
        try:
            avg, w2 = average_results(case, plan, res)
        except Exception as exc:  # noqa: BLE001
            avg, w2 = None, [f"averaging failed ({type(exc).__name__}: {exc}); final-iteration values kept"]
        w += w2
        if avg:
            res["averaged"] = avg
            solve["settled"] = bool(avg.get("settled"))
    if transient:
        for k in ("momentum_balance", "angular_momentum_balance"):
            if k in res.get("checks", {}):
                res["checks"][k]["note"] = ("from the time-averaged fields: the Reynolds stresses and the time "
                                            "derivative are not in it, so it is not judged")
    out["solve"] = solve
    out["results"] = res
    if study.get("expect"):
        out["expect"] = check_expect(res, study["expect"])
        out["passed"] = all(e["passed"] for e in out["expect"])
    kept = [x for x in old.get("warnings", []) if not x.startswith("averaging")]
    out["warnings"] = kept + [x for x in w if x not in kept]
    out.pop("unreliable_because", None)
    out["reliable"], why = _verdict(out, res)
    if why:
        out["unreliable_because"] = why
    oc, nc = old["results"].get("coefficients") or {}, res.get("coefficients") or {}
    changes = {k: [oc.get(k), nc.get(k)] for k in ("cd", "cl", "cm") if oc.get(k) != nc.get(k)}
    for k in ("part", "all_walls"):
        a_, b_ = (old["results"].get("forces") or {}).get(k), (res.get("forces") or {}).get(k)
        if a_ and b_ and any(a_.get(c) != b_.get(c) for c in ("fx", "fy", "fz")):
            changes[f"forces.{k}"] = [[a_.get(c) for c in ("fx", "fy", "fz")], [b_.get(c) for c in ("fx", "fy", "fz")]]
    for zn, z in (res.get("rotating") or {}).items():
        oz = (old["results"].get("rotating") or {}).get(zn) or {}
        for k in ("torque_Nm", "power_W"):
            if oz.get(k) != z.get(k):
                changes[f"rotating.{zn}.{k}"] = [oz.get(k), z.get(k)]
    for k in ("head_m", "power_W", "efficiency"):
        a_, b_ = (old["results"].get("pump") or {}).get(k), (res.get("pump") or {}).get(k)
        if a_ != b_:
            changes[f"pump.{k}"] = [a_, b_]
    if upgraded:
        changes["plan"] = upgraded
    out["reprocessed"] = {"by": __version__, "at": datetime.now().isoformat(timespec="seconds"),
                          "from": old.get("reprocessed", {}).get("by") or old.get("translator"), "fields": source,
                          "changes": changes}
    bak = folder / f"{name}.json.{old.get('translator', 'old')}.bak"
    if not bak.exists():
        bak.write_text(f.read_text())
    # the saved state from the fields just read, so render_images has what this version reads from a case (k, nut,
    # p_rms, p_below_* since 2026.11.12.4: run_20261108_s50_rc_open_s1's render_images field k gave KeyError 'k'
    # after reprocess, which read the case but kept the old state)
    added = []
    if onset is not _KEEP:
        out["reprocessed"]["onset"] = "replaced by the one given" if study.get("onset") else "removed"
        if not study.get("onset"):
            out["results"].pop("onset", None)
    if average is not _KEEP:
        out["reprocessed"]["average"] = (plan.get("monitors") or {}).get("settings") or average
    if sections is not _KEEP:
        out["reprocessed"]["sections"] = "replaced by the ones given" if study.get("sections") else "removed"
        if not study.get("sections"):
            out["results"].pop("sections", None)
    if from_case or replaced:
        from .render import save_state
        added = sorted(set(fields.get("scalars") or {}) - old_scalars)
        save_state(folder, mesh, plan, fields, study)
        out["reprocessed"]["state"] = {"saved": True, **({"fields_added": added} if added else {})}
    _save(out, folder, name)
    return {"name": name, "ok": True, "reliable": out["reliable"], "fields": source, "changes": changes,
            "backup": str(bak), **({"state_fields_added": added} if added else {})}


def execution_record(procs_requested: int, procs_used: int | None = None, launch: str | None = None,
                     binding: str = "default") -> dict:
    """The run record of llm-translators' docs/EXECUTION.md: where the study ran and on what."""
    from .foam import PLACEMENT, confined, hwthreads, physical_cores
    job = os.environ.get("SLURM_JOB_ID")
    mpi = None
    if launch:
        mpi = {"launch": launch, "binding": binding, "cores": physical_cores(), "hwthreads": hwthreads(),
               **({"confined": confined()} if job else {})}
        pl = PLACEMENT.get("log.foamRun")
        if pl:
            mpi["placement"] = pl
    return {"executor": "slurm" if job else os.environ.get("CFDT_EXECUTION", "local"), "slurm_job": job,
            "procs_requested": int(procs_requested), "procs_used": procs_used, "mpi": mpi}


def run_pace(case: Path, mesh, procs: int | None) -> dict | None:
    """solve.throughput: this job's solver pace (transient.throughput from log.foamRun: s per step or iteration,
    cell-steps per second in total and per rank) and the other jobs on its node as it ended (node_jobs): a slow run
    beside others shows why."""
    from .transient import throughput
    try:
        tp = throughput((Path(case) / "log.foamRun").read_text(errors="replace"), getattr(mesh, "ncells", None),
                        procs)
    except OSError:
        tp = None
    if tp and os.environ.get("SLURM_JOB_ID"):
        try:
            from .executor import node_jobs
            nj = node_jobs()
        except Exception:  # noqa: BLE001
            nj = None
        if nj is not None:
            tp["node_jobs_at_end"] = nj
    return tp


def placement_notes(execution: dict | None) -> list[str]:
    """Warnings about where the solver's ranks ran (execution.mpi.placement): ranks sharing a physical core, or an
    unconfined SLURM job whose ranks could not be pinned."""
    mpi = (execution or {}).get("mpi") or {}
    pl = mpi.get("placement") or {}
    out = []
    if pl.get("ranks_sharing_a_core"):
        out.append(f"{pl['ranks_sharing_a_core']} of the solver's {pl['ranks']} MPI ranks shared a physical core with "
                   f"another rank ({pl['cores_used']} cores for {pl['ranks']} ranks, {pl['basis']}): each runs at "
                   "about half speed. Give the job whole cores (fewer ranks, or SLURM --ntasks-per-core=1), see "
                   "execution.mpi.placement")
    if mpi.get("confined") is False and (mpi.get("binding") or "default") == "default":
        out.append("this SLURM job was not held to its own CPUs (no cgroup cpuset), so its ranks were not pinned to "
                   "cores and other jobs' ranks may run on the same cores: ask the admin for "
                   "TaskPlugin=task/cgroup,task/affinity with ConstrainCores=yes")
    return out


def velocity_scaled(residuals: dict, fields: dict) -> dict:
    """OpenFOAM normalises each velocity component's residual by that component's own variation; for a small
    component (heated channel: |Uy| <= 1e-6 m/s against 7.5e-4, residual stuck at 7e-3) that is round-off.
    Relative to the flow, the residual is smaller by mean|U_i| / mean|U|; other fields are left as they are."""
    Uc = np.asarray(fields.get("U", []), float)
    if not Uc.size:
        return dict(residuals)
    umean = float(np.linalg.norm(Uc, axis=1).mean())
    out = dict(residuals)
    for k, c in enumerate("xyz"):
        f = f"U{c}"
        if f in out and umean > 0:      # mean, like OpenFOAM's normalisation (a sum over the cells)
            out[f] = residuals[f] * min(1.0, float(np.abs(Uc[:, k]).mean()) / umean)
    return out


def zero_fields(fields: dict, plan: dict) -> list[str]:
    """Solved fields that are zero (velocity components, within 1e-4 of the peak speed) or uniform (pressure,
    enthalpy, within 1e-6 of their scale) everywhere. Their normalised residuals are round-off over a near-zero
    normalisation and never meet the target (exact solutions such as Couette flow: Uy = 0 and p = 0; isothermal
    energy runs: h)."""
    Uc = np.asarray(fields["U"], float)
    if not Uc.size:
        return []
    umax = float(np.abs(Uc).max())
    # a velocity component below 1e-4 of the peak speed cannot affect the results; its normalised residual can
    # stall far above the target (heated channel on mochi: Uy residual 7e-3 while Nu was within 1.5 %)
    out = [f"U{c}" for k, c in enumerate("xyz") if float(np.abs(Uc[:, k]).max()) <= 1e-4 * umax]
    en = plan.get("energy")
    rho = en["rho"] if en else 1.0                      # incompressible p is kinematic
    pc = np.asarray(fields["p"], float)
    if pc.size and float(np.ptp(pc)) <= 1e-6 * max(0.5 * rho * umax ** 2, 1e-300):
        out += ["p", "p_rgh"]
    T = fields.get("T")
    # no heat put in and low Mach (case.py): T varies only by the kinetic energy, up to u^2 / (2 cp)
    dT = 1e-6 * en["T_op"] + (umax ** 2 / en["cp"] if en and en.get("isothermal") else 0.0) if en else 0.0
    if en and T is not None and float(np.ptp(np.asarray(T, float))) <= dT:
        out.append("h")
    for n, sf in (fields.get("scalars") or {}).items():    # a tracer that is uniform (one value at every inlet)
        c = np.asarray(sf["internal"], float)
        if c.size and float(np.ptp(c)) <= 1e-6 * max(float(np.abs(c).max()), 1e-300):
            out.append(n)
    return out


def _free_flow_report(case: Path, study: dict, plan: dict, folder: Path, tstate: dict, warns: list) -> dict | None:
    """results.free_flow (solve.transient.free_flow); otherwise, for a transient pump run whose inlet holds the flow, a
    note that its pressure pulsation lands on the suction side."""
    from .freeflow import report, settings
    from .transient import sliding_zone
    cfg = settings(study, plan, folder)
    if cfg is None:
        holds = any(b.get("kind") == "inlet" and ({"flow_rate", "velocity", "mass_flow"} & set(b))
                    for b in study.get("bcs") or [])
        if holds and sliding_zone(study):
            warns.append("the inlet holds the flow: the pressure pulsation lands on the suction side (S50: the head "
                         "swung 11-21 m and the eye pressure +-48 kPa with the flow held, +-19 kPa with the inlet's "
                         "total pressure held, the means unchanged). For pressure pulsations use "
                         "solve.transient.free_flow")
        return None
    try:
        block, w = report(case, plan, cfg, tstate, study)
    except Exception as exc:  # noqa: BLE001 (a report must never fail a finished run)
        warns.append(f"free_flow: no report ({type(exc).__name__}: {exc})")
        return None
    warns += w
    return block


def _sections_into(study: dict, mesh, plan: dict, fields: dict, res: dict) -> list:
    """results.sections: flows (liquid and gas apart) through the study's internal surfaces (sections.py)."""
    if not study.get("sections"):
        return []
    from .sections import results as _sec
    try:
        r, w = _sec(study, mesh, plan, fields)
    except Exception as exc:  # noqa: BLE001
        return [f"sections: not computed ({type(exc).__name__}: {exc})"]
    if r:
        res["sections"] = r
    return w


def _onset_into(study: dict, mesh, plan: dict, fields: dict, res: dict) -> list:
    """study.onset: results.onset and the p_eff field (images, render_images); its warnings."""
    if not study.get("onset"):
        return []
    from .onset import evaluate
    try:
        ob, p_eff, w = evaluate(study, mesh, plan, fields, res)
    except Exception as exc:  # noqa: BLE001 (a screen must never fail a finished run)
        return [f"onset: not evaluated ({type(exc).__name__}: {exc})"]
    if ob:
        res["onset"] = ob
        fields.setdefault("scalars", {})["p_eff"] = {"internal": p_eff, "patches": {}}
    return w


def _verdict(out: dict, res: dict) -> tuple[bool, list]:
    """Whether the numbers may be reported as results: converged (residuals) or settled (the monitored
    quantities neither drift nor scatter over the averaging window), mass and momentum balanced."""
    why = []
    sv = out.get("solve", {})
    if sv.get("transient"):
        av = res.get("averaged", {})
        if not sv.get("settled"):
            why.append("the time averages have not converged "
                       f"({'; '.join(av.get('why', [])) or 'no averaged history: see results.averaged'})")
        ts = sv.get("time_step") or {}
        tol = max(sv.get("end_time", 0) * 1e-6, 0.5 * float(ts.get("dt") or 0) if ts.get("fixed") else 0.0)
        if sv.get("reached_time") is not None and sv["reached_time"] < sv.get("end_time", 0) - tol:
            why.append(f"the run stopped at t = {sv['reached_time']} s of {sv['end_time']} s")
        ch = res.get("checks", {})
        if ch.get("mass_balance", {}).get("error", 0) > 1e-3:
            why.append(f"mass balance off by {ch['mass_balance']['error']:.2%}")
        if ch.get("wall_flux", {}).get("fraction_of_inflow", 0) > 0.02:
            why.append(f"{ch['wall_flux']['fraction_of_inflow']:.1%} of the inflow passes through walls (see warnings)")
        sls = sv.get("sliding") or {}
        from .sliding import BALANCE_UNRELIABLE, NCC_UNDER_INVESTIGATION
        if sls and NCC_UNDER_INVESTIGATION:
            why.append(NCC_UNDER_INVESTIGATION)
        if (sls.get("interface_balance") or {}).get("error", 0) > BALANCE_UNRELIABLE:
            why.append(f"the flux through the sliding interface does not balance "
                       f"({sls['interface_balance']['error']:.2%} of the through-flow)")
        thin = (sls.get("interface_cells") or {}).get("thin_wall_cells") or {}
        if thin.get("unreliable"):
            why.append(f"snapped cells at walls next to the sliding interface, down to {thin['worst_fraction']:g} of "
                       "its cells' thickness: a wall feature lies within two cells of it (thin_wall_cells)")
        if why:
            why.append("do not report these numbers as results: raise solve.transient.end_time (a longer average), "
                       "or check the flow with images")
        return not why, why
    if not sv.get("converged") and not sv.get("settled"):
        if "settled" in sv:
            av = res.get("averaged", {})
            why.append("the solver did not converge (see solve.residuals) and the monitored quantities have not "
                       f"settled ({'; '.join(av.get('why', [])) or 'see results.averaged'})")
        else:
            why.append("the solver did not converge (see solve.residuals)")
    ch = res.get("checks", {})
    if ch.get("mass_balance", {}).get("error", 0) > 1e-3:
        why.append(f"mass balance off by {ch['mass_balance']['error']:.2%}")
    if ch.get("wall_flux", {}).get("fraction_of_inflow", 0) > 0.02:
        why.append(f"{ch['wall_flux']['fraction_of_inflow']:.1%} of the inflow passes through walls (see warnings)")
    if ch.get("gas_balance", {}).get("error", 0) > 0.05:
        gb = ch["gas_balance"]
        why.append(f"air not conserved: {gb['in_kg_s']:.3g} kg/s in, {gb['out_kg_s']:.3g} kg/s out "
                   f"({gb['error']:.0%})")
    if ch.get("alpha_bounds") and not ch["alpha_bounds"].get("ok", True):
        why.append(f"the liquid fraction left [0, 1] ({ch['alpha_bounds']['min']} .. {ch['alpha_bounds']['max']})")
    mb = ch.get("momentum_balance", {})
    if "note" not in mb and mb.get("error", 0) > 0.03:
        why.append(f"momentum balance off by {mb['error']:.2%}")
    eb = ch.get("energy_balance", {})
    if "note" not in eb and eb.get("error", 0) > 0.02:
        why.append(f"energy balance off by {ch['energy_balance']['error']:.2%}")
    for n, sb in (ch.get("scalar_balance") or {}).items():
        if sb.get("error", 0) > 1e-2:
            why.append(f"tracer {n}: balance off by {sb['error']:.2%}")
    if ch.get("age_balance", {}).get("error", 0) > 1e-2:
        why.append(f"age: balance off by {ch['age_balance']['error']:.2%}")
    if why:
        why.append("do not report these numbers as results: rerun with more solve.iterations, lower solve.relax "
                   "(e.g. 0.5) or a better mesh, and check that the quantities of interest stop changing")
    return not why, why


def _archive(case: Path, path: Path) -> str | None:
    try:
        with tarfile.open(path, "w:gz") as tf:
            for p in sorted(case.iterdir()):
                if not p.name.startswith("processor"):
                    tf.add(p, arcname=f"case/{p.name}")
        return str(path)
    except OSError:
        return None


def _prepare_transient(study: dict, folder: Path):
    """prepare(), once: a later SLURM job of the same transient study reloads the mesh, patches and plan instead
    of meshing and writing the case again. Returns (..., state) with state from <folder>/transient.json."""
    import pickle
    sf, pf = folder / "transient.json", folder / "prepared.pkl"
    state = json.loads(sf.read_text()) if sf.is_file() else {}
    if state.get("prepared") and pf.is_file():
        with open(pf, "rb") as f:
            mesh, patches, selection, plan, warns = pickle.load(f)
        return mesh, patches, selection, plan, list(warns), state
    tr = (study.get("solve") or {}).get("transient") or {}
    if tr.get("continue"):
        return _continue_transient(study, folder)
    mesh, patches, selection, plan, warns = prepare(study, folder)
    with open(pf, "wb") as f:
        pickle.dump((mesh, patches, selection, plan, warns), f)
    state = {"prepared": True, "segments": 0, "init_done": False, "started": False, "time_steps": 0}
    sf.write_text(json.dumps(state))
    return mesh, patches, selection, plan, warns, state


def _continue_transient(study: dict, folder: Path):
    """solve.transient.continue: a finished transient run, carried on to a later end_time in a new study folder.
    Its prepared mesh and plan, the case (latest time only, decomposed or not) and the monitors' history are copied;
    the averages go on, or start again from average_from when that is later than the old run's."""
    import pickle

    from .transient import continue_problems, copy_case, restart_averages, settings, source_folder
    bad = continue_problems(study)
    if bad:
        raise ValueError(bad[0])
    tr = study["solve"]["transient"]
    src = source_folder(tr["continue"])
    with open(src / "prepared.pkl", "rb") as f:
        mesh, patches, selection, plan, warns = pickle.load(f)
    old = json.loads((src / "transient.json").read_text())
    folder.mkdir(parents=True, exist_ok=True)
    t = copy_case(src / "case", folder / "case")
    old_from = float((plan.get("transient") or {}).get("average_from", 0.0))
    new = settings(study, mesh)
    if "average_from" not in tr:
        new["average_from"] = old_from
    new["init"] = 0
    plan["transient"] = new
    notes = [f"continued from {src} at t = {t:g} s"]
    if float(tr["end_time"]) <= t * (1 + 1e-6):
        new["end_time"] = max(float(new["end_time"]), t)
        notes.append(f"finish only: {src.name} is already written at end_time ({t:g} s), so nothing is solved again; "
                     "the fields, averages, results and pictures are made from it")
    if new["average_from"] > old_from * (1 + 1e-9) and new["average_from"] > 0:
        restart_averages(folder / "case")
        notes.append(f"time averages start again at {new['average_from']:g} s")
    _write_tr(folder / "case", study, plan, esi_ready=bool(plan.get("sliding", {}).get("backend") == "esi"))
    state = {"prepared": True, "segments": 0, "init_done": True, "started": True,
             "time_steps": int(old.get("time_steps", 0)), "init_iterations": old.get("init_iterations"),
             "continued_from": str(src), "continued_at": t, "sliding_done": bool(plan.get("sliding"))}
    with open(folder / "prepared.pkl", "wb") as f:
        pickle.dump((mesh, patches, selection, plan, list(warns) + notes), f)
    (folder / "transient.json").write_text(json.dumps(state))
    return mesh, patches, selection, plan, list(warns) + notes, state


def _write_tr(case: Path, study: dict, plan: dict, esi_ready: bool = False) -> list:
    """The transient run's system files: OpenFOAM 14's, or (solve.backend 'esi', once the case is the ESI sliding
    case) ESI's. Returns notes."""
    if esi_ready and plan.get("backend") == "esi":
        from .esi import write_transient as _esi_write
        return _esi_write(case, study, plan)
    from .transient import write_transient
    write_transient(case, study, plan)
    return []


def _solve_transient(case: Path, study: dict, plan: dict, timeout: float, procs: int, folder: Path, state: dict,
                     t_job: float, warns: list, mesh=None) -> dict:
    """The steady start (once), then the transient run up to this job's time budget. When end_time is not reached
    and this is a SLURM job, the next job is submitted (after this one) and {'continued': True, ...} returned."""
    from . import foam
    from .transient import after_init, write_transient
    tr = plan["transient"]
    sf = folder / "transient.json"
    esi = plan.get("backend") == "esi"
    bk = {"backend": "esi"} if esi else {}           # foam.run's backend (OpenFOAM 14 when not given)
    if esi:
        from .esi import require
        require()                                   # before any time is spent: the ESI environment must be there

    def save():
        sf.write_text(json.dumps(state))
    margin = min(900.0, max(60.0, 0.1 * timeout))
    job = os.environ.get("SLURM_JOB_ID")
    from .transient import latest_time as _latest
    t_begin = _latest(case) if state.get("started") else None      # where this job starts from (the last time written)
    if job:                                              # when this job stops itself (diverge-free): job_ends
        prev_end = previous_job_end(folder, state, case)
        if prev_end:
            state.setdefault("jobs", []).append(prev_end)
            warns.append(f"job {prev_end['job']} (segment {prev_end.get('segment')}) ended without finishing its part: "
                         f"{prev_end['why']}")
        state["job"] = {"id": job, "segment": int(state.get("segments", 0)) + 1, "started": round(t_job, 1),
                        "stops_at": round(t_job + timeout - margin, 1), "limit_at": round(t_job + timeout, 1),
                        "records": True, **({"t_start": t_begin} if t_begin is not None else {})}
        try:                                             # the other jobs on the node as this one starts
            from .executor import node_jobs
            nj = node_jobs()
        except Exception:  # noqa: BLE001
            nj = None
        if nj is not None:
            state["job"]["node_jobs_at_start"] = {"cpus": nj["cpus"], "jobs": [j["job"] for j in nj["jobs"]]}
        save()
        _chain_next(folder, study, tr, state, timeout, warns)
        save()
    if state.get("correct_mesh_phi") is False:          # switched off by an earlier job of this run
        tr["correct_mesh_phi"] = False
    if tr["init"] and not state.get("init_done"):
        info0 = foam.run(case, timeout, procs)
        state["init_iterations"] = info0["log"]["iterations"]
        after_init(case)
        write_transient(case, study, plan)
        state.update(init_done=True, started=True)
        save()
        resume = True
    else:
        resume = bool(state.get("started"))
        state["started"] = True
        save()
    if tr.get("init_from") and not state.get("mapped") and not state.get("init_done"):
        # init_from: an earlier run's fields on this mesh instead of a uniform start (a variant that differs near one
        # wheel needs less start-up time)
        # once per run: transient.json's 'mapped' keeps later SLURM jobs from mapping again
        from .transient import map_from, map_timeout
        fm = foam.find_foam()
        notes = []
        if _source_ready(Path(tr["init_from"]), folder, t_job, timeout, notes):
            notes += map_from(case, tr["init_from"], tr.get("init_fields", "last"),
                              lambda cmd, log: foam._step(fm, cmd, log, case, map_timeout()))[0]
        state.update(mapped=True, init_notes=notes)
        save()
        warns += notes
    elif state.get("init_notes"):
        warns += [n for n in state["init_notes"] if n not in warns]
    if plan.get("sliding") and not state.get("sliding_done"):
        # the zone's cells start turning: the mesh is split at its cylinder and coupled non-conformally (sliding.py),
        # or (solve.backend 'esi') by a cyclicAMI pair in ESI OpenFOAM (esi.py)
        fm = foam.find_foam()
        if not (case / "log.checkMesh").exists():            # the conformal mesh, before it is split
            foam._step(fm, "checkMesh", "log.checkMesh", case, 900, raise_on_error=False)
        if esi:
            from .esi import require, to_sliding as esi_to_sliding
            em = require()
            # ESI's own controlDict and schemes first: its utilities read system/ (OpenFOAM 14's function objects are
            # not ESI's)
            notes = _write_tr(case, study, plan, esi_ready=True)
            notes = esi_to_sliding(case, plan, mesh, lambda cmd, log: foam._step(em, cmd, log, case, 3600), procs,
                                   foam.launch(procs) if procs > 1 else None) + notes
            _write_tr(case, study, plan, esi_ready=True)          # the run's controlDict, with its function objects
        else:
            from .sliding import to_sliding
            notes = to_sliding(case, plan, mesh, lambda cmd, log: foam._step(fm, cmd, log, case, 3600), procs,
                               foam.launch(procs) if procs > 1 else None)
            write_transient(case, study, plan)
        state.update(sliding_done=True, sliding_notes=notes)
        save()
        warns += notes
        resume = True
    elif state.get("sliding_notes"):
        warns += [n for n in state["sliding_notes"] if n not in warns]
    # free_flow: the flow held while the run settles, then the inlet's total pressure (freeflow.py)
    from . import freeflow
    ffc = freeflow.settings(study, plan, folder)
    ffs = state.setdefault("free_flow", {}) if ffc else {}
    if ffc and not ffs.get("switched_at") and not ffs.get("failed"):
        t_start = float(state.get("continued_at") or 0.0)
        if ffc.get("p0_Pa") is not None:
            files = freeflow.switch_inlet(case, ffc["inlet"], ffc["p0_Pa"] / ffc["rho"])
            ffs.update(switched_at=t_start, p0_Pa=ffc["p0_Pa"], p0_from=ffc["p0_from"], files=len(files))
            save()
            warns.append(f"free_flow: the inlet holds the total pressure {ffc['p0_Pa']:.6g} Pa from the start "
                         f"({ffc['p0_from']}); the flow follows it")
        else:
            ffs.setdefault("t_switch", t_start + ffc["hold_s"])
            if ffs["t_switch"] < float(tr["end_time"]) - 1e-12:
                freeflow.set_end_time(case, ffs["t_switch"])          # stop there, switch, go on
            save()
    left = timeout - (time.time() - t_job)
    try:
        info = foam.run(case, max(left, 120.0), procs, resume=resume, deadline=t_job + timeout - margin, **bk)
    except foam.FoamError:
        # S50 on spark2 (2026.11.03): the first mesh motion crashed in OpenFOAM's mesh-flux correction at the
        # interface (fvMeshStitchers::moving::unconformInternalFaceCorrectMeshPhi, free(), exit 139). It is optional
        # (cfd.direct, 'Using NCC': conservation holds without it; it removes pressure noise): once more without it
        if esi or not (plan.get("sliding") and tr.get("correct_mesh_phi", True) and mesh_phi_crash(case)):
            raise
        tr["correct_mesh_phi"] = False
        write_transient(case, study, plan)
        note = ("OpenFOAM crashed in the sliding interface's mesh-flux correction (unconformInternalFaceCorrectMeshPhi, "
                "see log.foamRun.part*): run again with PIMPLE correctMeshPhi off; expect some pressure noise at the "
                "interface. Poor cells there (sliding.interface_cells) are a likely cause: improve them and set "
                "solve.transient.correct_mesh_phi true again")
        warns.append(note)
        state["sliding_notes"] = list(state.get("sliding_notes", [])) + [note]
        state["correct_mesh_phi"] = False
        save()
        left = timeout - (time.time() - t_job)
        info = foam.run(case, max(left, 120.0), procs, resume=True, deadline=t_job + timeout - margin)
    if ffc and ffs.get("t_switch") is not None and not ffs.get("switched_at") and not ffs.get("failed") \
            and info.get("time") is not None and float(info["time"]) >= ffs["t_switch"] - 0.5 * float(tr.get("dt") or 0):
        # the held phase is over: p0 from its last window, the inlet switched, and on to end_time in this job
        t_sw = float(info["time"])
        p0, how = freeflow.p0_from_monitor(case, ffc["inlet"], t_sw - ffc["window_s"], t_sw, ffc["rho"])
        freeflow.set_end_time(case, float(tr["end_time"]))
        if p0 is None:
            ffs["failed"] = how.get("why", "no inlet total pressure")
            warns.append(f"free_flow: the inlet's total pressure could not be read ({ffs['failed']}): the flow stays held")
        else:
            files = freeflow.switch_inlet(case, ffc["inlet"], p0 / ffc["rho"])
            ffs.update(switched_at=t_sw, p0_Pa=float(f"{p0:.6g}"), p0_from=ffc["p0_from"], p0_window=how, files=len(files))
            warns.append(f"free_flow: after {ffc['hold']} with the flow held, the inlet holds the total pressure "
                         f"{p0:.6g} Pa (the mean over the last {ffc['window']}); the flow follows it from t = {t_sw:g} s")
        save()
        state["time_steps"] = int(state.get("time_steps", 0)) + int(info["log"]["iterations"])
        left = timeout - (time.time() - t_job)
        if left > margin + 120.0 and t_sw < float(tr["end_time"]) - 1e-12:
            info = foam.run(case, left, procs, resume=True, deadline=t_job + timeout - margin, **bk)
        else:
            info = dict(info, reached_end=t_sw >= float(tr["end_time"]) - 1e-12, log=dict(info["log"], iterations=0))
    state["time_steps"] = int(state.get("time_steps", 0)) + int(info["log"]["iterations"])
    state["time"] = info.get("time")
    from .transient import courant_stats
    co = courant_stats(case / "log.foamRun")       # this job's segment (the log is renamed when the next one starts)
    if co:
        state.setdefault("courant", []).append({"segment": int(state.get("segments", 0)) + 1, "time": info.get("time"),
                                                **co})
    rec = {"job": job or "local", "segment": int(state.get("segments", 0)) + 1, "t_start": t_begin,
           "t_written": info.get("time"), "t_reached": log_time(case / "log.foamRun"),
           "ended_at": round(time.time(), 1)}
    pace = run_pace(case, mesh, procs)
    if pace:                                   # this job's pace and who it shared the node with
        rec["pace"] = {k: pace[k] for k in ("s_per_step", "cell_steps_per_s") if k in pace}
        if pace.get("node_jobs_at_end") is not None:
            rec["node_jobs_at_end"] = {"cpus": pace["node_jobs_at_end"]["cpus"],
                                       "jobs": [j["job"] for j in pace["node_jobs_at_end"]["jobs"]]}
    if (state.get("job") or {}).get("node_jobs_at_start") is not None and job:
        rec["node_jobs_at_start"] = state["job"]["node_jobs_at_start"]
    if info.get("end_not_written"):
        enw = info["end_not_written"]
        warns.append(f"the solver ran to end_time ({enw['reached']:g} s) but OpenFOAM did not write it: the fields "
                     f"(and their time averages) are those of t = {enw['written']:g} s; the monitors and force "
                     "histories cover the whole run")
    if info.get("reached_end"):
        state.setdefault("jobs", []).append(dict(rec, ended="end_time reached"))
        save()
        return info
    progressed = t_begin is None or (info.get("time") is not None and float(info["time"]) > float(t_begin) * (1 + 1e-9)
                                     + 1e-12)
    state["segments"] = int(state.get("segments", 0)) + 1
    save()
    from .executor import STOP_FILE, hand_over, stop_requested, submit
    if not progressed:
        # nothing written past where this job started: a next job would start from the same time and do the same
        # (the loop of mochi, 2026-12-02): the run stops here with what it has
        state["stopped"] = (f"after job {state['segments']}: it wrote nothing past t = {t_begin:g} s (reached "
                            f"{rec['t_reached']} s in its log)")
        state.setdefault("jobs", []).append(dict(rec, ended="no progress: stopped"))
        save()
        warns.append(f"the run was stopped: job {state['segments']} started at t = {t_begin:g} s and wrote no later time "
                     f"(its log reached {rec['t_reached']} s), so a next job would solve the same stretch again. Results "
                     f"at t = {info.get('time')} s of {tr['end_time']} s; see the case's log.foamRun.part* files")
    elif job and stop_requested(folder):
        # cancel(at='job_end'): this job's results, no next job; the run can go on from them (solve.transient.continue)
        state["stopped"] = f"after job {state['segments']} at t = {info.get('time')} s (cancel at job_end)"
        state.setdefault("jobs", []).append(dict(rec, ended="stopped (cancel at job_end)"))
        save()
        warns.append(f"the run was stopped at the end of job {state['segments']} as asked (cancel at job_end, "
                     f"{STOP_FILE}): results at t = {info.get('time')} s of {tr['end_time']} s; go on with "
                     "solve.transient.continue: '<request>/<study>'")
    elif job and state["segments"] < tr["max_jobs"]:
        state.setdefault("jobs", []).append(dict(rec, ended="time budget: wrote and stopped, next job continues"))
        save()
        nxt = hand_over(folder) or submit(folder.parent, folder.name, study, after=job, segment=state["segments"] + 1)
        if nxt.get("job_id"):
            return {"continued": True, "time": info.get("time"), "end_time": tr["end_time"], "next_job": nxt["job_id"],
                    "segment": state["segments"] + 1}
        warns.append(f"could not submit the next job ({nxt.get('why')}): results at t = {info.get('time')} s")
    else:
        state.setdefault("jobs", []).append(dict(rec, ended="max_jobs reached" if job else "one local run's time"))
        save()
        warns.append(f"the run stopped at t = {info.get('time')} s of {tr['end_time']} s "
                     f"({'max_jobs reached' if job else 'one local run: raise run.timeout_s'}): the averages cover less "
                     "time than asked")
    if procs > 1 and not foam.decomposed(case):
        fm = foam.find_foam()
        foam._step(fm, "reconstructPar -latestTime", "log.reconstructPar", case, 3600)
    return info


def log_time(log: Path) -> float | None:
    """The last simulated time a solver log reached ('Time = ...'), from its end."""
    try:
        with open(log, "rb") as f:
            f.seek(max(0, os.path.getsize(log) - 200000))
            tail = f.read().decode(errors="replace")
    except OSError:
        return None
    ts = re.findall(r"^Time = ([-+0-9.eE]+)s?\s*$", tail, re.M)
    try:
        return float(ts[-1]) if ts else None
    except ValueError:
        return None


def previous_job_end(folder: Path, state: dict, case: Path) -> dict | None:
    """The record of the run's previous SLURM job when it ended without saying how (killed for memory or time,
    cancelled, a node lost): why (from the end of job.log, as the status classifies a job that left the queue), the
    time its log reached and the last time written. None when it recorded its own end, or for runs started before
    2026.12.02.1 (no records)."""
    prev = state.get("job") or {}
    me = os.environ.get("SLURM_JOB_ID")
    if not prev.get("id") or not prev.get("records") or str(prev["id"]) == str(me):
        return None
    if any(str(r.get("job")) == str(prev["id"]) for r in state.get("jobs") or []):
        return None
    from .executor import final_state
    from .transient import latest_time
    from llmt_runtime import jobs as J
    log = Path(folder) / "job.log"
    tail = J.tail(log, 40) if log.is_file() else "(no job.log)"
    try:
        st, why = final_state(None, tail, folder)
    except Exception as exc:  # noqa: BLE001 (a record must never stop the run)
        st, why = "unknown", f"not classified ({type(exc).__name__}: {exc})"
    last = [ln for ln in tail.splitlines() if ln.strip()][-5:]
    return {"job": str(prev["id"]), "segment": prev.get("segment"), "t_start": prev.get("t_start"),
            "t_written": latest_time(case), "t_reached": log_time(Path(case) / "log.foamRun"),
            "ended": f"abnormally: {st}", "why": why, "log_tail": last, "seen_at": round(time.time(), 1)}


def _chain_next(folder: Path, study: dict, tr: dict, state: dict, timeout: float, warns: list) -> None:
    """solve.transient.chain 'together' (the default): the run's next job is submitted as this one starts, so it
    waits behind this job only, not behind the jobs other runs submit meanwhile (executor.presubmit_next). Not when
    this job is the run's last allowed one, when a stop at its end was asked, or when the study's estimate fits in
    this job."""
    from .executor import chain_of, estimate_minutes, presubmit_next, stop_requested
    seg = int(state.get("segments", 0)) + 1
    if chain_of(study) != "together" or seg >= tr["max_jobs"] or stop_requested(folder):
        return
    if seg == 1:
        try:
            est = estimate_minutes(study, "foam")
        except Exception:  # noqa: BLE001
            est = None
        if est is not None and est < 0.8 * timeout / 60:
            return
    try:
        nxt = presubmit_next(folder, study, seg + 1)
    except Exception as exc:  # noqa: BLE001 (the run goes on; its next job is submitted at its end instead)
        nxt, why = None, f"{type(exc).__name__}: {exc}"
    else:
        why = "sbatch refused it"
    if nxt:
        state["job"]["next_job"] = str(nxt["job_id"])
    else:
        warns.append(f"chain 'together': the next job could not be submitted early ({why}); it is submitted at the "
                     "end of this one instead")


def upgrade_plan(plan: dict, study: dict) -> list[str]:
    """A saved plan brought up to the current case writer's rules, for reprocess: walls with their own rotation at a
    zone's axis and speed count in the zone's torque (2026.11.03.5). The torque monitor of such an older run held
    the zone's named walls only (monitor_walls). Returns what changed."""
    from .case import same_speed_walls
    from .format import bc_names
    done = []
    bcs = [(n, b) for n, b in zip(bc_names(study), study.get("bcs") or []) if n in (plan.get("patches") or {})]
    radii = {z.get("name"): z.get("radius") for z in study.get("rotating") or [] if isinstance(z, dict)}
    for zn, zp in (plan.get("zones") or {}).items():
        if "radius_mm" not in zp and radii.get(zn) is not None:
            zp["radius_mm"] = float(radii[zn])
        if "rotating_walls" not in zp:
            continue
        zp.setdefault("monitor_walls", list(zp["rotating_walls"]))
        add = [n for n in same_speed_walls(bcs, zp) if n not in zp["rotating_walls"]]
        if add:
            zp["rotating_walls"] = list(zp["rotating_walls"]) + add
            done.append(f"zone {zn}: {', '.join(add)} (own rotation at the zone's speed) now count in its torque")
    return done


def mesh_phi_crash(case: Path) -> bool:
    """Did foamRun stop in the sliding interface's mesh-flux correction (a crash, not a fatal error)?"""
    try:
        t = (Path(case) / "log.foamRun").read_text(errors="replace")[-60000:]
    except OSError:
        return False
    return "CorrectMeshPhi" in t and any(k in t for k in ("Segmentation", "sigSegv", "free()", "signal 11", "Aborted",
                                                          "exited on signal", "SIGSEGV", "double free"))


def _save(out: dict, folder: Path, name: str) -> dict:
    """Atomically (temporary file, then rename): study_status never reads half a result."""
    from .executor import write_atomic
    write_atomic(folder / f"{name}.json", json.dumps(out, indent=1, default=float))
    return out
