"""Porous-zone reactions as forces on the part (2026.10.28.2): forces.porous, forces.part and the coefficients
with them, cd_walls_only, on_part, feat_loads, the per-step force history (OpenFOAM's porous columns, or a
constant from the fields), and reprocessing a finished study."""
from __future__ import annotations

import json

import numpy as np
import pytest

from cfd_translator import api, bench
from cfd_translator.average import DEFAULTS, _force_series, average_results, monitor_functions
from cfd_translator.post import results
from cfd_translator.render import save_state
from cfd_translator.runner import prepare

UP, RHO, MU, D, F = 0.01, 1000.0, 1e-3, 1e8, 1e3
DP = 0.05 * (MU * D * UP + 0.5 * RHO * F * UP ** 2)      # 52.5 Pa over the 50 mm block
A = 10e-3 * 1e-3                                           # the channel's section, m2


def _setup(tmp_path, **zone):
    """The porous channel benchmark's block, prepared (no solve), with the exact uniform flow and linear pressure
    drop across the block; the study is then called external, so the block alone is 'the part' (no walls)."""
    st = bench._cases()["porous_channel_1d"]["study"] | {
        "porous": [dict({"name": "bed", "region": {"box": [-25, -10, -1, 25, 10, 2]}, "darcy": D, "forchheimer": F}, **zone)]}
    mesh, patches, sel, plan, w = prepare(st, tmp_path)
    g = mesh.geometry()
    x = g["C"][:, 0]
    U = np.tile([UP, 0, 0], (mesh.ncells, 1))
    p = np.where(x < -25, DP, np.where(x > 25, 0.0, DP * (25 - x) / 50)) / RHO          # kinematic
    pat = {}
    for P in mesh.patches:
        f = np.arange(P["start"], P["start"] + P["n"])
        kind = plan["patches"][P["name"]]["kind"]
        pb = {"inlet": np.full(len(f), DP / RHO), "outlet": np.zeros(len(f))}.get(kind, p[mesh.owner[f]])
        pat[P["name"]] = {"U": np.tile([UP, 0, 0], (len(f), 1)), "p": pb, "phi": np.sum(g["Sf"][f] * [UP, 0, 0], axis=-1) * 1e-6,
                          "wss": None, "nut": None}
    ext = dict(st, domain={"kind": "external", "box": [-100, -5, 0, 100, 5, 1]},
               reference={"velocity": UP, "area": 10.0, "length": 50.0})
    return ext, mesh, plan, {"U": U, "p": p, "patches": pat}


def test_the_reaction_is_the_part_drag_and_equals_dp_times_area(tmp_path):
    st, mesh, plan, fields = _setup(tmp_path)
    res, warns = results(st, mesh, plan, fields)
    fp = res["forces"]["porous"]["bed"]
    assert fp["fx"] == pytest.approx(DP * A, rel=1e-9) and fp["on_part"] and abs(fp["fy"]) < 1e-15
    part = res["forces"]["part"]
    assert part["fx"] == pytest.approx(DP * A, rel=1e-9) and part["porous_included"] == ["bed"]
    assert part["walls"]["fx"] == 0                                    # no walls: the block alone
    q = 0.5 * RHO * UP ** 2
    co = res["coefficients"]
    assert co["cd"] == pytest.approx(DP * A / (q * 1e-5), rel=1e-6) and co["cd_walls_only"] == 0
    assert res["porous"]["bed"]["pressure_drop_Pa"] * A == pytest.approx(part["fx"], rel=0.02)   # the prompt's test
    # the momentum balance holds the porous source: in - out = boundary forces + reactions
    mb = res["checks"]["momentum_balance"]
    assert mb["error"] < 1e-6 and mb["porous_reaction_N"][0] == pytest.approx(DP * A)
    assert res["checks"]["porous_on_part"] == {"included": ["bed"], "excluded": []}
    assert res["feat_loads"]["total"][0] == pytest.approx(DP * A)       # no part face to carry it here
    # the reaction two other ways: per frontal area, and from the pressure and momentum through the zone's faces
    pz = res["porous"]["bed"]
    assert pz["frontal_area_m2"] == pytest.approx(A) and pz["pressure_drop_from_force_Pa"] == pytest.approx(DP)
    assert pz["face_balance"]["vs_force"] < 0.01 and pz["face_balance"]["reaction_N"][0] == pytest.approx(DP * A, rel=0.01)
    assert not any("differ" in w for w in warns)


def test_a_pressure_drop_that_does_not_match_the_force_is_flagged(tmp_path):
    st, mesh, plan, fields = _setup(tmp_path)
    flat = dict(fields, p=np.zeros(mesh.ncells),
                patches={n: dict(v, p=np.zeros(len(v["p"]))) for n, v in fields["patches"].items()})
    res, warns = results(st, mesh, plan, flat)
    pz = res["porous"]["bed"]
    assert pz["pressure_drop_Pa"] == 0 and pz["pressure_drop_from_force_Pa"] == pytest.approx(DP)
    assert pz["face_balance"]["vs_force"] == pytest.approx(1, abs=1e-6)
    assert any("'bed'" in w and "differ" in w for w in warns)
    assert res["forces"]["part"]["fx"] == pytest.approx(DP * A)        # the drag keeps the applied force


def test_on_part_false_leaves_it_out_with_a_warning(tmp_path):
    st, mesh, plan, fields = _setup(tmp_path, on_part=False)
    assert plan["porous"]["bed"]["on_part"] is False
    res, warns = results(st, mesh, plan, fields)
    assert "part" not in res["forces"] and res["forces"]["porous"]["bed"]["on_part"] is False
    assert res["checks"]["porous_on_part"]["excluded"] == ["bed"] and any("on_part: false" in w for w in warns)
    # internal flow: reported, never added to the walls
    st_int = dict(st, domain={"kind": "internal"})
    res, _ = results(st_int, mesh, plan | {"porous": {"bed": dict(plan["porous"]["bed"], on_part=True)}}, fields)
    assert res["forces"]["porous"]["bed"]["on_part"] is False and "porous_on_part" not in res["checks"]


def test_validation_of_on_part():
    from cfd_translator.format import validate_study
    st = bench._cases()["porous_channel_1d"]["study"]
    z = st["porous"][0]
    assert validate_study(dict(st, porous=[dict(z, on_part=False)]))["ok"]
    assert "on_part" in " ".join(validate_study(dict(st, porous=[dict(z, on_part="no")]))["errors"])


def test_monitor_asks_openfoam_for_the_porous_force(tmp_path):
    st, mesh, plan, fields = _setup(tmp_path)
    p2 = dict(plan, body_walls=["body"])
    st2 = dict(st, solve={"average": True})
    funcs, mon = monitor_functions(st2, p2, RHO)
    body = next(f for f in funcs if "cfdtF_body" in f)
    assert "porosity        yes;" in body and mon["forces"]["porosity"] is True
    p3 = dict(p2, porous={"bed": dict(plan["porous"]["bed"], on_part=False)})
    funcs, mon = monitor_functions(st2, p3, RHO)
    assert "porosity" not in next(f for f in funcs if "cfdtF_body" in f) and mon["forces"]["porosity"] is False


def _forces_dat(case, rows):
    d = case / "postProcessing" / "cfdtF_body" / "0"
    d.mkdir(parents=True)
    (d / "forces.dat").write_text("# Time forces(pressure viscous porous) moments(pressure viscous porous)\n" +
                                  "\n".join(rows) + "\n")


def test_force_history_with_porous_columns_and_with_a_constant(tmp_path):
    # OpenFOAM 14 with porosity: one file, 18 numbers; the porous part is kinematic (rhoRef 1)
    case = tmp_path / "c1"
    _forces_dat(case, [f"{i} ((1 0 0) (0.5 0 0) (0.002 0 0)) ((0 0 0) (0 0 0) (0 0 0))" for i in range(1, 4)])
    its, Fh = _force_series(case, "cfdtF_body", RHO)
    assert Fh[0] == pytest.approx([1 + 0.5 + 0.002 * RHO, 0, 0])
    # a run whose monitor held the walls only: the porous reaction from the fields is added as a constant
    case = tmp_path / "c2"
    d = case / "postProcessing" / "cfdtF_body" / "0"
    d.mkdir(parents=True)
    n = 2000
    rng = np.random.default_rng(1)
    fx = 1.0 + 1e-4 * rng.standard_normal(n)
    (d / "forces.dat").write_text("# Time forces(pressure viscous) moments(pressure viscous)\n" + "\n".join(
        f"{i + 1} (({fx[i]:.9g} 0 0) (0 0 0)) ((0 0 0) (0 0 0))" for i in range(n)) + "\n")
    q, Aref = 0.5 * RHO * UP ** 2, 1e-5
    res = {"forces": {"part": {"fx": 1.5, "fy": 0, "fz": 0, "porous_included": ["bed"]},
                      "porous": {"bed": {"fx": 0.5, "fy": 0, "fz": 0}}},
           "coefficients": {"cd": 1.5 / (q * Aref), "cl": 0.0, "drag_dir": [1, 0, 0], "lift_dir": [0, 1, 0],
                            "q_Pa": q, "area_m2": Aref, "cd_walls_only": 1.0 / (q * Aref)}}
    plan = {"rho": RHO, "patches": {}, "monitors": {"settings": dict(DEFAULTS), "pressure": {}, "torque": {},
                                                    "forces": {"fo": "cfdtF_body", "patches": ["body"]}}}
    avg, w = average_results(case, plan, res)
    assert avg["quantities"]["cd"]["mean"] == pytest.approx(1.5 / (q * Aref), rel=1e-4)
    assert "constant" in avg["porous_zones"] and res["coefficients"]["cd"] == pytest.approx(1.5 / (q * Aref), rel=1e-4)


def test_reprocess_puts_the_reaction_into_an_old_result(tmp_path, monkeypatch):
    root = tmp_path / "out"
    monkeypatch.setenv("CFDT_OUT", str(root))
    req = root / "run_20261025_000000_abcdef"
    sd = req / "car"
    sd.mkdir(parents=True)
    st, mesh, plan, fields = _setup(tmp_path / "prep")
    save_state(sd, mesh, plan, fields, st)
    (req / "request.json").write_text(json.dumps({"names": ["car", "other"]}))
    old = {"name": "car", "ok": True, "translator": "2026.10.25.6", "solver": "foam",
           "solve": {"converged": True}, "warnings": ["averaging: something old", "kept"],
           "results": {"coefficients": {"cd": 0.0, "cl": 0.0}, "forces": {}}}
    (sd / "car.json").write_text(json.dumps(old))
    r = api.reprocess(str(req))
    car = r["studies"]["car"]
    assert car["ok"] and car["fields"] == "the saved state" and r["studies"]["other"]["ok"] is False
    new = json.loads((sd / "car.json").read_text())
    q = 0.5 * RHO * UP ** 2
    assert new["results"]["coefficients"]["cd"] == pytest.approx(DP * A / (q * 1e-5), rel=1e-6)
    assert new["reprocessed"]["from"] == "2026.10.25.6" and "cd" in new["reprocessed"]["changes"]
    assert new["translator"] == "2026.10.25.6" and "kept" in new["warnings"]
    assert not any(x.startswith("averaging") for x in new["warnings"])
    assert (sd / "car.json.2026.10.25.6.bak").is_file()
    assert "error" in api.reprocess(str(tmp_path))                                  # not a request under CFDT_OUT
    assert "error" in api.reprocess(str(req), ["nope"])


def test_reprocess_saves_the_state_with_k_and_nut_from_the_case(tmp_path, monkeypatch):
    """run_20261108_s50_rc_open_s1: render_images field k gave KeyError 'k' after reprocess; reprocess read the case's
    fields (k, nut since 2026.11.12.4) but kept the old saved state."""
    from cfd_translator import foam
    from cfd_translator.render import load_state
    root = tmp_path / "out"
    monkeypatch.setenv("CFDT_OUT", str(root))
    req = root / "run_20261108_000000_abcdef"
    sd = req / "pump"
    sd.mkdir(parents=True)
    st, mesh, plan, fields = _setup(tmp_path / "prep")
    st = dict(st, model="kOmegaSST")
    save_state(sd, mesh, plan, fields, st)
    (sd / "case").mkdir()
    (req / "request.json").write_text(json.dumps({"names": ["pump"]}))
    (sd / "pump.json").write_text(json.dumps({"name": "pump", "ok": True, "translator": "2026.11.08.1", "solver": "foam",
                                              "solve": {"converged": True}, "results": {"forces": {}}}))
    r = api.render_images(str(sd), [{"name": "k_mid", "slice": {"axis": "z", "at": 5}, "field": "k"}])
    assert r.get("missing_fields") == ["k"] and "reprocess" in r["error"]
    n = mesh.ncells
    with_k = dict(fields, scalars={"k": {"internal": np.full(n, 0.5), "patches": {}},
                                   "nut": {"internal": np.full(n, 1e-5), "patches": {}}})
    monkeypatch.setattr(foam, "read_fields", lambda *a, **k: with_k)
    out = api.reprocess(str(req))["studies"]["pump"]
    assert out["ok"] and out["fields"] == "the case" and out["state_fields_added"] == ["k", "nut"]
    _, _, f2, _ = load_state(sd)
    assert set(f2["scalars"]) == {"k", "nut"} and float(f2["scalars"]["k"]["internal"][0]) == 0.5
    assert json.loads((sd / "pump.json").read_text())["reprocessed"]["state"]["fields_added"] == ["k", "nut"]


def test_reprocess_with_a_new_onset_block(tmp_path, monkeypatch):
    """S50 impeller variants (2026.11.13): a wrong hole_jets box; the seven variants screened again with corrected
    regions and the new robust statistics, without solving."""
    root = tmp_path / "out"
    monkeypatch.setenv("CFDT_OUT", str(root))
    req = root / "run_20261112_000000_onset"
    sd = req / "v"
    sd.mkdir(parents=True)
    st, mesh, plan, fields = _setup(tmp_path / "prep")
    save_state(sd, mesh, plan, fields, st)
    (req / "request.json").write_text(json.dumps({"names": ["v"]}))
    (sd / "v.json").write_text(json.dumps({"name": "v", "ok": True, "translator": "2026.11.12.17", "solver": "ref",
                                           "solve": {"converged": True}, "results": {"forces": {}}}))
    on = {"below": [1e5], "regions": [{"name": "box1", "box": [-1e3, -1e3, -1e3, 1e3, 1e3, 1e3]}], "exclude": False}
    r = api.reprocess(str(req), onset=on)["studies"]["v"]
    assert r["ok"], r
    new = json.loads((sd / "v.json").read_text())
    assert "box1" in new["results"]["onset"]["regions"] and new["reprocessed"]["onset"] == "replaced by the one given"
    from cfd_translator.render import load_state
    assert load_state(sd)[3]["onset"] == on                      # the saved state keeps the new block
    bad = api.reprocess(str(req), onset={"regions": ["hub"]})["studies"]["v"]
    assert bad["ok"] is False and bad["why"] == "invalid onset"
    api.reprocess(str(req), onset=False)
    assert "onset" not in json.loads((sd / "v.json").read_text())["results"]


def test_reprocess_with_other_averaging_settings(tmp_path, monkeypatch):
    """The seven S50 variants on spark1 ran 4000 iterations with the default 25 % window: means, standard errors and
    variant differences again over a 50 % window from the saved monitor histories, without solving."""
    root = tmp_path / "out"
    monkeypatch.setenv("CFDT_OUT", str(root))
    req = root / "run_20261112_000000_avg"
    sd = req / "v"
    sd.mkdir(parents=True)
    st, mesh, plan, fields = _setup(tmp_path / "prep")
    st = dict(st, rotating=[{"name": "rot", "axis": [0, 0, 1], "center": [0, 0, 0], "rpm": 1000, "radius": 5}])
    plan["monitors"] = {"settings": {"window": 0.25, "min_iterations": 500, "drift": 0.01, "scatter": 0.02}}
    save_state(sd, mesh, plan, fields, st)
    (req / "request.json").write_text(json.dumps({"names": ["v"]}))
    (sd / "v.json").write_text(json.dumps({"name": "v", "ok": True, "translator": "2026.11.13.2", "solver": "ref",
                                           "solve": {"converged": True}, "results": {"forces": {}}}))
    r = api.reprocess(str(req), average={"window": 0.5})["studies"]["v"]
    assert r["ok"], r
    new = json.loads((sd / "v.json").read_text())
    assert new["reprocessed"]["average"]["window"] == 0.5
    from cfd_translator.render import load_state
    _, plan2, _, st2 = load_state(sd)
    assert st2["solve"]["average"] == {"window": 0.5} and plan2["monitors"]["settings"]["window"] == 0.5
    bad = api.reprocess(str(req), average={"window": 2})["studies"]["v"]
    assert bad["ok"] is False and bad["why"] == "invalid average"



def test_free_flow_inlet_is_not_judged_against_the_held_flow(tmp_path):
    """free_flow (2026.11.20.2): the inlet holds a total pressure, so a flow off the held one is no warning and no
    inlet_flow_error (rung 2 g 5 on spark1, job 756: 'flow 0.00564014 m3/s, but the case prescribes 0.00555556')."""
    st, mesh, plan, fields = _setup(tmp_path)
    for n, pf in fields["patches"].items():
        if plan["patches"][n]["kind"] == "inlet":
            pf["phi"] = pf["phi"] * 1.015
    _, w = results(st, mesh, plan, fields)
    assert any("but the case prescribes" in x for x in w)
    ff = dict(st, solve=dict(st.get("solve") or {}, transient={"end_time": 1.0, "free_flow": True}))
    res, w = results(ff, mesh, plan, fields)
    assert not any("but the case prescribes" in x for x in w) and "inlet_flow_error" not in res["checks"]
