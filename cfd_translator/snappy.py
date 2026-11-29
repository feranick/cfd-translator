"""snappy.py — 3D meshes with snappyHexMesh: hexahedra refined towards the part, cut and snapped to its
surface and sharp edges, with prism layers on its walls.
Version: 2026.11.18.2

    mesh_snappy(study, folder) -> PolyMesh

1. Gmsh triangulates the part's surface (each CAD face keeps its tag). The bcs are chosen on that surface
   (and on the domain box's sides), exactly as on a Gmsh mesh, so the selectors work the same.
2. The surface goes to OpenFOAM as an OBJ with one region per bc; the domain box is the background
   (blockMesh) with one patch per bc. Part faces lying on a domain side (a half car's cut at y = 0, a tyre's
   flattened contact patch) are left out and the faces around them extended past the side, so the cut
   meshes cleanly. surfaceFeatures finds the sharp edges, snappyHexMesh refines (surface levels, edges,
   boxes / cylinders / spheres / distance from the part, narrow gaps), snaps and adds layers. Porous and
   rotating zones become cellZones whose faces are snapped to their box, cylinder or sphere.
3. The mesh is read back; every boundary face gets the tag of the CAD face it lies on (the nearest surface
   triangle of its bc), so per-face results (feat_loads) work as on a Gmsh mesh. checkMesh judges it; a mesh
   that fails is made again once with stricter quality settings.

Lengths: mm in the study, metres in the OpenFOAM files. Refinement level L means cells of size / 2^L.
"""
from __future__ import annotations

import math
import os
import re
import shutil
from pathlib import Path

import numpy as np

from .polymesh import BOX_SIDES, SCALE, MeshError, from_foam

PART = "part"
BOX_TAG0 = 1_000_000               # tags of the domain box's sides in the surface mesh
BOX_FACES = {"xmin": (0, 4, 7, 3), "xmax": (2, 6, 5, 1), "ymin": (1, 5, 4, 0),
             "ymax": (3, 7, 6, 2), "zmin": (0, 3, 2, 1), "zmax": (4, 5, 6, 7)}


# ---- sizes and levels -----------------------------------------------------------------------------
def level_for(h0: float, size: float) -> int:
    """The refinement level whose cells (h0 / 2^L) are no larger than size (7 % slack: background cells come out
    a little larger than mesh.size when the domain is not a whole number of them, and that must not cost a level)."""
    return max(0, int(math.ceil(math.log2(h0 / float(size)) - 0.1)))


def _nu(study: dict) -> float:
    from .format import fluid_props, thermo_props
    if study.get("energy"):
        th = thermo_props(study)
        return float(th["mu"]) / float(th["rho"])
    f = fluid_props(study["fluid"])
    if "rho" in f:
        return float(f["mu"]) / float(f["rho"])
    th = thermo_props(study)
    return float(th["mu"]) / float(th["rho"])


def _velocity(study: dict) -> float | None:
    ref = study.get("reference") or {}
    if ref.get("velocity"):
        return float(ref["velocity"])
    best = None
    for b in study.get("bcs", []):
        v = b.get("velocity") if b.get("kind") == "inlet" else None
        if isinstance(v, (int, float)):
            best = max(best or 0.0, abs(float(v)))
        elif isinstance(v, list) and len(v) == 3:
            best = max(best or 0.0, float(np.linalg.norm(v)))
    return best


def layer_plan(study: dict, surface_cell_mm: float | None, extent_mm: float | None) -> dict | None:
    """Prism layers: first height (given, or from a target y+ with a flat-plate friction estimate), growth,
    number (given, or the most whose whole stack fits in one of the finest surface cells: on the Ahmed body
    13 layers, 57 mm, on 10-20 mm cells collapsed to 1.5 on mochi), total; and the y+ the first cell should see
    (at its centre: half the first height, as results.y_plus measures it). surface_cell_mm: the finest."""
    L = (study.get("mesh") or {}).get("layers")
    if not L:
        return None
    nu = _nu(study)
    U = _velocity(study)
    Lref = (study.get("reference") or {}).get("length") or extent_mm
    u_tau = None
    out = {}
    if U and Lref:
        Re = U * float(Lref) * SCALE / nu
        cf = 0.0576 * Re ** -0.2 if Re > 5e5 else 0.664 / math.sqrt(max(Re, 1.0))
        u_tau = U * math.sqrt(cf / 2)
        out.update({"basis": {"velocity": U, "length_mm": float(Lref), "Re": float(f"{Re:.4g}"),
                              "cf_flat_plate": float(f"{cf:.4g}"), "u_tau": float(f"{u_tau:.4g}")}})
    if "first" in L:
        first = float(L["first"])
    elif "y_plus" in L:
        if not u_tau:
            raise MeshError("mesh.layers.y_plus needs a velocity (reference.velocity or an inlet velocity) and a "
                            "length (reference.length, else the part's size)")
        first = 2 * float(L["y_plus"]) * nu / u_tau / SCALE
        out["y_plus_target"] = float(L["y_plus"])
    else:
        raise MeshError("mesh.layers: give first (mm) or y_plus")
    r = float(L.get("growth", 1.2))
    def stack(k):
        return first * k if abs(r - 1) < 1e-12 else first * (r ** k - 1) / (r - 1)
    if "n" in L:
        n = int(L["n"])
    elif surface_cell_mm:
        n = 1
        while n < 30 and stack(n + 1) <= surface_cell_mm:
            n += 1
    else:
        n = 5
    total = stack(n)
    out.update({"n": n, "first_mm": float(f"{first:.4g}"), "growth": r, "total_mm": float(f"{total:.4g}"),
                "last_mm": float(f"{first * r ** (n - 1):.4g}")})
    if u_tau:
        out["y_plus_first_cell_estimate"] = float(f"{u_tau * first * SCALE / 2 / nu:.3g}")
    if surface_cell_mm:
        out["last_to_surface_cell"] = float(f"{first * r ** (n - 1) / surface_cell_mm:.3g}")
        out["stack_to_surface_cell"] = float(f"{total / surface_cell_mm:.3g}")
    return out


def settings(study: dict, external: bool, box: list, part_bb: tuple | None = None) -> dict:
    """Everything snappyHexMesh is told, in mm and levels (no OpenFOAM, no Gmsh): background cells, surface
    and edge levels, refinement regions, gap increment, layers, quality."""
    m = study.get("mesh") or {}
    h = float(m["size"])
    lo, hi = np.asarray(box[:3], float), np.asarray(box[3:], float)
    if external:
        n = np.maximum(1, np.round((hi - lo) / h)).astype(int)
    else:                                     # internal: the part's box plus a cell and a half, cells exactly h
        n = np.ceil((hi - lo) / h + 3).astype(int)
        c = 0.5 * (lo + hi)
        lo, hi = c - n * h / 2, c + n * h / 2
    lo, hi, n, aligned = align_to_caps(study, lo, hi, n, h, external)
    h0 = float(((hi - lo) / n).max())
    sf = m.get("surface", h / 8)
    smin, smax = (float(sf[0]), float(sf[1])) if isinstance(sf, list) else (float(sf), float(sf))
    Ls = (level_for(h0, smax), level_for(h0, smin))            # (min level: coarse, max level: fine)
    feat = m.get("features", smin)
    if feat is True:                          # on, at the finest surface size
        feat = smin
    Lf = level_for(h0, float(feat)) if feat else None
    gap = int(m.get("gap", 1))
    regions, dist = [], []
    for k, r in enumerate(m.get("refine") or []):
        L = level_for(h0, float(r["size"]))
        e = {"level": L, "cell_mm": h0 / 2 ** L}
        if "distance" in r:
            dist.append((float(r["distance"]), L))
            continue
        if "box" in r:
            e.update(shape="box", box=list(map(float, r["box"])))
        elif "cylinder" in r:
            c = r["cylinder"]
            a = np.asarray(c["axis"], float)
            a /= np.linalg.norm(a)
            s0, s1 = c.get("span", [-1e9, 1e9])
            ctr = np.asarray(c.get("center", [0, 0, 0]), float)
            e.update(shape="cylinder", p1=(ctr + max(s0, -1e7) * a).tolist(), p2=(ctr + min(s1, 1e7) * a).tolist(),
                     radius=float(c["radius"]))
            if float(c.get("inner_radius", 0) or 0) > 0:
                # a hollow cylinder (OpenFOAM 14 has no annulus searchable surface): a closed triangulated annulus
                # written to constant/geometry, refined inside (S50's sliding interface band, r 58.5-61 mm)
                e.update(shape="annulus", inner_radius=float(c["inner_radius"]))
        else:
            e.update(shape="sphere", center=list(map(float, r["at"])), radius=float(r["r"]))
        e["name"] = f"refine{k}"
        regions.append(e)
    dist.sort()
    dist = [(d, max(L for _, L in dist[i:])) for i, (d, _) in enumerate(dist)]     # nearer: at least as fine
    ext = float(np.max(np.asarray(part_bb[1]) - np.asarray(part_bb[0]))) if part_bb else None
    lay = layer_plan(study, h0 / 2 ** Ls[1], ext)
    q = m.get("quality") or {}
    quality = {"maxNonOrtho": float(q.get("max_non_ortho", 65)), "maxBoundarySkewness": 20.0,
               "maxInternalSkewness": float(q.get("max_skewness", 4)), "maxConcave": 80.0, "minVol": -1e30,
               "minTetQuality": 1e-15, "minTwist": 0.02, "minDeterminant": 0.001, "minFaceWeight": 0.05,
               "minVolRatio": 0.01, "nSmoothScale": 4, "errorReduction": 0.75}
    return {"h0": h0, "cells": n.tolist(), "lo": lo.tolist(), "hi": hi.tolist(), "surface": Ls,
            "surface_mm": [h0 / 2 ** Ls[0], h0 / 2 ** Ls[1]], "features": Lf, "gap": gap, "regions": regions,
            "distance": dist, "layers": lay, "quality": quality, "retry": bool(q.get("retry", True)),
            "max_cells": int(float(m.get("max_cells", 2e7))),
            "feature_angle": float(((m.get("layers") or {}).get("feature_angle", 130))),
            **({"aligned": aligned} if aligned else {})}


def align_to_caps(study: dict, lo, hi, n, h: float, external: bool):
    """A sliding zone's end planes (caps) on background-grid planes, as in the hand-built ESI S50 case (AMI weights
    0.98-1.16 with the hub crossing the lower cap): every refinement level splits the background cells in halves, so
    a cap on a background plane lies on cell faces at every level, mid-gap with whole cells on both sides, and needs
    no snapping. Perlmutter's sliding7 (2026.11.12) had its caps mid-cell: the snapped lower cap leaned 64.7 degrees
    by the hub, coverage fell to 0.51 and the projected volume fraction stayed at 0.54-0.95.
    Internal flow, a zone axis along x, y or z, and a finite span: the grid along the axis gets cells of
    span / ceil(span / h) (h or a little less, so both caps fall on planes) and is shifted so the lower cap is one.
    Returns (lo, hi, n, info or None); external domains (fixed boxes) and oblique axes are left as they are."""
    from .transient import sliding_zone
    z = sliding_zone(study)
    if z is None:
        return lo, hi, n, None
    a = np.asarray(z.get("axis", [0, 0, 1]), float)
    a = a / np.linalg.norm(a)
    k = int(np.argmax(np.abs(a)))
    if abs(abs(a[k]) - 1.0) > 1e-9:
        return lo, hi, n, {"done": False, "why": "the zone's axis is not along x, y or z"}
    span = z.get("span")
    if not span:
        return lo, hi, n, {"done": False, "why": "the zone has no span (no caps)"}
    if external:
        return lo, hi, n, {"done": False, "why": "external flow: the domain box is fixed"}
    c = float(np.asarray(z.get("center", [0, 0, 0]), float)[k])
    caps = sorted(c + a[k] * float(v) for v in span)
    sp = caps[1] - caps[0]
    m_ = max(1, int(math.ceil(sp / h - 1e-9)))
    dz = sp / m_
    lo, hi, n = np.array(lo, float), np.array(hi, float), np.array(n, int)
    # the same extent and margins (at least a cell and a half beyond the part), the lower cap on a grid plane
    need_lo, need_hi = lo[k] + 1.5 * h - 1e-9, hi[k] - 1.5 * h + 1e-9   # the part's extent along the axis
    j0 = int(math.ceil((caps[0] - (need_lo - 1.5 * dz)) / dz - 1e-9))   # planes below the lower cap
    j1 = int(math.ceil(((need_hi + 1.5 * dz) - caps[0]) / dz - 1e-9))   # planes above it
    lo[k], hi[k], n[k] = caps[0] - j0 * dz, caps[0] + j1 * dz, j0 + j1
    return lo, hi, n, {"done": True, "axis": "xyz"[k], "caps_mm": [round(caps[0], 6), round(caps[1], 6)],
                       "cell_mm": round(dz, 6), "cells_between_caps": m_}


def stricter(qs: dict) -> dict:
    """Quality settings for the second attempt when the first mesh fails checkMesh."""
    q = dict(qs)
    q.update(maxNonOrtho=max(45.0, qs["maxNonOrtho"] - 10), maxInternalSkewness=min(3.0, qs["maxInternalSkewness"]),
             maxBoundarySkewness=15.0, maxConcave=60.0, minDeterminant=0.01, minFaceWeight=0.1,
             nSmoothScale=6, errorReduction=0.6)
    return q


# ---- the part's surface (Gmsh) ------------------------------------------------------------------------
def surface_premesh(study: dict, workdir: Path, h_max: float, h_min: float, box: list | None):
    """Triangles of the part's surface, oriented out of the solid: (points mm, [(tag, tris)], inside point
    for internal flow or None, part bounding box). Each CAD face keeps its Gmsh tag."""
    surface_premesh.meta = {}
    if "stl" in study["geometry"]:
        return _stl_premesh(study, box)
    try:
        import gmsh
    except ImportError as exc:
        raise MeshError("snappy meshes need Gmsh for the part's surface (pip install gmsh)") from exc
    from .mesher import _gmsh_init, _part, _surface_mesh, generate
    _gmsh_init(gmsh)
    try:
        gmsh.model.add("surface")
        part = _part(gmsh, study, workdir, many=box is not None)
        vols = [v for _, v in part]
        vol = vols[0]
        bbs = np.array([gmsh.model.getBoundingBox(3, v) for v in vols])
        bb = np.r_[bbs[:, :3].min(axis=0), bbs[:, 3:].max(axis=0)]
        diag = float(np.linalg.norm(bb[3:] - bb[:3]))
        if len(vols) > 1:                            # which body each CAD face is on (forces by solid)
            for k, v in enumerate(vols):
                for _, s_ in gmsh.model.getBoundary([(3, v)], combined=False, oriented=False):
                    surface_premesh.meta[abs(int(s_))] = {"solid": k}
        gmsh.option.setNumber("Mesh.MeshSizeMax", h_max)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h_min)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 48)
        surface_premesh.notes = []
        generate(gmsh, 2, surface_premesh.notes)
        pts, _, surf = _surface_mesh(gmsh)
        meshed = {int(t) for t, tri in surf if len(tri)}
        unmeshed = []
        for _, s_ in gmsh.model.getBoundary([(3, v) for v in vols], combined=False, oriented=False):
            if abs(int(s_)) not in meshed:
                bb_ = gmsh.model.getBoundingBox(2, abs(int(s_)))
                unmeshed.append({"face": abs(int(s_)), "at": [round(0.5 * (bb_[k] + bb_[k + 3]), 3) for k in range(3)]})

        def inside(x) -> bool:
            return any(bool(gmsh.model.isInside(3, v, [float(c) for c in x])) for v in vols)
        out = []
        for tag, tri in surf:
            if tri.shape[1] != 3:
                raise MeshError("unexpected quadrilaterals in the surface mesh")
            P = pts[tri]
            nv = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
            a = np.linalg.norm(nv, axis=1)
            k = int(np.argmax(a))
            c, nn = P[k].mean(axis=0), nv[k] / a[k]
            eps = max(1e-5 * diag, 0.05 * math.sqrt(a[k]))
            ip, im = inside(c + eps * nn), inside(c - eps * nn)
            if ip and not im:
                tri = tri[:, ::-1]
            elif ip == im:
                # thin or ambiguous: the orientation OpenCASCADE gives the face in the solid's boundary
                sgn = {abs(s): (1 if s > 0 else -1) for _, s in gmsh.model.getBoundary([(3, v) for v in vols],
                                                                                         combined=False, oriented=True)}
                if sgn.get(tag, 1) < 0:
                    tri = tri[:, ::-1]
            out.append((int(tag), np.ascontiguousarray(tri)))
        ipt = None
        if box is None:                                    # internal flow: a point well inside the part
            h = h_min
            cands = [np.asarray(gmsh.model.occ.getCenterOfMass(3, vol))]
            g = np.linspace(0.13, 0.87, 7)
            cands += [bb[:3] + (bb[3:] - bb[:3]) * np.array([x, y, z]) for x in g for y in g for z in g]
            for c in cands:
                c = c + h * np.array([0.0123, 0.0217, 0.0311])
                if inside(c) and all(inside(c + d) for d in h * np.vstack([np.eye(3), -np.eye(3)])):
                    ipt = c
                    break
            if ipt is None:
                raise MeshError("found no point inside the part for snappyHexMesh (is it thinner than the surface cells?)")
        else:
            lo, hi = np.asarray(box[:3], float), np.asarray(box[3:], float)
            for corner in ((0.0137, 0.0219, 0.0313), (0.9863, 0.0219, 0.0313), (0.0137, 0.9781, 0.9687),
                           (0.9863, 0.9781, 0.9687), (0.5137, 0.9781, 0.9687)):
                c = lo + (hi - lo) * np.array(corner)
                if not inside(c):
                    ipt = c
                    break
            if ipt is None:
                raise MeshError("found no point of the domain box outside the part")
        surface_premesh.unmeshed = unmeshed               # read by mesh_snappy (keeps the return value as it was)
        return pts, out, ipt, (bb[:3], bb[3:])
    finally:
        gmsh.finalize()


def _stl_premesh(study: dict, box: list | None):
    """surface_premesh for a mesh geometry (meshsurf.load): its faces as tags 1.., an inside point (internal flow) or
    a point of the domain box outside every body."""
    from .meshsurf import SurfaceError, inside, load
    g = study["geometry"]
    try:
        L = load(g)
    except SurfaceError as exc:
        raise MeshError(str(exc)) from exc
    pts, tris, face = L["points"], L["tris"], L["face"]
    surface_premesh.notes = []
    if L["flipped"]:
        surface_premesh.notes.append(f"mesh geometry: {L['flipped']} triangles turned to point out of their body")
    multi = L["bodies"] > 1
    if multi and box is None:
        raise MeshError(f"the mesh geometry has {L['bodies']} separate bodies; internal flow meshes one fluid body "
                        "(join them)")
    order = np.argsort(face, kind="stable")
    uf, start = np.unique(face[order], return_index=True)
    bounds = list(start) + [len(order)]
    out = []
    for k, f in enumerate(uf):
        idx = order[bounds[k]:bounds[k + 1]]
        t = int(f) + 1
        out.append((t, np.ascontiguousarray(tris[idx])))
        i0 = idx[0]
        surface_premesh.meta[t] = {"group": L["names"][int(L["group"][i0])],
                                   **({"solid": int(L["body"][i0])} if multi else {})}
    lo_, hi_ = pts.min(axis=0), pts.max(axis=0)
    h = 1e-3 * float(np.linalg.norm(hi_ - lo_))
    ipt = None
    if box is None:
        g_ = np.linspace(0.13, 0.87, 7)
        cands = [lo_ + (hi_ - lo_) * np.array([x, y, z]) + h * np.array([0.123, 0.217, 0.311])
                 for x in g_ for y in g_ for z in g_]
        for c in cands:
            if inside(pts, tris, [c, *(c + d for d in h * np.vstack([np.eye(3), -np.eye(3)]))]).all():
                ipt = c
                break
        if ipt is None:
            raise MeshError("found no point inside the mesh geometry for snappyHexMesh")
    else:
        lo, hi = np.asarray(box[:3], float), np.asarray(box[3:], float)
        for corner in ((0.0137, 0.0219, 0.0313), (0.9863, 0.0219, 0.0313), (0.0137, 0.9781, 0.9687),
                       (0.9863, 0.9781, 0.9687), (0.5137, 0.9781, 0.9687)):
            c = lo + (hi - lo) * np.array(corner)
            if not inside(pts, tris, [c])[0]:
                ipt = c
                break
        if ipt is None:
            raise MeshError("found no point of the domain box outside the mesh geometry")
    surface_premesh.unmeshed = []
    surface_premesh.stl = {"triangles": int(len(tris)), "faces": len(out), "bodies": L["bodies"],
                           "groups": list(L["names"]), "body_volumes_mm3": [round(v, 3) for v in L["body_volumes_mm3"]]}
    return pts, out, ipt, (lo_, hi_)


def surface_health(pts: np.ndarray, surf: list, limit: int = 5) -> dict:
    """Is the part's triangulated surface closed? Edges used by one triangle are holes (a CAD face Gmsh could not
    mesh, or a gap in the geometry): snappyHexMesh's fluid region leaks through them. Edges used by more than two
    are where bodies touch along a line. Returns {open_edges, nonmanifold_edges, at: [mm], faces: [tags]}."""
    tris = [(tg, t) for tg, t in surf if len(t)]
    if not tris:
        return {"open_edges": 0, "nonmanifold_edges": 0, "at": [], "faces": []}
    T = np.concatenate([t for _, t in tris])
    tag = np.concatenate([np.full(len(t), tg) for tg, t in tris])
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    et = np.concatenate([tag, tag, tag])
    e.sort(axis=1)
    key = e[:, 0].astype(np.int64) * (int(e.max()) + 1) + e[:, 1]
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    c = cnt[inv]
    op, nm = c == 1, c > 2
    out = {"open_edges": int((cnt == 1).sum()), "nonmanifold_edges": int((cnt > 2).sum()), "at": [], "faces": []}
    if op.any():
        out["open_length_mm"] = round(float(np.linalg.norm(pts[e[op, 0]] - pts[e[op, 1]], axis=1).sum()), 4)
        mid = 0.5 * (pts[e[op, 0]] + pts[e[op, 1]])
        # a few places, far apart
        pick = [0]
        for _ in range(min(limit, len(mid)) - 1):
            d = np.min(np.linalg.norm(mid[:, None, :] - mid[pick][None, :, :], axis=2), axis=1)
            pick.append(int(np.argmax(d)))
        out["at"] = [[round(float(v), 3) for v in mid[k]] for k in dict.fromkeys(pick)]
        out["faces"] = sorted({int(t) for t in et[op]})[:20]
    return out


def cut_at_box(pts: np.ndarray, surf: list, box: list, h: float):
    """Part faces lying on a domain side (a half model's cut, a flattened contact patch) are not fluid
    boundaries: drop them, and extend the faces around them past the side by about a surface cell, so that
    snappyHexMesh cuts the part cleanly at the side. Returns (points, surface, {tag: side}, notes)."""
    lo, hi = np.asarray(box[:3], float), np.asarray(box[3:], float)
    tol = 1e-6 * float(np.linalg.norm(hi - lo)) + 1e-6
    planes = [(ax, lo[ax] if s == 0 else hi[ax], -1.0 if s == 0 else 1.0, BOX_SIDES[2 * ax + s])
              for ax in range(3) for s in (0, 1)]
    dropped, notes = {}, []
    keep = []
    for tag, tri in surf:
        P = pts[tri.ravel()]
        hit = [pl for pl in planes if np.all(np.abs(P[:, pl[0]] - pl[1]) < tol)]
        if hit:
            dropped[tag] = hit[0][3]
        else:
            keep.append((tag, tri))
    if not dropped:
        return pts, surf, {}, notes
    new_pts = [pts]
    npt = len(pts)
    out = []
    allE = np.concatenate([t[:, [0, 1]] for _, t in keep] + [t[:, [1, 2]] for _, t in keep] + [t[:, [2, 0]] for _, t in keep])
    u, cnt = np.unique(np.sort(allE, axis=1), axis=0, return_counts=True)
    single = {tuple(r) for r in u[cnt == 1].tolist()}
    for tag, tri in keep:
        e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        extra = []
        for ax, val, sgn, side in planes:
            if side not in dropped.values():
                continue
            on = np.abs(pts[e, ax] - val) < tol
            ee = e[on.all(axis=1)]
            if not len(ee):
                continue
            # only edges used once (the rim of the dropped face)
            ee = np.array([r for r in ee.tolist() if tuple(sorted(r)) in single], np.int64).reshape(-1, 2)
            if not len(ee):
                continue
            nodes = np.unique(ee)
            shift = np.zeros(3)
            shift[ax] = sgn * h
            moved = pts[nodes] + shift
            idx = {int(v): npt + i for i, v in enumerate(nodes)}
            new_pts.append(moved)
            npt += len(nodes)
            for a, b in ee:
                a2, b2 = idx[int(a)], idx[int(b)]
                extra += [(b, a, a2), (b, a2, b2)]
        out.append((tag, np.concatenate([tri, np.array(extra, np.int64).reshape(-1, 3)]) if extra else tri))
    notes.append(f"part faces on the domain sides left out (the part is cut there): "
                 f"{', '.join(f'{t} on {s}' for t, s in sorted(dropped.items()))}")
    return np.concatenate(new_pts), out, dropped, notes


def touching(pts: np.ndarray, surf: list, box: list, dropped: dict) -> list[str]:
    """Domain sides the part touches only at an edge or a point (tangent): snappyHexMesh would pinch cells
    there."""
    lo, hi = np.asarray(box[:3], float), np.asarray(box[3:], float)
    tol = 1e-6 * float(np.linalg.norm(hi - lo)) + 1e-6
    P = pts[np.unique(np.concatenate([t.ravel() for _, t in surf]))]
    out = []
    for ax in range(3):
        for s, val in ((0, lo[ax]), (1, hi[ax])):
            side = BOX_SIDES[2 * ax + s]
            if side in dropped.values():
                continue
            d = (P[:, ax] - val) * (1 if s == 0 else -1)
            if d.min() < -tol:
                continue                     # the part crosses the side: snappyHexMesh cuts it
            if d.min() < tol:
                out.append(side)
    return out


def box_triangles(box: list, start: int):
    """The domain box's sides as two triangles each, normals out of the box: (points, [(tag, tris)], info)."""
    x0, y0, z0, x1, y1, z1 = (float(v) for v in box)
    V = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
    surf, info = [], {}
    for i, side in enumerate(BOX_SIDES):
        a, b, c, d = BOX_FACES[side]
        tag = BOX_TAG0 + i
        surf.append((tag, np.array([[a, b, c], [a, c, d]], np.int64) + start))
        info[tag] = {"on": "box", "box": side}
    return V, surf, info


def narrow_gaps(pts: np.ndarray, surf: list, external: bool, width_mm: float, limit: int = 5) -> list[dict]:
    """Places where two facing walls of the part are closer than width_mm (fluid between them): what
    snappyHexMesh may leave with too few (or pinched) cells."""
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return []
    tri = np.concatenate([t for _, t in surf])
    P = pts[tri]
    c = P.mean(axis=1)
    nv = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    a = np.linalg.norm(nv, axis=1)
    ok = a > 0
    c, nv, a = c[ok], nv[ok] / a[ok, None], a[ok]
    if not external:
        nv = -nv                                       # into the fluid
    if len(c) > 400_000:
        sel = np.random.default_rng(0).choice(len(c), 400_000, replace=False)
        c, nv, a = c[sel], nv[sel], a[sel]
    edge = float(np.sqrt(2 * np.median(a)))
    r = max(width_mm, 1.5 * edge)
    pairs = cKDTree(c).query_pairs(r, output_type="ndarray")
    if not len(pairs):
        return []
    i, j = pairs[:, 0], pairs[:, 1]
    facing = np.einsum("ij,ij->i", nv[i], nv[j]) < -0.7
    d = c[j] - c[i]
    along = np.einsum("ij,ij->i", d, nv[i])
    lat = np.linalg.norm(d - along[:, None] * nv[i], axis=1)
    m = facing & (along > 1e-9) & (along < width_mm) & (lat < np.maximum(along, edge))
    if not m.any():
        return []
    i, j, w = i[m], j[m], along[m]
    order = np.argsort(w)
    found = []
    for k in order:
        x = 0.5 * (c[i[k]] + c[j[k]])
        if all(np.linalg.norm(x - np.asarray(f["at"])) > 5 * width_mm for f in found):
            found.append({"at": np.round(x, 1).tolist(), "width_mm": float(f"{w[k]:.3g}")})
            if len(found) >= limit:
                break
    return found


# ---- OpenFOAM files ---------------------------------------------------------------------------------
def _hdr(obj: str, cls: str = "dictionary", location: str = "system") -> str:
    return ("FoamFile\n{\n    format      ascii;\n    class       " + cls + ";\n    location    \"" + location +
            "\";\n    object      " + obj + ";\n}\n\n")


def _v(x) -> str:
    return "(" + " ".join(f"{float(v) * SCALE:.10g}" for v in x) + ")"


def write_obj(path: Path, pts: np.ndarray, regions: list) -> None:
    """regions: [(name, tris)]: one OBJ group per region (snappyHexMesh's surface regions); metres."""
    used = np.unique(np.concatenate([t.ravel() for _, t in regions]))
    remap = -np.ones(len(pts), np.int64)
    remap[used] = np.arange(len(used))
    with open(path, "w") as f:
        f.write("# cfd-translator: the part's surface, one group per boundary condition\n")
        f.write("".join(f"v {x * SCALE:.10g} {y * SCALE:.10g} {z * SCALE:.10g}\n" for x, y, z in pts[used]))
        for name, tri in regions:
            f.write(f"g {name}\n")
            t = remap[tri] + 1
            f.write("".join(f"f {a} {b} {c}\n" for a, b, c in t.tolist()))


def annulus_tris(p1, p2, r_in: float, r_out: float, cell: float):
    """A closed, outward-oriented triangulation of a hollow cylinder (mm): outer and inner walls, two flat rings.
    Segments so the facets stray less than a tenth of a cell from the circles."""
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    a = p2 - p1
    a = a / np.linalg.norm(a)
    e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    n = int(max(96, np.ceil(np.pi * np.sqrt(r_out / max(0.2 * cell, 1e-9)))))
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2)
    pts = np.concatenate([p1 + r_out * ring, p2 + r_out * ring, p1 + r_in * ring, p2 + r_in * ring])
    ob, ot, ib, it = 0, n, 2 * n, 3 * n
    tris = []
    for k in range(n):
        j = (k + 1) % n
        tris += [(ob + k, ob + j, ot + j), (ob + k, ot + j, ot + k)]          # outer wall
        tris += [(ib + k, it + j, ib + j), (ib + k, it + k, it + j)]          # inner wall
        tris += [(ob + k, ib + j, ob + j), (ob + k, ib + k, ib + j)]          # the p1 end
        tris += [(ot + k, ot + j, it + j), (ot + k, it + j, it + k)]          # the p2 end
    T = np.asarray(tris, np.int64)
    # each triangle facing out of the solid ring: away from its centroid's side
    P = pts[T]
    c = P.mean(axis=1)
    nv = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    d = c - p1
    ax = np.sum(d * a, axis=-1)
    rad = d - np.outer(ax, a)
    rn = np.linalg.norm(rad, axis=1)
    mid = 0.5 * (r_in + r_out)
    L = float(np.linalg.norm(p2 - p1))
    want = np.where((np.abs(ax) < 1e-9 * max(L, 1))[:, None], -a, np.where((np.abs(ax - L) < 1e-9 * max(L, 1))[:, None], a,
                    np.where((rn > mid)[:, None], rad, -rad)))
    flip = np.einsum("ij,ij->i", nv, want) < 0
    T[flip] = T[flip][:, ::-1]
    return pts, T


def annulus_obj(path: Path, e: dict) -> None:
    pts, T = annulus_tris(e["p1"], e["p2"], e["inner_radius"], e["radius"], e["cell_mm"])
    with open(path, "w") as f:
        f.write("# cfd-translator: a hollow cylinder (refinement region)\n")
        f.write("".join(f"v {x * SCALE:.10g} {y * SCALE:.10g} {z * SCALE:.10g}\n" for x, y, z in pts))
        f.write("".join(f"f {i + 1} {j + 1} {k + 1}\n" for i, j, k in T.tolist()))


def block_mesh_dict(st: dict, box_patches: list, internal: bool) -> str:
    """box_patches: [(patch name, type, [sides])]."""
    x0, y0, z0 = st["lo"]
    x1, y1, z1 = st["hi"]
    V = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    nx, ny, nz = st["cells"]
    b = [_hdr("blockMeshDict"), "vertices\n(\n" + "".join(f"    {_v(v)}\n" for v in V) + ");\n\n",
         f"blocks\n(\n    hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1)\n);\n\n", "boundary\n(\n"]
    for name, typ, sides in box_patches:
        fs = " ".join("(" + " ".join(map(str, BOX_FACES[s])) + ")" for s in sides)
        b.append(f"    {name}\n    {{\n        type {typ};\n        faces ({fs});\n    }}\n")
    b.append(");\n\n")
    if internal:
        b.append("defaultPatch\n{\n    name background;\n    type patch;\n}\n")
    return "".join(b)


def _level_pair(a: int, b: int) -> str:
    return f"({a} {b})"


def snappy_dict(st: dict, regions: list, inside_point, layer_patches: list, zones: list, quality: dict,
                layers_on: bool = True, outside_point=None, merge_faces: bool = True, flatness: float = 0.5) -> str:
    """regions: [(OBJ group, patch name, patch type)]; zones: [{name, shape, ..., level}]. outside_point: not used
    (with one, OpenFOAM 14 keeps every region but the outside one: see mesh_snappy). merge_faces false:
    addLayersControls mergeFaces false, after 'Multiple outside loops' (combineFaces, merging faces at narrow
    gaps)."""
    Lmin, Lmax = st["surface"]
    geo = [f"    {PART}\n    {{\n        type triSurface;\n        file \"{PART}.obj\";\n        regions\n        {{\n"]
    geo += [f"            {g} {{ name {n}; }}\n" for g, n, _ in regions]
    geo.append("        }\n    }\n")

    def shape(name, e):
        if e["shape"] == "box":
            bx = e["box"]
            return f"    {name}\n    {{\n        type box;\n        min {_v(bx[:3])};\n        max {_v(bx[3:])};\n    }}\n"
        if e["shape"] == "cylinder":
            return (f"    {name}\n    {{\n        type cylinder;\n        point1 {_v(e['p1'])};\n        point2 {_v(e['p2'])};\n"
                    f"        radius {e['radius'] * SCALE:.10g};\n    }}\n")
        if e["shape"] == "annulus":
            return f"    {name}\n    {{\n        type triSurface;\n        file \"{name}.obj\";\n    }}\n"
        return (f"    {name}\n    {{\n        type sphere;\n        centre {_v(e['center'])};\n"
                f"        radius {e['radius'] * SCALE:.10g};\n    }}\n")
    for e in st["regions"]:
        geo.append(shape(e["name"], e))
    for z in zones:
        geo.append(shape("zone_" + z["name"], z))
    rs = [f"        {PART}\n        {{\n            level {_level_pair(Lmin, Lmax)};\n"
          f"            gapLevelIncrement {st['gap']};\n            regions\n            {{\n"]
    rs += [f"                {g} {{ level {_level_pair(Lmin, Lmax)}; patchInfo {{ type {t}; }} }}\n" for g, _, t in regions]
    rs.append("            }\n        }\n")
    for z in zones:
        rs.append(f"        zone_{z['name']}\n        {{\n            level ({z['level']} {z['level']});\n"
                  f"            faceZone {z['name']};\n            cellZone {z['name']};\n            mode inside;\n        }}\n")
    rr = [f"        {e['name']} {{ mode inside; level {e['level']}; }}\n" for e in st["regions"]]
    if st["distance"]:
        lv = " ".join(f"({d * SCALE:.10g} {L})" for d, L in st["distance"])
        rr.append(f"        {PART} {{ mode distance; levels ({lv}); }}\n")
    feats = (f"( {{ file \"{PART}.extendedFeatureEdgeMesh\"; level {st['features']}; }} )"
             if st["features"] is not None else "()")
    lay = st["layers"]
    add = bool(lay and layer_patches and layers_on)
    q = quality
    out = [_hdr("snappyHexMeshDict"),
           f"castellatedMesh true;\nsnap            true;\naddLayers       {'true' if add else 'false'};\n\n",
           "geometry\n{\n", *geo, "}\n\n",
           "castellatedMeshControls\n{\n    maxLocalCells 2000000;\n"
           f"    maxGlobalCells {st['max_cells']};\n    minRefinementCells 10;\n    maxLoadUnbalance 0.10;\n"
           f"    nCellsBetweenLevels 3;\n    features {feats};\n    refinementSurfaces\n    {{\n", *rs, "    }\n",
           "    resolveFeatureAngle 30;\n    refinementRegions\n    {\n", *rr, "    }\n",
           f"    insidePoint {_v(inside_point)};\n" +
           (f"    outsidePoint {_v(outside_point)};\n" if outside_point is not None else "") +
           "    allowFreeStandingZoneFaces false;\n}\n\n",
           "snapControls\n{\n    nSmoothPatch 3;\n    tolerance 2.0;\n    nSolveIter 50;\n    nRelaxIter 5;\n"
           "    nFeatureSnapIter 10;\n    explicitFeatureSnap true;\n    implicitFeatureSnap false;\n"
           "    multiRegionFeatureSnap true;\n}\n\n"]
    if add:
        names = "|".join(layer_patches)
        out.append("addLayersControls\n{\n    relativeSizes false;\n    layers\n    {\n"
                   f"        \"({names})\" {{ nSurfaceLayers {lay['n']}; }}\n    }}\n"
                   f"    firstLayerThickness {lay['first_mm'] * SCALE:.6g};\n    expansionRatio {lay['growth']:.6g};\n"
                   f"    minThickness {lay['first_mm'] * SCALE:.6g};\n    nGrow 0;\n    featureAngle {st['feature_angle']:g};\n"
                   "    slipFeatureAngle 30;\n    nRelaxIter 5;\n    nSmoothSurfaceNormals 1;\n    nSmoothNormals 3;\n"
                   "    nSmoothThickness 10;\n    maxFaceThicknessRatio 0.5;\n    maxThicknessToMedialRatio 0.3;\n"
                   "    minMedialAxisAngle 90;\n    nBufferCellsNoExtrude 0;\n    nLayerIter 50;\n    nRelaxedIter 20;\n" +
                   ("" if merge_faces else "    mergeFaces false;\n") + "}\n\n")
    out.append("meshQualityControls\n{\n" + "".join(f"    {k} {v:g};\n" for k, v in q.items()) +
               f"    minFaceFlatness {flatness:g};\n    relaxed\n    {{\n        maxNonOrtho {max(q['maxNonOrtho'], 75):g};\n    }}\n}}\n\n"
               "mergeTolerance 1e-6;\n")
    return "".join(out)


def split3(procs: int, lengths) -> tuple:
    """Ranks along x, y, z (product procs) giving the most cube-like pieces of a box of these lengths."""
    L = [float(v) for v in lengths]
    best, bcost = (procs, 1, 1), float("inf")
    for a in range(1, procs + 1):
        if procs % a:
            continue
        for b in range(1, procs // a + 1):
            if (procs // a) % b:
                continue
            c = procs // a // b
            piece = [L[0] / a, L[1] / b, L[2] / c]
            cost = max(piece) / max(min(piece), 1e-30)
            if cost < bcost - 1e-12:
                best, bcost = (a, b, c), cost
    return best


def decompose_dict(procs: int, lengths) -> str:
    """snappyHexMesh in parallel also needs a distributor (to rebalance while refining; OpenFOAM 14 stops
    without one). hierarchical is built in (ptscotch needs the third-party library)."""
    n = split3(procs, lengths)
    return (_hdr("decomposeParDict") + f"numberOfSubdomains {procs};\n\ndecomposer      scotch;\n"
            f"distributor     hierarchical;\n\nhierarchical\n{{\n    n               ({n[0]} {n[1]} {n[2]});\n"
            "    order           xyz;\n}\n")


def control_dict() -> str:
    return (_hdr("controlDict") + "startFrom startTime;\nstartTime 0;\nstopAt endTime;\nendTime 1;\ndeltaT 1;\n"
            "writeControl timeStep;\nwriteInterval 1;\npurgeWrite 0;\nwriteFormat binary;\nwritePrecision 10;\n"
            "writeCompression off;\ntimeFormat general;\ntimePrecision 6;\nrunTimeModifiable false;\n")


# ---- logs -------------------------------------------------------------------------------------------
_STAGE = re.compile(r"^(Refined|Snapped|Layer) mesh : cells:(\d+)", re.M)


def parse_log(text: str) -> dict:
    """Cells after each stage, the final layer table, illegal faces, cells refined for narrow gaps, time."""
    out = {"cells": {m.group(1).lower(): int(m.group(2)) for m in _STAGE.finditer(text)}}
    lines = text.splitlines()
    for i, l in enumerate(lines):
        if re.match(r"^\s*patch\s+faces\s+layers\s+overall thickness", l):
            rows = []
            for r in lines[i + 3:]:
                f = r.split()
                if len(f) != 5:
                    break
                try:
                    rows.append({"patch": f[0], "faces": int(f[1]), "layers": float(f[2]),
                                 "thickness_mm": float(f[3]) / SCALE, "thickness_pct": float(f[4])})
                except ValueError:
                    break
            out["layers"] = rows
    m = re.search(r"Finished meshing with (\d+) illegal faces", text)
    out["illegal_faces"] = int(m.group(1)) if m else 0
    g = re.findall(r"close opposite surfaces\s*:\s*(\d+) cells", text)
    if g:
        out["gap_cells"] = sum(int(x) for x in g)
    m = re.search(r"Finished meshing in = ([\d.eE+-]+) s", text)
    if m:
        out["seconds"] = float(m.group(1))
    out["finished"] = "Finished meshing" in text
    k = text.find("FOAM FATAL")
    if k >= 0:
        out["fatal"] = "\n".join(l for l in text[k:k + 2000].splitlines()[:20] if l.strip())
    return out


def _read_cell_zones(d: Path) -> dict:
    """constant/polyMesh/cellZones (ASCII or binary) -> {name: cells}."""
    p = Path(d) / "cellZones"
    if not p.is_file():
        return {}
    raw = p.read_bytes()
    hdr = re.search(rb"FoamFile\s*\{(.*?)\}", raw, re.S)
    binary = bool(hdr and re.search(rb"format\s+binary", hdr.group(1)))
    pos = hdr.end() if hdr else 0
    out = {}
    for m in re.finditer(rb"(\w+)\s*\{\s*(?:type\s+\w+;\s*)?cellLabels\s+List<label>\s*", raw[pos:]):
        name = m.group(1).decode()
        at = pos + m.end()
        if raw[at:at + 1] == b"{" or re.match(rb"\d+\s*\{", raw[at:]):
            raise MeshError("uniform cellZone lists are not expected")
        mm = re.match(rb"(\d+)\s*\(", raw[at:])
        n = int(mm.group(1))
        op = at + mm.end() - 1
        if binary:
            size = 4 if raw[op + 1 + 4 * n:op + 2 + 4 * n] == b")" else 8
            a = np.frombuffer(raw, dtype="<i4" if size == 4 else "<i8", count=n, offset=op + 1)
        else:
            cl = raw.index(b")", op)
            a = np.array(raw[op + 1:cl].split(), np.int64)
        out[name] = np.asarray(a, np.int64)
    return out


def _read(path: Path) -> str:
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return ""


# ---- the whole path -----------------------------------------------------------------------------------
def _near_zone_edge(z: dict, x: np.ndarray, tol: float) -> bool:
    """Is point x (mm) within tol of zone z's boundary (box, sphere or cylinder from snappy's zone entries)?"""
    if z.get("shape") == "cylinder":
        p1, p2 = np.asarray(z["p1"], float), np.asarray(z["p2"], float)
        a = p2 - p1
        L = float(np.linalg.norm(a))
        a = a / L
        s_ = float(np.sum((x - p1) * a))
        r = float(np.linalg.norm((x - p1) - s_ * a))
        R = float(z["radius"])
        side = abs(r - R) <= tol and -tol <= s_ <= L + tol
        ends = r <= R + tol and (abs(s_) <= tol or abs(s_ - L) <= tol)
        return side or ends
    if z.get("shape") == "sphere":
        return abs(float(np.linalg.norm(x - np.asarray(z["center"], float))) - float(z["radius"])) <= tol
    if z.get("shape") == "box":
        b = np.asarray(z["box"], float)
        inside = np.all(x >= b[:3] - tol) and np.all(x <= b[3:] + tol)
        return bool(inside and min(np.min(np.abs(x - b[:3])), np.min(np.abs(x - b[3:]))) <= tol)
    return False


def cut_off_regions(mesh, open_patches: set) -> dict | None:
    """Cells not connected (through internal faces) to any face of an open patch (inlet, outlet, opening).
    None when every region reaches one; else {keep: cell indices, n_pockets, cells, volume_mm3, at: largest
    pocket's centre (mm)}."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    nc, ni = mesh.ncells, mesh.ninternal
    A = coo_matrix((np.ones(ni, np.int8), (mesh.owner[:ni], mesh.neighbour)), shape=(nc, nc))
    n, lab = connected_components(A, directed=False)
    if n <= 1:
        return None
    reach = np.zeros(n, bool)
    for p in mesh.info.get("foam_patches") or []:
        if p["name"] in open_patches and p["n"]:
            reach[lab[mesh.owner[p["start"]:p["start"] + p["n"]]]] = True
    if not reach.any() or reach.all():
        return None
    keepm = reach[lab]
    g = mesh.geometry()
    drop = ~keepm
    sizes = np.bincount(lab[drop], minlength=n)
    big = int(np.argmax(sizes))
    return {"keep": np.nonzero(keepm)[0], "n_pockets": int((~reach).sum()), "cells": int(drop.sum()),
            "volume_mm3": float(g["V"][drop].sum()),
            "at": [round(float(v), 1) for v in g["C"][lab == big].mean(axis=0)]}


# snappyHexMesh's memory, an estimate to calibrate with mesh.snappy.memory.peak_mb: every rank holds the whole
# surface (triangles, its search tree, the feature edges) and a share of the cells
RANK_BASE_MB = 50.0
TRI_KB = 0.55                    # per surface triangle, on every rank (the surface, its octree, the feature edges)
CELL_KB = 1.6                    # per cell, over all ranks
# fitted to the measured peaks of the coarse S50 (3.9 M cells, 0.74-0.76 M triangles; 2026.11.13): refining 7.13 GB
# on 2 ranks (carbonio), 8.5-9.4 GB on 6 (mochi); snapping 5.9 against 6.8-8.3 GB: about 0.4 GB per extra rank on
# ~6 GB that grows with the cells. The earlier '18 ranks killed in 58 GB' were crashes (SIGSEGV in doSnap)
MEM_FILL = 0.85                  # at most this share of the job's memory


def memory_estimate(procs: int, cells: float | None, triangles: int | None) -> dict:
    """{per_rank_mb, cells_mb, total_mb} of snappyHexMesh on procs ranks (an estimate)."""
    per = RANK_BASE_MB + TRI_KB * float(triangles or 1e6) / 1024
    cm = CELL_KB * float(cells or 0) / 1024
    return {"per_rank_mb": round(per), "cells_mb": round(cm), "total_mb": round(procs * per + cm),
            "triangles": int(triangles) if triangles else None, "cells_estimate": int(cells) if cells else None}


KILL_LOW = 0.5      # a snappyHexMesh killed (signal 9) below this share of the job's memory: not the memory limit


def meshing_procs(procs: int, cells: float | None, ntri: int, lim: float | None, given: bool) -> tuple[int, dict, str | None]:
    """snappyHexMesh's ranks within the job's memory (lim, MB): fewer than procs when the estimate does not fit and
    mesh.procs was not given. Returns (ranks, the estimate for them with limit_mb and procs, a note or None)."""
    mem = memory_estimate(procs, cells, ntri)
    note = None
    if lim and not given and procs > 1 and mem["total_mb"] > MEM_FILL * lim:
        fit = max([p for p in range(1, procs + 1) if memory_estimate(p, cells, ntri)["total_mb"] <= MEM_FILL * lim],
                  default=1)
        note = (f"snappyHexMesh on {fit} rank(s) instead of {procs}: every rank holds the whole surface ({ntri:,} "
                f"triangles, ~{mem['per_rank_mb'] / 1024:.2g} GB a rank) and {procs} would need ~{mem['total_mb'] / 1024:.3g}"
                f" GB of this job's {lim / 1024:.3g} GB (an estimate: mesh.procs sets the meshing ranks; the solver "
                "keeps its own)")
        procs = fit
        mem = memory_estimate(procs, cells, ntri)
    elif lim and mem["total_mb"] > MEM_FILL * lim:
        note = (f"snappyHexMesh may run out of memory: ~{mem['total_mb'] / 1024:.3g} GB estimated for {procs} rank(s) "
                f"({ntri:,} triangles on every rank, ~{(cells or 0) / 1e6:.2g} M cells) against {lim / 1024:.3g} GB: "
                "fewer meshing ranks (mesh.procs) or more memory (run.mem)")
    mem.update(limit_mb=int(lim) if lim else None, procs=procs)
    return procs, mem, note


def inward_cells(mesh) -> dict | None:
    """The cells behind boundary faces cfdt's quality check finds pointing into them (PolyMesh.quality's
    inward_face_ids), when there are few and they lie on walls: as wrong_oriented_cells."""
    q = mesh.quality()
    ids = np.asarray(q.get("inward_face_ids") or [], np.int64)
    if not len(ids) or q.get("inward_boundary_faces", 0) > ORIENT_MAX_FACES:
        return None
    ni = mesh.ninternal
    walls = [p for p in mesh.info.get("foam_patches") or [] if p.get("type") == "wall"]
    count = {}
    for p in walls:
        k = int(((ids >= p["start"]) & (ids < p["start"] + p["n"])).sum())
        if k:
            count[p["name"]] = k
    if not count:
        return None
    cells = np.unique(mesh.owner[ids])
    g = mesh.geometry()
    return {"cells": cells, "faces": int(len(ids)), "volume_mm3": float(np.abs(g["V"][cells]).sum()),
            "at": [np.round(g["C"][c], 1).tolist() for c in cells[:5]], "patch": max(count, key=count.get)}


def merge_bad(a: dict | None, b: dict | None) -> dict | None:
    """Two sets of cells to remove (wrong_oriented_cells, inward_cells) as one; the first's wall takes the faces."""
    if not a or not b:
        return a or b
    cells = np.unique(np.concatenate([a["cells"], b["cells"]]))
    return {"cells": cells, "faces": a["faces"] + b["faces"], "volume_mm3": a["volume_mm3"] + b["volume_mm3"],
            "at": (a["at"] + b["at"])[:5], "patch": a["patch"]}


ORIENT_MAX_FACES = 20


def wrong_oriented_cells(sd: Path, d: Path, mesh, cm: dict) -> dict | None:
    """The cells around the faces checkMesh wrote as incorrectly oriented (its face-pyramids check), when there are
    few (ORIENT_MAX_FACES) and they touch a wall: {cells, faces, volume_mm3, at, patch (the wall their exposed faces
    join)}. None otherwise (the mesh is kept as it is, and the warnings say checkMesh fails)."""
    errs = " ".join(cm.get("errors") or [])
    if "incorrectly oriented" not in errs and "pyramid" not in errs.lower():
        return None
    try:
        log = (Path(sd) / "log.checkMesh").read_text(errors="replace")
    except OSError:
        return None
    names = re.findall(r"faces with incorrect orientation to set (\S+)", log) or ["wrongOrientedFaces"]
    faces = []
    from .foamio import read_labels
    for nm in dict.fromkeys(names):
        f = Path(d) / "sets" / nm
        if f.is_file():
            try:
                faces += read_labels(f).tolist()
            except (OSError, ValueError):
                return None
    faces = np.unique(np.asarray(faces, np.int64))
    if not len(faces) or len(faces) > ORIENT_MAX_FACES:
        return None
    ni = mesh.ninternal
    cells = set(mesh.owner[faces].tolist()) | set(mesh.neighbour[faces[faces < ni]].tolist())
    cells = np.array(sorted(cells), np.int64)
    # the wall their exposed faces join: the wall patch among the boundary faces of these cells (most faces)
    bmask = np.isin(mesh.owner[ni:], cells)
    walls = {p["name"]: p for p in mesh.info.get("foam_patches") or [] if p.get("type") == "wall"}
    count = {}
    for p in walls.values():
        k = int(bmask[p["start"] - ni:p["start"] - ni + p["n"]].sum())
        if k:
            count[p["name"]] = k
    if not count:
        return None                                      # not at a wall: leave it
    g = mesh.geometry()
    return {"cells": cells, "faces": int(len(faces)), "volume_mm3": float(np.abs(g["V"][cells]).sum()),
            "at": [np.round(g["C"][c], 1).tolist() for c in cells[:5]], "patch": max(count, key=count.get)}


NOLAYERS = "_nolayers"


def touching_tags(surf: list, tags: set) -> set:
    """CAD faces (tags) of the triangulated surface that share a vertex with any face in tags (not those)."""
    if not tags:
        return set()
    verts = set()
    for tg, tri in surf:
        if tg in tags:
            verts.update(np.unique(tri).tolist())
    out = set()
    for tg, tri in surf:
        if tg not in tags and len(tri) and not verts.isdisjoint(np.unique(tri).tolist()):
            out.add(int(tg))
    return out


def _gap_text(gaps: list) -> str:
    if not gaps:
        return "No narrow gaps were found between facing walls."
    g = gaps[0]
    return (f"Narrowest gaps: {len(gaps)} place(s), e.g. {g.get('width_mm')} mm at {g.get('at')}." if isinstance(g, dict)
            else f"Narrow gaps: {gaps[:3]}.")


def mesh_snappy(study: dict, folder: Path):
    """The snappyHexMesh mesh; a MeshError carries what was found on the way (.notes: narrow gaps, holes, zones in
    gaps), so a failed run still reports it in its warnings."""
    notes: list = []
    try:
        return _mesh_snappy(study, folder, notes)
    except MeshError as exc:
        exc.notes = list(notes)
        raise
    except Exception as exc:  # noqa: BLE001 (foam.Killed and others: keep what was found)
        if type(exc).__name__ == "Killed":
            exc.notes = list(notes)
        raise


_STAGES = ((r"Refinement phase|Refining surface|Removing mesh beyond surface", "refining the mesh"),
           (r"Snapping phase|Snap phase|Morph phase|Snapping to features", "snapping to the surface"),
           (r"layer addition|Adding layers|Layer addition", "adding prism layers"))


def stage_of(text: str) -> str | None:
    """The snappyHexMesh phase a log stopped in."""
    best, at = None, -1
    for pat, what in _STAGES:
        hits = [m.start() for m in re.finditer(pat, text, re.I)]
        if hits and hits[-1] > at:
            best, at = what, hits[-1]
    return best


def _mesh_snappy(study: dict, folder: Path, notes: list):
    from . import foam
    from .executor import procs_of, timeout_s
    from .select import Groups, assign_bcs

    folder = Path(folder)
    m = study.get("mesh") or {}
    external = study.get("domain", {}).get("kind") == "external"
    box = list(map(float, study["domain"]["box"])) if external else None
    h = float(m["size"])
    sf = m.get("surface", h / 8)
    smin = float(min(sf) if isinstance(sf, list) else sf)
    smax = float(max(sf) if isinstance(sf, list) else sf)
    surface_premesh.unmeshed = []
    surface_premesh.stl = None
    pts, surf, ipt, pbb = surface_premesh(study, folder, 2 * smax, smin / 4, box)
    meta = dict(getattr(surface_premesh, "meta", {}) or {})
    # in_box / in_cyl selectors take exactly the triangles inside: split the faces they cut
    from .select import split_regions
    surf, meta_info, split_notes = split_regions(pts, surf, {t: {"on": "part", **meta.get(t, {})} for t, _ in surf}, study)
    notes += split_notes
    if external:
        st = settings(study, True, box, pbb)
    else:
        st = settings(study, False, list(pbb[0]) + list(pbb[1]), pbb)
    # CAD faces that are surfaces of revolution about each rotation axis of the study (walls with their own
    # rotation move along them: case.own_rotation_velocity)
    from .case import revolution_tags, rotation_key
    axes = {}
    for z in study.get("rotating") or []:
        axes[rotation_key(z["axis"], z.get("center"))] = (z["axis"], z.get("center"))
    for bc in study.get("bcs") or []:
        r = bc.get("rotation")
        if isinstance(r, dict) and "axis" in r:
            axes[rotation_key(r["axis"], r.get("center"))] = (r["axis"], r.get("center"))
    rev_tags = {k: revolution_tags(pts, surf, ax, c) for k, (ax, c) in axes.items()}
    # a closed surface, or the fluid region leaks (internal flow: out to the background box)
    notes += list(getattr(surface_premesh, "notes", []) or [])
    health = surface_health(pts, surf)
    unmeshed = list(getattr(surface_premesh, "unmeshed", []) or [])
    leak_hint = ""
    if unmeshed:
        leak_hint += (f" Gmsh could not triangulate {len(unmeshed)} CAD face(s) of the part (e.g. face {unmeshed[0]['face']} "
                      f"near {unmeshed[0]['at']} mm): the surface has holes there.")
    if health["open_edges"] and health.get("open_length_mm", 1e9) < smin and not unmeshed:
        # a seam where two CAD faces' triangulations do not share their nodes (fluid_s50_df2.step: B-rep closed,
        # 3 edges between faces 96 and 101): shorter than a surface cell, snappy does not see it
        leak_hint += (f" A seam of {health['open_edges']} triangle edges ({health['open_length_mm']:.3g} mm in all, "
                      f"less than a surface cell) between CAD faces {health['faces'][:8]} near "
                      f"{', '.join(map(str, health['at'][:2]))} mm: the triangulations of two faces do not share "
                      "their nodes there; harmless unless the fluid leaks.")
    elif health["open_edges"]:
        leak_hint += (f" The part's surface is not closed: {health['open_edges']} open edges (near "
                      f"{', '.join(map(str, health['at'][:3]))} mm; CAD faces {health['faces'][:8]}).")
    seam_only = bool(health["open_edges"]) and health.get("open_length_mm", 1e9) < smin and not unmeshed
    if leak_hint and seam_only:
        notes.append(leak_hint.strip())
    elif leak_hint:
        notes.append(leak_hint.strip() + " snappyHexMesh's fluid region can leak through such holes: fix the geometry "
                     "(fuse the bodies, close the faces) or coarsen mesh.surface there")
    if health["nonmanifold_edges"]:
        notes.append(f"{health['nonmanifold_edges']} edges of the part's surface are shared by more than two faces "
                     "(bodies touching along a line): snappyHexMesh may pinch or leak there; fuse them or move them apart")
    # no outsidePoint: with one, OpenFOAM 14 keeps every region but the outside point's (meshRefinement.C,
    # findRegions), so closed pockets (inside blades, a hub) stay and zonify stops ('For region 1 haven't set cell
    # zone', the pump on carbonio, 2026.10.31); a leak is still kept, since the inside point's region wins
    opt = None
    dropped = {}
    if external:
        pts, surf, dropped, nn = cut_at_box(pts, surf, box, st["surface_mm"][0])
        notes += nn
        for side in touching(pts, surf, box, dropped):
            notes.append(f"the part touches the domain side {side} only at an edge or a point: snappyHexMesh pinches "
                         "cells there; let the part cross the side a little (1 mm) or end on it with a flat face")
    # bcs on the part's surface (and the box's sides), as on a Gmsh mesh
    info = {t: dict(meta_info.get(t, {"on": "part"})) for t, _ in surf}
    allp, alls = pts, list(surf)
    if external:
        V, bs, binfo = box_triangles(box, len(pts))
        allp = np.concatenate([pts, V])
        alls += bs
        info.update(binfo)
    tags = np.concatenate([np.full(len(t), tg) for tg, t in alls])
    rings = np.concatenate([t[:, ::-1] if (external and info[tg]["on"] == "part") else t for tg, t in alls])
    groups = Groups(allp, rings, tags, info, external)
    patches, selection, warns = assign_bcs(groups, study, [])
    # regions of the OBJ (part faces) and patches of the background box
    tri_of = dict(surf)
    regions, box_patches, of_names = [], [], {}
    # mesh.layers.at_openings false: the wall faces that touch an inlet, outlet or opening get no layers (layers
    # can fold cells where they end at an open patch: S50, 2026.11.01). They go to a region of their own whose
    # patch is merged back into their bc when the mesh is read
    near_open = set()
    if st["layers"] and (m.get("layers") or {}).get("at_openings", True) is False:
        open_tags = {t for p in patches if p["kind"] in ("inlet", "outlet", "opening") for t in p["tags"]
                     if info[t]["on"] == "part"}
        near_open = touching_tags(surf, open_tags)
    for k, p in enumerate(patches):
        pt = [t for t in p["tags"] if info[t]["on"] == "part"]
        bt = [t for t in p["tags"] if info[t]["on"] == "box"]
        cut = [t for t in pt if t in near_open] if p["kind"] == "wall" else []
        rest = [t for t in pt if t not in cut]
        if rest:
            regions.append((f"r{k}", p["name"], p["type"], rest))
            for alias in (p["name"], f"{PART}_r{k}", PART):
                of_names.setdefault(alias, (k, rest))
        if cut:
            nm_ = p["name"] + NOLAYERS
            regions.append((f"r{k}o", nm_, p["type"], cut))
            for alias in (nm_, f"{PART}_r{k}o"):
                of_names[alias] = (k, cut)
            notes.append(f"no prism layers on {len(cut)} face(s) of {p['name']!r} touching an inlet or outlet "
                         "(mesh.layers.at_openings false)")
        pt = rest + cut
        if bt:
            nm = p["name"] if not pt else p["name"] + "_box"
            box_patches.append((nm, p["type"], [info[t]["box"] for t in bt]))
            of_names[nm] = (k, bt)
    if len(regions) > 1:
        of_names.pop(PART, None)
    # layers: the part's walls by default, or the bcs named in layers.on
    lay_on = (m.get("layers") or {}).get("on")
    layer_patches = []
    if st["layers"]:
        for k, p in enumerate(patches):
            pt = any(info[t]["on"] == "part" for t in p["tags"])
            bt = any(info[t]["on"] == "box" for t in p["tags"])
            if (lay_on is None and p["kind"] == "wall" and pt) or (lay_on and p["name"] in lay_on):
                if pt:
                    layer_patches += [p["name"], f"{PART}_r{k}"]
                if bt and lay_on:
                    layer_patches.append(p["name"] if not pt else p["name"] + "_box")
    # porous and rotating zones as snapped cellZones
    zones = []
    for z in list(study.get("porous") or []) + list(study.get("rotating") or []):
        reg = z.get("region") or {"cylinder": {k: z[k] for k in ("center", "axis", "radius", "span") if k in z}}
        e = {"name": z["name"]}
        dims = []
        if "box" in reg:
            e.update(shape="box", box=list(map(float, reg["box"])))
            dims = list(np.asarray(reg["box"][3:], float) - np.asarray(reg["box"][:3], float))
        elif "sphere" in reg:
            e.update(shape="sphere", center=list(map(float, reg["sphere"]["center"])), radius=float(reg["sphere"]["radius"]))
            dims = [2 * float(reg["sphere"]["radius"])]
        else:
            c = reg["cylinder"]
            a = np.asarray(c["axis"], float)
            a /= np.linalg.norm(a)
            lo_, hi_ = (np.asarray(st["lo"]), np.asarray(st["hi"]))
            big = float(np.linalg.norm(hi_ - lo_))
            s0, s1 = c.get("span", [-big, big])
            ctr = np.asarray(c.get("center", [0, 0, 0]), float)
            e.update(shape="cylinder", p1=(ctr + s0 * a).tolist(), p2=(ctr + s1 * a).tolist(), radius=float(c["radius"]))
            dims = [2 * float(c["radius"]), float(s1 - s0)]
        e["level"] = min(max(st["surface"][0], level_for(st["h0"], min(dims) / 6)), st["surface"][1] + 1)
        zones.append(e)
    # gaps narrower than three of the finest cells snappyHexMesh may make there
    h_gap = st["h0"] / 2 ** (st["surface"][1] + st["gap"])
    gaps = narrow_gaps(pts, surf, external, 3 * h_gap)
    zone_gap_text = ""
    for z in zones:
        near = [gp for gp in gaps if _near_zone_edge(z, np.asarray(gp["at"], float), 2 * max(h_gap, gp["width_mm"]))]
        if near:
            where = ", ".join(f"{gp['width_mm']} mm at {gp['at']}" for gp in near[:3])
            msg = (f"the boundary of zone {z['name']!r} runs through narrow gaps ({where}): "
                   "snappyHexMesh cannot close a zone inside a gap a few cells wide; move the zone's edge into open fluid "
                   "or into the solid")
            notes.append(msg)
            zone_gap_text += msg[0].upper() + msg[1:] + ". "
    # files
    sd = folder / "snappy"
    if sd.exists():
        shutil.rmtree(sd)
    for d in ("system", "constant/geometry", "0"):
        (sd / d).mkdir(parents=True, exist_ok=True)
    write_obj(sd / "constant" / "geometry" / f"{PART}.obj", pts, [(g, np.concatenate([tri_of[t] for t in tt]))
                                                                  for g, _, _, tt in regions])
    for e in st["regions"]:
        if e["shape"] == "annulus":
            annulus_obj(sd / "constant" / "geometry" / f"{e['name']}.obj", e)
    (sd / "system" / "controlDict").write_text(control_dict())
    (sd / "system" / "blockMeshDict").write_text(block_mesh_dict(st, box_patches, not external))
    (sd / "system" / "surfaceFeaturesDict").write_text(_hdr("surfaceFeaturesDict") +
                                                       f"surfaces (\"{PART}.obj\");\n\nincludedAngle   150;\n")
    foam.STAGE_OF = stage_of
    m_procs = (study.get("mesh") or {}).get("procs")
    want = int(m_procs) if m_procs else procs_of(study)
    # a machine's own cap on snappyHexMesh's ranks (CFDT_SNAPPY_PROCS, config/env): on mochi (x86, Open MPI 5.0.10,
    # 2026.11.13) the coarse S50 crashed in doSnap on 6 ranks for three of seven variants and meshed on 2 (carbonio,
    # same build and MPI); mesh.procs in a study still wins
    try:
        cap_sn = int(os.environ.get("CFDT_SNAPPY_PROCS", "") or 0)
    except ValueError:
        cap_sn = 0
    if cap_sn > 0 and not m_procs and want > cap_sn:
        notes.append(f"snappyHexMesh on {cap_sn} rank(s) (CFDT_SNAPPY_PROCS) instead of {want}")
        want = cap_sn
    procs, cap_note = foam.local_procs(want)
    if cap_note:
        notes.append("snappyHexMesh: " + cap_note)
    # every rank loads the whole surface and its feature edges: the memory grows with the ranks (S50 on mochi,
    # 2026.11.12: killed while snapping at 8.3 M and again at 3.7-4.2 M cells with 18 ranks in 58 GB)
    ntri = int(sum(len(v) for v in tri_of.values()))
    from .executor import cell_estimate
    try:
        cells_est = cell_estimate(study)
    except Exception:  # noqa: BLE001
        cells_est = None
    try:
        from llmt_runtime.memory import memory_limit_mb
        lim = memory_limit_mb()
    except Exception:  # noqa: BLE001
        lim = None
    procs, mem, note = meshing_procs(procs, cells_est, ntri, lim, bool(m_procs))
    if note:
        notes.append(note)
    snappy_memory = mem
    if procs > 1:
        (sd / "system" / "decomposeParDict").write_text(
            decompose_dict(procs, np.asarray(st["hi"], float) - np.asarray(st["lo"], float)))
    fm = foam.find_foam()
    if not fm or "error" in (fm or {}):
        raise MeshError((fm or {}).get("error", "snappy meshes need OpenFOAM (not found)"))
    tmo = timeout_s(study)
    reg3 = [(g, n, t) for g, n, t, _ in regions]
    attempts = []
    qual = st["quality"]
    merge_faces, flatness, attempt, quality_retried = True, 0.5, 0, False
    layers_dropped = False
    kept_layered = None
    crashes = []
    kills = []
    for layered in (True, False):
        quality_retried = False
        while True:
            for p in sd.glob("processor*"):
                shutil.rmtree(p, ignore_errors=True)
            shutil.rmtree(sd / "constant" / "polyMesh", ignore_errors=True)
            (sd / "system" / "snappyHexMeshDict").write_text(snappy_dict(st, reg3, ipt, layer_patches, zones, qual, layers_on=layered,
                                                                                outside_point=opt, merge_faces=merge_faces,
                                                                                flatness=flatness))
            (sd / "system" / "meshQualityDict").write_text(_hdr("meshQualityDict") +
                                                           "".join(f"{k} {v:g};\n" for k, v in qual.items()))
            foam._step(fm, "blockMesh", "log.blockMesh", sd, tmo)
            if not (sd / "constant" / "extendedFeatureEdgeMesh").is_dir() and st["features"] is not None:
                foam._step(fm, "surfaceFeatures", "log.surfaceFeatures", sd, tmo)
            if procs > 1:
                foam._step(fm, "decomposePar -force", "log.decomposePar", sd, tmo)
                for pd in sd.glob("processor*"):            # the surface and its edges, wherever the ranks look for them
                    for sub in ("geometry", "extendedFeatureEdgeMesh"):
                        if (sd / "constant" / sub).is_dir() and not (pd / "constant" / sub).exists():
                            shutil.copytree(sd / "constant" / sub, pd / "constant" / sub)
                rc = foam._step(fm, f"{foam.launch(procs)} snappyHexMesh -parallel",
                                "log.snappyHexMesh", sd, tmo, raise_on_error=False)
                log = parse_log(_read(sd / "log.snappyHexMesh"))
                if rc == 0:
                    foam._step(fm, "reconstructPar -constant", "log.reconstructPar", sd, tmo)
            else:
                rc = foam._step(fm, "snappyHexMesh", "log.snappyHexMesh", sd, tmo, raise_on_error=False)
                log = parse_log(_read(sd / "log.snappyHexMesh"))
            if rc == 0 and not log["finished"]:
                raise MeshError("snappyHexMesh left no finished log (log.snappyHexMesh): " + (_read(sd / "log.snappyHexMesh")[-1500:]
                                                                                              or "the file is missing"))
            if rc != 0 and foam.was_killed(_read(sd / "log.snappyHexMesh")[-30000:], rc):
                # killed from outside (carbonio, 8 GB, 2026.11.03: an MPI 'proc-aborted-strsignal' while adding
                # layers), not a meshing failure
                cells = list(log["cells"].values())
                pk = {k.split(":", 1)[1]: v for k, v in foam.PEAK_MB.items() if k.startswith("log.snappyHexMesh:")}
                peak = float(foam._LAST_PEAK[0] or 0.0)
                stg = stage_of(_read(sd / "log.snappyHexMesh"))
                if lim and peak and peak < KILL_LOW * lim:
                    # far below the job's limit: not the job's memory (mochi, Rogue DES, 2026-11-17: killed while
                    # snapping on 20 ranks at a measured 3.6 GB of 56 GB, marked out of memory with "give it 112G";
                    # the same geometry meshed on 6 ranks). A parallel fault, or a rank's spike between the samples
                    kills.append({"procs": procs, "stage": stg, "peak_mb": round(peak)})
                    what = (f"snappyHexMesh was killed{' while ' + stg if stg else ''} (signal 9) on {procs} rank(s) at a "
                            f"measured peak of {peak / 1024:.3g} GB of the job's {lim / 1024:.3g} GB (sampled every "
                            f"{foam.MEM_SAMPLE_S:g} s): probably not the job's memory limit")
                    if procs > 1 and len(kills) == 1:
                        nxt = max(1, procs // 3)
                        notes.append(f"{what}: made again on {nxt} rank(s)")
                        procs = nxt
                        if procs > 1:
                            (sd / "system" / "decomposeParDict").write_text(
                                decompose_dict(procs, np.asarray(st["hi"], float) - np.asarray(st["lo"], float)))
                        attempt += 1
                        continue
                    raise MeshError(f"{what}" + (f"; it was killed on {kills[0]['procs']} ranks first" if len(kills) > 1
                                                 else "") + f". Set mesh.procs lower (e.g. {max(1, procs // 3)}; 1 meshes "
                                    "in serial) or CFDT_SNAPPY_PROCS on this machine; more memory (run.mem) is unlikely "
                                    "to help.\n" + foam._tail(sd / "log.snappyHexMesh", 15))
                raise foam.Killed(foam.memory_hint("snappyHexMesh", stage_of(_read(sd / "log.snappyHexMesh")),
                                                   cells[-1] if cells else None) +
                                  (" Measured on this node: " + ", ".join(f"{k} {v / 1024:.3g} GB" for k, v in pk.items())
                                   if pk else "") +
                                  f". It ran on {procs} rank(s), each holding the whole surface ({ntri:,} triangles): "
                                  "fewer meshing ranks (mesh.procs, e.g. "
                                  f"{max(1, procs // 3)}) need less" + "\n" + foam._tail(sd / "log.snappyHexMesh", 15))
            txt_ = _read(sd / "log.snappyHexMesh")[-60000:] if rc != 0 else ""
            cr = foam.crash_of(txt_, rc) if rc != 0 else None
            if cr and "checkFaceFlatness" in txt_ and flatness > -1:
                cr = None                       # a known one, made again below without the flatness check
            if cr:
                # a crash (SIGSEGV, SIGABRT, SIGFPE), not a memory kill (mochi, S50 coarse base and standard recipe,
                # 2026.11.13: SIGSEGV in snappySnapDriver::doSnap at 8.7 GB of 58 GB with 6 and 18 ranks; the same
                # study meshes on spark1 and spark2): once more in serial, which tells a parallel fault from one
                # of this machine's OpenFOAM build
                import socket
                stg = stage_of(_read(sd / "log.snappyHexMesh"))
                build = foam.build_of(sd / "log.snappyHexMesh")
                where = f"{socket.gethostname()}, OpenFOAM {build or '?'}"
                msg = foam.crash_message("snappyHexMesh", cr, stg)
                crashes.append({"procs": procs, "signal": cr["name"], "in": cr.get("in"), "stage": stg,
                                "build": build, "host": socket.gethostname()})
                if procs > 1:
                    # the crash follows the decomposition (mochi coarse S50, 2026.11.13: 6 ranks crashed for three
                    # variants and meshed for four; carbonio meshed them on 2): fewer ranks first, then serial
                    nxt = max(2, procs // 3) if procs > 2 and not any(c["procs"] <= 2 for c in crashes[:-1]) else 1
                    notes.append(f"{msg} on {procs} ranks ({where}): made again on "
                                 + ("1 rank (serial)" if nxt == 1 else f"{nxt} ranks (another decomposition)"))
                    procs = nxt
                    if procs > 1:
                        (sd / "system" / "decomposeParDict").write_text(
                            decompose_dict(procs, np.asarray(st["hi"], float) - np.asarray(st["lo"], float)))
                    attempt += 1
                    continue
                raise MeshError(f"{msg} ({where}" + (f"; it crashed on {' and '.join(str(c['procs']) for c in crashes[:-1])} "
                                                    "ranks too" if len(crashes) > 1 else "") + "). A fault in snappyHexMesh, not in the study's size: "
                                "if the same study meshes on another machine, this machine's OpenFOAM build is the "
                                "suspect (run.host another machine meanwhile); else change the mesh where it snaps "
                                "(mesh.surface, mesh.gap, refinement near narrow gaps).\n" +
                                foam._tail(sd / "log.snappyHexMesh", 15))
            if rc != 0 or "fatal" in log:
                text = log.get("fatal") or foam._tail(sd / "log.snappyHexMesh")
                if "checkFaceFlatness" in text and flatness > -1:
                    # a degenerate face (zero area, in a narrow gap) made the flatness check divide by zero: the
                    # floating point trap stops snappyHexMesh (s180 gap05 on mochi, 2026.10.31). Again without it
                    flatness = -1.0
                    attempt += 1
                    notes.append("snappyHexMesh stopped on a floating point exception in its face-flatness check "
                                 "(degenerate faces in a narrow gap): made again with minFaceFlatness -1 (that check off)")
                    continue
                if "Multiple outside loops" in text and merge_faces:
                    # combineFaces could not merge the boundary faces at a narrow gap (layer addition): again without
                    merge_faces = False
                    attempt += 1
                    notes.append("snappyHexMesh stopped merging faces at a narrow gap ('Multiple outside loops'): made "
                                 "again with addLayersControls mergeFaces false")
                    continue
                hint = ""                   # first, so the result's 3000-character error keeps it
                if "Multiple outside loops" in text:
                    hint = ("This happens where two walls are much closer than the surface cells: " + _gap_text(gaps) +
                            " Open such gaps to at least three surface cells, or close them.")
                elif "haven't set cell zone" in text:
                    hint = ("snappyHexMesh could not tell which side of a zone's boundary some cells are on: a rotating or "
                            "porous zone whose edge runs through a gap narrower than the surface cells, or cells cut off "
                            "between walls. " + zone_gap_text + "Put the zone's edges in open fluid or in the solid "
                            "casing, or refine the gap.")
                elif "checkFaceFlatness" in text:
                    hint = ("snappyHexMesh hit a degenerate face even with the flatness check off: " + _gap_text(gaps) +
                            " Open or close the gap.")
                hint += leak_hint
                raise MeshError(("cfdt: " + hint.strip() + "\n" if hint.strip() else "") + "snappyHexMesh stopped:\n" +
                                text[-2400:])
            foam._step(fm, "checkMesh", "log.checkMesh", sd, min(tmo, 1800), raise_on_error=False)
            from .foamio import parse_checkmesh
            cm = parse_checkmesh((sd / "log.checkMesh").read_text(errors="replace"))
            rec = {"attempt": attempt + 1, "quality": {"maxNonOrtho": qual["maxNonOrtho"],
                                                       "maxInternalSkewness": qual["maxInternalSkewness"]},
                   "checkMesh": {k: cm[k] for k in ("ok", "failed_checks", "errors", "max_non_orthogonality", "max_skewness",
                                                    "min_volume", "cells") if k in cm},
                   "illegal_faces": log["illegal_faces"], "cells": log["cells"]}
            attempts.append(rec)
            if cm.get("ok") and not log["illegal_faces"]:
                break
            if quality_retried or not st["retry"]:
                break
            quality_retried = True
            attempt += 1
            qual = stricter(qual)
            notes.append("the first mesh failed checkMesh or had illegal faces: made again with stricter quality settings")
        # read it back; tags per face from the surface it lies on
        d = sd / "constant" / "polyMesh"
        mesh = from_foam(d)
        open_names = {nm for nm, (k, _) in of_names.items() if patches[k]["kind"] in ("inlet", "outlet", "opening")}
        pockets = cut_off_regions(mesh, open_names)
        # a few cells checkMesh finds inverted (its face pyramids) after the stricter retry: removed, their exposed
        # faces joining the wall they touch (coarse S50 noholes / rot0 on mochi, 2026.11.12: one inverted boundary
        # face at [5.4, -60.1, 33.8] in the impeller's tip gap, after both attempts)
        bad = wrong_oriented_cells(sd, d, mesh, attempts[-1]["checkMesh"] if attempts else {})
        # and those cfdt's own check finds pointing into their cells (a boundary face's pyramid below -1e-6 mm3) that
        # checkMesh passes: every completed coarse S50 mesh (mochi, carbonio, 2026.11.13) stopped on one at
        # [5.4, -60.1, 33.8] mm, which checkMesh did not report, so the step above never ran
        bad = merge_bad(bad, inward_cells(mesh))
        if pockets or bad:
            # cells cut off from every inlet and outlet (closed pockets in narrow gaps): their pressure has no
            # reference, the solver's first pressure solve gives NaN (s180, 2026.10.31: 75 regions). Remove them
            keepm = np.zeros(mesh.ncells, bool)
            keepm[pockets["keep"] if pockets else np.arange(mesh.ncells)] = True
            if bad:
                keepm[bad["cells"]] = False
            keep = np.nonzero(keepm)[0]
            sets = d / "sets"
            sets.mkdir(exist_ok=True)
            (sets / "cfdtKeep").write_text(_hdr("cfdtKeep", "cellSet", "constant/polyMesh/sets") +
                                           f"{len(keep)}\n(\n" + "\n".join(map(str, keep.tolist())) + "\n)\n")
            foam._step(fm, "subsetMesh -cellSet cfdtKeep -overwrite -noFields" +
                       (f" -patch {bad['patch']}" if bad else ""), "log.subsetMesh", sd, tmo)
            # the sets index the mesh before the subset: stale now (decomposePar stops on them: 'Illegal content
            # ... of set keep', s50_sliding_v14 on Perlmutter, 2026.11.13)
            shutil.rmtree(sets, ignore_errors=True)
            if pockets:
                notes.append(f"removed {pockets['n_pockets']} pocket(s) of the mesh cut off from every inlet and outlet "
                             f"({pockets['cells']} cells, {pockets['volume_mm3']:.4g} mm3, e.g. near {pockets['at']} mm): "
                             "snappyHexMesh closed them off in narrow gaps; left in, they make the pressure solver fail (NaN)")
            mesh = from_foam(d)
            if pockets:
                mesh.info["regions_removed"] = {k: pockets[k] for k in ("n_pockets", "cells", "volume_mm3", "at")}
            if bad:
                foam._step(fm, "checkMesh", "log.checkMesh", sd, min(tmo, 1800), raise_on_error=False)
                from .foamio import parse_checkmesh
                cm2 = parse_checkmesh((sd / "log.checkMesh").read_text(errors="replace"))
                attempts[-1]["checkMesh_after_removal"] = {k: cm2[k] for k in ("ok", "failed_checks", "errors")
                                                           if k in cm2}
                attempts[-1]["checkMesh"] = {**attempts[-1]["checkMesh"], **{k: cm2[k] for k in (
                    "ok", "failed_checks", "errors", "max_non_orthogonality", "max_skewness", "min_volume", "cells")
                    if k in cm2}}
                mesh.info["inverted_cells_removed"] = {k: bad[k] for k in ("faces", "volume_mm3", "at", "patch")}
                mesh.info["inverted_cells_removed"]["cells"] = int(len(bad["cells"]))
                notes.append(f"removed {len(bad['cells'])} cell(s) found inverted after the stricter retry (checkMesh's "
                             f"face pyramids, or a boundary face pointing into its cell; {bad['faces']} face(s), "
                             f"{bad['volume_mm3']:.3g} mm3, at "
                             f"{'; '.join(map(str, bad['at'][:3]))} mm); their exposed faces join wall {bad['patch']!r}. "
                             "checkMesh after: " + ("passes" if cm2.get("ok") else
                                                    "; ".join(e.strip("* ") for e in cm2.get("errors", [])[:2])
                                                    or "fails"))
        # prism layers can fold cells where a layered wall meets an inlet or outlet (S50, 2026.11.01: 92 degrees
        # 0.3 mm inside the outlet plane): such a mesh is made again without layers rather than rejected. So is one
        # that fails checkMesh (s50_Q40_vol_n35, 2026.11.03: 3 faces incorrectly oriented, worst 84 degrees); if the
        # mesh without layers fails checkMesh too, the layers were not the cause and the layered mesh is kept
        q_ = mesh.quality()
        cm_ = attempts[-1]["checkMesh"] if attempts else {"ok": True}
        if not layered and kept_layered is not None:
            if cm_.get("ok", True) or not q_["ok"]:
                notes.append("without prism layers the mesh passes checkMesh: it is used")
            else:
                # the layered one back (its files, cell zones and log)
                shutil.rmtree(d, ignore_errors=True)
                shutil.copytree(kept_layered["dir"], d)
                shutil.copyfile(kept_layered["log"], sd / "log.snappyHexMesh")
                mesh = kept_layered["mesh"]
                attempts.append(kept_layered["attempt"])
                layers_dropped = False
                notes.append("without prism layers the mesh fails checkMesh as well (" +
                             "; ".join(cm_.get("errors", [])[:3]) + "): the layers were not the cause, so the mesh "
                             "with layers is kept")
            break
        if (q_["ok"] and cm_.get("ok", True)) or not (layered and st["layers"] and layer_patches):
            break
        where = "; ".join(f"{w['deg']} deg at {w['at']}" for w in (q_.get("worst_non_ortho") or [])[:6])
        if not q_["ok"]:
            notes.append(f"the mesh with prism layers had folded cells ({q_.get('non_ortho_over_70', 0)} faces above 70 "
                         f"degrees; {where} mm): made again without layers. To keep layers elsewhere, leave them off the "
                         "walls there (mesh.layers.at_openings false for walls touching inlets and outlets, or "
                         "mesh.layers.on)")
        else:
            errs_ = "; ".join(e.strip("* ").strip() for e in cm_.get("errors", [])[:4]) or \
                f"{cm_.get('failed_checks', '?')} failed checks"
            notes.append(f"the mesh with prism layers fails checkMesh ({errs_}; {q_.get('non_ortho_over_70', 0)} faces "
                         f"above 70 degrees" + (f": {where} mm" if where else "") + "): made again without layers. "
                         "To keep layers elsewhere, leave them off the walls there (mesh.layers.on, or "
                         "mesh.layers.at_openings false)")
            keep = sd / "polyMesh.layered"
            shutil.rmtree(keep, ignore_errors=True)
            shutil.copytree(d, keep)
            shutil.copyfile(sd / "log.snappyHexMesh", sd / "log.snappyHexMesh.layered")
            kept_layered = {"dir": keep, "log": sd / "log.snappyHexMesh.layered", "mesh": mesh, "attempt": attempts[-1]}
        layers_dropped = True
    if layers_dropped:
        st = dict(st, layers=None)
    fp = mesh.info["foam_patches"]
    ni = mesh.ninternal
    g = mesh.geometry()
    btag = np.zeros(mesh.nboundary, np.int64)
    out_patches = []
    seen = set()
    for P in fp:
        if P["n"] == 0:
            continue
        hit = of_names.get(P["name"])
        if hit is None:
            if P["name"] == "background" and not external:
                raise MeshError(
                    f"the fluid leaks out of the part: snappyHexMesh kept {P['n']} faces of the background box around "
                    "it, so its fluid region reached the outside through a hole or a gap narrower than the surface "
                    "cells." + leak_hint + " " + _gap_text(gaps) +
                    " Close the opening in the geometry (or fuse touching bodies), or open narrow gaps to at least "
                    "three surface cells.")
            raise MeshError(f"snappyHexMesh left {P['n']} faces in an unexpected patch {P['name']!r} "
                            "(the part may not separate the domain as expected, or the inside point is wrong)" +
                            leak_hint)
        k, tg = hit
        f = np.arange(P["start"], P["start"] + P["n"])
        btag[f - ni] = _nearest_tags(g["Cf"][f], tg, tri_of, pts, info, box)
        p = patches[k]
        new_tags = {int(t) for t in np.unique(btag[f - ni])}
        if P["name"].endswith(NOLAYERS) and out_patches and out_patches[-1]["_k"] == k:
            out_patches[-1]["tags"] = sorted(set(out_patches[-1]["tags"]) | new_tags)    # back into its bc
        else:
            out_patches.append({"name": P["name"][:-len(NOLAYERS)] if P["name"].endswith(NOLAYERS) else P["name"],
                                "type": p["type"], "kind": p["kind"], "bc": p["bc"], "tags": sorted(new_tags), "_k": k})
        seen.add(k)
    for op in out_patches:
        op.pop("_k", None)
    for k, p in enumerate(patches):
        if k not in seen:
            raise MeshError(f"bc {p['name']!r} has no faces in the snappyHexMesh mesh (its faces are smaller than the "
                            "surface cells, or outside the fluid): refine mesh.surface or check the selector")
    mesh.btag = btag
    mesh.tag_info = {int(t): v for t, v in info.items()}
    mesh.zones = {}
    snapped = _read_cell_zones(d)
    report = parse_log(_read(sd / "log.snappyHexMesh"))
    lay = dict(st["layers"]) if st["layers"] else None
    if lay and lay.get("stack_to_surface_cell", 0) > 1.5:
        notes.append(f"mesh.layers: the stack ({lay['total_mm']} mm) is {lay['stack_to_surface_cell']} of the finest surface "
                     "cells; snappyHexMesh tends to collapse stacks thicker than about one cell (fewer layers, or leave n out)")
    if lay and report.get("layers"):
        cov = {r["patch"]: {k: r[k] for k in ("faces", "layers", "thickness_mm", "thickness_pct")} for r in report["layers"]}
        lay["coverage"] = cov
        part_rows = [r for r in report["layers"] if r["patch"] in layer_patches]
        if part_rows:
            fa = sum(r["faces"] for r in part_rows)
            lay["coverage_pct"] = float(f"{sum(r['thickness_pct'] * r['faces'] for r in part_rows) / max(fa, 1):.3g}")
            lay["layers_mean"] = float(f"{sum(r['layers'] * r['faces'] for r in part_rows) / max(fa, 1):.3g}")
            for r in part_rows:
                if r["thickness_pct"] < 60:
                    notes.append(f"layers on {r['patch']!r} reached only {r['thickness_pct']:.0f} % of their thickness "
                                 f"({r['layers']:.2g} of {lay['n']} layers on average): check its sharp edges and gaps, "
                                 "or lower mesh.layers.feature_angle / growth")
    if gaps:
        notes.append(f"narrow gaps: {len(gaps)} place(s) where facing walls are closer than 3 of the finest cells "
                     f"({3 * h_gap:.3g} mm), e.g. {gaps[0]['width_mm']} mm at {gaps[0]['at']}: refine there (mesh.refine) "
                     "or raise mesh.gap")
    for a in attempts[-1:]:
        cm = a["checkMesh"]
        if not cm.get("ok", True):
            notes.append(f"checkMesh still fails ({cm.get('failed_checks', '?')} checks; max non-orthogonality "
                         f"{cm.get('max_non_orthogonality', '?')}, max skewness {cm.get('max_skewness', '?')})")
    mesh.info.update({
        "kind": "snappy", "structured": False, "empty_tags": [], "size": st["h0"],
        "snappy": {"background_cells": st["cells"], "cell_mm": st["h0"], "surface_levels": list(st["surface"]),
                   **({"caps_on_grid": st["aligned"]} if st.get("aligned") else {}),
                   "surface_mm": [float(f"{x:.4g}") for x in st["surface_mm"]],
                   "features_level": st["features"], "gap_level_increment": st["gap"],
                   "refine": [{k: v for k, v in e.items() if k in ("name", "shape", "level", "cell_mm")} for e in st["regions"]]
                   + [{"shape": "distance", "distance_mm": d_, "level": L} for d_, L in st["distance"]],
                   "zones": {z["name"]: {"level": z["level"], "cells": int(len(snapped.get(z["name"], [])))} for z in zones},
                   "cells_by_stage": report.get("cells", {}), "seconds": report.get("seconds"),
                   "illegal_faces": report.get("illegal_faces", 0), "gap_cells": report.get("gap_cells", 0),
                   "attempts": attempts, "narrow_gaps": gaps, "procs": procs,
                   **({"crashes": crashes} if crashes else {}),
                   "openfoam_build": foam.build_of(sd / "log.snappyHexMesh"),
                   "memory": {**snappy_memory, "peak_mb": {k.replace("log.", ""): v for k, v in foam.PEAK_MB.items()
                                                           if k.startswith(("log.snappyHexMesh", "log.blockMesh",
                                                                            "log.surfaceFeatures", "log.decomposePar",
                                                                            "log.reconstructPar", "log.checkMesh"))}}},
        **({"mesh_geometry": surface_premesh.stl} if getattr(surface_premesh, "stl", None) else {}),
        "assigned": (out_patches, selection, warns + notes),
        "snapped_zones": snapped, "revolution_tags": rev_tags})
    if lay:
        mesh.info["layers"] = lay
    return mesh


def _nearest_tags(Cf: np.ndarray, tags: list, tri_of: dict, pts: np.ndarray, info: dict, box) -> np.ndarray:
    """The tag of the surface face each mesh face lies on: box sides by their plane, part faces by the
    nearest of their triangles (exact distance to the 8 nearest by centre)."""
    tags = list(tags)
    if len(tags) == 1:
        return np.full(len(Cf), tags[0], np.int64)
    out = np.empty(len(Cf), np.int64)
    btags = [t for t in tags if info[t]["on"] == "box"]
    ptags = [t for t in tags if info[t]["on"] == "part"]
    if btags:
        lo, hi = np.asarray(box[:3], float), np.asarray(box[3:], float)
        dist = []
        for t in btags:
            i = BOX_SIDES.index(info[t]["box"])
            ax, val = i // 2, (lo if i % 2 == 0 else hi)[i // 2]
            dist.append(np.abs(Cf[:, ax] - val))
        dist = np.array(dist)
    if ptags:
        from scipy.spatial import cKDTree

        from .select import _point_triangle_distance
        T = np.concatenate([tri_of[t] for t in ptags])
        TT = np.concatenate([np.full(len(tri_of[t]), t) for t in ptags])
        C = pts[T].mean(axis=1)
        k = min(8, len(C))
        _, idx = cKDTree(C).query(Cf, k=k)
        idx = idx.reshape(len(Cf), -1)
        best = np.full(len(Cf), np.inf)
        bt = np.zeros(len(Cf), np.int64)
        for j in range(idx.shape[1]):
            tri = T[idx[:, j]]
            dd = _point_triangle_distance(Cf, pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]])
            better = dd < best
            best[better] = dd[better]
            bt[better] = TT[idx[better, j]]
        pdist = best
    if btags and ptags:
        bmin = dist.min(axis=0)
        out = np.where(bmin < pdist, np.array(btags)[dist.argmin(axis=0)], bt)
    elif btags:
        out = np.array(btags)[dist.argmin(axis=0)]
    else:
        out = bt
    return out
