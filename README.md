# cfd-translator

Turns a **CFD study** (a geometry, a fluid, a turbulence model, boundary conditions on chosen faces) into an [OpenFOAM](https://openfoam.org) case and checked results, deterministically. It includes a command line (`cfdt`), a Python API and an MCP server (`cfdt-mcp`), so LLM-based tools can set up flows as studies and get the numbers back with their checks.

It is the CFD counterpart of [build123d-translator](https://github.com/feranick/build123d-translator) and [fea-translator](https://github.com/feranick/fea-translator). An LLM writes the study (the flexible part). The translator computes everything else: the mesh and its polyMesh files, which faces form which patch, inlet profiles face by face, turbulence inlet values, the case dictionaries. A checker then confirms the result with closed-form and published benchmarks, mass and momentum balance on every run, solver convergence, and expected values. Geometries are build123d-translator goals, STEP files or closed triangle meshes (STL, OBJ, PLY), so the same face selectors name CAD features, CFD boundary conditions and FEA loads. External-flow results include the wall forces as fea-translator loads.

Scope:
- **Steady flow**, laminar or k-ω SST (wall functions).
- Internal flow (the geometry is the fluid) or external flow (a domain box minus the part), 3D or 2D.
- Incompressible by default (OpenFOAM `incompressibleFluid`).
- With `"energy": true`, temperature is solved too (OpenFOAM `fluid`):
  - air is a compressible perfect gas, from low speed to transonic;
  - water keeps a constant density;
  - walls can be heated or cooled;
  - `gravity` adds buoyancy (natural convection).

## Install

On the machine that runs OpenFOAM (carbonio, Ubuntu):

```bash
# OpenFOAM 14 (openfoam.org), once
sudo sh -c "wget -O - https://dl.openfoam.org/gpg.key > /etc/apt/trusted.gpg.d/openfoam.asc"
sudo add-apt-repository http://dl.openfoam.org/ubuntu
sudo apt update && sudo apt -y install openfoam14

# the package, in the shared venv (alias cad)
cd ~/Software && git clone https://github.com/feranick/cfd-translator.git    # or: cd cfd-translator && git pull
source ~/Software/build123d-translator/.venv/bin/activate
pip install -e "$HOME/Software/llmt-runtime"     # the translators' shared runtime, first (or: pip install -r requirements-standalone.txt)
pip install -e "$HOME/Software/cfd-translator[mesh,mcp,test]"
```

The executor's shared code (workers, out of memory, the SLURM layer: settings, job.sh and job.json, submission, job states, the queue, cancel; request names, version recording; the MCP server's stale handling and tool wrapper) comes from **llmt-runtime** (`llmt-runtime>=2026.11.18.5`, a floor: any later version works). Inside llm-translators, `llmt install` / `llmt update` / `llmt deploy` install it first from the umbrella's pinned copy.

On **Linux ARM (aarch64**, e.g. DGX Spark) PyPI has no Gmsh wheels, so the `mesh` extra skips it; use Ubuntu's (Gmsh 4.12 on 24.04) and link its Python module into the venv (the venv must use the system's Python version, 3.12 on 24.04):

```bash
sudo apt install -y python3-gmsh
ln -sf /usr/lib/python3/dist-packages/gmsh.py "$VIRTUAL_ENV/lib/python3.12/site-packages/gmsh.py"
python -c "import gmsh; print(gmsh.__version__)"
```

**3D pictures with VTK** (optional: `"quality": "high"` surfaces and isosurfaces; Matplotlib draws everything else): add the `render` extra (PyVista and VTK wheels, also for aarch64) and one way for VTK to draw without a screen. A GPU driver's EGL is used first (the DGX Sparks' NVIDIA driver provides it), then OSMesa, then an X display; without any of them cfdt runs the drawing under `xvfb-run`:

```bash
pip install -e "$HOME/Software/cfd-translator[mesh,mcp,test,render]"
sudo apt install -y libosmesa6        # or: libegl1 (with a GPU driver), or: xvfb
cfdt status                           # render: {vtk: <version>, offscreen: ...} once a picture was asked for
```

On ARM, check that openfoam.org has an arm64 package before installing (`apt-cache policy openfoam14` after adding the repository). Without OpenFOAM, the package still meshes, writes cases (`cfdt case`) and runs the 2D reference solver.

The translator finds OpenFOAM through `CFDT_FOAM=/opt/openfoam14/etc/bashrc` (or `PATH` when the shell is already sourced). Any file that sets up OpenFOAM works there, since each OpenFOAM command sources it first: on clusters, an env script that loads the modules and sources the bashrc (`~/software/openfoam/env-of14.sh`, other/supercomputers/clusters.md). Without that variable, it uses `foamRun` on the PATH, or else the newest `/opt/openfoam*/etc/bashrc`. OpenFOAM .org 11 or later is needed (`foamRun`, `solver incompressibleFluid`), and 14 is the target. Without OpenFOAM, the package's reference solver runs the 2D box studies (`--solver ref`). For `solve.backend: "esi"` (sliding meshes on ESI OpenFOAM's cyclicAMI; esi.py), `CFDT_FOAM_ESI` names ESI's etc/bashrc, else the newest `/usr/lib/openfoam/openfoam2*/etc/bashrc` (the openfoam.com packages) or `~/OpenFOAM/OpenFOAM-v2*/etc/bashrc`; it is sourced only for that backend's commands, never with OpenFOAM 14's.

```bash
cfdt status                 # versions; OpenFOAM, Gmsh, b3dt, feat found?
pytest -q                   # 50 tests: 47 run anywhere (19 with a fake SLURM), 3 need Gmsh or OpenFOAM
cfdt bench                  # benchmarks, pass/fail against known answers
cfdt bench cavity_re1000 pipe_turbulent chain_plate      # the slow and chained ones, by name
```

## Use

```bash
cfdt format > study_format.json          # the study format (what an LLM reads first)
cfdt validate examples/studies.json      # static checks with fixable messages
cfdt run examples/studies.json           # mesh, solve, check; results in ~/cfdt_runs/run_*/
cfdt case examples/studies.json pipe_laminar   # write the OpenFOAM case only (inspect, run by hand)
cfdt images ~/cfdt_runs/run_.../<study> [views.json]   # more pictures of a finished study, without solving again
```

Every run writes `<request>/<study>/case` (an ordinary OpenFOAM case: open `case.foam` in ParaView), `<study>_case.tgz` and `<study>.json`. Environment: `CFDT_OUT` (~/cfdt_runs), `CFDT_WORKERS` (2), `CFDT_TIMEOUT` (3600 s per study), `CFDT_SOLVER` (auto | foam | ref), `CFDT_PROCS` (MPI ranks; 1).

## Running on SLURM

With `CFDT_EXECUTOR=slurm`, each study becomes a SLURM job instead of running in the MCP server's own workers. This follows llm-translators' [docs/EXECUTION.md](https://github.com/feranick/llm-translators/blob/main/docs/EXECUTION.md). Studies from every chat then share the machine through one queue. A job keeps running when the conversation, the server or its ssh connection ends, and any later server process collects it.

**Settings:**

| variable | default | meaning |
|---|---|---|
| `CFDT_EXECUTOR` | `local` | `slurm`: studies become SLURM jobs |
| `CFDT_SLURM_MIN_MINUTES` | 0 | studies estimated below this run locally (the estimate validation returns) |
| `CFDT_SLURM_ARGS` | | extra `sbatch` arguments, split as a shell does (several in one value: `--nice=5 --nodelist=spark-5da5`); a `--mem` here wins over `CFDT_SLURM_MEM`, a `--nodelist`/`-w` over `CFDT_SLURM_NODE` |
| `CFDT_SLURM_MEM` | `auto` | the job's `--mem` (per node): `auto` from the cell estimate (2 GB + 4 GB per million cells, on several nodes 2 GB each + their share; 8G a node when unknown), a size, or `none` (SLURM's default) |
| `CFDT_SLURM_NODE` | `local` | in a cluster of several nodes: `local` keeps jobs on this machine's node (home folders not shared), `any`, or a node list |
| `CFDT_SLURM_TIME` | `timeout` | the job's `--time` (llmt-runtime's meanings): `timeout` = ceil(timeout/60) + 10 minutes; `max` = the partition's own limit (`UNLIMITED` where it has none); `estimate` = max(`CFDT_SLURM_TIME_MIN` 20, 3 × the study's time estimate + 10), at most `timeout`, each run's own timeout fitted inside it (a study with `run.timeout_s` or without an estimate takes `timeout`); a number of minutes (at least `timeout`) |
| `CFDT_EXIT_WHEN_STALE` | (shared installs) | `1`/`0`: a server whose release is no longer current exits when idle (STALE_SERVER) |
| `CFDT_STALE_CHECK_S` | `10` | seconds between two looks of the MCP server at the install (an idle stale server exits within about two) |
| `CFDT_RENDER` | `auto` | `matplotlib`: never use VTK (high-quality surfaces fall back to Matplotlib, isosurfaces are skipped) |
| `CFDT_RENDER_TIMEOUT` | 900 | seconds for the VTK drawing process |
| `CFDT_ISO_VOXELS` | 6e6 | grid points for an isosurface (finer: sharper vortices, more memory: ~150 bytes each) |
| `CFDT_SNAPPY_PROCS` | (none) | at most this many snappyHexMesh ranks on this machine (a study's mesh.procs wins); x86 machines with Open MPI 5 (mochi, carbonio): 2, where snappy crashed in doSnap on 6 |
| `CFDT_DIVERGE_CO` | `1e4` | a Courant number above it stops a run as diverged (also NaN residuals, and p/U initial residuals ≥ 0.5 for 30 transient steps in a row) |
| `CFDT_DIVERGE_WRITE_S` | `600` | how long a diverged transient run may take to write its fields (stopAt writeNow) before it is killed; 0 kills at once. The result's `diverged` lists the worst cells of those fields |
| `CFDT_CPU_WATCH_S` | 60 | in a SLURM job, how often it looks for other processes on its CPUs (`execution.cpu_sharing`, a warning, and `shared_cpus` in the progress) |
| `CFDT_PROCS` | 1 | MPI ranks per study (`--ntasks`); a study's `solve.procs` overrides it |
| `CFDT_TIMEOUT` | 3600 | seconds per study; the job asks for ceil(timeout/60) + 10 minutes (`CFDT_SLURM_TIME=timeout`, the default), so the translator stops itself first |
| `CFDT_MPIRUN` | `mpirun` | the MPI launcher; inside a job, OpenMPI's mpirun uses the allocation |
| `CFDT_SLURM_NODES` | `1` | the most nodes one job may use (llmt-runtime): a study whose ranks exceed a node's cores runs on `--nodes=K` with balanced `--ntasks-per-node`; `caps.procs` is a node's cores × K; memory is per node (`--mem`): `run.mem` is each node's, and the estimate gives each node 2 GB + its share of 4 GB per million cells (8G a node when unknown). Needs `CFDT_SLURM_NODE=any` (or a node list) and, on a cluster with several node kinds, `-p` / `-C` in `CFDT_SLURM_ARGS` (Perlmutter: `-C cpu`) |
| `CFDT_JOB_SETUP` | (unset) | shell lines written into every `job.sh` before the command (module loads, the OpenFOAM environment, the venv), newlines or a literal `\n` between them, so jobs do not depend on the submitting shell |
| `CFDT_LAUNCH` | (unset) | the whole MPI launch prefix as a template, `{n}` the ranks (clusters: `srun -n {n} --cpu-bind=cores` on Perlmutter, `mpirun -n {n}` or `srun --mpi=pmix -n {n}` on Engaging; other/supercomputers/clusters.md); unset: `$CFDT_MPIRUN -np N`. Used for foamRun, snappyHexMesh and the sliding mesh's utilities |
| `CFDT_CELLS_PER_RANK` | 5000 | a study runs on at most cells/5000 ranks, so small cases run serially |
| `CFDT_MAX_TIMEOUT`, `CFDT_MAX_MEM`, `CFDT_MAX_PROCS` | (none) | ceilings for a study's `run` settings (`CFDT_MAX_MEM` per node; the node's own cap is what a job can get there: llmt-runtime's `node_mem_limit`) |

A study's `"queue": true` or `false` forces SLURM or local; it never overrides `CFDT_EXECUTOR=local`.

**Per-study run settings.** `config/env` holds the machine's defaults, edited by hand. A study can override some of them for itself with `"run": {"timeout_s": 30000, "mem": "12G", "procs": 10, "queue": true}`:
- `timeout_s` sets the solver's timeout and the job's `--time` (+10 min).
- `mem` becomes the job's `--mem`, replacing any memory request in `CFDT_SLURM_ARGS`; the other arguments stay.
- `procs` sets the ranks (still capped by the cell estimate); `queue` is as above.
- Validation refuses values above the `CFDT_MAX_*` ceilings. `tool_status().executor` shows the defaults and `caps`.
- Every result records `execution.limits = {timeout_s, mem, from_study}`.

**What a submission writes**, in `<request>/<name>/`:
- `job.sh` (llmt-runtime's): the job name `cfdt:<request>:<name>`, `--chdir`, `--output=job.log`, `--ntasks`, `--nodes=1` (with `CFDT_SLURM_NODES` > 1 and more ranks than a node's cores: `--nodes=K` and `--ntasks-per-node`; none when `CFDT_SLURM_ARGS` sets `--nodes`/`-N`), `--ntasks-per-core=1` (whole cores: OpenMPI 5 refuses more ranks than cores, 'allocation-overload'; left out when `CFDT_SLURM_ARGS` places the ranks itself, e.g. `-c`), `--time`, `--mem`, `--nodelist` (when pinned), `--export=ALL`, then `<python> -m cfd_translator.cli run-study <request> <name>`. `sbatch job.sh` reruns it by hand, with its memory.
- `job.json`: the job id, submission time, ranks, time limit (`time_min`, `slurm_time`, `time_from`, `timeout_s`), memory (`mem`, `mem_from`), `cells_estimate`, the `sbatch` command, the study's `run`, a transient study's `segment` and `previous_jobs`, `after` (the jobs it waits for), and the `translator` and `runtime` versions.

If `sbatch` fails, the study's result is `{"ok": false, "why": "could not submit: ..."}`. There is no silent local fallback.

**States** (`study_status` → `progress.<name>.state`, and `jobs()`):

| state | how it is known | what it reports |
|---|---|---|
| `queued` | `squeue` says PENDING | `reason`, `expected_start`, and `ahead` (pending jobs before it) |
| `running` | `squeue` says RUNNING | iteration, `eta_min_max`, `job_elapsed_min` |
| done | `<name>.json` exists | the result |
| `timed_out`, `out_of_memory`, `cancelled`, `failed` | the job left the queue without a result: `sacct`, or `job.log` when there is no accounting | `ok: false`, `why`, and what to change |

The four finished-failure states are written as the study's result, so they stay final. `study_status` makes one `squeue` call per request. It returns SLURM studies still pending after at most 15 s, since they don't need the server.

**Tools:**
- `jobs(limit, active)`: the newest requests with jobs, from any conversation, with the queue of cfdt jobs and the machine's CPUs.
- `cancel(request, names)`: `scancel`, plus a `cancel` flag file. In local mode the flag stops the OpenFOAM run, in whatever process runs it, within a second. The solver's whole process group is killed, mpirun and every rank, on cancel and on timeout.

**The run record.** Every study result, local or SLURM, has the `execution` block of EXECUTION.md: `{executor: slurm | local | by hand, slurm_job, procs_requested, procs_used, mpi: {launch, binding, cores, hwthreads} | null}`.
- `procs_used` can be lower than `procs_requested` (the cell cap), and `launch` is the command as run.
- The former `executor: {kind, job_id, procs}` block of `run-study` results stays for now.

`tool_status()` / `cfdt status` reports `executor: {kind, sbatch, min_minutes, procs, time_limit_min, time, slurm_time, args, timeout_s, caps, nodes, node, node_cores, cores_shared?, mem, runtime}` (in local mode `{kind, workers, procs, timeout_s, caps, runtime}`), which `llmt status` reads. The CLI has `cfdt jobs [--active]`, `cfdt cancel REQUEST [NAMES...]`, `cfdt reprocess REQUEST [NAMES...]` and `cfdt run-study REQUEST NAME`.

## A study

```json
{"pipe_laminar": {
  "geometry": {"cylinder": [5, 200]},
  "fluid": "water",
  "model": "laminar",
  "bcs": [{"kind": "inlet", "faces": {"nz": -1}, "flow_rate_lpm": 0.5, "profile": "parabolic"},
          {"kind": "outlet", "faces": {"nz": 1}, "pressure": 0}],
  "mesh": {"size": 0.8, "extrude": 80},
  "expect": [{"quantity": "pressure_drop", "value": 6.80, "tol": 0.03}]}}
```

- **geometry**: `{"goal": <b3dt goal>}`, `{"step": path}`, `{"box": [lx, ly, lz]}`, `{"cylinder": [r, h]}` or `{"annulus": [r_in, r_out, h]}` (axis Z). Lengths are in mm, with Z up, the base on z = 0, and the part centred in X/Y (as in b3dt).
  - `{"stl": path, "scale": 1, "groups": ...}`: a closed triangle mesh (STL ascii or binary, OBJ, PLY), meshed with snappy. It must be watertight; each body is turned outward. Named solids (ASCII STL), OBJ groups, a PLY face label or `groups` (`{name: [triangle indices]}`, one name per triangle, or a JSON file) become face groups for `{"group": name}`.
  - Several bodies (a car and its wheels) are allowed for external flow: results add `forces_by_solid`, and `{"solid": k}` selects a body's faces. Internal flow needs one fluid body (validation says to fuse them).
- **domain**: `internal` (default) means the geometry is the fluid. `{"kind": "external", "box": [x0, y0, z0, x1, y1, z1]}` means the fluid is that box minus the geometry.
- **2d**: `true` gives a one-cell-thick mesh along Z with `empty` front and back. The domain must be a prism along Z.
- **fluid**: `air`, `water`, `{"rho", "mu"}`, or a name with overrides. **model**: `laminar` or `kOmegaSST`.
- **energy** (heat transfer and compressible gas): `"energy": true` switches to OpenFOAM's `fluid` solver.
  - **Fluids:** `air` is a perfect gas (M 28.96, cp 1005, μ 1.825e-5, Pr 0.71), with density from p and T. `water` has constant density (cp 4182, Pr 7). Custom fluids are `{mu, cp, pr or k}` plus `molar_mass` for a gas or `rho` for a liquid.
  - **conditions:** `{p, T}` sets the operating pressure (Pa absolute, default 101325) and the initial or ambient temperature (°C, default 20). All study pressures stay gauge, relative to `conditions.p`; temperatures are in °C.
  - **gravity:** `[gx, gy, gz]` (m/s²) adds buoyancy. OpenFOAM then solves `p_rgh`, with `constant/g` and `pRef` written for it.
  - **Inlets:** a `temperature`, plus velocity or flow rate as before, or `mass_flow` (kg/s). Gases can instead use `total_pressure` (Pa gauge) with `total_temperature` (isentropic `totalPressure`/`totalTemperature`).
  - **Outlets and openings:** a backflow `temperature`.
  - **Walls:** `T` (°C), `q` (W/m² into the fluid), `power` (W), or `h` with `T_inf`, the same names as fea-translator's thermal bcs. Otherwise they're adiabatic.
  - **Transonic formulation:** switched on when the inlet's estimated Mach number exceeds 0.3.
  - **Not yet combined with energy:** rotating zones and the reference solver.
- **bcs**: the kinds are listed below. Faces use the selectors of b3dt and feat: `nx/ny/nz` (+ `at`), `pts`, `cyl_r` (+ `side`), `all`, lists for a union; plus `group`, `solid`, `in_box: [x0, y0, z0, x1, y1, z1]` and `in_cyl: {axis, center, r, span or x/y/z: [lo, hi], r_in}` (faces whose centroid lies inside; snappy meshes split faces at the region's boundary first). External studies add `{"box": "xmin" … "zmax"}` for the domain sides. For external flow the normals are the solid part's, so one selector names the same face in b3dt, feat and here. A face is taken by at most one bc (`all` yields to the others). Faces no bc takes become the no-slip patch `walls`.

| kind | parameters | OpenFOAM (U / p) |
|---|---|---|
| inlet | `velocity` (number = normal in, or `[vx, vy, vz]`), or `flow_rate` (m3/s), or `flow_rate_lpm`; `profile` uniform or parabolic; `swirl {axis, center, rpm or tangential}`; `intensity`, `length_scale` | fixedValue (our values, face by face) / zeroGradient |
| outlet | `pressure` (Pa, 0) | inletOutlet / fixedValue p/ρ |
| opening | `pressure` (Pa, 0) | pressureInletOutletVelocity / fixedValue p/ρ |
| wall | `velocity` (moving wall; tangential part), or `rotation` (a rotating zone's name, or `{axis, center, rpm}`) | noSlip, fixedValue (sliding: tangential part; rotating: rigid ω × r), or MRFnoSlip (rotating with a zone) / zeroGradient |
| slip | | slip / zeroGradient |
| symmetry | | symmetry |

The parabolic profile is the fully developed laminar one for circular, rectangular (series solution) and 2D inlets. It is scaled so the flow rate is exact. `swirl` adds a tangential velocity face by face (solid body with `rpm`, uniform speed with `tangential` in m/s) without changing the flow rate. Use it for flow leaving an impeller that isn't modelled, or a swirler.

- **rotating** (pumps, fans, mixers): `[{name, axis, center, rpm, radius, span}]` defines rotating zones (MRF, frozen rotor). Each is a cylinder about `axis` through `center` (mm), with `span` [s0, s1] along the axis (default: all). The cells whose centres lie inside form the zone, as `topoSet cylinderToCell` would.
  - The impeller's faces are a wall with `"rotation": "<zone name>"`. They must lie inside the zone.
  - Those walls get OpenFOAM 14's `MRFnoSlip`, with the rigid velocity ω × r. Other walls stay at rest.
  - The zone's cylinder should contain only fluid and the rotating walls. Its ends and rim go in fluid (mid-gap in a narrow side gap) or inside solid casing, never through a stationary wall: OpenFOAM's MRF pushes fluid through any stationary wall inside the zone (and any rotating wall outside it) that is not a surface of revolution about the axis, and cfdt stops such a case. A semi-open impeller whose vane tips sit in a 1 mm side gap: put the zone's flat ends at mid-gap; the vane tips' faces whose cells fall just outside the zone (within two cells) are accepted with a note, since MRFnoSlip moves every face of the wall at Ω×r.
  - **Sliding mesh** (`"motion": "sliding"`; default `"mrf"`): the zone's cells turn with the rotor, so the results no longer depend on where a frozen rotor stands against the cutwater or the stator vanes, and the rotor-stator interaction is in them. Needs `mesh.mesher: "snappy"` (the zone's cylinder must be a meshed surface) and `solve.transient`; one sliding zone per study, no MRF zones beside it. `guide('pumps')` has the setup.
    - With more than one rank the conformal case is decomposed first and the steps below run in parallel (`-parallel`), and the case stays decomposed: decomposePar on a mesh that already has the couple loops over every pair of its faces (hours for a million faces a side). Results are read from the processor directories.
    - The steady start (`solve.transient.init`) runs with MRF on the conformal mesh. Then, once, before the transient run: the zone's boundary faces become a faceZone, `createBaffles` turns them into two patches (`<zone>_rotor`, `<zone>_stator`; `movingWallSlipVelocity` / `zeroGradient`), `splitBaffles` separates their points, `createNonConformalCouples -fields` couples them non-conformally (OpenFOAM 14 NCC), `constant/dynamicMeshDict` turns the zone (`solidBody`, `rotatingMotion`, rpm), MRFProperties goes, and the rotor's walls become `movingWallVelocity`. These run in serial; the case is decomposed afterwards. PIMPLE gets `correctPhi`, `correctMeshPhi` (`pcorr.*`, `MeshPhi` solvers), two outer correctors.
    - Time steps: `maxCo` 2 (`max_co`) and at most `degrees_per_step` (1) of rotation per step; `max_co: null` runs at exactly `degrees_per_step` a step with no Courant limit (narrow gaps with micrometre cells: S50). `end_time` in seconds (revolutions × 60 / rpm; about 10); the averaging window is cut to whole revolutions ending at `end_time`, and torque, head, power and efficiency are averaged over them (`results.averaged`, batch means of whole revolutions for the standard error). `solve.sliding` reports the revolutions, the averaged ones, the interface and the rotor walls.
    - Checks before the run: the zone's boundary must be a surface of revolution about the axis (mean lean under 5 degrees, under 1 % of its area over 20: a Gmsh zone, chosen by cell centres, is a staircase and is refused); walls turning with the zone must bound zone cells (rotor faces outside it, other than surfaces of revolution, over 1 % of the wall: stopped); stationary walls must not bound zone cells unless they are surfaces of revolution (over 1 %: stopped). The MRF wall-leak check only adds a note (it concerns the steady start).

- **cavitation** (pumps, valves, nozzles): `{npsh: m | [m, ...], temperature (C, 20) | p_vapour (Pa), vapour {rho, mu} (liquids other than water), model SchnerrSauer | Kunz | Merkle, iterations (4000), ramp (0.3), head_drop (0.03), sigma (0.07), max_co (2), inlet_gas_fraction}`. With `inlet_gas_fraction` (a fraction 0-0.2; a list with one per `npsh` point; or `{saturated_at: Pa, release}`: the air a liquid saturated at that pressure cannot hold at each point's inlet pressure, Henry's law) the second phase is air entering with the liquid instead of vapour: OpenFOAM 14 `compressibleVoF`, water at constant density and perfect-gas air (isothermal), the same NPSH sweep and outlet; no vapour (the pressure is bounded at the vapour pressure and cells reaching it are reported). Liquid and vapour as one mixture with a vapour fraction (OpenFOAM 14 `incompressibleVoF`, `VoFCavitation` fvModel; `cavitation.py`), MRF zones as in the steady pump, pseudo-steady with local time stepping (`localEuler`). One inlet and one outlet: the inlet holds the absolute total pressure p_v + ρ g NPSH (`uniformTotalPressure`), the outlet draws the inlet's flow rate as a mass flow (`flowRateOutletVelocity massFlowRate`). The inlet pressure starts high enough for no vapour and falls to its target over the first `ramp` of the iterations; the flow rises from 5 % over the first tenth. The last quarter is averaged (head, torque, power).
  - A list of NPSH values is a sweep: one study per value (`<name>_npsh<value>`); `variants.<name>.npsh_curve` gives head and vapour volume against NPSH and `npsh3_m`, the NPSH where the head is 3 % below the highest-NPSH point's (linear between the two points around it). The highest NPSH should be free of vapour (warned otherwise).
  - `results.cavitation`: `vapour_volume_mm3`, `vapour_fraction`, `vapour_region` (cells, centroid, box), `walls` (area with mostly vapour per wall), `min_pressure_Pa` (absolute) and where, `npsh_inlet_m` (from the flow-weighted inlet total pressure), `sigma_tip`, `alpha_bounds`; images: field `vapour` on slices. Pressures in the other results are gauge to the inlet's target total pressure. With vapour present the momentum balances use the liquid's density and are not judged; a liquid fraction outside [0, 1] makes the run unreliable.
  - Not yet: transient or sliding-mesh cavitation, energy, tracers, porous zones; wall shear and y+ (their function objects are left out of VoF runs).
- **scalars** (mixing): `[{name, inlets: {<inlet bc>: value}, Sc (1) | diffusivity (m²/s), Sct (0.7)}]`. Passive tracers carried by the converged flow; inlets not listed get 0, walls have zero flux. Laminar runs with a `diffusivity` use it as given; otherwise D = ν/Sc (+ ν_t/Sct for kOmegaSST).
- **age** (residence time): `true` or `{Sc, Sct}`. The mean age of fluid a (s): div(φ a) − div(D ∇a) = 1, a = 0 at every inlet. Its flow-weighted outlet mean is the mean residence time; it equals V/Q when nothing diffuses back through the inlets, whatever the flow. Old fluid marks dead zones. (The full residence-time distribution needs a transient tracer pulse: not available.)
- **porous** (packed beds, catalyst monoliths, filters): `[{name, region, darcy, forchheimer, axes} | ergun | monolith]`.
  - `region`: `{box: [x0, y0, z0, x1, y1, z1]}`, `{cylinder: {center, axis, radius, span}}` or `{sphere: {center, radius}}` (mm). The cells whose centres lie inside form the zone (zones may not overlap).
  - Resistance per unit volume −(μ d + ½ ρ |U| f) U, with U the superficial velocity. `darcy` d (1/m²) and `forchheimer` f (1/m) are numbers or `[along e1, e2, e3]` with `axes: [[e1], [e2]]`.
  - `ergun: {particle_diameter (mm), porosity}`: d = 150 (1−ε)²/(ε³ d_p²), f = 3.5 (1−ε)/(ε³ d_p).
  - `on_part` (default true): in external flow, the zone's reaction (the force of the air on the medium, = −`force_on_fluid_N`) counts as a force on the part: in `forces.part`, the coefficients, `feat_loads` and the averaged history. A radiator in a car's nose is held by the car. `false` is for a separate screen, or a fan not attached to the part.
  - `monolith: {channel (mm), open_fraction, shape: round | square}` with `axes` (e1 = channel direction): laminar channels, d₁ = 32 (round) or 28.4 (square) /(ε d_h²); across, 1000 d₁.
  - Give the zone enough cells along the flow: OpenFOAM's collocated grid makes the velocity dip in the zone's first and last cells, so Δp is low by roughly a quarter of the fraction of zone cells on its faces (−2.6 % with 20 cells along a block, −0.4 % with 100); `face_cell_fraction` is reported, with a warning above 5 %.
  - Not modelled: heat in the solid, reactions on its surface.

- **mesh**:
  - A box geometry with `cells [nx, ny, nz]` (+ `grading`) gets a structured hex mesh, as blockMesh would make.
  - Otherwise Gmsh meshes the domain (`mesher: "gmsh"`, the default). `size` is in mm.
  - For prisms along Z, `extrude: n` sweeps a 2D mesh of the bottom face (quads by default) into n layers.
  - `layers: {n, first | y_plus, growth}` adds boundary layers on the walls, in 2D or swept Gmsh meshes.
  - Plain 3D Gmsh meshes are tetrahedra, improved by Netgen's optimiser (`optimize`, default true).
  - `refine`: `[{size, and one of: at + r (sphere) | box: [x0, y0, z0, x1, y1, z1] | cylinder: {center, axis, radius, inner_radius (hollow), span} | distance (mm from the part's faces)}]`, for both meshers.
  - **`mesher: "snappy"`** (3D; vehicles, external aero; `snappy.py`): snappyHexMesh.
    - `size` is the background hex. `surface` is the cell size on the part: a number, or `[finest, coarsest]`; the finest is used where the surface curves or meets itself at an angle. The default is size/8.
    - `features` is the cell size along sharp edges (default: the finest surface size; `false` turns it off). The edges come from surfaceFeatures (angles sharper than 30°) and are snapped to, so spoiler and tailgate edges stay sharp.
    - `gap` adds levels where facing walls are closer than about a cell (snappy's `gapLevelIncrement`, default 1). Gaps still narrower than three of the finest cells are listed in `mesh.snappy.narrow_gaps` with a warning.
    - `layers: {first (mm) | y_plus, n, growth (1.2), on, feature_angle (130)}`.
      - The layers go on the part's walls, or on the bcs named in `on` (a ground wall too).
      - With `y_plus`, the first height comes from a flat-plate estimate (`reference.velocity` and `length`, else the part's size).
      - Without `n`, the number of layers is chosen so the last one is about half a surface cell.
      - Layers end gracefully at sharp corners and in wedges such as a tyre on the ground (feature angle, medial-axis thinning).
      - `mesh.layers` reports `first_mm`, `total_mm`, `y_plus_first_cell_estimate`, and the coverage per patch (faces, mean layers, % of the thickness reached), with `coverage_pct` over the layered walls.
    - `quality: {max_non_ortho (65), max_skewness (4), retry (true)}`.
      - checkMesh judges the mesh (non-orthogonality, skewness, minimum volume).
      - A mesh that fails, or has illegal faces, is made again once with stricter settings.
      - Both attempts are reported in `mesh.snappy.attempts`.
    - `max_cells` caps snappyHexMesh's cell count (2e7).
    - The bcs are chosen on the part's surface before meshing, with the same selectors as on a Gmsh mesh. After meshing, each boundary face gets the tag of the CAD face it lies on, so per-face results (`feat_loads`) and rotating-wheel or moving-ground bcs carry over.
    - Part faces that lie on a domain side (a half car's cut at y = 0, a tyre's flattened contact patch) are left out, and the faces around them are extended past that side. snappyHexMesh then cuts the part cleanly there.
    - A part that touches a side only at an edge or a point is warned about: let it cross the side by a millimetre, or end on it with a flat face.
    - Porous and rotating zones become cellZones whose faces are snapped to their box, cylinder or sphere.
    - Runs on `run.procs` ranks (decomposePar, mpirun, reconstructPar). The files are in `<study>/snappy`.
- **solve**: `iterations` (2000; 3000 for kOmegaSST), `residual` (1e-5), `relax {U, other, p}`, `procs` (MPI ranks; default `CFDT_PROCS` or 1), `average`; energy runs also `transonic`, `consistent`, `start`, `ramp`.
- **solve.transient** (unsteady flow): `{end_time (s), average_from (s, end/3), max_co (1; null: a fixed step, dt or degrees_per_step), write_interval (end/10), init (steady iterations first: 500 turbulent, 0 laminar), max_jobs (10), dt}` with `model` laminar, kOmegaSST (URANS) or kOmegaSSTDES (DES).
  - The steady start's solution is time 0; then PIMPLE with an adjustable time step; U and p are averaged from `average_from` (UMean, pMean), and results come from the means.
  - `coefficients.cd`/`cl` are time averages of the force history, with `cd_min/max`, `cl_min/max`, `frequency_Hz` and `strouhal` (reference.length / velocity); `averaged` has the time series statistics. Reliable when the averages converged (drift < 2 %, standard error < 1 %).
  - A run longer than its SLURM job (`run.timeout_s`) writes, stops and continues in the next job by itself (at most `max_jobs`).
  - **`continue: "<request>/<study>"`** carries a finished transient run on to a later `end_time` in a new study: the prepared mesh, the case's latest time and the monitors' history are copied (no meshing, no steady start); the averages go on, or start again when `average_from` is later than the old run's. Validation refuses it when that run is not on this machine or `end_time` is not later.
- **run**: `{timeout_s, mem, procs, queue}`, this study's overrides of the machine's defaults (see Running on SLURM).
- **reference**: `velocity`, `area` (mm2), `length`, `cofr`, `drag_dir`, `lift_dir`, `p` (gauge zero).
- **probes**: `{name, at}` or `{name, line: {from, to, n}}`.
- **expect**: `[{quantity, value, tol | abs}]`, where `quantity` is a dotted path into the results.
- **images**: `true` for the default views, or a list of views. The PNGs are written after the solve.
  - Defaults: 2D studies get |U| with streamlines and the pressure on the plane. External 3D studies get top and side slices through the part with streamlines, plus the pressure on the part. Internal 3D studies get a mid slice and the wall pressure.
  - Slice: `{name, slice: {axis: x | y | z, at: mm}, field: u | ux | uy | uz | p | cp (| T | mach | a tracer | age), streamlines, window: [a0, a1, b0, b1]}`. Tracers and the age are added to the default views.
  - Surface: `{name, surface: part | walls | <wall bc>, field: p | cp | wall_shear, view: [elev, azim]}`. `"quality": "high"` draws it with VTK: lit, smooth shading, no depth-sorting artifacts; where VTK cannot draw it falls back to Matplotlib with a warning.
  - Isosurface (3D, VTK): `{name, iso: {field: q | u | cp_total, value: number | auto}, color: u | p | cp | none, window: [x0, x1, y0, y1, z0, z1], view}`. `q` is the Q-criterion (1/s², from Gauss gradients of the cell velocities: vortices, such as a DES wake's), `u` the speed, `cp_total` the total-pressure coefficient (`0` outlines the wake's losses). `auto`: the volume-weighted 90th percentile of the positive Q in the window (0.5 × reference.velocity for `u`, 0 for `cp_total`); the result gives the value used. The default window runs from a quarter of the part's length ahead of it to 1.5 lengths behind (external flow), else the whole mesh. The part's walls are drawn grey with it (translucent for internal flow).
  - VTK images mirror half models on their symmetry side (`"mirror": false` to show the half). The fields are cell values; the drawing runs in its own process (`render_vtk.py`), from `state.npz`.
  - Any image: `clim: [lo, hi] | full | robust` (colour range; robust = 2nd-98th percentile, the default on surfaces). `cp` = (p - reference.p) / (½ρ·reference.velocity²), on slices too.
  - Every run also saves its mesh and final fields (`state.npz`), so `render_images` / `cfdt images` can make other views later without solving again.
  - For ParaView: each finished case has an empty `case/case.foam` (`files.paraview`); open it in ParaView (Decomposed Case for a parallel run's processor folders).

### Results

| key | what |
|---|---|
| `flow.<bc>.Q`, `Q_lpm`, `mdot`, `U_mean` | flow through inlets, outlets and openings (positive = into the domain) |
| `pressure.<bc>.p_mean`, `p_total` | area-mean static pressure; flow-weighted total pressure (Pa) |
| `pressure_drop`, `total_pressure_drop`, `head_loss_m` | mean inlet minus mean outlet (Pa); total-pressure loss / (ρ g) in m (use it for losses: static drops include velocity changes) |
| `flow.<bc>.angular_momentum_in` | moment-of-momentum flux into the domain about `reference.cofr` (N m) |
| `rotating.<zone>.torque_Nm`, `power_W` | torque by the fluid on the zone's rotating walls (about its axis) and power to the fluid |
| `pump.head_m`, `flow_m3h`, `power_W`, `efficiency` | with a rotating zone, an inlet and an outlet: total-head rise and hydraulic efficiency ρ g Q H / P |
| `forces.<wall bc>.fx/fy/fz`, `mx/my/mz`, `pressure`, `viscous` | force by the fluid on each wall patch (N), moments about `reference.cofr` (N m) |
| `forces.part` (external) / `forces.all_walls` (internal) | total over the part's faces / all walls |
| `coefficients.cd`, `cl`, `cm` | with `reference.velocity` and `area` (drag along the inlet velocity unless `drag_dir` is given) |
| `probes.<name>.ux/uy/uz/u/p` | values at points; lists for lines |
| `wall_shear.<bc>.mean/max`, `y_plus.<bc>` | Pa; y⁺ = u_τ y / ν from the wall shear (relative to a moving wall), with `part`, `moving` and OpenFOAM's k-based value as `openfoam`; `y_plus_part_mean` (turbulent) judges the part's walls |
| `max_velocity` | largest cell velocity and where it is |
| `feat_loads` | external flow: one fea-translator `force` bc per part face (`pts` selector, N), ready to paste into a feat study of the same part |
| `images.<name>.path`, `what`, `min`, `max` | the PNGs (show them with the MCP tool `get_image`) |
| `heat.<wall bc>.Q_W`, `q_mean`, `T_mean_C` (+ `h`, `Nu` with `reference.T` and `length`) | energy: heat into the fluid through each wall (OpenFOAM's `wallHeatFlux`), wall temperatures |
| `flow.<bc>.mdot`, `T_mean_C`, `mach`; `max_mach`, `T_min_C`, `T_max_C`; `probes.<name>.T`, `mach` | energy: mass flow, flow-weighted temperature, Mach number |
| `feat_thermal` | energy, external flow: fea-translator thermal bcs per part face. `convection` gives h from the CFD heat and wall temperature, with `T_inf`; `heat_flux` is the heat into the part; plus the total |
| `scalars.<name>.outlets.<bc>.mean`, `min`, `max`, `mixing_index`; `volume_mean`; `probes.<name>.<scalar>` | tracers: flow-weighted outlet values; mixing index = 1 − CoV over the outlet |
| `age.mean_residence_time_s`, `V_over_Q_s`, `volume_mean`, `max_s`, `max_at`, `volume_fraction_older_than_2tau` | mean age: outlet mean (residence time), V/Q, dead zones |
| `forces.porous.<zone>.fx..mz`, `on_part`; `forces.part.walls`, `porous_included`; `coefficients.cd_walls_only`, `cl_walls_only`, `cm_walls_only` | porous zones: the reaction on what holds each medium (moments about `reference.cofr`). External flow adds the zones with `on_part` to `forces.part` and the coefficients; the `*_walls_only` values are what cfdt reported before 2026.10.28.2. In `feat_loads` each reaction goes on the part face nearest to its zone (`cfd_porous_<zone>`: move it to the faces that hold the medium) |
| `porous.<zone>.pressure_drop_from_force_Pa`, `frontal_area_m2`, `face_balance` | the zone's reaction per unit frontal area, and from the pressure and momentum through its faces (`vs_force`: their difference relative to the force). In a 1D zone all three agree with `pressure_drop_Pa`; a warning says when the measured drop differs from the force's by more than 15 % |
| `porous.<zone>.pressure_drop_Pa`, `superficial_velocity`, `uniformity_index_out`, `force_on_fluid_N`, `darcy_1_m2`, `forchheimer_1_m` | porous zones: flow-weighted pressure upstream minus downstream of the zone, flow uniformity leaving it (1 − ½ mean\|u − ū\|/ū) |
| `checks` | `mass_balance`, `momentum_balance` (with MRF and porous terms), `angular_momentum_balance`, `energy_balance` (energy), `scalar_balance.<name>`, `age_balance`, `inlet_flow_error`, `wall_shear_vs_ours` |

Each study's result has **`reliable`**. It is false, with `unreliable_because`, when the solver did not converge, or the mass balance is off by more than 0.1%, the momentum balance by more than 3%, or a tracer's or the age's balance by more than 1%. Those numbers must not be reported as results.

It also has `selection` (what every bc took: face kind, area, normal, radius, side), `mesh` (cells, volume, non-orthogonality, closedness), `solve` (converged, iterations, last residuals, checkMesh), `warnings` and `files`.

**Interface** (read by other tools; kept stable): `forces.part.*`, `feat_loads.bcs`, `feat_loads.total`, `flow.<bc>.Q`, `pressure_drop`, `coefficients.*`.

## The checker

**Every run checks itself:**

- **Mass:** the boundary fluxes (`phi`) sum to zero.
- **Momentum over the whole boundary:**

  ```
  Σ_faces ( ρ U_f φ_f + (p_f − p_ref) S_f + F_viscous,f ) = 0
  ```

  - Wall terms use OpenFOAM's `wallShearStress`, open boundaries ν_eff·snGrad(U).
  - With OpenFOAM's conservative face fluxes this holds to convergence. Above 3% the run warns.
- **Angular momentum** (about `reference.cofr`): the same sum of moments. Finite volumes don't conserve it exactly, so it's reported, and the swirl and Taylor–Couette benchmarks bound it at 3%.
- **Rotating zones:** both balances include the frame's source, ρ Ω × U over the zone's cells.
- **Inlets:** the measured inlet flow must equal the prescribed one (this checks the case writing and the reading).
- **Wall shear:** our own wall shear (ν_eff (U_f − U_P)·Δ, tangential) is compared with OpenFOAM's.
- **Solver and mesh:** solver convergence, the residuals, and checkMesh, plus our own mesh checks: closed cells, positive volumes, outward boundary normals, upper-triangular face order, non-orthogonality. The schemes and non-orthogonal correctors follow the non-orthogonality.

**Benchmarks** (`cfdt bench`):

| case | reference | tolerance | reference solver | OpenFOAM |
|---|---|---|---|---|
| couette_2d | Q = UH/2, τ = μU/H | 0.5 % | pass (exact, 1e-16) | pass (exact: 0) |
| channel_2d | dp = 12 μ L U / H², wall force | 1 % | pass (0.13 %) | pass (0.13 %, 0.17 %) |
| cavity_re100 | Ghia, Ghia & Shin 1982, 30 centreline points | 0.02 U | pass (max 0.0086) | pass (max 0.0087) |
| pipe_poiseuille | dp = 8 μ L Q / (π R⁴), wall force (swept disk, Gmsh) | 2 % | — | pass (0.80 %, 0.88 %) |
| cylinder_2d1 | Schäfer & Turek 1996, Re 20: cD 5.58, cL 0.0106, Δp 0.1174 Pa | 2 % / 0.005 / 5 % | — | pass (cD 5.581: 0.03 %; Δp 0.11733: 0.06 %; cL 0.0078: low, inside 0.005) |
| cavity_re1000 (slow) | Ghia 1982 | 0.03 U | — | pass (max 0.0101; 16k cells, 28 s) |
| pipe_turbulent (slow) | Colebrook, Re 5×10⁴, kOmegaSST | 10 % | — | pass (3.1 %: dp 1591 vs 1642 Pa; residuals stall at 2e-4, 'not converged' after 3000 iterations, 184 s) |
| taylor_couette_2d | rotating inner cylinder: torque 4πμωR₁²R₂²/(R₂²−R₁²), u_t = Ar + B/r, angular momentum balance | 2 % / 2 % / 3 % | — | to run |
| taylor_couette_mrf | the same with a rotating zone (MRF) around the inner cylinder; power = Tω | 2 % | — | to run |
| swirl_pipe | solid-body swirl inlet: angular momentum in = ρUωπR⁴/2, flow unchanged, balance | 2 % / 1e-6 / 3 % | — | to run |
| pipe_poiseuille_mpi | pipe_poiseuille on 4 MPI ranks (`solve.procs`) | 2 % | — | to run |
| conduction_slab_2d | still air between plates at 60/20 °C: q = kΔT/H, linear T | 1 % / 0.2 K | — | to run |
| heated_channel_2d | water, both walls 100 W/m², fully developed: Nu = 8.235; outlet bulk T from the energy balance | 3 % / 0.05 K | — | to run |
| natural_cavity_ra1e4 | de Vahl Davis (1983) square cavity, Ra 10⁴, air: mean hot-wall Nu 2.243 | 2 % | — | to run |
| venturi_subsonic | 2D venturi (b3dt spline outline), slip walls: quasi-1D isentropic mass flow and throat pressure (M_t ≈ 0.60) | 2 % / 3 % | — | to run |
| pipe_air_low_mach | air with energy at Mach 0.0015: Hagen–Poiseuille | 2 % | — | to run |
| chain_thermal | b3dt block at 60 °C in 20 °C air → `feat_thermal` convection + heater with the CFD heat → copper block at 60 °C | 1 K | — | to run |
| chain_plate | b3dt plate → cfdt → feat: support reaction = −CFD force | 1 % | — | pass (reaction = −CFD force to 2e-5; feat 2026.10.16.8; 58 s) |
| mixing_layer_2d | two streams after a splitter plate, slip walls: c = ½ erfc(−y / (2√(Dx/U))); outlet mean ½ | 0.02 / 1e-3 | — | pass (5 probes within 0.002; outlet mean 0.50004; balance 9e-5; 18k cells, 16 s on 3 ranks) |
| tracer_two_streams | unequal streams: outlet mean = Q₁/(Q₁+Q₂) (conservation) | 1e-3 | — | pass (0.66667; balance 5e-6) |
| age_cavity_2d | channel with a side cavity, laminar: outlet mean age = V/Q (exact for any flow), age balance, dead zone | 1 % / 1e-3 | — | pass (13.987 s vs 14.0: −0.09 %; balance 1.5e-4; 29 % of the volume older than 2V/Q, max 115 s in the cavity corner) |
| porous_channel_1d | Darcy–Forchheimer block in a slip channel: Δp = L(μ d U + ½ ρ f U²), force, momentum balance | 1 % | — | pass (52.31 vs 52.5 Pa: −0.4 % with 100 cells along the block; −2.6 % with 20: the cell velocity dips at the block's faces on a collocated grid; momentum balance 3e-11) |
| ergun_bed | the same from particle size and porosity: Ergun's equation | 1 % | — | pass (501.1 vs 503.9 Pa: −0.55 %) |
| porous_slab_external | a porous slab across a 2D external domain; the part (a post) is slip, so its drag is the slab's reaction: = Δp × A | 2 % (5 % against the formula) | — | not yet run (2026.10.28.2) |
| porous_anisotropic | block with axes at 45°: the momentum balance closes only if OpenFOAM's rotated resistance equals ours; transverse/axial force vs the 1D 0.82 | 2e-3 / 25 % | — | pass (balance 5.7e-4; ratio 0.71: the flow turns near the block's ends) |

The **reference solver** (`refsolver.py`) is a 2D steady Navier–Stokes solver: MAC grid, central differences, Picard iteration with a sparse direct solve. It reads the written case (polyMesh, `0/U`, `0/p`, `physicalProperties`), not the study, so a mistake in the translation shows up there too. A test changes ν in the case file and checks that the answer follows.

**Assumptions about OpenFOAM and Gmsh** (each with what would catch it; all confirmed by the OpenFOAM 14 runs on carbonio, 2026-10-16, including the Ghia Re 1000 values typed from the paper):

1. **Sign of `wallShearStress`.** It is R·n with n into the domain and R = −viscous stress (from the v14 source), so the viscous force on a wall is −ρ τ A. → channel_2d and pipe_poiseuille wall forces, and the momentum balance on every run.
2. **Missing boundary values.** Patches written without `value` (zeroGradient, noSlip, slip, symmetry) are evaluated as OpenFOAM does: cell value, zero, or the tangential part. → couette_2d and the momentum balance; the reader is tested on files in OpenFOAM's output style.
3. **What `phi` contains.** Its boundary values are outward volumetric fluxes (m³/s) at the last time. → `inlet_flow_error` on every run.
4. **Function-object fields.** `wallShearStress` and `yPlus` (in controlDict, `writeControl writeTime`) write their fields at the converged time, which `writeAndEnd` writes (from the v14 source). If they are missing, our snGrad estimate is used and `wall_shear_vs_ours` is absent. → channel_2d.
5. **Accepted input syntax.** Numeric dimension sets, `nu` without dimensions, and `simulationType laminar;` alone (Stokes, from the v14 source) are accepted. → any run.
7. **Energy (2026.10.18.1, checked against the OpenFOAM 14 sources, not yet run):**
   - `externalTemperature` takes `q`/`Q` as Function1s (`constant x`) and `h`/`Ta` for convection.
   - `prghPressure` takes `p` (absolute).
   - `totalPressure` takes `p0`, `psi`, `gamma`; `totalTemperature` takes `T0`, `gamma`.
   - `wallHeatFlux` is positive from the wall into the fluid.
   - `phi` is a mass flux.
   - Buoyancy is switched on by `0/p_rgh`.
   - Inferred, not seen in a tutorial: the `constant/pRef` file format, and `pressureInletOutletVelocity` paired with `prghPressure`. → conduction_slab_2d, natural_cavity_ra1e4, venturi_subsonic and the energy balance on every run.
6. **Gmsh details.** Boundary layers in 2D come from the `BoundaryLayer` field. After the side faces are removed, the bottom face's curves are matched by bounding box. → the Gmsh tests and cylinder_2d1.

**Limits:**

- Plain 3D meshes are tetrahedra without boundary layers, so turbulent external flow needs fine meshes. y⁺ is reported, with a warning outside 30–300.
- Steady flow only. No supersonic shocks (no density-based solver), no conjugate heat transfer inside solids (one-way to feat via `feat_thermal`), and no radiation.
- Rotating zones are frozen rotor: the impeller's position relative to the volute is fixed, and blade-passing effects are absent.

## How it works

1. `format.py` validates the study. Every error names the key and the fix.
2. `mesher.py` builds the fluid domain, which is one of:
   - a structured box;
   - Gmsh (OpenCASCADE): the goal/STEP/primitive, cut out of the domain box for external flow, meshed as tetrahedra or as a 2D mesh of the bottom face (quads, boundary layers) swept along Z;
   - snappyHexMesh (`snappy.py`): Gmsh triangulates the part's surface; the bcs are chosen on it; an OBJ with one region per bc, blockMesh, surfaceFeatures and snappyHexMesh make the mesh; `polymesh.from_foam` reads it back (binary files, faces of any size) and tags every boundary face with its CAD face.

   Boundary faces keep the tag of the CAD face they lie on.
3. `polymesh.py` turns cells into OpenFOAM's polyMesh. Faces are oriented outward from their cells (checked against centroids, so mesher node order never matters). Internal faces are matched and sorted by owner and neighbour. Boundary faces are grouped by patch. Geometry is computed with OpenFOAM's formulas.
4. `select.py` evaluates the selectors and assigns faces to patches. The `selection` report says what each bc took.
5. `case.py` writes the case:
   - inlet values face by face, scaled to the exact flow rate;
   - k = 1.5 (I U)² and ω = √k / (C_μ^¼ L);
   - kinematic pressures;
   - schemes chosen from the mesh's non-orthogonality.
6. `foam.py` runs `checkMesh` and `foamRun` (or MPI). `foamio.py` reads the logs and the last time's fields. `refsolver.py` is the alternative solver.
7. `post.py` computes results and invariants from the fields; `runner.py` ties one study together. `api.py`, `cli.py` and `mcp_server.py` are the interfaces.

## Guides and reuse

- **`guide(topic)`** (MCP tool; `cfdt guide [topic]`): how to set up a kind of study, condensed from the runs that validated it, longer than `study_format` can hold. `vehicle_aero`: domain, snappy sizes, prism layers, geometry pitfalls, steady RANS vs DES, averaging windows, reporting, which Ahmed benchmark to run. `study_format`'s conventions point to it.
- **Ahmed benchmarks** (slow, by name): `ahmed25_snappy`, `ahmed35_snappy` (steady L1) and `ahmed35_des` (DES L2), the vehicle-aero study's cases (60 m/s, stationary floor), each with a physics check against the wind tunnel and a regression check against what cfdt 2026.10.22.10 produced; `ahmed25_L1..L3`, `ahmed35_L1..L3`, `ahmed*_des_mg` (40 m/s, moving ground). Results recorded so far:

  | Case | L1 (scale 1) | L2 (0.707) | L3 (0.5) | Tunnel |
  |---|---|---|---|---|
  | 25 deg, steady, stationary floor, 60 m/s | 0.289 (Cl scatter 5.7 %) | 0.311 | 0.295 | 0.2875 |
  | 35 deg, steady, stationary floor, 60 m/s | 0.285 (settled) | 0.288 (drift 3.4 %) | 0.404 (attached: wrong state) | 0.26 |
  | 35 deg, DES L2, stationary floor | | 0.2387 (0.230-0.247, 22.7 Hz) | | 0.26 |
  | 25 / 35 deg, steady, moving ground, 40 m/s (L4: 1.6M cells) | 0.322 / 0.310 | 0.293 / 0.297 | 0.266 / 0.273 (L4 0.253 / 0.265) | 0.285 / 0.26 |

- **Reusing a workflow across chats.** The benchmarks (`run_benchmarks`) and the conventions in `study_format` are the shared record of what works. If you repeat a multi-tool workflow often (for example photos → build123d-translator CAD → cfdt mesh check → Ahmed benchmark → DES), you can also save it as a personal Claude skill (e.g. "cfdt vehicle aero"). The skill holds the steps and your own defaults, and works in any of your chats. Keep the physics and accuracy numbers in the repo, so there is one source of truth, and have the skill point to them.

## For LLM tools: the MCP server

Tools: `study_format`, `guide`, `validate_studies`, `add_geometry` / `list_geometry` (geometry by reference: goals, goal files, STEP, STL/OBJ/PLY), `run_studies` (returns within ~45 s; long studies come back `pending` with `progress`: state, iteration, s/iteration, `eta_min_max`, job id), `study_status` (`window=[t0, t1]`: averages of a transient run over any window), `jobs` (SLURM runs from any conversation), `cancel`, `get_case`, `get_image` (a PNG as an image Claude can see and show), `render_images` (other views of a finished study), `reprocess` (results again from finished cases with the current post-processing, no solving; the old result kept as a `.bak`), `run_benchmarks` (with SLURM: submits and returns; `bench_status(bench)` collects), `import_results` (a request run with cfdt on a cluster the servers cannot reach, packed there with `cfdt pack`: other/supercomputers/clusters.md), `get_file` (base64, for callers on another machine). In `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
"cfdt": {"command": "/usr/bin/ssh",
         "args": ["-T", "-o", "BatchMode=yes", "nicola@carbonio",
                  "/home/nicola/Software/build123d-translator/.venv/bin/cfdt-mcp"]}
```

Polling costs tokens: every `study_status` call is a model turn. The server's instructions therefore tell the model to report the expected finish time and stop when a run needs more than about 5 minutes, and to collect the result later.

`cfdt-mcp --http 8768 --host 0.0.0.0` serves streamable HTTP instead of stdio.

The server's common code is llmt-runtime's `Server` (`mcp_server.GUARD`; llm-translators docs/SHARED.md, "Stale servers"). Every tool runs in a worker thread under a 48 s deadline: SLURM commands, submissions and the waits of `run_studies`, `study_status`, `run_benchmarks`, `bench_status`, `get_case`, `render_images` and `reprocess` keep to it, so each answers within its `wait_s` (at most 50). Errors reach the caller as ToolError text. A server whose install changed (a release: `current` points elsewhere; a checkout: cfdt's or llmt-runtime's `__init__.py` carries another version) refuses a call that finds it idle with `STALE_SERVER` and exits; an idle one exits by itself (a look every `CFDT_STALE_CHECK_S`, 10 s); a busy one (a call, or a study in its worker pools) answers with a `server_stale` note. The exit stops the worker pools for at most 10 s, then exits whatever happens. Each server writes a log, `$CFDT_OUT/.server/<time>_<host>_<pid>.log` (the newest 20 kept: calls, their times, failures with tracebacks, signals, a crash's stack); SIGTERM, SIGHUP and SIGINT stop the worker pools first (`llmt servers --stop`).

## Files

```
cfd_translator/
  format.py     study format, validation          case.py       the OpenFOAM case
  polymesh.py   cells -> polyMesh, box, extrusion  foam.py       runs OpenFOAM, reads fields
  mesher.py     Gmsh meshing                       foamio.py     readers (fields, logs, checkMesh, polyMesh)
  snappy.py     snappyHexMesh meshing (surface, dictionaries, layers report, face tags)
  cavitation.py cavitation (incompressibleVoF, VoFCavitation): case, results, NPSH curve
  sliding.py    sliding mesh: pre-run checks, faceZone, createBaffles/splitBaffles/createNonConformalCouples, dynamicMeshDict
  select.py     selectors, bc -> patches           post.py       results and invariants
  refsolver.py  2D MAC reference solver            runner.py     one study end to end
  cpushare.py   other processes on a SLURM job's CPUs (/proc)
  render.py     images (matplotlib), saved state      render_vtk.py 3D images with VTK: lit surfaces, isosurfaces (Q)
  bench.py      benchmarks                         api.py, cli.py, mcp_server.py
  executor.py   SLURM jobs: submit, run-study, states, jobs, cancel
  average.py    per-iteration monitors, window averages, 'settled'
  scalars.py    tracers and the mean age            porous.py     porous zones
  variants.py   geometry by reference, mesh_scales / variants, mesh-convergence comparison
  guides.py     guide(topic): vehicle_aero, pumps
  transient.py  URANS / DES / laminar unsteady runs, steady start, stop-and-continue over SLURM jobs
  transfer.py   pack a request on a cluster (cfdt pack), import it on a cfdt machine (import_results)
  io_util.py    pure-stdlib atomic JSON I/O, numeric/vector helpers
tests/conftest.py (a bare machine for every test), test_cfd.py, test_slurm.py, test_average.py, test_scalars.py, test_porous.py, test_snappy.py, test_variants.py, test_transient.py, test_mcp_server.py, test_render_vtk.py, test_porous_force.py, test_sliding.py, test_cavitation.py, test_clusters.py, test_geometry_router.py, test_runtime.py, test_esi.py (data/: a captured v2506 log)
examples/studies.json      planning.md (session context)      CHANGELOG.md (full version history)
other/supercomputers/clusters.md   running cfdt itself on NERSC Perlmutter and MIT Engaging: OpenFOAM 14 builds, settings
                                   (multi-node jobs, CFDT_JOB_SETUP), pack and import; env-of14-*.sh, of14-tests.sh
other/sliding_meshes.md   rotating machines with a sliding mesh: ESI cyclicAMI against OpenFOAM 14 NCC (coupling, measured
                          step limits and costs, meshing rules and checks, start-up, validation, pitfalls, decision guide)
other/esi_v2506_backend.md   the ESI v2506 backend for sliding meshes (solve.backend 'esi', esi.py): scope, environment,
                             dialect mapping, run sequence, logs, lessons, cost model, tests
other/supercomputers/openfoam-v2506-hpc-recipes.md   building and running ESI OpenFOAM v2506 on MIT Engaging and NERSC Perlmutter (reference;
                                     cfdt itself targets openfoam.org OpenFOAM 14)
```

## Versions

See [CHANGELOG.md](CHANGELOG.md) for the full version history and release notes. The version is set in one place, `cfd_translator/__init__.py` (`pyproject.toml` reads it dynamically; `cfdt status` prints it).

Author: Nicola Ferralis <feranick@hotmail.com>
