# ucmd-bridge

External backends for `ucmd run` (PLAN.md E3.7, ADR 0010). The first one is OpenMM, which runs
the model of a system package on a GPU through OpenCL.

## How it is used

The machine profile selects the backend; packages and `run.toml` stay unchanged:

```toml
[executables]
ucmd-openmm = "/abs/path/to/ucmd-engine/bridge/docker/ucmd-openmm-docker.sh"

[backend]
kind = "openmm"
platform = "OpenCL"      # default; "CPU" or "Reference" without a GPU
precision = "double"     # default; "mixed" is 2.3x faster, thermostatted runs only (ADR 0012)
```

Then `ucmd run run.toml` works as usual, from the shell, the study driver or the GUI:

1. `ucmd` evaluates the reference single point with the CPU engine. It uses the start
   positions, displaced by a seeded 0.01 nm so that forces have thermal size.
2. It hands over to `ucmd-openmm` (exec, so stop signals reach it).
3. `ucmd-openmm` refuses to run unless energy and forces agree within 1e-6 and 1e-5 relative
   (ADR 0010). In mixed or single precision the force tolerance is 2e-4: the single-precision
   forces of the 7036-atom electrolyte differ by 5.5e-5 (`validation/e37-openmm`). Mixed
   precision is admitted instead by a statistical comparison with double (umbrella ADR 0012 §3).
   Drude packages fail this check in mixed precision and run in double (umbrella #73).
   **On a GPU in double precision** the check first computes a known offset and subtracts it:
   OpenMM's GPU platforms keep charges and charge products as float32 in every precision mode, and
   with the 3-4 e of a Drude core and its Drude particle that alone is 1.5e-6 of the energy of 200
   DMC. `src/ucmd_bridge/charge_storage.py` computes it from the package's charges, never from the
   measured deviation; the limits stay and apply to the rest (umbrella ADR 0012, note of
   2026-12-31; evidence in `validation/start-check-float32`). The log line, with the numbers of the
   DMC start that was refused before:

       conformance with ucmd …: energy 1.3e-08, forces 8.9e-08 (relative); energy deviation
       -0.209224 kJ/mol, predicted from the 32-bit charge storage -0.211131, rest +0.001907 (…)

   and the trajectory's backend attributes hold `conformance_energy_offset_kjmol`,
   `conformance_energy_rest_kjmol` and `conformance_energy_rest_relative` (the number the limit
   applied to). `conformance_energy_relative` stays the whole deviation. Without these three
   attributes no offset was predicted: mixed and single precision, the CPU and Reference
   platforms, and older bridges.
4. It runs with the engine's integrators as OpenMM CustomIntegrators: velocity Verlet,
   Nosé–Hoover chain, Langevin BAOAB, all with full-step velocities. C-rescale becomes
   MonteCarloBarostat (same ensemble).
5. It writes the spec's thermo table and H5MD or XYZ trajectory, and its own checkpoint.
   `velocities = true` and `forces = true` add those series to an H5MD trajectory (full-step, in
   canonical order); with an XYZ trajectory they are refused (`E_UNSUPPORTED`). Any other
   `[output]` key or table it does not write (`OUTPUT_KEYS`) is refused too, before the run
   starts: `ucmd` checks run.toml against its own spec version, and the bridge the machine
   profile names may be older (UnitcellMD#117).
6. It writes positions in canonical order. On the GPU, OpenMM's output exchanged identical
   molecules (pilot of 2026-11-20); `identity.py` tracks the molecules every 250 steps and
   undoes it. An ambiguous match stops the run (see `validation/e37-identity`).

## Drude particles (POL-D3, spec 0.2.0)

A package with Drude sites (OPLS&Pol form) runs with `src/ucmd_bridge/drude.py`; its docstring
defines every term and the exclusions. In short:

- **Particles:** cores at the canonical indices, then the Drude particles. Outputs hold cores only;
  the force on an atom is that on its core and Drude particle together.
- **Forces:** springs (`DrudeForce`, without its own screened pairs), PME over all charges, a
  CustomNonbondedForce for Thole on every Drude pair and the Li⁺ damping, a CustomBondForce for
  Thole on the excluded and 1-4 pairs, `lj_species_scale` on the LJ, its 1-4 pairs and its tail.
- **Dynamics:** `DrudeNoseHooverIntegrator` from `[thermostat]` (nose-hoover-chain) and `[drude]`
  (`temperature_K`, `tau_ps`), or NVE without a thermostat. A fresh run first relaxes the Drude
  particles with the atoms fixed.
- **Gas phase (opt-in, not spec'd; umbrella ADR 0032):** with `drude_dynamics = "scf"` in
  the profile's `[backend]` (`--drude-dynamics scf`), one non-periodic molecule runs
  Born–Oppenheimer dynamics: the Drude particles are relaxed before every force kick
  (`drude_scf.py`; force norm below `drude_scf_tolerance_kjmol_nm`, default 10⁻³ kJ/mol/nm,
  proposed, pending the author) and the atoms move with their full mass by Langevin BAOAB
  (`[thermostat] langevin`; the spec's `[drude] temperature_K` and `friction_per_ps` are required
  but not used) or velocity Verlet. For ⟨U_gas⟩ of ΔH_vap; refuses periodic packages, barostats,
  constraints and mixed precision (`validation/drude-gas`).
- **Always checked against the CPU engine:** start a Drude run with `ucmd run`, which writes the
  reference single point with the Drude particles in it (extended order). Without one the bridge
  refuses the run; nothing in `run.toml` can switch that off.
- **NPT and the pressure tensor (POL-D3p):** `[barostat]` runs as OpenMM's MonteCarloBarostat,
  which moves each molecule rigidly; every Drude particle is in its core's molecule (checked at
  start), so the barostat never changes a core–Drude vector. `pressure_tensor` gives the atomic
  tensor of all particles (units.md §4); in its probe system the Thole/damping kernel and PME's
  real-space Coulomb end at zero at their cutoffs, and the LJ tail carries K_LJ.
  - **Rule:** a barostat never changes a core–Drude vector (spec 0.2.1, units.md §4;
    umbrella ADR 0028, decided 2026-12-19). Since OpenMM 8.6 the barostat
    could also scale every particle on its own (`scaleMoleculesAsRigid = false`); the bridge
    refuses that for Drude packages, because its acceptance would count the 1 K Drude
    coordinates at the atoms' temperature (a polarizable ideal gas comes out at twice its
    volume; umbrella `docs/research/barostat-drude`).
  - **Backend deviation, molecular pressure** (`pressure_molecular_bar`, and the pressure that
    drives the barostat): OpenMM's `computeCurrentPressure` takes −dU/dV under a scaling of the
    molecules' *geometric centres* (unweighted mean of the particle positions,
    `ReferenceMonteCarloBarostat.cpp`), with the kinetic part of the centres of mass. units.md §4
    defines W_mol about the *centres of mass*. The two differ in each state by
    Σ_G (C_G − R_G)·F_G/(3V) (C_G centroid, R_G centre of mass, F_G total force on the molecule)
    and have the same mean (both scalings sample the same ensemble). In a Drude package the
    0.4 amu Drude particle weighs in the centroid like a heavy atom. Use single values only for
    monitoring; compare means. OpenMM's own docstring says "center of mass"; the code uses the
    centroid.
  - **Precision of the tensor:** HIP mixed precision is 5–14 bar off the engine's analytic virial
    in single configurations, HIP double ≤ 0.24 bar (`validation/pol-d3p-npt/REPORT.md` §3).
    Production tensors of Drude packages therefore run in double, as all Drude production does
    (umbrella `docs/design/polarizability.md`, #73).
- **Refused:** `max_distance_nm` (OpenMM does not count wall events; its silent default wall is
  switched off), Langevin and CSVR, constraints, a Thole cutoff beyond `cutoff_nm`.

Evidence: `validation/pol-d3-drude/REPORT.md`, `validation/pol-d3p-npt/REPORT.md`.

## Repairing trajectories written before the identity fix

GPU trajectories written before 2026-11-20 can contain exchanged molecule labels. Collective
quantities (κ, t₊, L_ij) are right; self-diffusion and residence times are not. Write a
corrected copy (the source stays unchanged; the copy records what was done):

```sh
python -m ucmd_bridge.repair out/trajectory.h5 out/trajectory.repaired.h5 --package SYSTEM.ucsys
```

## GPU container (AMD, ROCm)

The host needs no ROCm or OpenCL; the container brings them.

```sh
docker build -t ucmd-openmm:gfx906 --build-arg BASE=<ROCm image for your GPU> bridge/docker
```

`docker/ucmd-openmm-docker.sh` runs it:
- it passes `/dev/kfd` and the GPUs in `UCMD_OPENMM_DEVICES` (default `/dev/dri/renderD129`);
- it mounts the workspace and the current directory at the same paths, and runs as your user.

## Development

```sh
python3 -m venv .venv && .venv/bin/pip install -e '.[openmm,dev]' ../../spec/validator
.venv/bin/pytest          # needs target/release/ucmd (or debug) and ../../spec fixtures
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

The tests run the whole chain on OpenMM's Reference platform:
- argon, a charged crystal with PME;
- restarts, refusals and a graceful stop;
- the Nosé–Hoover chain against the CPU engine from the same state (thermo equal to 1e-6).
