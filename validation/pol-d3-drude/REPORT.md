# POL-D3: the Drude backend of the OpenMM bridge

- **Model:** OPLS&Pol's form (Wang & Wu, npj Comput. Mater. 12, 248 (2026), SI Eqs. 9–24) as the
  spec 0.2.0 proposal writes it (umbrella PR #59, system-package.md §5.4–5.5; not approved yet).
  - *Note 2026-12-23:* spec 0.2.0 has since been approved by the author (2026-12-11, umbrella
    ADR 0026) and tagged `spec-v0.2.0`. The approval changed choice 8: Drude particles start
    relaxed, as the bridge already did (§4.1). The rest of this report is unchanged.
- **Code:** `bridge/src/ucmd_bridge/drude.py`, `model.py`, `package.py`, `openmm_backend.py`.
- **Versions:** OpenMM 8.6.1 (Reference and CPU platforms), Python 3.13, NumPy 2.5.5, 2026-12-11.
- **State:** model and dynamics checked on the CPU; the timing ran on the GPU (MI50, HIP mixed) on
  2026-12-11, queue job `j20261211-223636-c97a` (§5).

The test system is `bridge/tests/data/drude-ec2-lipf6.ucsys`: two EC, one Li⁺, one PF₆⁻ (28 atoms, 20
Drude particles), OPLS&Pol's printed numbers on M1's bonded terms and geometry.

## 1. The model (tests in `bridge/tests/test_drude.py`)

| check | result | required |
|---|---|---|
| energy (springs, Coulomb, Thole, damping) against a NumPy evaluation of the spec's formula, 4 clusters | ≤ 4·10⁻¹³ relative | 10⁻¹⁰ |
| two Drude dipoles against the closed form | passes | 10⁻¹² |
| forces against central differences, all terms, with PME and without | passes | 10⁻⁷ of the largest force |
| LJ with K_LJ, 1-4 pairs, tail, with and without pair overrides, against a NumPy sum | passes | 10⁻⁷ |
| Li⁺–EC against the M4-0 assembly (§2) | 1·10⁻¹⁴ (E), 3·10⁻¹⁵ (F) | 10⁻⁹, 10⁻⁸ |
| CPU platform (single-precision pair forces) against Reference, forces | 1.5·10⁻⁵ | 2·10⁻⁴ (ADR 0012) |
| systems of packages without Drude particles, `main` against this branch | identical XML (argon, Kob–Andersen, NaCl, water, the M1 box) | identical |

The fixture passes the proposal's validator, and the bridge refuses all eleven of the proposal's invalid
Drude and species-scale packages.

## 2. The independent oracle

`oracle.py` evaluates `tools/ffcheck/li_binding_drude.py` of the umbrella repo (M4-0, "screened"
reading) for Li⁺ and one EC at a fixed, displaced geometry. That code has its own pair list and takes
its charges, polarizabilities and LJ from the transcribed tables, not from the fixture.

    UMBRELLA/tools/oracle/.venv/bin/python validation/pol-d3-drude/oracle.py UMBRELLA
    # E = -113.4295245119 kJ/mol, |F|max = 3873.503284 kJ/mol/nm; the bridge: -113.4295245119

It was run with umbrella `origin/main` in an equivalent environment (OpenMM 8.6.1), because the disk's
virtual environments were broken on that day. The result is `bridge/tests/data/drude_oracle.json`.

## 3. Dynamics

- **NVE, thermostats off** (periodic test system, velocity Verlet, 1 ps, Reference): the energy's standard deviation
  is 10⁻³ of the kinetic energy's at 0.5 fs and 2.4·10⁻⁴ at 0.25 fs. The ratio is 4.2, i.e. second
  order in the step.
- **Dual Nosé–Hoover** (cluster, 80 ps, 293.15 K and 1 K, τ 0.1 and 0.05 ps, last 95 %):

  | step | T atoms | T Drude | largest core–Drude distance | drift of the conserved energy |
  |---|---|---|---|---|
  | 1 fs | 292.8 K | 1.016 K | 0.0150 nm | 0.022 kJ/mol/ps (0.11 k_BT per dof and ns) |
  | 0.5 fs | 297.1 K | 1.018 K | 0.0146 nm | 0.004 kJ/mol/ps (0.02) |

  The temperatures of 81 degrees of freedom are uncertain by several K.

## 4. Two findings about OpenMM

1. **Starting on the cores diverges in a large system.** The proposal starts every Drude particle on its
   core. In the 7036-atom box (3708 Drude particles, CPU platform) the relative motion is at 79 K
   after one step, and the run is NaN at step 22. The forces stay normal (below 5600 kJ/mol/nm, no
   Li⁺ contact below 0.168 nm), and with chain length 1 the same start survives, so the cause is the
   1 K chain, not the model. From Drude particles relaxed at fixed atoms, chain length 3 runs (T_D 0.3 K
   after one step, 1.1 K at step 400). **The bridge therefore relaxes them first** (3 s), which
   deviates from the proposal (ADR 0026, choice 8).
2. **Wall events cannot be counted.** `DrudeNoseHooverIntegrator` has no counter (only
   `get/setMaxDrudeDistance`), and its default is a wall at 0.02 nm. The bridge sets it to 0 (off) and
   refuses `max_distance_nm`. The thermo column `drude_max_distance_nm` shows a runaway.

Also: `computeHeatBathEnergy` crashes the process before the first step (worked around), and OpenMM's
kinetic energy leaves out the core–Drude relative motion with this integrator (the bridge adds it).

## 5. Timing

Limit: at most 4× the plain LJ model (AI-2 §2.1). `provisional_package.py` writes a package for timing
only, from M1's geometry and OPLS&Pol's printed numbers (K_LJ of PF₆⁻–PF₆⁻ is not printed and left
at 1). POL-D2's packages replace it.

    # in the umbrella repo's root, ENGINE the checkout of this repo
    M1=studies/2026-11-28_box-size-1M-nvt1x/systems/m1_1x_s1/minimized.ucsys
    T=ENGINE/validation/pol-d3-drude
    python $T/provisional_package.py UMBRELLA $M1 $T/out/provisional-drude.ucsys
    python3 tools/queue/ucmd_queue.py submit command --needs gpu-hip-mixed --priority 1 --as pol-bridge \
        --title "POL-D3 timing: complete Drude model against LJ" -- \
        bash $T/run_gpu.sh $T/timing.py $M1 $T/out/provisional-drude.ucsys --out $T/out/timing_hip.json

**GPU result** (2026-12-11 23:37–23:42 CET, queue job `j20261211-223636-c97a`, OpenMM 8.5 HIP mixed, MI50,
10 000 steps per variant; the CPU was busy with a Psi4 job and a game, so absolute speeds are low, and the
ratios are what counts). Output `out/timing_hip.json` (ignored by git).

| variant | ns/day | cost against `lj` | T | T Drude | largest core–Drude distance |
|---|---|---|---|---|---|
| `lj` (production) | 46.5 | 1 | 297 K | – | – |
| `lj-nh` | 72.2 | 0.64 | 291 K | – | – |
| `drude` (1.4 nm) | 33.5 | **1.39** | 294 K | 1.05 K | 0.0090 nm |
| `drude-1.2` | 36.9 | 1.26 | 292 K | 1.06 K | 0.0095 nm |

**The complete model is within the limit (1.39 ≤ 4) and stays stable** (`valid` in every row). The ratio is
lower than the CPU smoke test's 2.42 because on the GPU part of the `lj` cost is the bridge's own
Nosé–Hoover chain, which runs on the busy CPU (compare `lj-nh`); measured on an idle CPU the ratio may be
higher, still far below 4.

**CPU smoke test** (2026-12-11, 300 + 100 steps on a busy workstation, so the ratios are only indicative;
7036 atoms, 10 744 particles). All four variants stayed finite:

| variant | cost against `lj` | T | T Drude | largest core–Drude distance |
|---|---|---|---|---|
| `lj` (production) | 1 | 296 K | – | – |
| `lj-nh` (OpenMM's own Nosé–Hoover) | 0.85 | 292 K | – | – |
| `drude` (1.4 nm) | 2.42 | 291 K | 1.11 K | 0.0093 nm |
| `drude-1.2` | 1.98 | 291 K | 1.11 K | 0.0093 nm |

## 6. Not covered

- Any GPU platform, and mixed precision: the core and Drude charges are large (up to 2.7 e) and nearly
  cancel, so single-precision energies lose about three digits. The conformance tolerance of 10⁻⁶ on
  the energy may need a look there.
- Conformance with the Rust engine (its Drude forces are in work), constraints, the pressure tensor,
  NPT (the barostat moves whole molecules, Drude particles included, but it was not tested).
- A published number of the paper: that is D4's reproduction gate.
