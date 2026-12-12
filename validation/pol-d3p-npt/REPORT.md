# POL-D3p: NPT and the pressure tensor with Drude particles

- **Task:** POL-D3p of iteration 2 (umbrella `docs/design/polarizability.md`): density, Green–Kubo viscosity and
  pressure need NPT and the pressure tensor for Drude packages, which the POL-D3 bridge refused.
- **Code:** `bridge/src/ucmd_bridge/drude.py`, `model.py`, `openmm_backend.py`, `pressure.py`.
- **Versions:** OpenMM 8.6.1 (Reference and CPU platforms, tests); OpenMM 8.5 in the HIP image `ucmd-openmm:gfx906-hip`
  (GPU, AMD Radeon VII); engine `b3ad7b4` (umbrella spec 0.2.0), 2026-12-12.
- **State:** model checked on the CPU against the forces and the Rust engine; the GPU check ran as queue job
  `j20261212-134112-ce16` (§3). The NPT run is a smoke test of the machinery, not a density result.

## 1. What changes

- **NPT:** `[barostat]` runs as OpenMM's `MonteCarloBarostat` beside the `DrudeNoseHooverIntegrator`. It scales
  molecule centres. Each Drude particle is in its core's OpenMM molecule (a `DrudeForce` pair), so a core–Drude vector
  is never scaled; the run checks this at the start and refuses otherwise. The spec leaves this open (ADR 0026, "Not
  covered"): **a question for the author.** `tau_ps` and `compressibility_per_bar` are not used by this barostat.
- **Pressure tensor:** the atomic tensor over all particles, cores and Drude particles alike (`spec/units.md` §4), from
  the existing strain probe. In the probe system of a Drude package the Thole/Tang–Toennies kernel and PME's real-space
  Coulomb are shifted to zero at their cutoffs (a constant per pair: the forces do not change). The virial-route LJ tail
  now covers K_LJ and Drude packages. The refusal of `pressure_tensor` with Drude particles is removed.
- **Packages without Drude particles are unchanged:** identical model and probe XML, tail and tensor against
  fingerprints recorded on `b3ad7b4` (argon, charged case), and a byte-identical argon NPT thermo table.

## 2. Model checks (tests in `bridge/tests/test_drude_pressure.py`, fixture `drude-ec2-lipf6.ucsys`)

| check | test | required |
|---|---|---|
| every tensor component against Σ r⊗F of the forces (cluster) | `test_each_component_is_the_virial_of_the_forces_in_a_cluster` | 10⁻⁵ of the largest component |
| probe system has the forces of the Drude model | `test_the_probe_system_has_the_forces_of_the_drude_model` | 10⁻⁹ of the largest force |
| tensor against the Rust engine's analytic virial (PME, K_LJ, with and without tail) | `test_the_tensor_is_the_engines_virial` | 0.1 bar |
| tail with Drude particles and K_LJ against the literal atom-pair sum | `test_the_tail_with_drude_particles_and_k_lj_is_the_atom_pair_sum` | 10⁻¹² relative |
| trace against OpenMM's atomic pressure | `test_the_trace_is_openmms_atomic_pressure` | 0.1 bar |
| molecular trace against OpenMM's molecular (barostat) pressure | `test_the_molecular_trace_is_openmms_molecular_pressure` | 0.1 bar |
| every Drude particle in its core's molecule; a barostat move keeps every core–Drude vector | `test_every_drude_particle_is_in_its_cores_molecule`, `test_a_barostat_move_keeps_every_core_drude_vector` | 10⁻¹² nm |
| packages without Drude particles unchanged | `test_packages_without_drude_particles_are_unchanged` | XML identical; tensor 10⁻¹⁰ relative |

Measured on the workstation by the implementing agent (PR #6): Σ r⊗F to 4·10⁻⁶ relative, the engine's virial to
1.1·10⁻³ bar, OpenMM's atomic pressure to 1.5·10⁻³ bar and its molecular pressure to 2·10⁻³ bar. `pytest`: 124 passed,
16 of them new; one refusal row is removed, because that behaviour now exists.

**Tolerance note:** the fingerprint of packages without Drude particles first compared the tensor at 10⁻¹² relative.
The CI runner differed from the workstation by 1.9·10⁻¹² relative in two components of the charged case (same OpenMM
8.6.1, identical XML): FFT and summation rounding divided by the strain 10⁻³. The test now allows 10⁻¹⁰ (commit
`ec29df1`); the XML identity check stays exact.

## 3. GPU check (queue job `j20261212-134112-ce16`, `run_gpu.sh`)

The 7036-atom R0 box (OPLS&Pol as published, builder source `opls-pol`, positions and cell of M1's start, package
`r0_m1start` of umbrella study `2026-12-12_pol-chain-smoke`), `npt.toml`: 293.15 K, 1 bar, 1 fs, 50 ps, Nosé–Hoover
chain τ 0.2 ps, Drude 1 K τ 0.05 ps, barostat every 10 steps; HIP double precision. The first attempt (`da07`) got
SIGTERM from outside at 8.8 ps with the run healthy; this is the retry.

    bash validation/pol-d3p-npt/run_gpu.sh RUN_DIR        # through the queue only
    python3 validation/pol-d3p-npt/analyze.py RUN_DIR     # summary.json

- **Conformance** with the Rust engine at the start: energy 1.8·10⁻⁷, forces 7.2·10⁻⁸ (relative).
- **Speed:** 50 000 steps in 610 s, 7.1 ns/day with a tensor every 100 steps.
- **Drude particles:** temperature 1.07 K in every block (maximum 1.19 K); largest core–Drude distance 0.0112 nm;
  atoms 292.3–294.4 K. The conserved energy stays finite.
- **Density** from 1.195 g/cm³ (M1's packing): 10 ps blocks

  | block (ps) | ρ (g/cm³) | p atomic (bar) | p molecular (bar) |
  |---|---|---|---|
  | 0–10 | 1.1692 | −2 | +108 |
  | 10–20 | 1.1722 | +81 | +109 |
  | 20–30 | 1.1727 | −86 | −47 |
  | 30–40 | 1.1742 | +49 | +71 |
  | 40–50 | 1.1779 | +92 | −45 |

  It falls to about 1.165 within 8 ps, then rises by 0.17 g/cm³/ns: **not converged in 50 ps.** Over 10–50 ps the
  atomic pressure (tensor trace) averages +34 bar and the molecular +22 bar, target 1 bar; block noise is about
  ±80 bar, the off-diagonal standard deviation 520–570 bar.
- **Tensor against the engine's analytic virial** on three configurations (`engine_check.py`): Reference ≤ 0.25 bar,
  HIP double ≤ 0.24 bar, HIP mixed 5.3–13.7 bar on a virial of up to 57 000 bar (rounding of mixed precision).
  One tensor takes 0.14 s in double and 0.07 s in mixed precision (the first call 6–7 s, compilation).

The engine binary of that run was built from `b3ad7b4` with this branch's bridge uncommitted (`b3ad7b460c8c-dirty`
in the log); the bridge code is the code of this branch. Run outputs stay on the machine (`~/ucmd-runs`, not in git).

## 4. Not covered

- Whether the barostat should move a Drude particle with its core (rigid molecules, as here) is not in the spec
  (ADR 0026): the author's choice.
- The density of the polarizable model: 50 ps does not converge it. That is the D4 gate's run, not this task.
- Mixed precision for the tensor: 5–14 bar is below the block noise of a 10 ps mean but above V-1's 1 bar criterion
  for single configurations; production tensors run in double unless the author decides otherwise.
