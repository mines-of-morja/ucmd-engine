# The algebraic description (docs/theory.md) against the engine

- **Date:** 2026-11-28.
- **Engine:** ucmd 0.0.0, release binary built at `36b2837` (the Rust sources are the same at
  `main` = `dea7ebd`). NumPy 2.5.4, CPU only.
- **Command:** `PYTHON=<python with NumPy> validation/theory/run.sh` (about a minute); output in
  `out/check.txt`.
- **Method:** [check.py](check.py) implements the equations of `docs/theory.md` independently in
  NumPy and compares with `ucmd singlepoint`, `ucmd run` and `ucmd minimize`.
- **System:** three five-atom chains and two ions (17 atoms), triclinic box or isolated, with
  every bonded form, 1-4 pairs, exclusions and, in some cases, 12 constraints. **The parameters
  are arbitrary test values, not a force field.**
- **Result:** the equations reproduce the engine. Three discrepancies in the engine are
  confirmed (below). No pass threshold was fixed in advance; the numbers are reported as found.

## Single points

Maximum absolute differences (energy terms in kJ/mol, forces in kJ mol⁻¹ nm⁻¹, virial in
kJ/mol); the largest force is about 560.

| Coulomb | ΔU per term | ΔF | ΔW |
|---|---|---|---|
| direct (isolated) | 7·10⁻¹⁵ | 4·10⁻¹³ | 2·10⁻¹⁴ |
| Ewald | 8·10⁻¹³ | 3·10⁻¹³ | 9·10⁻¹⁴ |
| PME | 6·10⁻¹⁴ | 5·10⁻¹³ | 2·10⁻¹² |
| PME with LJ tail correction | 6·10⁻¹⁴ | 5·10⁻¹³ | 2·10⁻¹² |

## Trajectories (40 steps; NPT 20 steps; 0.5 fs)

Potential, kinetic and conserved energy, and volume, at every step. All differences are
≤ 5·10⁻⁹, the printed precision of the thermo table (11 significant digits).

| Case | Covers |
|---|---|
| `nve` | velocity Verlet |
| `nhc`, `nhc_pme` | Nosé–Hoover chain, isolated and periodic |
| `nhc_cons` | SHAKE and RATTLE |
| `csvr0` | CSVR placement and bookkeeping, in the limit T → 0 (no noise) |
| `baoab0`, `baoab0_cons` | BAOAB order, with and without constraints, T → 0 |
| `npt`, `npt_cons` | C-rescale drift term, molecular pressure and scaling, constraint virial, barostat work; T → 0, volume change 0.14 nm³ |

## Minimizer

FIRE to max |F| < 5 kJ mol⁻¹ nm⁻¹: 280 steps in both, final positions equal within
1.1·10⁻¹² nm. No constraints in this case.

## Not covered

- The noise terms of CSVR, Langevin and C-rescale, and the random samplers (read from the
  source only).
- The neighbour list, pair overrides, the geometric combination rule, the potential-shift
  cutoff.
- The OpenMM backend, the i-PI and ucmd-ff providers.

## Confirmed discrepancies in the engine (not fixed here)

1. **Conserved quantity of constrained Langevin dynamics drifts.** `Dynamics::step_with` books
   the thermostat's ΔK before RATTLE removes the noise along the constraints.
   - Measured −149.1 kJ mol⁻¹ ps⁻¹; −N_c k_BT(1 − c²)/2 per step predicts −149.3 (N_c = 12,
     300 K, γ = 5 ps⁻¹, 20 000 steps).
   - Without constraints: 0.0.
2. **Constrained runs start too cold.** `initial_state` scales to T, then
   `project_initial_state` removes the velocity along the constraints. Step 0 reads 224 K for
   300 K requested (expected on average: 300 K × 36/48 = 225 K).
3. **`remove_angular` is not counted during the run.** `Dynamics::new` passes
   `angular_removed = false`: N_f = 48 instead of 45 for 17 atoms.
