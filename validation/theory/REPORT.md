# The algebraic description (docs/theory.md) against the engine

- **Date:** 2026-11-28; repeated 2026-11-29 after the fixes below.
- **Engine:** ucmd 0.0.0, release build of branch `theory-and-fixes`. NumPy 2.5.4, CPU only.
- **Command:** `PYTHON=<python with NumPy> validation/theory/run.sh` (about a minute); output in
  `out/check.txt`.
- **Method:** [check.py](check.py) implements the equations of `docs/theory.md` independently in
  NumPy and compares with `ucmd singlepoint`, `ucmd run` and `ucmd minimize`.
- **System:** three five-atom chains and two ions (17 atoms), triclinic box or isolated, with
  every bonded form, 1-4 pairs, exclusions and, in some cases, 12 constraints. **The parameters
  are arbitrary test values, not a force field.**
- **Result:** the equations reproduce the engine. No pass threshold was fixed in advance; the
  numbers are reported as found.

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
- The OpenMM backend and the ucmd-ff provider. The i-PI provider has its own case, `../ipi`.

## Discrepancies found, and fixed

The first run, against `main` (`36b2837`), confirmed three errors. The same cases after the
fixes:

| Case (17 atoms, 12 constraints, 300 K) | `36b2837` | fixed |
|---|---|---|
| constrained Langevin, drift of `conserved_energy` (γ = 5 ps⁻¹, 20 000 steps) | −149.1 kJ mol⁻¹ ps⁻¹ (predicted from the cause: −149.3) | 0.000 |
| constrained NVE, temperature at step 0 | below 300 K (224 K in the Langevin case) | 300.0000 K |
| `remove_angular`: N_f during the run | 48 instead of 45 | 45 (33 with constraints) |
| `remove_angular`: temperature at step 0 | 238 K | 300.0000 K |

Langevin runs report step 0 below the requested temperature by design: their N_f counts the
centre of mass, which the start velocities do not carry (282.35 K without, 276.92 K with
constraints, both as documented).

For constrained Langevin the independent implementation with the corrected heat definition
(theory.md §9.3) matches the engine's conserved energy to 5·10⁻¹⁰ (`baoab0_cons`).
