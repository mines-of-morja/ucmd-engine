# Drude particles in the engine (POL-D3e): energies and forces

Scope: single points. The engine computes the energy, forces and virial of a polarizable package
at given positions, as the reference for the OpenMM bridge. Drude dynamics are not implemented
in the Rust engine.

The format is that of spec 0.2.0 (umbrella
[PR #59](https://github.com/mines-of-morja/UnitcellMD/pull/59)), approved by the author on
2026-12-11 and tagged `spec-v0.2.0` (umbrella
[ADR 0026](https://github.com/mines-of-morja/UnitcellMD/blob/main/docs/decisions/0026-drude-polarization-in-the-spec.md)).
The approval changed only where Drude particles start in a run (ADR 0026, choice 8).

## Types and who owns what

| Crate | Part |
|---|---|
| `ucmd-core` | data: `DrudeParams`, `DrudeSettings`, `TangToennies`, `SpeciesEpsilonScale`, `DrudeSite`; `System::{drude_sites, n_drude, n_particles}`; range checks when the system is built |
| `ucmd-io` | reads spec 0.1.x and 0.2.x; refuses Drude keys in a 0.1.x file; codes `E_DRUDE`, `E_SPECIES_SCALE`; reads `[drude]` of `run.toml` |
| `ucmd-force` | `Guarded` requires `n_particles` forces, all finite |
| `ucmd-providers-classical` | the physics: `drude.rs` and `nonbonded.rs` |
| `ucmd-cli` | `ucmd singlepoint --positions`; refusals |
| `ucmd-md` | unchanged |

The dependency rules of `scripts/check-architecture.sh` are unchanged.

## Particle order

A Drude particle is an auxiliary site, not an atom. `System::n_atoms()` and the canonical atom
order are unchanged. A provider sees the *extended* order: all atoms (the cores), then one Drude
particle per polarizable atom, in the order of those atoms. Without Drude particles the two
orders are the same.

A Drude particle must be given near its core, in the same unwrapped image. One more than half a
cell away is an error, because its spring would be computed with the wrong image.

## Energy

With q′ the atom charge, δ the dipole charge (−q_DP on the core, +q_DP on the Drude particle),
w the Coulomb weight of the atom pair (0 excluded, `scale14`, 1 otherwise) and r the distance of
the two sites:

| Energy term in the report | Expression | Pairs |
|---|---|---|
| `coulomb` | k_e w q q / r by the chosen method (direct, Ewald, PME); core charge q′ − q_DP, Drude charge q_DP | all particles. A Drude particle has the exclusions of its atom; core and own Drude particle are excluded |
| `drude_spring` | ½ k d², k = `k_kjmol_nm2`; α = k_e q_DP²/k | core and own Drude particle |
| `thole` | k_e δ δ (S(r) − w)/r, S = 1 − (1 + s r/2) e^(−s r), s = ½(a_a + a_b)/(α_a α_b)^(1/6) | sites of two different polarizable atoms within `thole_cutoff_nm`, bonded or not, at full weight |
| `tang_toennies` | k_e w (q′_a δ_b + δ_a q′_b)(f(r) − 1)/r, f = 1 − c e^(−br) Σ_{n≤N} (br)ⁿ/n! | as `thole`, if at least one atom is of a damped type |
| `lj`, `lj14`, tail | ε of every atom pair times the species scale K_LJ of its molecule-type pair | all LJ pairs, including 1-4, intramolecular and the long-range correction |

Three choices worth checking in a review:

- The Thole weight is 1 whatever the connectivity, so an excluded pair keeps its screened
  dipole–dipole energy. A 1-4 pair gets S, not `scale14` · S.
- Tang–Toennies damping needs both atoms polarizable: it acts on charge–dipole energy between
  sites, and the pair list is the Thole list.
- S − w and f − 1 are computed without subtracting nearly equal numbers. The Ewald correction of
  an excluded pair uses a series below αr = 0.01, so a Drude particle may sit on its core.

`thole_cutoff_nm` plus the list skin must not exceed half the smallest cell height. Otherwise the
provider returns an error.

## Command

```sh
ucmd singlepoint run.toml --positions x.npy --particle-forces p.npy > r.json
```

`x.npy` is (n_particles, 3) in nm, extended order. `r.json` has the energy, the terms and the
virial; `p.npy` has the force on every particle (kJ/mol/nm). `--drude-at-cores` replaces
`--positions` and puts every Drude particle on its core. `--forces` writes one force per atom,
the sum of core and Drude particle.

`ucmd run` with `backend = "openmm"` writes the same arrays as the backend reference, so the
bridge's conformance check compares all particles.

## Refused

| What | Error |
|---|---|
| `ucmd run` in this backend, `minimize`, `rerun` of a Drude package | `E_UNSUPPORTED` |
| Drude particles in `lennard-jones`, `ucmd-ff` or `i-pi` providers | provider error at start |
| a species ε scale in `lennard-jones` or `ucmd-ff` | provider error at start |

## Evidence

| Test | Result | Criterion |
|---|---|---|
| package without Drude particles or scale, against a fingerprint recorded before the change | bit-identical, 1 and 7 threads, debug and release | bit-identical |
| finite differences, spring | forces 1.3e-13, virial 2e-9 | 1e-6 |
| finite differences, Thole | 1.7e-7, 4.8e-8 | 1e-6 |
| finite differences, Tang–Toennies | 2.3e-9, 8.5e-10 | 1e-6 |
| finite differences, whole model, PME | 2.1e-8, 4.2e-9 | 1e-6 |
| two-particle closed forms, Thole and Tang–Toennies | passes | 1e-13 |
| Ewald splitting parameter varied, energy | passes | 1e-9 |

The finite-difference tests of single terms leave out force components below 1 kJ/mol/nm, where
rounding of cancelling pair energies dominates.

Conformance with the bridge (`claude/pol-d3-bridge` at 6389862, OpenMM 8.6.1, Reference platform,
double precision), PME, cutoff 1.2 nm, random Drude displacements. The second box has test
charges, not published parameters:

| System | Particles | Energy, relative | max\|ΔF\|/max\|F\| |
|---|---|---|---|
| 2 EC + LiPF₆ | 48 | 1.2e-10 | 4.7e-14 |
| 1 M LiPF₆ in EC:EMC, K_LJ, dispersion correction | 10 744 | 2.0e-9 | 1.0e-13 |
| the same without the dispersion correction | 10 744 | 1.1e-12 | 1.0e-13 |

The 2.0e-9 comes from the dispersion correction: without it the energies agree to 1.1e-12. Which of
the two codes is less exact there was not checked.
