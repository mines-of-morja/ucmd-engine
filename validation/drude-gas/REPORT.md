# Drude packages in the gas phase: Born–Oppenheimer dynamics on the OpenMM bridge

- **Why:** ΔH_vap = ⟨U_gas⟩ − ⟨U_liq⟩/N + RT needs ⟨U_gas⟩ of one molecule. For a fixed-charge model the
  CPU engine runs it (Langevin BAOAB, 1 fs). For a Drude package nothing did: the bridge ran Drude particles
  only with OpenMM's `DrudeNoseHooverIntegrator`, which samples one molecule in vacuum badly (deterministic,
  no centre-of-mass thermostat, no T_com to read a target from), and refused Langevin. C0 left ΔH_vap out for
  this reason.
- **Design:** umbrella ADR 0032 (draft, awaiting the author; number provisional), amending ADR 0020: Drude
  particles relaxed before every force kick, the atoms on that surface with Langevin BAOAB.
- **Code:** `bridge/src/ucmd_bridge/drude_scf.py`, hooks in `openmm_backend.py` (`--drude-dynamics scf`,
  `--drude-scf-tolerance`, `--drude-scf-max-iterations`); machine-profile keys `[backend] drude_dynamics`
  and `drude_scf_tolerance_kjmol_nm` (`crates/ucmd-io/src/config.rs`), passed on by `ucmd run` only when set.
  Not in the spec: the run.toml key is proposed in the ADR, not made.
- **Defaults proposed, pending the author (ADR 0032 Q32.2):** tolerance 10⁻³ kJ/mol/nm on the norm of the
  forces on all Drude particles, at most 100 iterations per relaxation (else the run stops with an
  emergency checkpoint).
- **Versions:** OpenMM 8.6.1 (Reference platform), Python 3.13, engine and bridge of branch
  `claude/fix-drude-gas-phase` (engine binary `c055da698800`), 2026-12-30. CPU only.

## 1. What it does

Per step: B (half kick of the atoms), A, O (Langevin, atoms only), A, then the relaxation, then B. The
relaxation starts from a second-order prediction (each Drude particle moved by its displacement of the last
step), then runs conjugate gradients on the Drude forces, preconditioned by the spring constants, with the
Hessian product from a force difference; the residual is recomputed from the forces after each sweep. Only
the force group of the Drude-dependent terms is evaluated during the relaxation. Each core carries its atom's
full mass, the Drude particles stay at rest (no kinetic energy, Drude temperature 0 in the thermo table). On
the Reference platform the pair kernels (K_LJ, Thole, Tang–Toennies) of a non-periodic package are explicit
pair lists: 28 µs per force evaluation for one EC instead of 332 µs, the same energy (tests: 10⁻¹²).

Refused with `scf`: periodic packages, barostats, constraints, `remove_com_every`, thermostats other than
Langevin, an integrator other than velocity Verlet without a thermostat, mixed or single precision, and a
checkpoint written with the other mode (without `--force`). Without the option nothing changes (all bridge
and engine tests pass unchanged; a profile without the keys gives the bridge the same command line).

## 2. CPU checks (`bridge/tests/test_drude_scf.py`, `test_openmm_backend.py`, `crates/ucmd-cli/tests/drude.rs`)

| check | result | required |
|---|---|---|
| pair lists against the pair kernels: one EC and EC₂–Li⁺–PF₆⁻, with and without Drude particles | equal | 10⁻¹² relative (E and F) |
| relaxation against an independent L-BFGS minimum (10⁻⁷), 100 steps, one EC and the cluster | Drude positions within 10⁻⁷ nm, energy within 10⁻⁸ kJ/mol, no failure | 10⁻⁷ nm, 10⁻⁸ kJ/mol, < 30 iterations |
| NVE (velocity Verlet on the Born–Oppenheimer surface, cluster, 1 ps), σ_E/σ_K at 0.5 and 0.25 fs | 1.14·10⁻³ and 2.5·10⁻⁴, ratio 4.6, drift 2·10⁻⁴ K̄/ps; the same at tolerance 10⁻⁵ | < 2·10⁻³, ratio 3–5, drift < 2·10⁻³ K̄/ps |
| for comparison: NVE of the extended system (POL-D3 report §3) | 1·10⁻³ and 2.4·10⁻⁴, ratio 4.2 | |
| BAOAB, one EC, 298.15 K, 1 fs, γ = 5 ps⁻¹, 80 ps: configurational temperature on the Born–Oppenheimer surface | 299.2 ± 4.0 K (kinetic, full step: 296.5 K) | within 3 SE of 298.15 K, SE < 3 % |
| without Drude particles: the integrator against the bridge's velocity Verlet and BAOAB | bit for bit (300 steps NVE, 300 steps at 0 K, the first step at 300 K) | bit for bit |
| `ucmd run` with the profile key: the bridge's System against the engine's reference single point (EC in the test; EC, EMC and DMC R0 by hand) | ≤ 2.7·10⁻¹⁵ (E), ≤ 1.0·10⁻¹⁵ (F) | test: 10⁻¹² (hand-off: 10⁻⁶, 10⁻⁵) |
| `ucmd singlepoint` at the bridge's positions after 20 relaxed steps | same E and F (10⁻¹²), engine's |F_Drude| below the tolerance | 10⁻¹², < 10⁻³ kJ/mol/nm |
| run, restart (same thermo rows), refusals, a relaxation that does not converge stops the run | pass | |

Why the Langevin comparison runs bit for bit only for one step: OpenMM's Reference platform draws random numbers
for every computation of a custom integrator, so the relaxation's extra computations shift the Gaussian numbers
of the following steps. The arithmetic is checked at 0 K over 300 steps.

## 3. The fixed-charge path against the CPU engine (≤ 2 min)

The fixed-charge EMC gas package of the umbrella's baseline (`studies/2026-11-27_emc-dhvap-baseline`,
`emc_gas_s1.ucsys`) through `ucmd run` with `drude_dynamics = "scf"` (no Drude particles: the relaxation is
empty, 0.00 iterations): 3 seeds × 1.5 ns, the first 0.1 ns skipped, 2 094 ns/day on one core.

| | ⟨U_gas⟩ (kJ/mol) | kinetic T (K) |
|---|---|---|
| this path, seeds 1–3 | −21.99 ± 0.16, −22.13 ± 0.16, −21.81 ± 0.18 (block errors) | 292.0, 292.4, 292.3 |
| this path, mean | **−21.97 ± 0.09** | |
| CPU engine (baseline, 3 × 10 ns) | **−21.84 ± 0.03** | 292.4 |

Difference −0.13 kJ/mol, 1.4 combined standard errors: agrees (criterion: within 2). The queued run (§5)
repeats it at the baseline's length.

    UCMD=<this branch>/target/release/ucmd validation/drude-gas/run.sh UMBRELLA OUT 1.5 3 emc-fixed
    UMBRELLA/ucmd-engine/bridge/.venv/bin/python validation/drude-gas/analyze.py OUT --skip-ps 100 \
        --reference emc-fixed=-21.84,0.03

## 4. Speed (Reference platform, one core, double; a shared machine, so ±30 %)

| package | atoms + Drude particles | iterations per relaxation (mean, max) | ns/day | 10 ns |
|---|---|---|---|---|
| EMC fixed charge | 15 + 0 | 0 | 2 100 | 11 min |
| DMC (R0, C0's molecule) | 12 + 6 | 10.0, 12 | 172 | 1.4 h |
| EMC (R0, C0's molecule) | 15 + 7 | 10.7, 13 | 146 | 1.6 h |
| EC (bridge fixture) | 10 + 6 | 11.0, 14 | 209 | 1.2 h |

## 5. Check B on the CPU queue

The plan, as written before the run:


`run.sh` with the defaults: 3 seeds × 10 ns of `emc-fixed`, `emc-r0` and `dmc-r0`, nine single-core runs at
once, about 1.7 h wall time and 9.5 core-hours. The R0 packages are the first molecule of C0's boxes
(`gas_package.py`); the runs continue from their checkpoints if stopped. Then `analyze.py OUT --reference
emc-fixed=-21.84,0.03`. Pass: `emc-fixed` within 2 combined SE of −21.84; for the R0 cases, no relaxation
failure and ⟨U_gas⟩ with an SE ≤ 0.05 kJ/mol. Their ΔH_vap needs C0's liquid ⟨U⟩, which ran with dual
Nosé–Hoover (half-step thermostat; ADR 0032 "ΔH_vap corrections" lists the terms).

**Result (2026-12-31).** CPU queue job `j20261230-212445-d228` ran `run.sh` with the defaults (author's go
2026-12-30; this branch at c7eba04, whose engine and bridge code equal c055da6's: the binary reports
`ucmd 0.0.0 (c055da698800)`). Job `j20261230-212456-70d0` ran `analyze.py OUT --reference
emc-fixed=-21.84,0.03` (default `--skip-ps 500`); its output is `check_b.json`, unchanged. Nine runs of 10 ns,
9.5 ns analysed each, 1 h 44 min wall time for the job.

| case | ⟨U_gas⟩ (kJ/mol), mean of 3 seeds | seeds s1, s2, s3 (block errors) | kinetic T (K) | SCF iterations: mean, max; not converged |
|---|---|---|---|---|
| emc-fixed | **−21.858 ± 0.045** | −21.823 ± 0.051, −21.803 ± 0.083, −21.947 ± 0.052 | 292.0–292.5 | 0, 0; 0 |
| emc-r0 | **−86.091 ± 0.022** | −86.123 ± 0.076, −86.103 ± 0.085, −86.048 ± 0.056 | 292.0–292.5 | 10.65, 13; 0 of 10⁷ per run |
| dmc-r0 | **−54.634 ± 0.031** | −54.695 ± 0.048, −54.598 ± 0.029, −54.610 ± 0.051 | 292.6–292.8 | 9.96, 12; 0 of 10⁷ per run |

- **emc-fixed:** −0.017 kJ/mol from the CPU engine's −21.84 ± 0.03, 0.32 combined SE: **agrees** (criterion 2).
  The kinetic temperature matches the baseline's 292.4 K.
- **R0 cases:** no relaxation failure in 9·10⁷ relaxations, and SE 0.022 and 0.031 kJ/mol, both ≤ 0.05:
  **pass.**
- **Speed:** 138 ns/day for R0's EMC on one core of a shared machine, inside §4's ±30 % of 146.
- **Not a ΔH_vap.** These ⟨U_gas⟩ are not combined with a liquid here. The liquid half, with the corrections of
  ADR 0032 item 5 or a liquid at the gas phase's integrator and time step, is the umbrella's task BW-1.

## 6. Not covered

- Periodic systems and the liquid: the option refuses them; the liquid stays on `DrudeNoseHooverIntegrator`.
- GPU platforms: the relaxation works there in principle (CustomIntegrator), but one molecule is too small to
  gain anything, and mixed precision would not reach the tolerance (refused).
- The stiff-mode offset between the gas phase (BAOAB, configurations at T₀) and a Nosé–Hoover liquid
  (umbrella ADR 0020): a correction of ΔH_vap, not of this code; ADR 0032 lists the check (GPU).
