# V-1 — the bridge's pressure tensor, and Green–Kubo on the GPU

- **Design and criteria:** `docs/design/V-1-viscosity-gpu.md` (umbrella), decided 2026-11-28 by agent viscosity under the
  author's delegation; ADR 0022.
- **Code:** branch `v1-bridge-pressure-tensor`:
  - `bridge/src/ucmd_bridge/pressure.py` (TensorProbe);
  - `model.py` (`for_virial`, `tail_virial_v`);
  - `openmm_backend.py`, `outputs.py`.
- **Outputs:** in `out/`, not in git.
- **Placement:** the text was written by agent viscosity; the orchestrator placed it here because the harness refused the
  agent's write.

## 1. What is checked

1. **Criterion 1:** the bridge tensor equals the CPU engine's within 1 bar per component on liquid single points, in double
   precision at ε = 10⁻³. Systems: SPC/Fw water and the 1 M M1 box, with EMC added.
2. Why OpenMM's own estimators cannot be used, and the cause of the benchmark gap of job ded7.
3. The sampling interval.
4. **Criterion 4:** Green–Kubo η of SPC/Fw on the GPU, against Wu 2006 (0.75 ± 0.01) and our CPU value (0.768 ± 0.015). This
   includes atomic against molecular stress, and the half-step kinetic correction.

## 2. Single points (criterion 1) and OpenMM's estimators

**States.** Each is the last frame of an equilibrated trajectory, with fresh Maxwell–Boltzmann velocities without total
momentum (seed 20261128):
- water: 512 SPC/Fw, `2026-11-20_water-spcfw-viscosity-cpu`, NVT 300.2 K;
- m1_1M: 7036 atoms, `2026-11-25_timestep-1M-0p5fs` base_s1, 20 °C;
- emc: 500 EMC, `2026-11-25_timestep-emc-1fs` s1, 25 °C.

The engine value is row 0 of `ucmd run` with `steps = 0`.

**Bridge minus engine, maximum over the six components (bar):**

| ε | 10⁻² | 3·10⁻³ | **10⁻³** | 3·10⁻⁴ | 10⁻⁴ |
|---|---|---|---|---|---|
| water, Reference (8.6.1) | 54.33 | 4.94 | **0.60** | 0.58 | 0.86 |
| water, HIP double (8.5) | 54.34 | 4.95 | **0.62** | 0.58 | 0.86 |
| water, HIP mixed | 54.55 | 6.66 | 4.88 | 32.2 | 105.8 |
| m1_1M, Reference | 15.75 | 1.32 | **0.35** | 0.88 | 1.83 |
| m1_1M, HIP double | 15.74 | 1.31 | **0.33** | 0.87 | 1.82 |
| m1_1M, HIP mixed | 15.77 | 1.34 | 2.23 | 5.72 | 22.6 |
| emc, Reference | 14.91 | 1.53 | **0.40** | 0.68 | 1.08 |
| emc, HIP double | 14.88 | 1.51 | **0.38** | 0.66 | 1.06 |
| emc, HIP mixed | 14.93 | 1.69 | 1.32 | 6.30 | 11.8 |

- **Criterion 1 passes** on Reference and HIP double.
- **Mixed precision** and OpenMM's CPU platform have single-precision energies (water: 3.9–4.1 bar at 10⁻³, 24 bar at 10⁻⁴ on
  the CPU platform). Their differences are rounding noise that grows as 1/ε. The noise is white, so it does not bias
  Green–Kubo.

**Cost per tensor (ms):**

| | water | 1 M | EMC |
|---|---|---|---|
| HIP mixed | 7.3 | 9.3 | 10.1 |
| HIP double | 12.8 | 22.2 | 22.0 |

Repeatability in mixed precision: 0.3–0.7 bar.

**OpenMM's estimators on the same states (bar):**

| | water | m1_1M | emc |
|---|---|---|---|
| engine XY, XZ, YZ | −225.8, −1595.6, −1263.3 | −337.5, 477.3, 745.0 | 191.3, −130.8, −184.7 |
| flexible barostat XY, XZ, YZ (any version) | −153.4, −104.2, −132.6 | 5.8, 56.5, −12.2 | −6.1, 36.2, −27.5 |
| kinetic Σ m v_a v_b/V | −153.4, −104.2, −132.6 | 5.8, 56.5, −12.2 | −6.1, 36.2, −27.5 |
| flexible atomic trace/3: 8.6.1 Reference / 8.5 HIP | 1427.2 / 4187.5 | 956.4 / 3627.9 | −548.9 / 3674.1 |
| flexible rigid trace/3: 8.6.1 / 8.5 HIP | 362.3 / 1315.3 | 123.0 / 296.8 | −167.2 / 235.4 |
| kinetic, all atoms, trace/3 | 4040.0 | 3594.2 | 3624.6 |
| bridge atomic trace/3 | 1419.4 | 955.2 | −547.5 |
| molecular trace/3: side file / engine `pressure_molecular_bar` | 368.3 / 367.8 | 105.3 / 105.2 | −173.1 / −173.4 |
| scalar MonteCarloBarostat | 346.0 | 123.5 | −165.0 |

- **The flexible barostat's off-diagonals are the kinetic part alone**, within 10⁻⁹ bar of it.
- **In 8.5 its diagonal is the kinetic part plus a little**, on HIP and on the CPU platform (water, 8.5 CPU: 4212.6 atomic and
  1342.3 rigid). 8.6.1 is right up to the cutoff jumps. This explains the ded7 gap.
- On single states the atomic and molecular pressures differ by about 1000 bar; only their averages agree.

## 3. Why the probe has its own energy (`strain_check.py`, zero velocities)

**Water (bar):**

| ε | W_xx/V analytic | engine FD | OpenMM FD | probe FD | W_yx/V analytic | engine FD | OpenMM FD | probe FD |
|---|---|---|---|---|---|---|---|---|
| 10⁻³ | −1867.64 | −1859.31 | −1859.31 | −1867.10 | −72.46 | −64.40 | −64.40 | −72.49 |
| 10⁻⁴ | | −1886.42 | −1886.42 | −1867.25 | | −152.67 | −152.67 | −71.78 |
| 10⁻⁵ | | −1993.36 | −1993.38 | −1866.36 | | −71.15 | −71.17 | −71.17 |
| 10⁻⁶ | | −1734.05 | −1733.59 | −1876.21 | | −63.63 | −63.89 | −63.89 |

**1 M box:** W_xx/V −2980.96 against the probe's −2980.62 (10⁻³); W_yx/V −343.31 against −343.13 (10⁻³) and −343.31 (10⁻⁴).

- **The engine and OpenMM have the same energy function.** Their energies agree to 1.8·10⁻⁹ relative, and their strain
  differences to 0.5 bar or better.
- **The truncated energy jumps** when a pair crosses r_c, so its differences scatter around the virial of the forces.
- **The probe** (LJ shifted, the same forces, the virial-route tail) matches the virial to 0.5 bar at 10⁻³. The residue at
  small ε is the Coulomb real-space cutoff.

## 4. Sampling interval

**CPU water** (atomic tensor every 2 fs, 3.8 ns, 5 blocks, maximum lag 5 ps; `sampling.py`):

| interval (fs) | 2 | 4 | 6 | 8 | 10 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|---|---|
| η (mPa s) | 0.768 | 0.768 | 0.770 | 0.858 | 0.837 | 0.781 | 0.880 | 0.859 |

From 8 fs on, the O–H stretch aliases to zero frequency.

**GPU carbonates** (tensor every step; EMC 35 ps and 1 M 20 ps analysed). The table gives the largest relative deviation of the
subsampled running integral from the 1 fs one, over lags 0.5–2 ps:

| interval (fs) | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|
| EMC | 0.23 % | 0.68 % | 1.30 % | 2.10 % | 3.08 % | 8.70 % |
| 1 M | 0.26 % | 0.68 % | 1.39 % | 2.05 % | 3.09 % | 9.28 % |

- At 2 ps lag, 4 fs gives 0.5578 against 0.5581 mPa s for EMC, and 0.5365 against 0.5377 for the 1 M box. These are short-run
  values, not results.
- **The 1 % rule fails at 4 fs, so the study samples every 2 fs.**

## 5. SPC/Fw Green–Kubo on the GPU (criterion 4)

- **Job 5487 (mixed precision) did not run this part.** The bridge refused at the model-identity check: energy 30293.716273
  against 30293.684262 kJ/mol, 1.1·10⁻⁶ against the tolerance 10⁻⁶; forces 4.6·10⁻⁶ against 2·10⁻⁴. The tolerance is
  unchanged.
- **Repeat in HIP double precision** (`run_water_gk.sh`, jobs j20261129-084427-030b and j20261129-084441-0a22):
  - NVT 300.2 K at 1.012 g/cm³, Nosé–Hoover τ 1 ps, 1 fs, 1.5 ns, tensor every 4 fs, with the side file.
  - **Pass:** |η − 0.75| ≤ 2√(σ² + 0.01²) and |η − 0.768| ≤ 2√(σ² + 0.015²).
  - **The atomic tensor is kept** if the molecular η agrees within 2σ and the half-step correction moves η by less than 3 %.
  - **Result: pass.** Jobs 030b (stopped at the time limit after step 1 231 152) and 0a22 (continued from the checkpoint to step 1 500 000)
    completed the run; the judgement printed by `gpu_report.py` is in the queue log `queue/logs/j20261129-084441-0a22.log`:
    1300 ps analysed, 4 fs sampling, η (atomic tensor) = 0.661 ± 0.067 mPa s, molecular tensor 0.656 ± 0.067, half-step kinetic
    0.656 ± 0.067; `pass_wu` true (|0.661 − 0.75| = 0.089 ≤ 0.136), `pass_cpu` true (|0.661 − 0.768| = 0.107 ≤ 0.138),
    `keep_atomic` true (molecular − atomic = −0.004 mPa s, half-step correction −0.6 %).
  - **Record of a loss (2026-12-04):** the raw output of this run (`out/run_water_gk_double`, `out/gpu_report.json`) lived in the
    worktree `ucmd-engine-visc`, which the agent removed after merging the branch; `git worktree remove` deleted the ignored `out/`
    folder. The numbers above are the ones the job printed into its log; the trajectory and tensor files are gone. Re-running
    needs two GPU jobs of about 2 h (`run_water_gk.sh`, 1.5 ns, HIP double) and is not planned, since the result is a pass with its
    judgement preserved. Lesson: do not remove a worktree before copying its ignored output.
- **Temperature offset:** the slow modes of water sit 6.1 K warm at 1 fs (V-3, ADR 0020). Wu's 1 fs run and our CPU run carry
  the same offset.

## 6. Commands and versions

- **Versions:**
  - engine: this worktree's `target/release/ucmd`, built at 5c38cb2;
  - host OpenMM: 8.6.1;
  - image: `ucmd-openmm:gfx906-hip`, OpenMM 8.5.
- **Single points:**
  - `python single_points.py prepare NAME --package … --trajectory … --run-toml … --temperature-K T --ucmd ../../target/release/ucmd --out out`
  - `python single_points.py bridge NAME --out out --platform Reference|HIP --precision double|mixed`
- **Strain check:** `python strain_check.py NAME --out out --ucmd ../../target/release/ucmd`
- **CPU sampling:** `ucmd-analysis/.venv/bin/python sampling.py <water thermo> --temperature-K 300.2 --skip-ps 200 --intervals 1,2,3,4,5,6,8,10 --out out/water_cpu_sampling.json`
- **GPU:**
  1. `bash ucmd-engine-visc/validation/v1-pressure-tensor/run_gpu.sh` (job 5487);
  2. `run_water_gk.sh [final]`;
  3. `ucmd-analysis/.venv/bin/python gpu_report.py --out out/gpu_report.json`.
- **Bridge tests:** `bridge/.venv/bin/pytest`, 55 passed, ruff clean.
