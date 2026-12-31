# The start check and OpenMM's 32-bit charge storage

*Written by Claude (Opus 5.6), 2026-12-31, for the author to check.*

- **Task:** decision D1 of the umbrella's `docs/decisions/delegated-2026-12-29.md`. The start check computes the energy
  offset of OpenMM's 32-bit charge storage from the package, prints it, subtracts it, and applies the same limits
  (energy 10⁻⁶, forces 10⁻⁵, relative) to the rest.
- **Code:** `bridge/src/ucmd_bridge/charge_storage.py`, `conformance` in `openmm_backend.py`; tests in
  `bridge/tests/test_charge_storage.py`.
- **State:** the prediction agrees with 20 recorded start checks (§2), and the refused DMC
  start passes on the GPU with the values expected beforehand (§4).

## 1. What is predicted, and where

- **Source:** `CommonCalcNonbondedForce.cpp`, `kernels/nonbondedParameters.cc` and `kernels/pmeExclusions.cc` of OpenMM
  8.3.1, 8.5.0 and 8.6.1 (the storage is the same in all three). The module docstring lists the four roundings.
- **Applied:** HIP, CUDA and OpenCL in double precision, for every package, with or without Drude particles.
- **Not applied, checked as before:**
  - GPU mixed and single precision: the arithmetic is 32-bit too, and the −0.78 kJ/mol of HIP mixed on the R0 box is not
    this offset (+0.07);
  - the CPU platform: it copies positions and charges to `float` and computes pairs in single precision, whatever is
    asked for (`platforms/cpu/src/CpuKernels.cpp`);
  - the Reference platform: float64 throughout, nothing to predict.
- **Against the study** (`studies/2026-12-17_pol-precision-terms/float32_storage.py`, umbrella; re-implemented here from
  the equations): the bridge also counts what the rounded charges change in the reciprocal-space mesh, which the study
  left out. That is 5·10⁻⁵ kJ/mol for the R0 box and 2.5·10⁻³ for the same box as packed.

## 2. Recorded start checks

    python validation/start-check-float32/check.py RUN_DIR... --groups precision_terms.json     # no GPU

OpenMM 8.6.1, Reference platform, 2026-12-31. The deviations were recorded by the runs themselves (`out/trajectory.h5`;
DMC: the refusal in `run.log`). kJ/mol; E_ref is the energy of the conformance configuration.

| run (umbrella `studies/`) | recorded on | E_ref | deviation | predicted | rest | rest / E_ref | rest after the other 32-bit parameters |
|---|---|---|---|---|---|---|---|
| R0 electrolyte, `pol-chain-smoke` r0_m1start | HIP 8.5 | 406266 | +0.0757 | +0.0696 | +0.0061 | 1.5·10⁻⁸ | −0.0001 |
| – PME direct space, exclusions, 1-4 (job `a50c`) | HIP 8.5 | | +0.19347 | +0.19347 | 0.00000 | | |
| – PME reciprocal space (job `a50c`) | HIP 8.5 | | −0.12390 | −0.12391 | 0.00000 | | |
| R0 electrolyte as packed, r0_packed | HIP 8.5 | 522368 | +0.0784 | +0.0706 | +0.0079 | 1.5·10⁻⁸ | +0.0011 |
| **R0 neat DMC, refused** (`eb2b`) | HIP 8.5 | 143193 | **−0.2092** | **−0.2111** | **+0.0019** | **1.3·10⁻⁸** | 0.0000 |
| R0 neat EMC (`eb2b`) | HIP 8.5 | 164710 | −0.0383 | −0.0409 | +0.0026 | 1.6·10⁻⁸ | +0.0001 |
| OPLS EC, `pure-solvent-densities` | OpenCL 8.3.1 | 201200 | −0.0008 | −0.0005 | −0.0003 | 1.5·10⁻⁹ | 0.0000 |
| OPLS EMC, 25 °C and 40 °C | OpenCL 8.3.1 | 229077, 236970 | +0.0028, +0.0014 | −0.0056 | +0.0084, +0.0070 | 3.7·10⁻⁸ | 0.0000 |
| M1 electrolyte, `soricel-speedtest` | CUDA 8.6.1 | 369494 | +0.0167 | +0.0008 | +0.0160 | 4.3·10⁻⁸ | +0.0003 |
| SPC/Fw water, 12 starts of 6 studies | HIP 8.5 | 22786–31830 | −0.0011 to −0.0023 | −0.0068, −0.0077 | +0.0055 to +0.0061 | ≤ 2.5·10⁻⁷ | 0.0000 |

- **EMC's sign:** its log gives only 2.3·10⁻⁷. The trajectory file holds both energies: −0.0383 kJ/mol, the predicted sign.
- **What the rest is:** bond, angle, torsion and LJ parameters are 32-bit as well. Rounding them too leaves at most
  0.0011 kJ/mol in every case (last column, `other_parameters` in `check.py`). The bridge does **not** subtract that
  part; D1 covers the charges only, and the rest is at most a quarter of the limit in these runs.
- **For water the judged number grows** (from at most 0.9·10⁻⁷ to at most 2.5·10⁻⁷), because there the two parts have opposite signs. None
  of these 20 starts would be refused by the new check.

## 3. Tests (no GPU)

`bridge/tests/test_charge_storage.py`, 29 tests on the 28-particle Drude fixture, whose raw deviation is above the limit:

| what | how |
|---|---|
| the prediction | against a term-by-term NumPy evaluation with float32 storage and an exact Ewald sum, periodic and cluster, to 10⁻³ of the offset |
| the limit is where it was | deviation = prediction passes; with 0.95 of the limit on top it passes, with 1.05 it is refused, both signs |
| a wrong parameter in the backend's package | permanent charge, Drude charge, Drude spring, LJ ε: refused at 1.1 times the error that moves the energy by the limit, accepted at 0.5 times |
| forces | refused at 1.5 times their limit, whatever the energy |
| platforms | no prediction on Reference and CPU, nor in mixed and single precision; the log line there is the old one |
| the record | log line and H5MD attributes hold deviation, prediction and rest |

Four deliberate defects (prediction taken from the measured deviation; wrong sign; products of excluded pairs left out;
applied in mixed) each fail between 6 and 8 of them.

## 4. The check on the GPU: passed

`run_gpu.sh RUN_DIR OUT_DIR` repeats the refused DMC start with this bridge in HIP double, then runs 100 steps. It goes
through the umbrella's queue (about a minute):

    python3 tools/queue/ucmd_queue.py submit command --needs gpu-hip-double-pol --as SESSION \
        --title "DMC start check with the 32-bit charge offset (about 1 min)" -- \
        bash ENGINE_CHECKOUT/validation/start-check-float32/run_gpu.sh DMC_200_T25C_RUN_DIR NEW_OUT_DIR

Expected, fixed before the run: deviation −0.2092, prediction −0.2111, rest +0.0019 kJ/mol, each within 0.0005; exit 0.
Anything else is a finding, not a reason to change the check.

**Result** (2026-12-31, job `j20261230-233529-dd2e`, Radeon VII, OpenMM 8.5, HIP double, this branch at `ad966f6`): exit 0.

| kJ/mol | expected | measured |
|---|---|---|
| deviation | −0.2092 | −0.209224 |
| prediction | −0.2111 | −0.211131 |
| rest | +0.0019 | +0.001907 |

The rest is 1.3·10⁻⁸ of the energy (limit 10⁻⁶); forces 8.9·10⁻⁸ (limit 10⁻⁵). The 100 steps are not a result.
