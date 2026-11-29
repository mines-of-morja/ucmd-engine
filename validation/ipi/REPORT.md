# The i-PI provider against ASE's SocketClient (PLAN.md E3.1)

**Result: PASS**, 2026-11-29.

- **Engine:** branch `theory-and-fixes`, release build. **Client:** ASE 3.29.0 `SocketClient` with
  ASE's `LennardJones`, NumPy 2.5.5, constants pinned to spec/units.md §2 (ADR 0007).
- **Command:** `PYTHON=<python with ASE> validation/ipi/run.sh` (about a minute); output in
  `out/check.txt`.
- **Criteria** (written into `check.py` before the first run): energy, forces (max over rms) and
  virial agree to 1e-10 relative with the engine's own Lennard-Jones; runs agree to 1e-8; a
  client without stress is refused unless `virial = false`; a killed client gives an error and an
  emergency checkpoint.
- **System:** the spec fixture `argon-864`, cubic, and sheared (b_x = 0.25 a_x).

## Single points

| Cell | energy | forces | virial |
|---|---|---|---|
| cubic | 6e-15 | 1.6e-13 | 1.0e-14 |
| sheared | 4e-15 | 3.6e-13 | 3e-15 |

These also meet ADR 0007's expectation (1e-12 of the rms force).

## Runs of 200 steps (4 fs), socket against in process

| Run | what moved | difference in the thermo table |
|---|---|---|
| NVE, cubic | U over 583 kJ/mol, p over 1536 bar | none, except one last printed digit of the total energy (1e-7 kJ/mol) |
| CSVR + C-rescale, sheared | U over 461 kJ/mol, V over 1.39 nm³ | none |

## Behaviour

| Case | Result |
|---|---|
| TCP instead of a Unix socket | single point succeeds |
| periodic client with `use_stress=False` | refused: "all-zero virial" |
| the same with `virial = false` | runs; the pressure column is `nan` |
| client killed in its 21st evaluation | exit status 1, "the i-PI client disconnected", emergency checkpoint of step 19 |
| socket file afterwards | removed |

## Not covered

- Only ASE was tried. Other i-PI clients (i-PI's own drivers, CP2K, Quantum ESPRESSO) were not.
- Isolated systems and the extra string are tested with the mock client only
  (`crates/ucmd-providers-ipi/tests/protocol.rs`).
- ADR 0007: an extra string that is not a JSON object is an error. A client that sends other
  text there will be refused.
- `ucmd` does not start the client itself (optional in E3.1).
