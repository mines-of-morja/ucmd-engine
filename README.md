# ucmd-engine

The molecular-dynamics engine of **UnitcellMD**. It propagates a system package with
interchangeable force providers: the integrator never knows where forces come from. An in-process
classical force field, an ML potential or a quantum-chemistry program behind a socket all
implement the same `ForceProvider` contract.

The plan, the shared spec and the agent rules live in the umbrella repository
[UnitcellMD](https://github.com/mines-of-morja/UnitcellMD).

## Status

**E1 (minimal engine) and E2 core are on `main`** (umbrella gates E1 and E2 core approved).

- velocity Verlet with thermostats as operators: CSVR, Nosé–Hoover chains, Langevin BAOAB;
- periodic triclinic cells;
- the `force-field` provider for parameterized packages:
  - bonds, angles, proper and improper dihedrals;
  - Lennard-Jones with exclusions and scaled 1-4 pairs;
  - Coulomb direct, Ewald or smooth PME;
- an alternative provider, `ucmd-ff`: the separately developed force-field engine
  [ucmd-ff](https://github.com/mines-of-morja/ucmd-ff). It covers the same terms, with direct
  Coulomb or classic Ewald. It is a second, independent implementation for cross-checks and
  small systems. `run.toml` switches between the two by `kind` (below);
- a FIRE minimizer (`ucmd minimize`);
- H5MD trajectories; exact checkpoints and restarts;
- threads that change only the speed: results are bitwise identical on any machine and for
  any thread count (umbrella ADR 0010);
- validated against OpenMM:
  - argon (`validation/argon/REPORT.md`);
  - the 1 M LiPF₆ in EC:EMC electrolyte box (`validation/m2a/REPORT.md`);
- constraints (RATTLE), e.g. rigid water;
- the C-rescale barostat (NPT, isotropic), validated for argon against OpenMM's
  MonteCarloBarostat (`validation/npt-argon/REPORT.md`);
- GPU runs through OpenMM (`bridge/`), checked against the CPU engine at start
  (`validation/e37-openmm/REPORT.md`), with the pressure tensor for Green–Kubo viscosity
  (`validation/v1-pressure-tensor/REPORT.md`);
- Drude polarization (spec 0.2.0): energies and forces in the CPU engine (`docs/drude.md`);
  Drude dynamics only on the OpenMM backend, experimental (`bridge/README.md`); one molecule in
  the gas phase with Born–Oppenheimer dynamics, opt-in (`validation/drude-gas`).

Speed work on the CPU backend (E2.8) comes later, and Drude dynamics in the CPU engine are
planned. Anisotropic pressure coupling is not implemented. The state of every capability is in
the umbrella repo's `docs/CAPABILITIES.md` and `docs/STATUS.md`.

## Usage

```sh
cargo build --release
ucmd=target/release/ucmd
$ucmd check path/to/system.ucsys            # validate a package (same codes as ucmd-spec)
$ucmd check run.toml                         # validate a run configuration and its package
$ucmd singlepoint run.toml [--forces f.npy]  # energy, terms, virial of the initial state (JSON)
$ucmd singlepoint run.toml --positions x.npy --particle-forces p.npy  # Drude packages: docs/drude.md
$ucmd minimize run.toml --out minimized.ucsys  # FIRE until max |F| < 100 kJ/mol/nm (--max-force)
$ucmd run run.toml                           # run; outputs in [output] of run.toml
$ucmd run run.toml --restart out/checkpoint.ucchk   # continue bitwise identically
# Ctrl-C or SIGTERM stops a run gracefully: the step completes, the checkpoint is written, the
# outputs are closed, and the exit status is 130 or 143. Another Ctrl-C more than a second later
# ends it at once.
# Every restart is recorded in the H5MD trajectory under /parameters/ucmd/restarts/NNN (step,
# time, engine, hardware, the run configuration; with --force also the overridden differences).
# If the providers of a forced restart report other energy terms, the thermo table and the
# trajectory need other file names in run.toml; the run is refused otherwise.
$ucmd export run.toml --checkpoint out/checkpoint.ucchk --out equilibrated.ucsys
$ucmd rerun run.toml --trajectory out/trajectory.h5 --out energies.tsv
```

`run.toml` and the system package are described in the spec (`spec/run-config.md`,
`spec/system-package.md`). Examples: `examples/argon-quickstart/` and `examples/electrolyte/`
(a builder-made LiPF₆ box: minimize, then NVT).

The number of threads comes from the machine profile (`threads`, default all logical cores;
`UCMD_MACHINE_PROFILE` points to another profile).

## Crates

| Crate | Role |
|---|---|
| `ucmd-core` | units (CODATA 2018), periodic cell, immutable system, state |
| `ucmd-force` | `ForceProvider` contract, result guard, composite provider, observers, provider test kit |
| `ucmd-providers-classical` | harmonic, Lennard-Jones, neighbour lists, bonded terms, nonbonded with Ewald and PME, the `force-field` provider |
| `ucmd-providers-ipi` | out-of-process providers over the i-PI socket protocol (E3) |
| `ucmd-providers-ff` | the `ucmd-ff` provider: adapter to the external ucmd-ff library (own repository, pinned by tag in `Cargo.toml`) |
| `ucmd-md` | velocity Verlet as operators, CSVR, Nosé–Hoover chains, Langevin BAOAB, FIRE, kinetics, Maxwell–Boltzmann velocities, run loop |
| `ucmd-io` | package and run-config readers, NPY, thermo/XYZ/H5MD writers, H5MD reader, checkpoints |
| `ucmd-cli` | the `ucmd` binary; the only crate that knows the concrete providers |

`ucmd-md` depends only on `ucmd-core` and `ucmd-force`. `scripts/check-architecture.sh`
enforces all dependency rules.

## Choosing the force field

Both classical providers read the same package parameters. One `[[providers]]` table selects
one of them:

```toml
[[providers]]
kind = "force-field"        # the engine's own: neighbour lists, PME, threads
cutoff_nm = 1.2
coulomb = "pme"

# or

[[providers]]
kind = "ucmd-ff"            # ucmd-ff: all pairs, or minimum image + classic Ewald
cutoff_nm = 1.2             # periodic systems only; also the real-space Ewald cutoff
ewald_tolerance = 1e-5      # α = √(−ln 2δ)/r_c, as for force-field; or ewald_alpha_per_nm
```

ucmd-ff agrees with the engine's provider and with OpenMM:
- the OpenMM molecule references (EC, EMC, LiPF₆, all bonded forms) to 1e-8 per term;
- the engine's classic Ewald at the same α to about 1e-12;
- `crates/ucmd-cli/tests/ucmd_ff_provider.rs`.

Its pair loops are O(N²), so it is meant for checks and small systems, not production speed.

## External force programs (i-PI)

The engine is an i-PI server; the client, for example ASE's `SocketClient`, supplies energy,
forces and virial (`validation/ipi`):

```toml
[[providers]]
kind = "i-pi"
socket = "/tmp/ipi_mycalc"   # ASE: SocketClient(unixsocket="mycalc"); or host and port
timeout_ms = 600000          # for the connection and for each answer, one evaluation included
# virial = false             # a client without stress: no pressure, no barostat
```

Start `ucmd run`, then the client: the engine waits `timeout_ms` for it. Periodic ASE clients
need `use_stress=True` (their default). For round-off agreement set ASE to CODATA 2018 with the
bohr and hartree of spec/units.md §2 (ADR 0007).

## Build and test

```sh
cargo build --workspace
UCMD_REQUIRE_SPEC=1 cargo test --workspace    # contract tests need ../spec (workspace layout)
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
scripts/check-architecture.sh
cargo build --workspace --no-default-features # without HDF5: XYZ trajectories only
validation/argon/run.sh                       # E1.12 against OpenMM (needs tools/oracle)
validation/m2a/run.sh                         # M2a electrolyte chain (needs the builder, ~30 min)
```

- Requires a stable Rust toolchain (rustup); edition 2024, MSRV 1.85.
- The default `h5md` feature builds a bundled static HDF5, which needs cmake and a C compiler
  (one-time build of about a minute).

## Units

nm, ps, amu (g/mol), kJ/mol, e and K, everywhere inside the engine and in its files. The
extended-XYZ debug output uses Å for viewers.

## License

Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
