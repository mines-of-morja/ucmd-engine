//! End-to-end tests of the `ucmd` binary on spec fixtures (E1.9, E1.11). Fixtures come from
//! `$UCMD_SPEC_DIR` or `../spec` in the workspace; tests are skipped without them unless
//! `UCMD_REQUIRE_SPEC` is set.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code

use std::path::{Path, PathBuf};
use std::process::Command;

fn ucmd() -> Command {
    Command::new(env!("CARGO_BIN_EXE_ucmd"))
}

fn spec() -> Option<PathBuf> {
    let dir = std::env::var_os("UCMD_SPEC_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../spec"));
    if dir.join("fixtures").is_dir() {
        Some(dir)
    } else {
        assert!(
            std::env::var_os("UCMD_REQUIRE_SPEC").is_none(),
            "no spec fixtures at {}",
            dir.display()
        );
        None
    }
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
    }
}

/// A run directory with a copy of `package` and the given run.toml body.
fn run_dir(name: &str, spec: &Path, package: &str, run_toml: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    copy_dir(
        &spec.join("fixtures/valid").join(package),
        &dir.join("system.ucsys"),
    );
    std::fs::write(dir.join("run.toml"), run_toml).unwrap();
    dir
}

#[test]
fn binary_runs_and_reports_version() {
    let output = ucmd().arg("--version").output().unwrap();
    assert!(output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stdout)
            .starts_with(concat!("ucmd ", env!("CARGO_PKG_VERSION")))
    );
}

#[test]
fn check_reports_codes_and_exit_status() {
    let Some(spec) = spec() else { return };
    let ok = ucmd()
        .arg("check")
        .arg(spec.join("fixtures/valid/water-2"))
        .output()
        .unwrap();
    assert!(ok.status.success());
    let bad = ucmd()
        .arg("check")
        .arg(spec.join("fixtures/invalid/molecule-split"))
        .output()
        .unwrap();
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stdout).contains("E_MOLECULE_SPLIT"));
    let run = ucmd()
        .arg("check")
        .arg(spec.join("fixtures/runs/argon-nvt.toml"))
        .output()
        .unwrap();
    assert!(run.status.success());
}

#[test]
fn harmonic_nve_run_conserves_energy() {
    let Some(spec) = spec() else { return };
    let dir = run_dir(
        "harmonic-nve",
        &spec,
        "harmonic-3d",
        r#"spec_version = "0.1.0"
system = "system.ucsys"

[run]
integrator = "velocity-verlet"
timestep_fs = 1.0
steps = 2000
seed = 1

[[providers]]
kind = "harmonic-tether"
k_kjmol_nm2 = 1000.0

[output.thermo]
file = "thermo.tsv"
every = 10
"#,
    );
    let status = ucmd()
        .arg("run")
        .arg(dir.join("run.toml"))
        .status()
        .unwrap();
    assert!(status.success());
    let table = std::fs::read_to_string(dir.join("out/thermo.tsv")).unwrap();
    let header: Vec<&str> = table
        .lines()
        .next()
        .unwrap()
        .trim_start_matches("# ")
        .split('\t')
        .collect();
    for name in [
        "step",
        "time_ps",
        "temperature_K",
        "pressure_bar",
        "volume_nm3",
        "conserved_energy_kjmol",
    ] {
        assert!(
            header.contains(&name),
            "column {name} of spec/run-config.md missing: {header:?}"
        );
    }
    assert_eq!(header[5], "conserved_energy_kjmol");
    let conserved: Vec<f64> = table
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.split('\t').nth(5).unwrap().parse().unwrap())
        .collect();
    assert_eq!(conserved.len(), 201);
    let (lo, hi) = conserved
        .iter()
        .fold((f64::MAX, f64::MIN), |(lo, hi), &e| (lo.min(e), hi.max(e)));
    assert!(
        (hi - lo) / hi.abs() < 1e-3,
        "energy fluctuation {}",
        (hi - lo) / hi.abs()
    );
}

#[test]
fn argon_run_writes_a_spec_valid_trajectory() {
    let Some(spec) = spec() else { return };
    let run_toml = std::fs::read_to_string(spec.join("fixtures/runs/argon-nvt.toml"))
        .unwrap()
        .replace(
            "system = \"../valid/argon-864\"",
            "system = \"system.ucsys\"",
        )
        .replace("steps = 25000", "steps = 200");
    let dir = run_dir("argon-nvt", &spec, "argon-864", &run_toml);
    let status = ucmd()
        .arg("run")
        .arg(dir.join("run.toml"))
        .status()
        .unwrap();
    assert!(status.success());
    let trajectory = dir.join("out/trajectory.h5");
    assert!(trajectory.is_file());
    let validator = spec.join("validator/.venv/bin/ucmd-spec");
    if validator.is_file() {
        let output = Command::new(validator)
            .arg("validate-trajectory")
            .arg(&trajectory)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
    } else {
        eprintln!("ucmd-spec not installed; trajectory not validated");
    }
}

/// The argon NVT fixture with checkpoints every 100 steps and frames every 50 steps.
fn restart_base(spec: &Path) -> String {
    std::fs::read_to_string(spec.join("fixtures/runs/argon-nvt.toml"))
        .unwrap()
        .replace(
            "system = \"../valid/argon-864\"",
            "system = \"system.ucsys\"",
        )
        .replace("every = 5000", "every = 100")
        .replace(
            "[output.trajectory]\nfile = \"trajectory.h5\"\nevery = 100",
            "[output.trajectory]\nfile = \"trajectory.h5\"\nevery = 50",
        )
}

/// Run `base` (with `steps = 25000`) for 200 steps in one go and as 100 steps + restart + 100
/// steps. The end states, the thermostat state and the thermo tables must agree bitwise.
/// Returns the directory of the split run.
fn assert_restart_is_bitwise(name: &str, spec: &Path, base: &str) -> PathBuf {
    assert_restart_is_bitwise_in(name, base, &|dir, toml| {
        run_dir(dir, spec, "argon-864", toml)
    })
}

/// [`assert_restart_is_bitwise`] in run directories made by `make(name, run_toml)`. A copy of the
/// checkpoint the restart starts from is kept as `first-segment.ucchk` in the split run's
/// directory.
fn assert_restart_is_bitwise_in(
    name: &str,
    base: &str,
    make: &dyn Fn(&str, &str) -> PathBuf,
) -> PathBuf {
    let full = make(
        &format!("{name}-full"),
        &base.replace("steps = 25000", "steps = 200"),
    );
    let output = ucmd()
        .arg("run")
        .arg(full.join("run.toml"))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let split = make(
        &format!("{name}-split"),
        &base.replace("steps = 25000", "steps = 100"),
    );
    assert!(
        ucmd()
            .arg("run")
            .arg(split.join("run.toml"))
            .status()
            .unwrap()
            .success()
    );
    std::fs::copy(
        split.join("out/checkpoint.ucchk"),
        split.join("first-segment.ucchk"),
    )
    .unwrap();
    std::fs::write(
        split.join("run.toml"),
        base.replace("steps = 25000", "steps = 200"),
    )
    .unwrap();
    let status = ucmd()
        .arg("run")
        .arg(split.join("run.toml"))
        .arg("--restart")
        .arg(split.join("out/checkpoint.ucchk"))
        .status()
        .unwrap();
    assert!(status.success());

    let a = ucmd_io::Checkpoint::read(&full.join("out/checkpoint.ucchk")).unwrap();
    let b = ucmd_io::Checkpoint::read(&split.join("out/checkpoint.ucchk")).unwrap();
    assert_eq!((a.meta.step, b.meta.step), (200, 200));
    // bitwise; on failure, say how many components differ and by how much at most
    let same_bits = |what: &str, x: &[ucmd_core::Vec3], y: &[ucmd_core::Vec3]| {
        let pairs = x.iter().zip(y).flat_map(|(p, q)| {
            let (p, q) = (p.to_array(), q.to_array());
            (0..3).map(move |d| (p[d], q[d]))
        });
        let differ: Vec<f64> = pairs
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .map(|(p, q)| (p - q).abs())
            .collect();
        assert!(
            x.len() == y.len() && differ.is_empty(),
            "{what} differ: {} of {} components, by up to {:e}",
            differ.len(),
            3 * x.len(),
            differ.iter().fold(0.0, |m: f64, d| m.max(*d))
        );
    };
    same_bits("positions", &a.state.positions, &b.state.positions);
    same_bits("velocities", &a.state.velocities, &b.state.velocities);
    assert_eq!(
        a.meta.thermostat_work_kjmol.to_bits(),
        b.meta.thermostat_work_kjmol.to_bits()
    );
    assert_eq!(a.meta.thermostat_rng, b.meta.thermostat_rng);
    let state_bits = |s: &[f64]| s.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        state_bits(&a.meta.thermostat_state),
        state_bits(&b.meta.thermostat_state),
        "thermostat state differs"
    );
    let thermo = |d: &Path| std::fs::read_to_string(d.join("out/thermo.tsv")).unwrap();
    assert_eq!(thermo(&full), thermo(&split), "thermo tables differ");
    // the whole files, metadata included: every f64 of it must survive the restart exactly
    let bytes = |d: &Path| std::fs::read(d.join("out/checkpoint.ucchk")).unwrap();
    assert!(bytes(&full) == bytes(&split), "checkpoint files differ");
    split
}

/// E1.10: 200 steps in one go equal 100 steps + restart + 100 steps, bitwise (CSVR included:
/// its random generator state travels in the checkpoint), and the outputs are identical.
#[test]
fn restart_is_bitwise_identical() {
    let Some(spec) = spec() else { return };
    let base = restart_base(&spec);
    let split = assert_restart_is_bitwise("restart", &spec, &base);

    // a changed configuration is refused
    std::fs::write(
        split.join("run.toml"),
        base.replace("steps = 25000", "steps = 300")
            .replace("tau_ps = 0.5", "tau_ps = 0.6"),
    )
    .unwrap();
    let refused = ucmd()
        .arg("run")
        .arg(split.join("run.toml"))
        .arg("--restart")
        .arg(split.join("out/checkpoint.ucchk"))
        .output()
        .unwrap();
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("E_RESTART_MISMATCH"));

    // provenance: the first restart is recorded; with --force the run continues and the
    // override is recorded with its difference (spec/checkpoint.md)
    #[cfg(feature = "h5md")]
    {
        let trajectory = split.join("out/trajectory.h5");
        let full = split.with_file_name("restart-full");
        assert!(
            ucmd_io::read_restarts(&full.join("out/trajectory.h5"))
                .unwrap()
                .is_empty()
        );
        let first = ucmd_io::read_restarts(&trajectory).unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!((first[0].step, first[0].forced), (100, false));
        assert!(first[0].differences.is_empty());
        assert!(first[0].run_config_toml.contains("tau_ps = 0.5"));
        let forced = ucmd()
            .arg("run")
            .arg(split.join("run.toml"))
            .arg("--restart")
            .arg(split.join("out/checkpoint.ucchk"))
            .arg("--force")
            .status()
            .unwrap();
        assert!(forced.success());
        let both = ucmd_io::read_restarts(&trajectory).unwrap();
        assert_eq!(both.len(), 2);
        assert_eq!((both[1].step, both[1].forced), (200, true));
        assert_eq!(both[1].differences.len(), 1);
        assert!(both[1].differences[0].starts_with("run configuration: "));
        assert!(both[1].run_config_toml.contains("tau_ps = 0.6"));
    }

    let validator = spec.join("validator/.venv/bin/ucmd-spec");
    if validator.is_file() {
        let output = Command::new(validator)
            .arg("validate-trajectory")
            .arg(split.join("out/trajectory.h5"))
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
    }
}

/// ucmd-engine#27: a table and a trajectory have one set of energy terms. `--force` with providers
/// that report other terms is refused before any output changes; with other file names the run goes
/// on in new files.
#[test]
fn a_restart_with_other_energy_terms_needs_other_files() {
    let Some(spec) = spec() else { return };
    // two providers: each is a term of its own (a single one without named parts has no column)
    let second = "[[providers]]\nkind = \"lennard-jones\"\nname = \"second\"\ncutoff_nm = 0.85\n\
                  cutoff_mode = \"potential-shift\"\n\n";
    let base = restart_base(&spec).replace("[output]\n", &format!("{second}[output]\n"));
    let dir = run_dir(
        "restart-terms",
        &spec,
        "argon-864",
        &base.replace("steps = 25000", "steps = 100"),
    );
    let run = |toml: &str, args: &[&str]| {
        std::fs::write(dir.join("run.toml"), toml).unwrap();
        ucmd()
            .arg("run")
            .arg(dir.join("run.toml"))
            .args(args)
            .output()
            .unwrap()
    };
    let checkpoint = dir.join("out/checkpoint.ucchk");
    let restart = ["--restart", checkpoint.to_str().unwrap()];
    let forced = [restart[0], restart[1], "--force"];
    let stderr = |o: &std::process::Output| String::from_utf8_lossy(&o.stderr).to_string();
    let first = std::fs::read_to_string(dir.join("run.toml")).unwrap();
    let first = run(&first, &[]);
    assert!(first.status.success(), "{}", stderr(&first));
    let read = |name: &str| std::fs::read(dir.join("out").join(name)).unwrap();
    let outputs = ["thermo.tsv", "trajectory.h5", "checkpoint.ucchk"];
    let before = outputs.map(read);

    let renamed = base
        .replace("steps = 25000", "steps = 200")
        .replace("name = \"second\"", "name = \"third\"");
    let refused = run(&renamed, &forced);
    assert!(!refused.status.success(), "the new term went missing");
    let message = stderr(&refused);
    for part in ["thermo.tsv", "energy terms", "second", "third"] {
        assert!(message.contains(part), "{part} is not in: {message}");
    }
    assert!(outputs.map(read) == before, "an output was changed");

    let other_files = renamed
        .replace("thermo.tsv", "thermo-2.tsv")
        .replace("trajectory.h5", "trajectory-2.h5");
    let output = run(&other_files, &forced);
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        outputs[..2]
            .iter()
            .map(|n| read(n))
            .eq(before[..2].to_vec())
    );
    let table = String::from_utf8(read("thermo-2.tsv")).unwrap();
    let mut lines = table.lines();
    assert!(lines.next().unwrap().contains("\tterm:third_kjmol"));
    assert!(lines.next().unwrap().starts_with("110\t"), "{table}");
    #[cfg(feature = "h5md")]
    {
        let restarts = ucmd_io::read_restarts(&dir.join("out/trajectory-2.h5")).unwrap();
        assert_eq!(restarts.len(), 1);
        assert_eq!((restarts[0].step, restarts[0].forced), (100, true));
    }

    // the same run without its table: something is missing, nothing was asked to change
    std::fs::remove_file(dir.join("out/thermo-2.tsv")).unwrap();
    let longer = other_files.replace("steps = 200", "steps = 300");
    assert!(!run(&longer, &restart).status.success());
}

/// E2.6: the Nosé–Hoover chain variables travel in the checkpoint (format v2), so a restart
/// is bitwise identical; the chain moves away from its initial state.
#[test]
fn restart_with_nose_hoover_chain_is_bitwise_identical() {
    let Some(spec) = spec() else { return };
    let base = restart_base(&spec).replace(
        "kind = \"csvr\"\ntemperature_K = 94.4\ntau_ps = 0.5",
        "kind = \"nose-hoover-chain\"\ntemperature_K = 94.4\ntau_ps = 0.5\nchain_length = 3",
    );
    assert!(base.contains("nose-hoover-chain"));
    let split = assert_restart_is_bitwise("restart-nhc", &spec, &base);
    let c = ucmd_io::Checkpoint::read(&split.join("out/checkpoint.ucchk")).unwrap();
    assert_eq!(c.meta.thermostat_state.len(), 6, "ξ₁..ξ₃ and v_ξ₁..v_ξ₃");
    assert!(c.meta.thermostat_state.iter().any(|x| *x != 0.0));
    assert!(c.meta.thermostat_rng.is_none());
}

/// E2.7: with the C-rescale barostat, 200 steps equal 100 + restart + 100 bitwise: the cell,
/// the barostat's random stream and its work travel in the checkpoint. The box does move.
#[test]
fn restart_with_c_rescale_barostat_is_bitwise_identical() {
    let Some(spec) = spec() else { return };
    let base = restart_base(&spec).replace(
        "[[providers]]",
        "[barostat]\nkind = \"c-rescale\"\npressure_bar = 1.0\ntau_ps = 0.5\n\
         compressibility_per_bar = 2e-4\nevery = 5\n\n[[providers]]",
    );
    assert!(base.contains("c-rescale"));
    let split = assert_restart_is_bitwise("restart-barostat", &spec, &base);
    let c = ucmd_io::Checkpoint::read(&split.join("out/checkpoint.ucchk")).unwrap();
    assert!(c.meta.barostat_rng.is_some());
    assert!(c.meta.barostat_work_kjmol != 0.0);
    let initial =
        std::fs::read_to_string(spec.join("fixtures/valid/argon-864/system.json")).unwrap();
    let v0: serde_json::Value = serde_json::from_str(&initial).unwrap();
    let l0 = v0["cell_nm"][0][0].as_f64().unwrap();
    let l = c.state.cell.as_ref().unwrap().rows()[0].x;
    assert!(
        (l / l0 - 1.0).abs() > 1e-6,
        "the box did not change: {l0} → {l}"
    );
    let thermo = std::fs::read_to_string(split.join("out/thermo.tsv")).unwrap();
    let volumes: std::collections::BTreeSet<_> = thermo
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.split('\t').nth(8).unwrap().to_string())
        .collect();
    assert!(
        volumes.len() > 10,
        "the thermo table records the changing volume"
    );
}

/// A run directory with a periodic box of 5³ SPC/Fw molecules (the model of the `water-2`
/// fixture) on a cubic lattice of 0.31 nm, each at the equilibrium geometry in one of six
/// orientations; the cell edge is 1.55 nm, about 1 g/cm³.
fn water_box_dir(name: &str, spec: &Path, run_toml: &str) -> PathBuf {
    const N: usize = 5;
    const SPACING_NM: f64 = 0.31;
    let dir = run_dir(name, spec, "water-2", run_toml);
    let package = dir.join("system.ucsys");
    let edge = N as f64 * SPACING_NM;
    let mut doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(package.join("system.json")).unwrap())
            .unwrap();
    doc["name"] = "water-box-125".into();
    doc["description"] = "125 SPC/Fw molecules on a cubic lattice, periodic (test box)".into();
    doc["periodicity"] = serde_json::json!([true, true, true]);
    doc["cell_nm"] = serde_json::json!([[edge, 0.0, 0.0], [0.0, edge, 0.0], [0.0, 0.0, edge]]);
    doc["components"][0]["count"] = (N * N * N).into();
    doc["atom_count"] = (3 * N * N * N).into();
    std::fs::write(
        package.join("system.json"),
        serde_json::to_string_pretty(&doc).unwrap(),
    )
    .unwrap();
    let (r_oh, half_angle) = (0.1012_f64, 113.24_f64.to_radians() / 2.0);
    let (along, across) = (r_oh * half_angle.cos(), r_oh * half_angle.sin());
    let mut x = Vec::new();
    for m in 0..N * N * N {
        let (i, j, k) = (m / (N * N), m / N % N, m % N);
        let o = ucmd_core::Vec3::new(
            (i as f64 + 0.5) * SPACING_NM,
            (j as f64 + 0.5) * SPACING_NM,
            (k as f64 + 0.5) * SPACING_NM,
        );
        // the bisector along ±(one axis), the H–H direction along the next axis
        let sign = if m / 3 % 2 == 0 { 1.0 } else { -1.0 };
        let mut h = [[0.0; 3], [0.0; 3]];
        for (side, hk) in [1.0, -1.0].iter().zip(h.iter_mut()) {
            hk[m % 3] = sign * along;
            hk[(m + 1) % 3] = side * across;
        }
        x.push(o);
        x.extend(h.map(|d| o + ucmd_core::Vec3::from_array(d)));
    }
    ucmd_io::npy::write_vec3_array(&package.join("positions.npy"), &x).unwrap();
    dir
}

/// The water box under NPT (CSVR, C-rescale) with PME and the automatic grid, 0.5 fs steps,
/// checkpoints every 100 steps. α is given, so the tolerance sets only the grid: 0.31 nm·5 =
/// 1.55 nm and `ewald_tolerance` put the automatic grid at 25 for the package's cell.
const WATER_NPT_PME: &str = r#"spec_version = "0.1.0"
system = "system.ucsys"

[run]
integrator = "velocity-verlet"
timestep_fs = 0.5
steps = 25000
seed = 20261223

[velocities]
generate = "maxwell-boltzmann"
temperature_K = 300.0

[thermostat]
kind = "csvr"
temperature_K = 300.0
tau_ps = 0.1

[barostat]
kind = "c-rescale"
pressure_bar = 1.0
tau_ps = 0.5
compressibility_per_bar = 4.5e-5
every = 5

[[providers]]
kind = "force-field"
cutoff_nm = 0.6
coulomb = "pme"
ewald_alpha_per_nm = 5.0
ewald_tolerance = TOLERANCE
neighbor_skin_nm = 0.1

[output]
directory = "out"

[output.thermo]
file = "thermo.tsv"
every = 10

[output.checkpoint]
file = "checkpoint.ucchk"
every = 100
"#;

/// Invariant 8 with PME under NPT: the automatic grid is chosen from the package's cell, which
/// a run and its restarts share, not from the cell at the first evaluation of each process.
///
/// The box shrinks by 0.15 % in the first 100 steps (1.55 → 1.5477 nm). The tolerance puts
/// ⌈2α·h/(3·tol^{1/5})⌉ at 24.020 for the package's cell (grid 25) and at 23.985 for the cell
/// of the checkpoint (grid 24), about 0.07 % from the boundary on either side; both are
/// asserted. With α given, the tolerance changes only the grid, so the trajectory is the same
/// for every tolerance that gives 25 at the start. A restart that chose the grid from its own
/// start cell would continue on 24³ and leave the continuous trajectory.
#[test]
fn restart_with_pme_under_npt_keeps_the_automatic_grid() {
    let Some(spec) = spec() else { return };
    let tolerance = 4.605e-4;
    let base = WATER_NPT_PME.replace("TOLERANCE", &format!("{tolerance:e}"));
    let split = assert_restart_is_bitwise_in("restart-npt-pme", &base, &|dir, toml| {
        water_box_dir(dir, &spec, toml)
    });

    // the case is the one meant: the cell at step 100 gives another automatic grid
    let grid =
        |cell: &ucmd_core::Cell| ucmd_providers_classical::pme::grid_for(cell, 5.0, tolerance);
    let start = ucmd_io::read_package(&split.join("system.ucsys"))
        .unwrap()
        .state
        .cell
        .unwrap();
    let at_restart = ucmd_io::Checkpoint::read(&split.join("first-segment.ucchk"))
        .unwrap()
        .state
        .cell
        .unwrap();
    assert_eq!(grid(&start), [25; 3]);
    assert_ne!(
        grid(&at_restart),
        grid(&start),
        "the box moved from {:?} to {:?} nm without changing the automatic grid",
        start.heights(),
        at_restart.heights()
    );
}

/// Invariant 8 for providers built from the start state: `anchor = "initial"` tethers to the
/// package's positions in a restart too, not to the positions of the checkpoint.
#[test]
fn restart_keeps_the_initial_tether_anchors() {
    let Some(spec) = spec() else { return };
    let base = r#"spec_version = "0.1.0"
system = "system.ucsys"

[run]
integrator = "velocity-verlet"
timestep_fs = 1.0
steps = 25000
seed = 1

[[providers]]
kind = "harmonic-tether"
k_kjmol_nm2 = 1000.0
anchor = "initial"

[output]
directory = "out"

[output.thermo]
file = "thermo.tsv"
every = 10

[output.checkpoint]
file = "checkpoint.ucchk"
every = 100
"#;
    assert_restart_is_bitwise_in("restart-tether", base, &|dir, toml| {
        run_dir(dir, &spec, "harmonic-3d", toml)
    });
}

/// E2.7: under NPT the conserved quantity H = K + U + P₀V + bath − barostat work stays
/// constant up to integration error. The energy of each rescaling is booked by the trapezoid
/// rule; a one-sided estimate let H drift by ±2 kJ/mol/ps here (45 kJ/mol over 20 ps).
///
/// Without the LJ tail correction: its pressure is the virial integral beyond the cutoff
/// (P_tail·V ≈ 2·E_tail), not −dE_tail/dV (= E_tail/V), because pairs cross the cutoff when the
/// box scales. With it, H follows the volume by design (66 kJ/mol over 10 ps here), as in other
/// codes; the sampled ensemble uses the virial pressure either way.
#[test]
fn the_conserved_energy_holds_under_npt() {
    let Some(spec) = spec() else { return };
    let base = restart_base(&spec)
        .replace(
            "dispersion_correction = true",
            "dispersion_correction = false",
        )
        .replace("steps = 25000", "steps = 2500")
        .replace("every = 10\n", "every = 1\n")
        .replace(
            "[[providers]]",
            "[barostat]\nkind = \"c-rescale\"\npressure_bar = 100.0\ntau_ps = 1.0\n\
             compressibility_per_bar = 2e-4\nevery = 10\n\n[[providers]]",
        );
    let dir = run_dir("npt-conserved", &spec, "argon-864", &base);
    assert!(
        ucmd()
            .arg("run")
            .arg(dir.join("run.toml"))
            .status()
            .unwrap()
            .success()
    );
    let thermo = std::fs::read_to_string(dir.join("out/thermo.tsv")).unwrap();
    let mut lines = thermo.lines();
    let names: Vec<&str> = lines
        .next()
        .unwrap()
        .trim_start_matches("# ")
        .split('\t')
        .collect();
    let (h, v) = (
        names
            .iter()
            .position(|n| *n == "conserved_energy_kjmol")
            .unwrap(),
        names.iter().position(|n| *n == "volume_nm3").unwrap(),
    );
    let rows: Vec<Vec<f64>> = lines
        .map(|l| l.split('\t').map(|x| x.parse().unwrap()).collect())
        .collect();
    let range = |k: usize| {
        let xs = rows.iter().map(|r| r[k]);
        xs.clone().fold(f64::MIN, f64::max) - xs.fold(f64::MAX, f64::min)
    };
    assert!(range(v) > 0.05, "the volume moves: {}", range(v));
    assert!(range(h) < 1.0, "H range over 10 ps: {} kJ/mol", range(h));
}

/// E2.7: a barostat takes its temperature from the thermostat, so it needs one.
#[test]
fn a_barostat_without_a_thermostat_is_refused() {
    let Some(spec) = spec() else { return };
    let base = restart_base(&spec)
        .replace(
            "[thermostat]\nkind = \"csvr\"\ntemperature_K = 94.4\ntau_ps = 0.5\n",
            "",
        )
        .replace(
            "[[providers]]",
            "[barostat]\nkind = \"c-rescale\"\npressure_bar = 1.0\ntau_ps = 0.5\n\
             compressibility_per_bar = 2e-4\n\n[[providers]]",
        );
    assert!(!base.contains("[thermostat]"));
    let dir = run_dir("barostat-no-thermostat", &spec, "argon-864", &base);
    let out = ucmd()
        .arg("run")
        .arg(dir.join("run.toml"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("a barostat needs a thermostat"));
}

/// UnitcellMD#117: an output the run asks for and no writer can produce stops the run before
/// it starts. The .xyz viewer format holds positions only; velocities or forces requested with
/// it were dropped, and the run ended with exit status 0 (invariant 7).
#[test]
fn an_xyz_trajectory_refuses_velocities_and_forces() {
    let Some(spec) = spec() else { return };
    for key in ["velocities", "forces"] {
        let base = restart_base(&spec)
            .replace("steps = 25000", "steps = 20")
            .replace(
                "file = \"trajectory.h5\"\nevery = 50",
                &format!("file = \"t.xyz\"\nevery = 10\n{key} = true"),
            );
        assert!(base.contains(&format!("{key} = true")));
        let dir = run_dir(&format!("xyz-refuses-{key}"), &spec, "argon-864", &base);
        let out = ucmd()
            .arg("run")
            .arg(dir.join("run.toml"))
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{key}: the run did not stop");
        assert!(
            stderr.contains("E_UNSUPPORTED") && stderr.contains(key),
            "{key}: {stderr}"
        );
        assert!(!dir.join("out/t.xyz").exists() && !dir.join("out/thermo.tsv").exists());
    }
}

/// E2.6: Langevin BAOAB restarts bitwise: the random stream travels in the checkpoint.
#[test]
fn restart_with_langevin_baoab_is_bitwise_identical() {
    let Some(spec) = spec() else { return };
    let base = restart_base(&spec)
        .replace(
            "integrator = \"velocity-verlet\"",
            "integrator = \"langevin-baoab\"",
        )
        .replace(
            "kind = \"csvr\"\ntemperature_K = 94.4\ntau_ps = 0.5",
            "kind = \"langevin\"\ntemperature_K = 94.4\nfriction_per_ps = 1.0",
        );
    assert!(base.contains("langevin-baoab") && base.contains("friction_per_ps"));
    let split = assert_restart_is_bitwise("restart-langevin", &spec, &base);
    let c = ucmd_io::Checkpoint::read(&split.join("out/checkpoint.ucchk")).unwrap();
    assert!(c.meta.thermostat_rng.is_some());
    assert!(c.meta.thermostat_state.is_empty());
}

/// B2a: SIGTERM stops a run gracefully. The current step completes, the checkpoint is written,
/// the trajectory is closed and still valid, and the exit status is 128 + 15. The run then
/// continues from that checkpoint.
#[cfg(unix)]
#[test]
fn sigterm_stops_a_run_gracefully() {
    use std::process::Stdio;
    use std::time::{Duration, Instant};
    let Some(spec) = spec() else { return };
    let base = restart_base(&spec);
    let dir = run_dir(
        "sigterm",
        &spec,
        "argon-864",
        &base.replace("steps = 25000", "steps = 1000000"),
    );
    let child = ucmd()
        .arg("run")
        .arg(dir.join("run.toml"))
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let thermo = dir.join("out/thermo.tsv");
    let deadline = Instant::now() + Duration::from_secs(120);
    while std::fs::read_to_string(&thermo).map_or(0, |t| t.lines().count()) < 5 {
        assert!(Instant::now() < deadline, "the run made no progress");
        std::thread::sleep(Duration::from_millis(50));
    }
    let kill = Command::new("kill")
        .arg("-TERM")
        .arg(child.id().to_string())
        .status()
        .unwrap();
    assert!(kill.success());
    let output = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(143), "{stderr}");
    assert!(stderr.contains("stopped by SIGTERM"), "{stderr}");
    let stopped = ucmd_io::Checkpoint::read(&dir.join("out/checkpoint.ucchk")).unwrap();
    assert!(stopped.meta.step > 0 && stopped.meta.step < 1_000_000);

    let validator = spec.join("validator/.venv/bin/ucmd-spec");
    if validator.is_file() {
        let check = Command::new(validator)
            .arg("validate-trajectory")
            .arg(dir.join("out/trajectory.h5"))
            .output()
            .unwrap();
        assert!(
            check.status.success(),
            "{}",
            String::from_utf8_lossy(&check.stdout)
        );
    }
    std::fs::write(
        dir.join("run.toml"),
        base.replace(
            "steps = 25000",
            &format!("steps = {}", stopped.meta.step + 20),
        ),
    )
    .unwrap();
    let resumed = ucmd()
        .arg("run")
        .arg(dir.join("run.toml"))
        .arg("--restart")
        .arg(dir.join("out/checkpoint.ucchk"))
        .status()
        .unwrap();
    assert!(resumed.success());
    let end = ucmd_io::Checkpoint::read(&dir.join("out/checkpoint.ucchk")).unwrap();
    assert_eq!(end.meta.step, stopped.meta.step + 20);
}

/// Start `argon-nvt` for a million steps and wait for its first thermo rows.
#[cfg(unix)]
fn started_run(name: &str, spec: &Path) -> (PathBuf, std::process::Child) {
    use std::time::{Duration, Instant};
    let text = restart_base(spec).replace("steps = 25000", "steps = 1000000");
    let dir = run_dir(name, spec, "argon-864", &text);
    let child = ucmd()
        .arg("run")
        .arg(dir.join("run.toml"))
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let thermo = dir.join("out/thermo.tsv");
    let deadline = Instant::now() + Duration::from_secs(120);
    while std::fs::read_to_string(&thermo).map_or(0, |t| t.lines().count()) < 13 {
        assert!(Instant::now() < deadline, "the run made no progress");
        std::thread::sleep(Duration::from_millis(20));
    }
    (dir, child)
}

/// `timeout` sends SIGTERM twice in a row, to its child and to the process group. That is one
/// request: the run still stops gracefully (ucmd-engine#11).
#[cfg(unix)]
#[test]
fn sigterms_in_a_row_are_one_request() {
    let Some(spec) = spec() else { return };
    let (dir, child) = started_run("sigterm-twice", &spec);
    // a burst, because signals that arrive before the first is handled merge into it
    let burst = format!(
        "for i in 1 2 3 4 5 6 7 8 9 10; do kill -TERM {}; sleep 0.001; done; true",
        child.id()
    );
    let kill = Command::new("sh").arg("-c").arg(burst).output().unwrap();
    assert!(kill.status.success());
    let output = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(143), "{stderr}");
    assert!(stderr.contains("stopped by SIGTERM"), "{stderr}");
    ucmd_io::Checkpoint::read(&dir.join("out/checkpoint.ucchk")).unwrap();
}

/// After SIGKILL the trajectory opens and the run continues from its last checkpoint
/// (ucmd-engine#11).
#[cfg(all(unix, feature = "h5md"))]
#[test]
fn a_killed_run_keeps_its_trajectory_and_restarts() {
    let Some(spec) = spec() else { return };
    let (dir, mut child) = started_run("sigkill", &spec);
    child.kill().unwrap();
    child.wait().unwrap();
    let trajectory = dir.join("out/trajectory.h5");
    let left = ucmd_io::H5mdReader::open(&trajectory).expect("the trajectory after SIGKILL");
    assert!(left.len() >= 2, "{} frames", left.len());
    drop(left);
    let checkpoint = dir.join("out/checkpoint.ucchk");
    let step = ucmd_io::Checkpoint::read(&checkpoint).unwrap().meta.step;
    let text = restart_base(&spec).replace("steps = 25000", &format!("steps = {}", step + 50));
    std::fs::write(dir.join("run.toml"), text).unwrap();
    let resumed = ucmd()
        .arg("run")
        .arg(dir.join("run.toml"))
        .arg("--restart")
        .arg(&checkpoint)
        .output()
        .unwrap();
    assert!(
        resumed.status.success(),
        "{}",
        String::from_utf8_lossy(&resumed.stderr)
    );
    let whole = ucmd_io::H5mdReader::open(&trajectory).unwrap();
    assert_eq!(whole.len() as u64, (step + 50) / 50 + 1);
}

/// `ucmd export` turns a checkpoint into a valid package that carries the checkpoint's state.
#[test]
fn export_writes_a_valid_package_with_velocities() {
    let Some(spec) = spec() else { return };
    let dir = run_dir(
        "export",
        &spec,
        "harmonic-3d",
        r#"spec_version = "0.1.0"
system = "system.ucsys"

[run]
integrator = "velocity-verlet"
timestep_fs = 1.0
steps = 50
seed = 1

[[providers]]
kind = "harmonic-tether"
k_kjmol_nm2 = 1000.0

[output.checkpoint]
file = "checkpoint.ucchk"
every = 50
"#,
    );
    assert!(
        ucmd()
            .arg("run")
            .arg(dir.join("run.toml"))
            .status()
            .unwrap()
            .success()
    );
    let out = dir.join("exported.ucsys");
    let status = ucmd()
        .arg("export")
        .arg(dir.join("run.toml"))
        .arg("--checkpoint")
        .arg(dir.join("out/checkpoint.ucchk"))
        .arg("--out")
        .arg(&out)
        .status()
        .unwrap();
    assert!(status.success());
    let package = ucmd_io::read_package(&out).unwrap();
    let checkpoint = ucmd_io::Checkpoint::read(&dir.join("out/checkpoint.ucchk")).unwrap();
    assert!(package.has_velocities);
    assert_eq!(package.state.positions, checkpoint.state.positions);
    assert_eq!(package.state.velocities, checkpoint.state.velocities);
    assert!(ucmd().arg("check").arg(&out).status().unwrap().success());
}

/// `ucmd rerun` on a trajectory reproduces the potential energies the run itself recorded.
#[test]
fn rerun_reproduces_the_recorded_energies() {
    let Some(spec) = spec() else { return };
    let run_toml = std::fs::read_to_string(spec.join("fixtures/runs/argon-nvt.toml"))
        .unwrap()
        .replace(
            "system = \"../valid/argon-864\"",
            "system = \"system.ucsys\"",
        )
        .replace("steps = 25000", "steps = 200")
        .replace(
            "[output.thermo]\nfile = \"thermo.tsv\"\nevery = 10",
            "[output.thermo]\nfile = \"thermo.tsv\"\nevery = 50",
        )
        .replace(
            "[output.trajectory]\nfile = \"trajectory.h5\"\nevery = 100",
            "[output.trajectory]\nfile = \"trajectory.h5\"\nevery = 50",
        );
    let dir = run_dir("rerun", &spec, "argon-864", &run_toml);
    assert!(
        ucmd()
            .arg("run")
            .arg(dir.join("run.toml"))
            .status()
            .unwrap()
            .success()
    );
    let out = dir.join("rerun.tsv");
    let status = ucmd()
        .arg("rerun")
        .arg(dir.join("run.toml"))
        .arg("--trajectory")
        .arg(dir.join("out/trajectory.h5"))
        .arg("--out")
        .arg(&out)
        .status()
        .unwrap();
    assert!(status.success());
    let column = |path: &Path, index: usize| -> Vec<String> {
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .filter(|l| !l.starts_with('#'))
            .map(|l| l.split('\t').nth(index).unwrap().to_string())
            .collect()
    };
    let recorded = column(&dir.join("out/thermo.tsv"), 2);
    let reevaluated = column(&out, 2);
    assert_eq!(recorded.len(), 5);
    assert_eq!(recorded, reevaluated);
}

/// Spec 0.1.1: `[output.thermo] pressure_tensor` writes six columns whose trace / 3 is the
/// pressure column; a non-periodic system is refused (E_INCOMPATIBLE).
#[test]
fn the_pressure_tensor_columns_add_up_to_the_pressure() {
    let Some(spec) = spec() else { return };
    let text = std::fs::read_to_string(spec.join("fixtures/runs/argon-pressure-tensor.toml"))
        .unwrap()
        .replace(
            "system = \"../valid/argon-864\"",
            "system = \"system.ucsys\"",
        )
        .replace("steps = 25000", "steps = 200");
    let dir = run_dir("pressure_tensor", &spec, "argon-864", &text);
    let out = ucmd()
        .arg("run")
        .arg(dir.join("run.toml"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let table = std::fs::read_to_string(dir.join("out/thermo.tsv")).unwrap();
    let mut lines = table.lines();
    let names: Vec<&str> = lines
        .next()
        .unwrap()
        .trim_start_matches("# ")
        .split('\t')
        .collect();
    let col = |n: &str| names.iter().position(|c| *c == n).unwrap();
    let tensor = ucmd_io::thermo::PRESSURE_TENSOR_COLUMNS.map(col);
    assert_eq!(
        tensor,
        [9, 10, 11, 12, 13, 14].map(|k| k + names.len() - 15)
    );
    let mut rows = 0;
    for line in lines {
        let v: Vec<f64> = line.split('\t').map(|x| x.parse().unwrap()).collect();
        let trace = (v[tensor[0]] + v[tensor[1]] + v[tensor[2]]) / 3.0;
        let p = v[col("pressure_bar")];
        assert!(
            (trace - p).abs() <= 1e-8 * p.abs().max(1.0),
            "{trace} vs {p}"
        );
        assert!(v[tensor[3]].is_finite() && v[tensor[3]] != 0.0);
        rows += 1;
    }
    assert_eq!(rows, 21);

    let flat = std::fs::read_to_string(spec.join("fixtures/runs/harmonic-nve.toml"))
        .unwrap()
        .replace(
            "system = \"../valid/harmonic-3d\"",
            "system = \"system.ucsys\"",
        )
        .replace("spec_version = \"0.1.0\"", "spec_version = \"0.1.1\"")
        + "\n[output]\ndirectory = \"out\"\n\n[output.thermo]\nfile = \"t.tsv\"\nevery = 1\npressure_tensor = true\n";
    let dir = run_dir("pressure_tensor_flat", &spec, "harmonic-3d", &flat);
    let out = ucmd()
        .arg("check")
        .arg(dir.join("run.toml"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
    assert!(text.contains("E_INCOMPATIBLE"), "{text}");
}

/// Spec 0.1.3: `[output.thermo] pressure_molecular` adds one last column, which equals the pressure
/// column of a system without bonds and comes after the tensor; a
/// non-periodic system is refused (E_INCOMPATIBLE).
#[test]
fn the_molecular_pressure_column_is_written() {
    let Some(spec) = spec() else { return };
    let base = std::fs::read_to_string(spec.join("fixtures/runs/argon-pressure-tensor.toml"))
        .unwrap()
        .replace(
            "system = \"../valid/argon-864\"",
            "system = \"system.ucsys\"",
        )
        .replace("spec_version = \"0.1.1\"", "spec_version = \"0.1.3\"")
        .replace("steps = 25000", "steps = 200")
        .replace(
            "pressure_tensor = true",
            "pressure_tensor = true\npressure_molecular = true",
        );
    let dir = run_dir("pressure_molecular", &spec, "argon-864", &base);
    let out = ucmd()
        .arg("run")
        .arg(dir.join("run.toml"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let table = std::fs::read_to_string(dir.join("out/thermo.tsv")).unwrap();
    let mut lines = table.lines();
    let names: Vec<&str> = lines
        .next()
        .unwrap()
        .trim_start_matches("# ")
        .split('\t')
        .collect();
    assert_eq!(names.last(), Some(&"pressure_molecular_bar"));
    let atomic = names.iter().position(|c| *c == "pressure_bar").unwrap();
    let mut rows = 0;
    for line in lines {
        let v: Vec<f64> = line.split('\t').map(|x| x.parse().unwrap()).collect();
        assert_eq!(v.len(), names.len());
        let (p, m) = (v[atomic], v[names.len() - 1]);
        assert!((p - m).abs() <= 1e-8 * p.abs().max(1.0), "{p} vs {m}");
        rows += 1;
    }
    assert_eq!(rows, 21);

    let flat = std::fs::read_to_string(spec.join("fixtures/runs/harmonic-nve.toml"))
        .unwrap()
        .replace(
            "system = \"../valid/harmonic-3d\"",
            "system = \"system.ucsys\"",
        )
        .replace("spec_version = \"0.1.0\"", "spec_version = \"0.1.3\"")
        + "\n[output]\ndirectory = \"out\"\n\n[output.thermo]\nfile = \"t.tsv\"\nevery = 1\npressure_molecular = true\n";
    let dir = run_dir("pressure_molecular_flat", &spec, "harmonic-3d", &flat);
    let out = ucmd()
        .arg("check")
        .arg(dir.join("run.toml"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
    assert!(text.contains("E_INCOMPATIBLE"), "{text}");
}

/// E2.5: a package with model constraints runs (RATTLE) and keeps them, and minimizes on the
/// constraint manifold.
#[test]
fn rigid_water_runs_and_minimizes_with_constraints() {
    let Some(spec) = spec() else { return };
    let dir = run_dir(
        "constraints_rigid",
        &spec,
        "water-2",
        "spec_version = \"0.1.0\"\nsystem = \"system.ucsys\"\n\n[run]\nintegrator = \"velocity-verlet\"\n\
         timestep_fs = 1.0\nsteps = 2000\nseed = 1\n\n[[providers]]\nkind = \"force-field\"\n\
         coulomb = \"direct\"\n\n[output]\ndirectory = \"out\"\n\n[output.thermo]\n\
         file = \"t.tsv\"\nevery = 10\n",
    );
    // SPC/Fw held rigid at its equilibrium geometry: three distances per molecule
    let path = dir.join("system.ucsys/system.json");
    let mut doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let (r_oh, theta) = (0.1012_f64, 113.24_f64.to_radians());
    let r_hh = 2.0 * r_oh * (theta / 2.0).sin();
    doc["molecule_types"]["SPCFw"]["constraints"] = serde_json::json!([
        {"atoms": [0, 1], "length_nm": r_oh},
        {"atoms": [0, 2], "length_nm": r_oh},
        {"atoms": [1, 2], "length_nm": r_hh}
    ]);
    std::fs::write(&path, serde_json::to_string(&doc).unwrap()).unwrap();
    // the fixture is deliberately distorted (so its forces are not zero): place both molecules
    // exactly at the rigid geometry, 0.5 nm apart, in different orientations
    let h = theta / 2.0;
    let mut x = Vec::new();
    for (o, flip) in [
        (ucmd_core::Vec3::ZERO, 1.0),
        (ucmd_core::Vec3::new(0.5, 0.1, 0.0), -1.0),
    ] {
        x.push(o);
        x.push(o + ucmd_core::Vec3::new(r_oh * h.sin(), flip * r_oh * h.cos(), 0.0));
        x.push(o + ucmd_core::Vec3::new(-r_oh * h.sin(), flip * r_oh * h.cos(), 0.0));
    }
    ucmd_io::npy::write_vec3_array(&dir.join("system.ucsys/positions.npy"), &x).unwrap();
    let out = ucmd()
        .arg("run")
        .arg(dir.join("run.toml"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let table = std::fs::read_to_string(dir.join("out/t.tsv")).unwrap();
    let mut lines = table.lines();
    let names: Vec<&str> = lines
        .next()
        .unwrap()
        .trim_start_matches("# ")
        .split('\t')
        .collect();
    let col = |n: &str| names.iter().position(|c| *c == n).unwrap();
    let rows: Vec<Vec<f64>> = lines
        .map(|l| l.split('\t').map(|x| x.parse().unwrap()).collect())
        .collect();
    let range = |k: usize| {
        let v = rows.iter().map(|r| r[k]);
        v.clone().fold(f64::MIN, f64::max) - v.fold(f64::MAX, f64::min)
    };
    // the two molecules attract and exchange ~19 kJ/mol between U and K; the total holds to
    // 0.4 % of that during the close approach and drifts by ~1e-4 kJ/mol (2026-11-20)
    let (exchanged, spread) = (range(col("potential_kjmol")), range(col("total_kjmol")));
    let drift = (rows[rows.len() - 1][col("total_kjmol")] - rows[0][col("total_kjmol")]).abs();
    assert!(
        exchanged > 5.0,
        "the test needs energy exchange, got {exchanged}"
    );
    assert!(
        spread < 0.01 * exchanged,
        "spread {spread} of {exchanged} kJ/mol exchanged"
    );
    assert!(drift < 1e-3 * exchanged, "drift {drift} kJ/mol");
    // E2.5 step 5: minimization with constraints (FIRE on the constraint manifold)
    let min = ucmd()
        .args(["minimize", "--out", "min.ucsys", "--max-force", "1"])
        .arg(dir.join("run.toml"))
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(
        min.status.success(),
        "{}",
        String::from_utf8_lossy(&min.stderr)
    );
    let x = ucmd_io::npy::read_vec3_array(&dir.join("min.ucsys/positions.npy"), 6).unwrap();
    for mol in [0, 3] {
        for (i, j, d) in [(0, 1, r_oh), (0, 2, r_oh), (1, 2, r_hh)] {
            let r = (x[mol + i] - x[mol + j]).length();
            assert!((r - d).abs() < 1e-9 * d, "constraint {i}-{j}: {r} vs {d}");
        }
    }
}

/// (temperature_K, kinetic_kjmol) of every thermo row.
fn temperature_and_kinetic(table: &Path) -> Vec<(f64, f64)> {
    let text = std::fs::read_to_string(table).unwrap();
    let mut lines = text.lines();
    let names: Vec<&str> = lines
        .next()
        .unwrap()
        .trim_start_matches("# ")
        .split('\t')
        .collect();
    let col = |n: &str| names.iter().position(|c| *c == n).unwrap();
    let (t, k) = (col("temperature_K"), col("kinetic_kjmol"));
    lines
        .map(|l| {
            let v: Vec<f64> = l.split('\t').map(|x| x.parse().unwrap()).collect();
            (v[t], v[k])
        })
        .collect()
}

/// An NVE run of the two SPC/Fw molecules of `water-2` in vacuum with generated velocities at
/// 300 K; `momentum` is extra run.toml text, `rigid` holds the three distances of each molecule.
fn water_start(name: &str, momentum: &str, rigid: bool) -> Option<Vec<(f64, f64)>> {
    let spec = spec()?;
    let dir = run_dir(
        name,
        &spec,
        "water-2",
        &format!(
            "spec_version = \"0.1.0\"\nsystem = \"system.ucsys\"\n\n[run]\n\
             integrator = \"velocity-verlet\"\ntimestep_fs = 0.2\nsteps = 20\nseed = 5\n\n\
             [velocities]\ngenerate = \"maxwell-boltzmann\"\ntemperature_K = 300.0\n\n{momentum}\n\
             [[providers]]\nkind = \"force-field\"\ncoulomb = \"direct\"\n\n\
             [output]\ndirectory = \"out\"\n\n[output.thermo]\nfile = \"t.tsv\"\nevery = 1\n"
        ),
    );
    if rigid {
        let path = dir.join("system.ucsys/system.json");
        let mut doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        // the distances the fixture's positions already have: molecule 0 gives the lengths and
        // molecule 1 is placed as its rigid copy, 0.5 nm away
        let mut x =
            ucmd_io::npy::read_vec3_array(&dir.join("system.ucsys/positions.npy"), 6).unwrap();
        for k in 0..3 {
            x[3 + k] = x[k] + ucmd_core::Vec3::new(0.5, 0.1, 0.05);
        }
        ucmd_io::npy::write_vec3_array(&dir.join("system.ucsys/positions.npy"), &x).unwrap();
        doc["molecule_types"]["SPCFw"]["constraints"] = serde_json::json!([
            {"atoms": [0, 1], "length_nm": (x[0] - x[1]).length()},
            {"atoms": [0, 2], "length_nm": (x[0] - x[2]).length()},
            {"atoms": [1, 2], "length_nm": (x[1] - x[2]).length()}
        ]);
        std::fs::write(&path, serde_json::to_string(&doc).unwrap()).unwrap();
    }
    let out = ucmd()
        .arg("run")
        .arg(dir.join("run.toml"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    Some(temperature_and_kinetic(&dir.join("out/t.tsv")))
}

/// N_f that the thermo table used: 2K / (T k_B).
fn degrees_of_freedom_of(row: (f64, f64)) -> f64 {
    2.0 * row.1 / (row.0 * ucmd_core::units::BOLTZMANN_KJMOL_K)
}

/// The start velocities are scaled after the constraint projection, so that the run starts at the
/// requested temperature (it started at 300 K · N_f/(3N − 3) = 180 K on average).
#[test]
fn a_constrained_run_starts_at_the_requested_temperature() {
    let Some(rows) = water_start("start_constrained", "", true) else {
        return;
    };
    // 18 coordinates − 6 constraints − 3 for the centre of mass
    assert!((degrees_of_freedom_of(rows[0]) - 9.0).abs() < 1e-6);
    assert!((rows[0].0 - 300.0).abs() < 1e-6, "T₀ = {}", rows[0].0);
}

/// `remove_angular` takes three degrees of freedom from the start and from the run, and the start
/// has the requested temperature after the rotation is removed.
#[test]
fn remove_angular_is_counted_and_the_start_temperature_holds() {
    for (name, rigid, dof) in [
        ("angular_flexible", false, 12.0),
        ("angular_rigid", true, 6.0),
    ] {
        let Some(rows) = water_start(name, "[momentum]\nremove_angular = true\n", rigid) else {
            return;
        };
        for row in &rows {
            let used = degrees_of_freedom_of(*row);
            assert!((used - dof).abs() < 1e-6, "{name}: N_f {used}, not {dof}");
        }
        assert!(
            (rows[0].0 - 300.0).abs() < 1e-6,
            "{name}: T₀ = {}",
            rows[0].0
        );
    }
}
