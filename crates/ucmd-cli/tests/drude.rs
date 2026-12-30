//! Packages with Drude particles on the command line (POL-D3e): single points, the hand-off to
//! the OpenMM backend, and the refusals. The package is written here, in the format of the
//! spec 0.2.0; its numbers are test numbers, not a force field.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use ucmd_core::Vec3;
use ucmd_io::npy::{read_vec3_array, write_vec3_array};

const ATOMS: usize = 5;
const PARTICLES: usize = 8; // a molecule and two cations: three polarizable atoms
const POLARIZABLE: [usize; 3] = [0, 3, 4];

const RUN: &str = r#"
spec_version = "0.2.0"
system = "drude.ucsys"

[run]
integrator = "velocity-verlet"
timestep_fs = 1.0
steps = 10
seed = 7

[drude]

[[providers]]
kind = "force-field"
"#;

fn package() -> String {
    let drude = |q: f64| {
        format!(
            r#""drude": {{"charge_e": {q}, "k_kjmol_nm2": 418400.0, "mass_amu": 0.4, "thole_a": 2.6}}"#
        )
    };
    format!(
        r#"{{"format": "ucmd-system", "spec_version": "0.2.0", "name": "drude",
"units": {{"length": "nm", "time": "ps", "mass": "amu", "energy": "kJ/mol", "charge": "e", "temperature": "K", "angle": "deg"}},
"periodicity": [false, false, false], "cell_nm": null,
"molecule_types": {{
 "M": {{"formal_charge_e": 0, "atoms": [
   {{"name": "O", "element": "O", "mass_amu": 15.999, "charge_e": -0.4, "type": "o", {o}}},
   {{"name": "H", "element": "H", "mass_amu": 1.008, "charge_e": 0.4, "type": "h"}},
   {{"name": "H2", "element": "H", "mass_amu": 1.008, "charge_e": 0.0, "type": "h"}}],
   "bonds": [{{"atoms": [0, 1], "form": "harmonic", "params": {{"r0_nm": 0.1, "k_kjmol_nm2": 4e5}}}},
             {{"atoms": [0, 2], "form": "harmonic", "params": {{"r0_nm": 0.1, "k_kjmol_nm2": 4e5}}}}]}},
 "X": {{"formal_charge_e": 1, "atoms": [{{"name": "X", "element": "Li", "mass_amu": 6.94, "charge_e": 0.5, "type": "x", {x}}}], "bonds": []}}}},
"components": [{{"molecule_type": "M", "count": 1}}, {{"molecule_type": "X", "count": 2}}],
"atom_count": {ATOMS},
"forcefield": {{"name": "test numbers", "combination_rule": "geometric", "scale_14_lj": 0.5, "scale_14_coulomb": 0.5,
 "atom_types": {{"o": {{"sigma_nm": 0.3, "epsilon_kjmol": 0.6}}, "h": {{"sigma_nm": 0.0, "epsilon_kjmol": 0.0}}, "x": {{"sigma_nm": 0.15, "epsilon_kjmol": 0.7}}}},
 "drude": {{"thole_screening": "all-drude-pairs", "thole_cutoff_nm": 1.2,
   "damping": [{{"form": "tang-toennies", "core_types": ["x"], "b_per_nm": 45.0, "c": 1.0, "order": 4}}]}},
 "lj_species_scale": [{{"molecule_types": ["X", "M"], "epsilon_scale": 0.5}}]}},
"provenance": {{"created_by": "ucmd-cli tests", "created_utc": "2026-12-11T00:00:00Z"}}}}"#,
        o = drude(-1.7),
        x = drude(-0.24),
    )
}

fn atoms() -> Vec<Vec3> {
    vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.1, 0.0, 0.0),
        Vec3::new(-0.03, 0.1, 0.0),
        Vec3::new(-0.2, -0.05, 0.02),
        Vec3::new(0.35, 0.2, -0.1),
    ]
}

/// A run directory with the package and RUN.
fn run_dir(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    let package_dir = dir.join("drude.ucsys");
    std::fs::create_dir_all(&package_dir).unwrap();
    std::fs::write(package_dir.join("system.json"), package()).unwrap();
    write_vec3_array(&package_dir.join("positions.npy"), &atoms()).unwrap();
    std::fs::write(dir.join("run.toml"), RUN).unwrap();
    std::fs::write(dir.join("machine.toml"), "").unwrap();
    dir
}

fn ucmd(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ucmd"))
        .env("UCMD_MACHINE_PROFILE", dir.join("machine.toml"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap()
}

fn report(output: &Output) -> serde_json::Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn bits(v: &[Vec3]) -> Vec<u64> {
    v.iter()
        .flat_map(|f| f.to_array().map(f64::to_bits))
        .collect()
}

#[test]
fn a_single_point_takes_all_particles_and_reports_atoms() {
    let dir = run_dir("drude-singlepoint");
    assert!(ucmd(&dir, &["check", "run.toml"]).status.success());
    // without Drude positions there is no default
    let refused = ucmd(&dir, &["singlepoint", "run.toml"]);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("3 Drude particles"));
    // atoms only: the wrong number of rows
    write_vec3_array(&dir.join("x.npy"), &atoms()).unwrap();
    let args = ["singlepoint", "run.toml", "--positions", "x.npy"];
    assert!(!ucmd(&dir, &args).status.success());

    let mut x = atoms();
    let displaced = [0.004, -0.006, 0.003];
    x.extend(
        POLARIZABLE
            .iter()
            .zip(displaced)
            .map(|(&a, d)| atoms()[a] + Vec3::splat(d)),
    );
    write_vec3_array(&dir.join("x.npy"), &x).unwrap();
    let mut args = args.to_vec();
    args.extend(["--forces", "f.npy", "--particle-forces", "p.npy"]);
    let r = report(&ucmd(&dir, &args));
    assert_eq!((&r["atoms"], &r["drude_particles"]), (&5.into(), &3.into()));
    let spring: f64 = displaced
        .iter()
        .map(|d| 0.5 * 418_400.0 * 3.0 * d * d)
        .sum();
    let terms = &r["energy_terms_kjmol"];
    let got = terms["drude_spring"].as_f64().unwrap();
    assert!((got - spring).abs() < 1e-9 * spring, "{got} vs {spring}");
    for name in ["thole", "tang_toennies"] {
        assert!(terms[name].as_f64().unwrap().abs() > 1e-3, "{name}");
    }
    // invariant 4: the force on an atom is that on its core and its Drude particle
    let f = read_vec3_array(&dir.join("f.npy"), ATOMS).unwrap();
    let mut p = read_vec3_array(&dir.join("p.npy"), PARTICLES).unwrap();
    for (k, a) in POLARIZABLE.into_iter().enumerate() {
        p[a] = p[a] + p[ATOMS + k];
    }
    assert_eq!(bits(&f), bits(&p[..ATOMS]));
    // Drude particles on their cores: no spring energy
    let r = report(&ucmd(
        &dir,
        &["singlepoint", "run.toml", "--drude-at-cores"],
    ));
    assert_eq!(r["energy_terms_kjmol"]["drude_spring"], 0.0);
}

#[test]
fn the_engines_own_dynamics_refuse_drude_particles() {
    let dir = run_dir("drude-refused");
    let run = ["run", "run.toml"];
    let minimize = ["minimize", "run.toml", "--out", "relaxed.ucsys"];
    for args in [&run[..], &minimize[..]] {
        let output = ucmd(&dir, args);
        assert!(!output.status.success());
        let message = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(message.contains("E_UNSUPPORTED"), "{message}");
        assert!(message.contains("Drude"), "{message}");
    }
    assert!(!dir.join("out").exists() && !dir.join("relaxed.ucsys").exists());
}

/// `ucmd run` with the OpenMM backend hands over a reference configuration of all particles; the
/// backend must reproduce its energy and forces before it runs.
#[cfg(unix)]
#[test]
fn the_backend_reference_covers_all_particles() {
    let dir = run_dir("drude-backend");
    std::fs::write(
        dir.join("machine.toml"),
        "[executables]\nucmd-openmm = \"/bin/true\"\n\n[backend]\nkind = \"openmm\"\n",
    )
    .unwrap();
    let output = ucmd(&dir, &["run", "run.toml"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let reference = dir.join("out/backend-reference");
    let x = read_vec3_array(&reference.join("positions.npy"), PARTICLES).unwrap();
    for (k, a) in POLARIZABLE.into_iter().enumerate() {
        let d = (x[ATOMS + k] - x[a]).length();
        assert!(
            d > 0.0 && d < 0.1,
            "Drude particle {k} is {d} nm from its core"
        );
    }
    let meta = std::fs::read_to_string(reference.join("reference.json")).unwrap();
    let meta: serde_json::Value = serde_json::from_str(&meta).unwrap();
    assert_eq!(meta["drude_particles"], 3);
    // the same numbers from a single point at those positions
    let r = report(&ucmd(
        &dir,
        &[
            "singlepoint",
            "run.toml",
            "--positions",
            "out/backend-reference/positions.npy",
            "--particle-forces",
            "p.npy",
        ],
    ));
    assert_eq!(r["energy_kjmol"], meta["energy_kjmol"]);
    let handed = read_vec3_array(&reference.join("forces.npy"), PARTICLES).unwrap();
    let again = read_vec3_array(&dir.join("p.npy"), PARTICLES).unwrap();
    assert_eq!(bits(&handed), bits(&again));
}

/// The Drude keys of the machine profile's `[backend]` reach the bridge as its options
/// (umbrella ADR 0032 draft), and a profile without them hands over the command line as before.
#[cfg(unix)]
#[test]
fn the_backend_drude_keys_are_passed_on_only_when_set() {
    use std::os::unix::fs::PermissionsExt;
    let dir = run_dir("drude-backend-options");
    let fake = dir.join("fake-openmm.sh");
    std::fs::write(
        &fake,
        "#!/bin/sh\necho \"$@\" > \"$(dirname \"$0\")/args.txt\"\n",
    )
    .unwrap();
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
    let profile = |extra: &str| {
        let text = format!(
            "[executables]\nucmd-openmm = \"{}\"\n\n[backend]\nkind = \"openmm\"\nplatform = \"Reference\"\n{extra}",
            fake.display()
        );
        std::fs::write(dir.join("machine.toml"), text).unwrap();
        let output = ucmd(&dir, &["run", "run.toml"]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        std::fs::read_to_string(dir.join("args.txt")).unwrap()
    };
    let plain = profile("");
    assert!(!plain.contains("--drude"), "{plain}");
    assert!(
        plain.contains("--platform Reference --precision double"),
        "{plain}"
    );
    let scf = profile("drude_dynamics = \"scf\"\ndrude_scf_tolerance_kjmol_nm = 1e-5\n");
    assert!(
        scf.contains("--drude-dynamics scf --drude-scf-tolerance 0.00001"),
        "{scf}"
    );
}

#[test]
fn drude_keys_need_spec_0_2() {
    let dir = run_dir("drude-in-0-1");
    let path = dir.join("drude.ucsys/system.json");
    std::fs::write(&path, package().replace("\"0.2.0\"", "\"0.1.3\"")).unwrap();
    let output = ucmd(&dir, &["check", "drude.ucsys"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("E_SCHEMA"));
}
