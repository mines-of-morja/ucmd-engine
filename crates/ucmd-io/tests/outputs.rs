//! What the readers refuse and what the writers leave on disk: ucmd-engine#11 (a trajectory after
//! a hard stop), #19 (provider names), #23 (spec version), #24 (numbers that are not finite) and
//! #25 (thermo columns after a restart).

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests may panic

use std::path::PathBuf;
use ucmd_core::Vec3;
#[cfg(feature = "h5md")]
use ucmd_core::{AtomTemplate, MoleculeType, System};
use ucmd_force::{ForceResult, Observer, Snapshot};
use ucmd_io::thermo::{OptionalColumns, ThermoWriter};
use ucmd_io::{RunConfig, load_run_config};

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[cfg(feature = "h5md")]
fn two_atoms() -> System {
    let atom = AtomTemplate {
        name: "X".into(),
        element: 0,
        mass_amu: 1.0,
        charge_e: None,
        atom_type: None,
        drude: None,
    };
    let molecule = MoleculeType {
        name: "X".into(),
        formal_charge_e: 0,
        atoms: vec![atom],
        bonds: vec![],
        angles: vec![],
        dihedrals: vec![],
        impropers: vec![],
        constraints: vec![],
    };
    System::new("t", vec![molecule], &[(0, 2)], None, [false; 3]).unwrap()
}

/// Let `observer` record steps 0..`steps`, without closing it.
fn record(observer: &mut dyn Observer, steps: u64) {
    let forces = ForceResult {
        energy: Some(1.0),
        forces: vec![Vec3::ZERO; 2],
        ..ForceResult::default()
    };
    let pressure = Some(ucmd_core::Mat3::IDENTITY);
    for step in 0..steps {
        observer
            .observe(&Snapshot {
                step,
                time_ps: 0.001 * step as f64,
                positions: &[Vec3::ZERO, Vec3::X * step as f64],
                velocities: &[Vec3::ZERO; 2],
                cell: None,
                forces: &forces,
                kinetic_energy: 0.0,
                temperature_k: 0.0,
                conserved_energy: Some(1.0),
                pressure_bar: pressure,
                molecular_pressure_bar: pressure,
            })
            .unwrap();
    }
}

#[cfg(feature = "h5md")]
fn trajectory(path: &std::path::Path, spec_version: &str) -> ucmd_io::H5mdWriter {
    let provenance = ucmd_io::H5mdProvenance {
        spec_version: spec_version.into(),
        engine_version: "t".into(),
        git_hash: "t".into(),
        author: "t".into(),
        system_json: "{}".into(),
        run_config_toml: String::new(),
        system_sha256: String::new(),
        hardware: "t".into(),
    };
    let options = ucmd_io::H5mdOptions {
        every: 1,
        velocities: true,
        forces: false,
        float32: false,
    };
    ucmd_io::H5mdWriter::create(path, &two_atoms(), options, &provenance).unwrap()
}

/// Invariant 9: the trajectory records the spec version of its run.
#[cfg(feature = "h5md")]
#[test]
fn a_trajectory_names_its_spec_version() {
    for expected in ["0.1.3", "0.2.0"] {
        let path = scratch(&format!("spec-version-{expected}")).join("trajectory.h5");
        drop(trajectory(&path, expected));
        let version = hdf5::File::open(&path)
            .and_then(|f| f.group("parameters/ucmd"))
            .and_then(|g| g.attr("spec_version"))
            .and_then(|a| a.read_scalar::<hdf5::types::VarLenUnicode>())
            .unwrap();
        assert_eq!(version.as_str(), expected);
    }
}

/// The file on disk is complete after every frame: a copy taken while the writer still runs is
/// what a hard stop (SIGKILL, the end of a batch job) leaves behind.
#[cfg(feature = "h5md")]
#[test]
fn a_trajectory_is_readable_without_a_clean_end() {
    let dir = scratch("h5md");
    let path = dir.join("trajectory.h5");
    let mut writer = trajectory(&path, "0.2.0");
    record(&mut writer, 7);
    let copy = dir.join("copy.h5");
    std::fs::copy(&path, &copy).unwrap();
    let reader = ucmd_io::H5mdReader::open(&copy).expect("a file left by a hard stop");
    assert_eq!(reader.len(), 7);
    assert_eq!(reader.frame(6).unwrap().positions[1], Vec3::X * 6.0);
}
