//! What the readers refuse and what the writers leave on disk: ucmd-engine#11 (a trajectory after
//! a hard stop), #19 (provider names), #23 (spec version), #24 (numbers that are not finite), #25
//! (thermo columns after a restart) and #27 (energy terms after a restart).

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

const RUN: &str = r#"spec_version = "0.1.0"
system = "system.ucsys"

[run]
integrator = "velocity-verlet"
timestep_fs = 2.0
steps = 10
seed = 1

[velocities]
generate = "maxwell-boltzmann"
temperature_K = 300.0

[thermostat]
kind = "csvr"
temperature_K = 300.0
tau_ps = 0.5

[barostat]
kind = "c-rescale"
pressure_bar = 1.0
tau_ps = 2.0
compressibility_per_bar = 4.5e-5

[[providers]]
kind = "force-field"
cutoff_nm = 0.9
"#;

fn load(name: &str, text: &str) -> Result<RunConfig, String> {
    let path = scratch(name).join("run.toml");
    std::fs::write(&path, text).unwrap();
    load_run_config(&path).map_err(|e| e.to_string())
}

#[test]
fn a_setting_that_is_not_finite_is_refused() {
    load("finite", RUN).unwrap();
    for (k, line) in [
        "timestep_fs = 2.0",
        "generate = \"maxwell-boltzmann\"\ntemperature_K = 300.0",
        "kind = \"csvr\"\ntemperature_K = 300.0",
        "tau_ps = 0.5",
        "pressure_bar = 1.0",
        "tau_ps = 2.0",
        "compressibility_per_bar = 4.5e-5",
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(RUN.matches(line).count(), 1, "{line}");
        let (key, _) = line.rsplit_once(" = ").unwrap();
        for value in ["inf", "nan"] {
            let text = RUN.replace(line, &format!("{key} = {value}"));
            let result = load(&format!("finite-{k}-{value}"), &text);
            assert!(result.is_err(), "{key} = {value} was accepted");
        }
    }
}

#[test]
fn two_providers_with_one_name_are_refused() {
    let second = |extra: &str| {
        format!("{RUN}\n[[providers]]\nkind = \"harmonic-tether\"\nk_kjmol_nm2 = 1.0\n{extra}")
    };
    load("names-kinds", &second("")).unwrap();
    let error = load("names-explicit", &second("name = \"force-field\"\n")).unwrap_err();
    assert!(
        error.contains("force-field") && error.contains("/providers/1"),
        "{error}"
    );
    let twice = second("") + "\n[[providers]]\nkind = \"harmonic-tether\"\nk_kjmol_nm2 = 2.0\n";
    assert!(load("names-default", &twice).is_err());
    load("names-given", &(twice.clone() + "name = \"second\"\n")).unwrap();
    // E_SCHEMA comes before E_INCOMPATIBLE (spec/run-config.md §3)
    let both = twice + "[output.thermo]\nfile = \"thermo.tsv\"\nevery = 0\n";
    let error = load("names-and-schema", &both).unwrap_err();
    assert!(error.contains("E_SCHEMA"), "{error}");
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
    record_terms(observer, steps, &[]);
}

/// [`record`] with these energy terms, each 1 kJ/mol.
fn record_terms(observer: &mut dyn Observer, steps: u64, terms: &[&str]) {
    let forces = ForceResult {
        energy: Some(1.0),
        energy_terms: terms.iter().map(|t| ((*t).to_string(), 1.0)).collect(),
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

#[test]
fn a_restart_with_other_thermo_columns_is_refused() {
    let path = scratch("columns").join("thermo.tsv");
    let sets = [(false, false), (true, false), (false, true), (true, true)].map(
        |(pressure_tensor, pressure_molecular)| OptionalColumns {
            pressure_tensor,
            pressure_molecular,
        },
    );
    for before in sets {
        let mut writer = ThermoWriter::create(&path, 1, before).unwrap();
        record(&mut writer, 5);
        drop(writer);
        let text = std::fs::read_to_string(&path).unwrap();
        for after in sets.into_iter().filter(|s| *s != before) {
            let Err(error) = ThermoWriter::open_append(&path, 1, 2, after, &[]) else {
                panic!("{before:?} -> {after:?} was accepted");
            };
            assert!(error.to_string().contains("thermo.tsv"), "{error}");
            assert_eq!(
                std::fs::read_to_string(&path).unwrap(),
                text,
                "the file was changed"
            );
        }
        drop(ThermoWriter::open_append(&path, 1, 2, before, &[]).unwrap());
        let kept = std::fs::read_to_string(&path).unwrap();
        assert_eq!(kept.lines().count(), 4, "header and steps 0 to 2");
    }
}

fn names(terms: &[&str]) -> Vec<String> {
    terms.iter().map(|t| (*t).to_string()).collect()
}

/// #27: one new term, one lost term, one renamed term, none at all; the order plays no part.
const OTHER_TERMS: [&[&str]; 4] = [
    &["ff/bond", "ff/lj", "wall"],
    &["ff/lj"],
    &["ff/bond", "lj"],
    &[],
];

#[test]
fn a_restart_with_other_energy_terms_leaves_the_thermo_table_alone() {
    let path = scratch("thermo-terms").join("thermo.tsv");
    let columns = OptionalColumns::default();
    let mut writer = ThermoWriter::create(&path, 1, columns).unwrap();
    record_terms(&mut writer, 5, &["ff/bond", "ff/lj"]);
    drop(writer);
    let text = std::fs::read_to_string(&path).unwrap();
    for other in OTHER_TERMS {
        let Err(error) = ThermoWriter::open_append(&path, 1, 2, columns, &names(other)) else {
            panic!("{other:?} was accepted");
        };
        assert!(error.to_string().contains("ff/bond, ff/lj"), "{error}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
    }
    let same = names(&["ff/lj", "ff/bond"]);
    drop(ThermoWriter::open_append(&path, 1, 2, columns, &same).unwrap());
    let kept = std::fs::read_to_string(&path).unwrap();
    assert_eq!(kept.lines().count(), 4, "header and steps 0 to 2");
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
    ucmd_io::H5mdWriter::create(path, &two_atoms(), OPTIONS, &provenance).unwrap()
}

#[cfg(feature = "h5md")]
const OPTIONS: ucmd_io::H5mdOptions = ucmd_io::H5mdOptions {
    every: 1,
    velocities: true,
    forces: false,
    float32: false,
};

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

#[cfg(feature = "h5md")]
#[test]
fn a_restart_with_other_energy_terms_leaves_the_trajectory_alone() {
    let path = scratch("h5md-terms").join("trajectory.h5");
    let mut writer = trajectory(&path, "0.2.0");
    record_terms(&mut writer, 5, &["ff/bond", "ff/lj"]);
    drop(writer);
    let bytes = std::fs::read(&path).unwrap();
    let restart = ucmd_io::RestartRecord {
        step: 2,
        time_ps: 0.002,
        forced: true,
        differences: vec!["run configuration: a -> b".into()],
        engine_version: "t".into(),
        engine_git_hash: "t".into(),
        hardware: "t".into(),
        run_config_toml: String::new(),
    };
    let append = |terms: &[&str]| {
        ucmd_io::H5mdWriter::open_append(&path, &two_atoms(), OPTIONS, &names(terms), &restart)
    };
    for other in OTHER_TERMS {
        let Err(error) = append(other) else {
            panic!("{other:?} was accepted");
        };
        assert!(error.to_string().contains("ff/bond, ff/lj"), "{error}");
        assert!(std::fs::read(&path).unwrap() == bytes, "the file changed");
    }
    drop(append(&["ff/lj", "ff/bond"]).unwrap());
    assert_eq!(ucmd_io::H5mdReader::open(&path).unwrap().len(), 3);
    assert_eq!(ucmd_io::read_restarts(&path).unwrap().len(), 1);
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
