//! `ucmd`: the command-line entry point and composition root of the UnitcellMD engine.
//!
//! This is the only crate that knows the concrete force providers ([`registry`]). It wires
//! package, run configuration, machine profile, providers, dynamics and writers together.

mod hardware;
mod registry;

// The i-PI providers are registered in E3.1; the dependency already exists for the crate graph.
use ucmd_providers_ipi as _;
mod runner;

use anyhow::{Context, Result, anyhow, bail};
use clap::{Parser, Subcommand};
use signal_hook::consts::{SIGINT, SIGTERM};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use ucmd_core::units::{BAR_PER_KJMOL_NM3, PS_PER_FS};
use ucmd_core::{State, System};
use ucmd_force::{EvalRequest, ForceProvider, ForceResult, Guarded, Observer};
use ucmd_io::{
    MachineProfile, Package, RunConfig, SpecError, ThermostatSection, load_run_config, read_package,
};
use ucmd_md::kinetics::{degrees_of_freedom, remove_com_velocity};
use ucmd_md::random::{
    STREAM_BAROSTAT, STREAM_CONFORMANCE, STREAM_THERMOSTAT, STREAM_VELOCITIES, stream,
};
use ucmd_md::velocities::{maxwell_boltzmann, prepare_start_velocities};
use ucmd_md::{
    CRescale, CRescaleConfig, Csvr, Dynamics, DynamicsConfig, Langevin, NoseHooverChain, Thermostat,
};

/// Engine version and git commit, for provenance.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
const GIT_HASH: &str = env!("UCMD_GIT_HASH");

#[derive(Parser)]
#[command(name = "ucmd", version = concat!(env!("CARGO_PKG_VERSION"), " (", env!("UCMD_GIT_HASH"), ")"), about = "UnitcellMD engine")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Validate a system package (directory) or a run.toml (with its package).
    Check {
        /// Package directory or run.toml.
        path: PathBuf,
    },
    /// Run the simulation described by a run.toml.
    Run {
        /// The run configuration.
        run_toml: PathBuf,
        /// Continue from this checkpoint; outputs are cut back to its step and appended.
        #[arg(long)]
        restart: Option<PathBuf>,
        /// Restart even if the package or configuration differ from the checkpoint's.
        #[arg(long)]
        force: bool,
    },
    /// Turn a checkpoint into a new system package (positions, velocities, current cell), e.g. to
    /// continue an equilibrated state with a different protocol.
    Export {
        /// The run configuration whose package the checkpoint belongs to.
        run_toml: PathBuf,
        /// The checkpoint.
        #[arg(long)]
        checkpoint: PathBuf,
        /// Directory of the new package (created; must not exist).
        #[arg(long)]
        out: PathBuf,
    },
    /// Evaluate the providers on every frame of an H5MD trajectory; writes a TSV with step, time,
    /// potential energy, virial pressure and energy terms.
    Rerun {
        /// The run configuration (package and providers).
        run_toml: PathBuf,
        /// H5MD trajectory to evaluate.
        #[arg(long)]
        trajectory: PathBuf,
        /// Output table (TSV).
        #[arg(long)]
        out: PathBuf,
    },
    /// Relax the package's positions with FIRE (E2.0) and write them as a new package, e.g. after
    /// packing. Uses the package and providers of run.toml; writes nothing unless it converges.
    Minimize {
        /// The run configuration (package and providers).
        run_toml: PathBuf,
        /// Directory of the new package (created; must not exist).
        #[arg(long)]
        out: PathBuf,
        /// Convergence: largest atomic force in kJ mol⁻¹ nm⁻¹.
        #[arg(long, default_value_t = 100.0)]
        max_force: f64,
        /// Give up after this many steps.
        #[arg(long, default_value_t = 10_000)]
        max_steps: u64,
    },
    /// Evaluate the providers once on the initial state and print energies as JSON.
    Singlepoint {
        /// The run configuration.
        run_toml: PathBuf,
        /// Also write the forces on the atoms (kJ mol⁻¹ nm⁻¹) as NPY. The force on a polarizable
        /// atom is the sum of the forces on its core and its Drude particle.
        #[arg(long)]
        forces: Option<PathBuf>,
        /// Evaluate these positions (nm, NPY float64) instead of the package's: the atoms and,
        /// for a polarizable package, then the Drude particles in the order of their atoms.
        #[arg(long)]
        positions: Option<PathBuf>,
        /// Polarizable package without --positions: put every Drude particle on its core.
        #[arg(long, conflicts_with = "positions")]
        drude_at_cores: bool,
        /// Also write the forces on all particles, atoms (cores) and then Drude particles, as NPY.
        #[arg(long)]
        particle_forces: Option<PathBuf>,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Check { path } => check(&path),
        Command::Run {
            run_toml,
            restart,
            force,
        } => run(&run_toml, restart.as_deref(), force),
        Command::Singlepoint {
            run_toml,
            forces,
            positions,
            drude_at_cores,
            particle_forces,
        } => singlepoint(
            &run_toml,
            positions.as_deref(),
            drude_at_cores,
            forces.as_deref(),
            particle_forces.as_deref(),
        ),
        Command::Minimize {
            run_toml,
            out,
            max_force,
            max_steps,
        } => minimize(&run_toml, &out, max_force, max_steps),
        Command::Export {
            run_toml,
            checkpoint,
            out,
        } => export(&run_toml, &checkpoint, &out),
        Command::Rerun {
            run_toml,
            trajectory,
            out,
        } => rerun(&run_toml, &trajectory, &out),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        // the shell convention for a process ended by a signal: 128 + its number
        Err(e) => match e.downcast_ref::<Stopped>() {
            Some(stop) => ExitCode::from(u8::try_from(128 + stop.signal).unwrap_or(1)),
            None => {
                eprintln!("error: {e:#}");
                ExitCode::FAILURE
            }
        },
    }
}

/// A run that ended early on request; carries the signal number for the exit status.
#[derive(Debug)]
struct Stopped {
    signal: usize,
}

impl std::fmt::Display for Stopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "stopped by signal {}", self.signal)
    }
}

impl std::error::Error for Stopped {}

fn spec(e: SpecError) -> anyhow::Error {
    anyhow!("{e}")
}

/// `ucmd check`: same output convention as `ucmd-spec validate`.
fn check(path: &Path) -> Result<()> {
    let outcome = if path.is_dir() {
        read_package(path).map(|p| p.warnings)
    } else {
        load_run_config(path).and_then(|c| {
            let package = read_package(&c.system_dir())?;
            c.check_against_system(&package.system)?;
            Ok(package.warnings)
        })
    };
    match outcome {
        Ok(warnings) => {
            println!("OK  {}", path.display());
            for (code, message) in warnings {
                println!("  {code}  {message}");
            }
            Ok(())
        }
        Err(e) => {
            println!("INVALID  {}\n  {e}", path.display());
            Err(anyhow!("{} is invalid", path.display()))
        }
    }
}

/// Configuration, package and machine profile of a run, after all cross-checks.
struct Setup {
    config: RunConfig,
    package: Package,
    #[cfg_attr(not(feature = "h5md"), allow(dead_code))] // only the H5MD writer reads it so far
    machine: MachineProfile,
    system_json: String,
    /// Worker threads in use (machine profile; provenance only).
    threads: usize,
}

fn setup(run_toml: &Path) -> Result<Setup> {
    let config = load_run_config(run_toml).map_err(spec)?;
    let machine = MachineProfile::load().map_err(spec)?;
    let threads = hardware::start_threads(machine.threads)?;
    let package = read_package(&config.system_dir()).map_err(spec)?;
    for (code, message) in &package.warnings {
        eprintln!("warning: {code}  {message}");
    }
    config.check_against_system(&package.system).map_err(spec)?;
    let system_json = std::fs::read_to_string(config.system_dir().join("system.json"))?;
    Ok(Setup {
        config,
        package,
        machine,
        system_json,
        threads,
    })
}

/// The engine's own dynamics, minimizer and rerun move atoms only.
fn refuse_drude(system: &System, what: &str) -> Result<()> {
    if system.n_drude() > 0 {
        bail!(
            "E_UNSUPPORTED  {what} of a package with Drude particles is not implemented in this backend (single points are: `ucmd singlepoint`)"
        );
    }
    Ok(())
}

fn singlepoint(
    run_toml: &Path,
    positions: Option<&Path>,
    drude_at_cores: bool,
    forces_out: Option<&Path>,
    particle_forces_out: Option<&Path>,
) -> Result<()> {
    let s = setup(run_toml)?;
    let state = &s.package.state;
    let system = &s.package.system;
    let positions = match positions {
        Some(path) => {
            ucmd_io::npy::read_vec3_array(path, system.n_particles()).map_err(|e| anyhow!("{e}"))?
        }
        None if system.n_drude() > 0 && !drude_at_cores => bail!(
            "the package has {} Drude particles: give all particle positions with --positions, or --drude-at-cores",
            system.n_drude()
        ),
        None => {
            let mut x = state.positions.clone();
            x.extend(system.drude_sites().iter().map(|d| state.positions[d.atom]));
            x
        }
    };
    let mut provider = Guarded::new(registry::make_providers(&s.config, state)?);
    provider
        .initialize(&s.package.system)
        .map_err(|e| anyhow!("{e}"))?;
    let mut out = ForceResult::default();
    let request = EvalRequest {
        need_virial: provider.capabilities().virial,
        ..EvalRequest::everything()
    };
    provider
        .evaluate(&positions, state.cell.as_ref(), &request, &mut out)
        .map_err(|e| anyhow!("{e}"))?;
    let virial = out.virial.map(|w| {
        (0..3)
            .map(|a| (0..3).map(|b| w.col(b)[a]).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    });
    let virial_pressure = match (out.virial, state.cell.as_ref()) {
        (Some(w), Some(c)) => {
            Some((w.col(0)[0] + w.col(1)[1] + w.col(2)[2]) / (3.0 * c.volume()) * BAR_PER_KJMOL_NM3)
        }
        _ => None,
    };
    let max_force = out.forces.iter().map(|f| f.length()).fold(0.0, f64::max);
    let report = serde_json::json!({
        "system": s.package.system.name,
        "atoms": s.package.system.n_atoms(),
        "drude_particles": system.n_drude(),
        "energy_kjmol": out.energy,
        "energy_terms_kjmol": out.energy_terms.iter().map(|(n, e)| (n.clone(), *e)).collect::<std::collections::BTreeMap<_, _>>(),
        "virial_kjmol": virial,
        "virial_pressure_bar": virial_pressure,
        "max_force_kjmol_nm": max_force,
        "engine": format!("ucmd {VERSION} ({GIT_HASH})"),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    if let Some(path) = particle_forces_out {
        ucmd_io::npy::write_vec3_array(path, &out.forces)?;
    }
    if let Some(path) = forces_out {
        let mut on_atoms = out.forces[..system.n_atoms()].to_vec();
        for (d, f) in system
            .drude_sites()
            .iter()
            .zip(&out.forces[system.n_atoms()..])
        {
            on_atoms[d.atom] += *f;
        }
        ucmd_io::npy::write_vec3_array(path, &on_atoms)?;
    }
    Ok(())
}

/// Initial velocities and momentum handling of spec/run-config.md (`[velocities]`, `[momentum]`).
fn minimize(run_toml: &Path, out: &Path, max_force: f64, max_steps: u64) -> Result<()> {
    if out.exists() {
        bail!("{} exists; choose a new directory", out.display());
    }
    let s = setup(run_toml)?;
    refuse_drude(&s.package.system, "minimization")?;
    let state = &s.package.state;
    let mut provider = Guarded::new(registry::make_providers(&s.config, state)?);
    provider
        .initialize(&s.package.system)
        .map_err(|e| anyhow!("{e}"))?;
    let config = ucmd_md::minimize::FireConfig {
        max_force_kjmol_nm: max_force,
        max_steps,
        ..ucmd_md::minimize::FireConfig::default()
    };
    let mut positions = state.positions.clone();
    eprintln!(
        "ucmd {VERSION} ({GIT_HASH}) minimize: {} atoms, FIRE until max |F| < {max_force} kJ/mol/nm\n  hardware: {}",
        s.package.system.n_atoms(),
        hardware::describe(s.threads)
    );
    let started = Instant::now();
    let report = ucmd_md::minimize::minimize(
        &mut provider,
        s.package.system.masses(),
        &mut positions,
        state.cell.as_ref(),
        &ucmd_md::Constraints::from_system(&s.package.system),
        &config,
        |step, energy, force| {
            if step % 100 == 0 {
                eprintln!(
                    "  step {step:>6}  E = {energy:.4} kJ/mol  max |F| = {force:.2} kJ/mol/nm"
                );
            }
        },
    )
    .map_err(|e| anyhow!("minimization failed: {e}"))?;
    eprintln!(
        "{}: {} steps in {:.1} s, E {:.4} → {:.4} kJ/mol, max |F| {:.1} → {:.2} kJ/mol/nm",
        report.reason,
        report.steps,
        started.elapsed().as_secs_f64(),
        report.energy_start_kjmol,
        report.energy_kjmol,
        report.max_force_start_kjmol_nm,
        report.max_force_kjmol_nm
    );
    if !report.converged {
        bail!(
            "not converged ({}); nothing written. Raise --max-steps or --max-force, or check the system",
            report.reason
        );
    }
    let mut doc: serde_json::Value = serde_json::from_str(&s.system_json)?;
    let original = doc["provenance"].take();
    doc["provenance"] = serde_json::json!({
        "created_by": format!("ucmd {VERSION} ({GIT_HASH}) minimize"),
        "created_utc": utc_now(),
        "notes": format!("FIRE 2.0 minimization of the package of {}", run_toml.display()),
        "minimization": {
            "method": "FIRE 2.0 (Guénolé et al. 2020), semi-implicit Euler",
            "steps": report.steps,
            "max_force_criterion_kjmol_nm": max_force,
            "energy_start_kjmol": report.energy_start_kjmol,
            "energy_kjmol": report.energy_kjmol,
            "max_force_start_kjmol_nm": report.max_force_start_kjmol_nm,
            "max_force_kjmol_nm": report.max_force_kjmol_nm,
            "run_config_toml": s.config.resolved_toml(),
        },
        "hardware": hardware::describe(s.threads),
        "derived_from": original,
    });
    std::fs::create_dir_all(out)?;
    std::fs::write(
        out.join("system.json"),
        serde_json::to_string_pretty(&doc)? + "\n",
    )?;
    ucmd_io::npy::write_vec3_array(&out.join("positions.npy"), &positions)?;
    read_package(out).map_err(|e| anyhow!("the minimized package is invalid: {e}"))?;
    eprintln!("wrote {}", out.display());
    Ok(())
}

fn initial_state(s: &Setup, dof: f64) -> Result<State> {
    let mut state = s.package.state.clone();
    let masses = s.package.system.masses();
    if let Some(v) = &s.config.velocities {
        state.velocities = maxwell_boltzmann(
            masses,
            v.temperature_k,
            dof,
            true,
            &mut stream(s.config.run.seed, STREAM_VELOCITIES),
        );
    } else {
        remove_com_velocity(&mut state.velocities, masses);
    }
    // after the draw: rotation and the velocities along constraints are removed, and generated
    // velocities are scaled again, with the degrees of freedom that are left
    prepare_start_velocities(
        &state.positions,
        &mut state.velocities,
        masses,
        state.cell.as_ref(),
        &ucmd_md::Constraints::from_system(&s.package.system),
        s.config.momentum.as_ref().is_some_and(|m| m.remove_angular),
        s.config.velocities.as_ref().map(|v| (v.temperature_k, dof)),
    )
    .map_err(|e| anyhow!("{e}"))?;
    Ok(state)
}

/// Whether a restart continues the output at `path`. A forced restart with a changed configuration
/// may name a new file, which is then created; without a change, a missing file is an error.
fn continues(path: &Path, restart: Option<&ucmd_io::RestartRecord>) -> bool {
    restart.is_some_and(|r| !r.forced || path.exists())
}

/// The outputs of a run. `terms` are the names of the energy terms that the providers report.
fn observers(
    s: &Setup,
    restart: Option<&ucmd_io::RestartRecord>,
    terms: &[String],
) -> Result<Vec<Box<dyn Observer>>> {
    let restart_step = |path: &Path| restart.filter(|_| continues(path, restart)).map(|r| r.step);
    let mut list: Vec<Box<dyn Observer>> = Vec::new();
    let Some(output) = &s.config.output else {
        return Ok(list);
    };
    let dir = s.config.output_dir();
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let e = |e: ucmd_force::ObserverError| anyhow!("{e}");
    if let Some(thermo) = &output.thermo {
        let path = dir.join(&thermo.file);
        let columns = ucmd_io::thermo::OptionalColumns {
            pressure_tensor: thermo.pressure_tensor,
            pressure_molecular: thermo.pressure_molecular,
        };
        list.push(Box::new(match restart_step(&path) {
            Some(step) => {
                ucmd_io::ThermoWriter::open_append(&path, thermo.every, step, columns, terms)
                    .map_err(e)?
            }
            None => ucmd_io::ThermoWriter::create(&path, thermo.every, columns).map_err(e)?,
        }));
    }
    if let Some(trajectory) = &output.trajectory {
        let path = dir.join(&trajectory.file);
        let elements = s.package.system.elements();
        if path.extension().is_some_and(|x| x == "xyz") {
            list.push(Box::new(match restart_step(&path) {
                Some(step) => {
                    ucmd_io::XyzWriter::open_append(&path, trajectory.every, elements, step)
                        .map_err(e)?
                }
                None => ucmd_io::XyzWriter::create(&path, trajectory.every, elements).map_err(e)?,
            }));
        } else {
            list.push(h5md_writer(s, &path, trajectory, restart, terms)?);
        }
    }
    Ok(list)
}

#[cfg(feature = "h5md")]
fn h5md_writer(
    s: &Setup,
    path: &Path,
    t: &ucmd_io::TrajectoryOutput,
    restart: Option<&ucmd_io::RestartRecord>,
    terms: &[String],
) -> Result<Box<dyn Observer>> {
    let options = ucmd_io::H5mdOptions {
        every: t.every,
        velocities: t.velocities,
        forces: t.forces,
        float32: t.precision.as_deref() == Some("float32"),
    };
    let writer = match restart {
        Some(record) if continues(path, restart) => {
            ucmd_io::H5mdWriter::open_append(path, &s.package.system, options, terms, record)
        }
        _ => {
            let provenance = ucmd_io::H5mdProvenance {
                spec_version: s.config.spec_version.clone(),
                engine_version: VERSION.into(),
                git_hash: GIT_HASH.into(),
                author: s
                    .machine
                    .author_name
                    .clone()
                    .unwrap_or_else(|| "anonymous".into()),
                system_json: s.system_json.clone(),
                run_config_toml: s.config.resolved_toml(),
                system_sha256: s.package.system.system_sha256.clone(),
                hardware: hardware::describe(s.threads),
            };
            ucmd_io::H5mdWriter::create(path, &s.package.system, options, &provenance).and_then(
                |writer| {
                    restart.map_or(Ok(()), |r| writer.record_restart(r))?;
                    Ok(writer)
                },
            )
        }
    }
    .map_err(|e| anyhow!("{e}"))?;
    Ok(Box::new(writer))
}

#[cfg(not(feature = "h5md"))]
fn h5md_writer(
    _: &Setup,
    path: &Path,
    _: &ucmd_io::TrajectoryOutput,
    _: Option<&ucmd_io::RestartRecord>,
    _: &[String],
) -> Result<Box<dyn Observer>> {
    bail!(
        "{}: this build has no H5MD support (feature \"h5md\"); use a .xyz trajectory",
        path.display()
    )
}

/// Displacement (nm, standard deviation per component) of the conformance configuration: thermal
/// size, so that relative force differences are meaningful even for a minimized start.
const CONFORMANCE_DISPLACEMENT_NM: f64 = 0.01;

/// E3.7 (ADR 0010): hand the run to an external backend after writing the reference single
/// point it must reproduce. The configuration is the package's start positions, displaced by a
/// seeded 0.01 nm; the backend evaluates exactly these positions and refuses to run if energy
/// or forces differ beyond the tolerances in the reference file.
fn run_external_backend(
    s: &Setup,
    run_toml: &Path,
    restart: Option<&Path>,
    force: bool,
    backend: &ucmd_io::BackendSection,
) -> Result<()> {
    let exe = s.machine.executables.get("ucmd-openmm").ok_or_else(|| {
        anyhow!("backend \"openmm\" needs [executables] ucmd-openmm in the machine profile")
    })?;
    let state = &s.package.state;
    let mut rng = stream(s.config.run.seed, STREAM_CONFORMANCE);
    let mut noise = || CONFORMANCE_DISPLACEMENT_NM * ucmd_md::random::standard_normal(&mut rng);
    let mut positions: Vec<ucmd_core::Vec3> = state
        .positions
        .iter()
        .map(|r| *r + ucmd_core::Vec3::new(noise(), noise(), noise()))
        .collect();
    // Drude particles follow the atoms, each displaced from its (displaced) core; the arrays in
    // the hand-off hold all particles in that order.
    for d in s.package.system.drude_sites() {
        positions.push(positions[d.atom] + ucmd_core::Vec3::new(noise(), noise(), noise()));
    }
    let mut provider = Guarded::new(registry::make_providers(&s.config, state)?);
    provider
        .initialize(&s.package.system)
        .map_err(|e| anyhow!("{e}"))?;
    let mut out = ForceResult::default();
    let request = EvalRequest {
        need_virial: provider.capabilities().virial,
        ..EvalRequest::everything()
    };
    provider
        .evaluate(&positions, state.cell.as_ref(), &request, &mut out)
        .map_err(|e| anyhow!("{e}"))?;
    let dir = s.config.output_dir().join("backend-reference");
    std::fs::create_dir_all(&dir)?;
    ucmd_io::npy::write_vec3_array(&dir.join("positions.npy"), &positions)?;
    ucmd_io::npy::write_vec3_array(&dir.join("forces.npy"), &out.forces)?;
    let cell = state
        .cell
        .as_ref()
        .map(|c| c.rows().iter().map(|v| v.to_array()).collect::<Vec<_>>());
    let reference = serde_json::json!({
        "energy_kjmol": out.energy,
        "cell_nm": cell,
        "displacement_nm": CONFORMANCE_DISPLACEMENT_NM,
        "atoms": s.package.system.n_atoms(),
        "drude_particles": s.package.system.n_drude(),
        "tolerance_energy_relative": 1e-6,
        "tolerance_force_relative": 1e-5,
        "engine": format!("ucmd {VERSION} ({GIT_HASH})"),
        "system_sha256": s.package.system.system_sha256,
    });
    std::fs::write(
        dir.join("reference.json"),
        serde_json::to_string_pretty(&reference)?,
    )?;
    let mut command = std::process::Command::new(exe);
    command
        .arg("run")
        .arg(run_toml)
        .arg("--reference")
        .arg(&dir)
        .arg("--platform")
        .arg(backend.platform.as_deref().unwrap_or("OpenCL"))
        .arg("--precision")
        .arg(backend.precision.as_deref().unwrap_or("double"));
    if let Some(d) = &backend.device {
        command.arg("--device").arg(d);
    }
    // only when set, so that the command line of every other run stays as it was
    if let Some(m) = &backend.drude_dynamics {
        command.arg("--drude-dynamics").arg(m);
    }
    if let Some(t) = backend.drude_scf_tolerance_kjmol_nm {
        command.arg("--drude-scf-tolerance").arg(t.to_string());
    }
    if let Some(r) = restart {
        command.arg("--restart").arg(r);
    }
    if force {
        command.arg("--force");
    }
    eprintln!(
        "ucmd {VERSION} ({GIT_HASH}): backend openmm via {} (reference single point in {})",
        exe.display(),
        dir.display()
    );
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // exec: the backend receives SIGINT/SIGTERM directly and stops gracefully itself
        Err(anyhow!(
            "could not start {}: {}",
            exe.display(),
            command.exec()
        ))
    }
    #[cfg(not(unix))]
    {
        let status = command.status()?;
        std::process::exit(status.code().unwrap_or(1));
    }
}

/// An output the run asks for and no writer can produce stops the run before it starts
/// (invariant 7). The .xyz viewer format holds positions only; velocities or forces asked for
/// with it were dropped, and the run ended with exit status 0 (UnitcellMD#117). The OpenMM
/// backend refuses the same request with the same message.
fn refuse_unwritable_outputs(config: &RunConfig) -> Result<()> {
    let Some(t) = config.output.as_ref().and_then(|o| o.trajectory.as_ref()) else {
        return Ok(());
    };
    if Path::new(&t.file).extension().is_some_and(|x| x == "xyz") {
        for (key, asked) in [("velocities", t.velocities), ("forces", t.forces)] {
            if asked {
                bail!(
                    "E_UNSUPPORTED  [output.trajectory] {key}: an .xyz trajectory holds positions only; use a .h5 file"
                );
            }
        }
    }
    Ok(())
}

fn run(run_toml: &Path, restart: Option<&Path>, force: bool) -> Result<()> {
    let s = setup(run_toml)?;
    refuse_unwritable_outputs(&s.config)?;
    if let Some(b) = s.machine.backend.as_ref().filter(|b| b.kind == "openmm") {
        return run_external_backend(&s, run_toml, restart, force, b);
    }
    let system = &s.package.system;
    refuse_drude(system, "dynamics")?;
    let checkpoint = restart
        .map(ucmd_io::Checkpoint::read)
        .transpose()
        .map_err(|e| anyhow!("{e}"))?;
    let fingerprint = s.config.fingerprint();
    let mut differences = Vec::new();
    if let Some(c) = &checkpoint {
        let short = |hash: &str| hash.chars().take(12).collect::<String>();
        if c.meta.system_sha256 != system.system_sha256 {
            differences.push(format!(
                "system.json: {} -> {}",
                short(&c.meta.system_sha256),
                short(&system.system_sha256)
            ));
        }
        if c.meta.run_config_sha256 != fingerprint {
            differences.push(format!(
                "run configuration: {} -> {}",
                short(&c.meta.run_config_sha256),
                short(&fingerprint)
            ));
        }
        if !differences.is_empty() && !force {
            bail!(
                "E_RESTART_MISMATCH  the package or run configuration differ from the checkpoint's (use --force to override)"
            );
        }
    }
    let removed_angular = s.config.momentum.as_ref().is_some_and(|m| m.remove_angular);
    let dof = degrees_of_freedom(
        system.n_atoms(),
        system.n_constraints(),
        true,
        removed_angular,
    );
    let state = match &checkpoint {
        Some(c) => c.state.clone(),
        None => initial_state(&s, dof)?,
    };
    let thermostat: Option<Box<dyn Thermostat>> = match &s.config.thermostat {
        None => None,
        Some(ThermostatSection::Csvr {
            temperature_k,
            tau_ps,
        }) => {
            let rng = match checkpoint
                .as_ref()
                .and_then(|c| c.meta.thermostat_rng.clone())
            {
                Some(saved) => serde_json::from_value::<rand_chacha::ChaCha8Rng>(saved)?,
                None => stream(s.config.run.seed, STREAM_THERMOSTAT),
            };
            Some(Box::new(Csvr::new(*temperature_k, *tau_ps, rng)))
        }
        Some(ThermostatSection::NoseHooverChain {
            temperature_k,
            tau_ps,
            chain_length,
        }) => Some(Box::new(NoseHooverChain::new(
            *temperature_k,
            *tau_ps,
            chain_length.unwrap_or(3) as usize,
        ))),
        Some(ThermostatSection::Langevin {
            temperature_k,
            friction_per_ps,
        }) => {
            let rng = match checkpoint
                .as_ref()
                .and_then(|c| c.meta.thermostat_rng.clone())
            {
                Some(saved) => serde_json::from_value::<rand_chacha::ChaCha8Rng>(saved)?,
                None => stream(s.config.run.seed, STREAM_THERMOSTAT),
            };
            Some(Box::new(Langevin::new(
                *temperature_k,
                *friction_per_ps,
                rng,
            )))
        }
    };
    let barostat = match &s.config.barostat {
        None => None,
        Some(b) => {
            if b.coupling.as_deref() == Some("anisotropic") {
                bail!("anisotropic pressure coupling is not implemented yet (E2.7 has isotropic)");
            }
            let temperature_k = match &s.config.thermostat {
                Some(
                    ThermostatSection::Csvr { temperature_k, .. }
                    | ThermostatSection::NoseHooverChain { temperature_k, .. }
                    | ThermostatSection::Langevin { temperature_k, .. },
                ) => *temperature_k,
                None => bail!("a barostat needs a thermostat: C-rescale takes its temperature"),
            };
            let rng = match checkpoint
                .as_ref()
                .and_then(|c| c.meta.barostat_rng.clone())
            {
                Some(saved) => serde_json::from_value::<rand_chacha::ChaCha8Rng>(saved)?,
                None => stream(s.config.run.seed, STREAM_BAROSTAT),
            };
            let config = CRescaleConfig {
                pressure_bar: b.pressure_bar,
                tau_ps: b.tau_ps,
                compressibility_per_bar: b.compressibility_per_bar,
                every: b.every.unwrap_or(10),
                temperature_k,
            };
            Some(
                CRescale::new(config, rng)
                    .ok_or_else(|| anyhow!("barostat parameters out of range"))?,
            )
        }
    };
    // From the package's state, not the checkpoint's: a restart builds the same providers as the
    // run it continues (tether anchors, the cell of the automatic PME grid; invariant 8).
    let provider = registry::make_providers(&s.config, &s.package.state)?;
    let remove_com_every = s.config.momentum.as_ref().map_or(0, |m| m.remove_com_every);
    // The centre-of-mass momentum stays zero under NVE, CSVR and Nosé–Hoover chains, but
    // Langevin noise thermalizes it unless it is removed (the convention of GROMACS and OpenMM).
    let langevin = matches!(
        s.config.thermostat,
        Some(ThermostatSection::Langevin { .. })
    );
    let config = DynamicsConfig {
        dt_ps: s.config.run.timestep_fs * PS_PER_FS,
        remove_com_every,
        com_removed: !(langevin && remove_com_every == 0),
        // Langevin noise thermalizes the rotation too, and nothing removes it again
        angular_removed: removed_angular && !langevin,
        energy_every_step: false,
        virial_every_step: false,
    };
    let mut dynamics =
        Dynamics::new(system, provider, state, config, thermostat).map_err(|e| anyhow!("{e}"))?;
    if let Some(b) = barostat {
        dynamics = dynamics.with_barostat(b).map_err(|e| anyhow!("{e}"))?;
    }
    let start_step = dynamics.state().step;
    if let Some(c) = &checkpoint {
        dynamics.restore_thermostat_work(c.meta.thermostat_work_kjmol);
        dynamics.restore_barostat_work(c.meta.barostat_work_kjmol);
        if let Err(e) = dynamics.restore_thermostat_state(&c.meta.thermostat_state) {
            let file = restart.unwrap_or(Path::new("")).display();
            if !force {
                bail!("{file}: {e}");
            }
            // --force across a thermostat change, e.g. CSVR equilibration → NHC production
            eprintln!("warning: {file}: {e}; the thermostat starts from a fresh state (--force)");
        }
    }
    // every restart goes into the trajectory's provenance; a forced one with its differences
    let restart = checkpoint.as_ref().map(|c| ucmd_io::RestartRecord {
        step: c.meta.step,
        time_ps: c.meta.time_ps,
        forced: !differences.is_empty(),
        differences: differences.clone(),
        engine_version: VERSION.into(),
        engine_git_hash: GIT_HASH.into(),
        hardware: hardware::describe(s.threads),
        run_config_toml: s.config.resolved_toml(),
    });
    // the forces of the start state are known by now, and with them the energy terms
    let terms: Vec<String> = (dynamics.snapshot().forces.energy_terms.iter())
        .map(|(name, _)| name.clone())
        .collect();
    let mut observers = observers(&s, restart.as_ref(), &terms)?;
    let steps = s.config.run.steps.saturating_sub(start_step);
    let out_dir = s.config.output_dir();
    std::fs::create_dir_all(&out_dir)?;
    let plan = s
        .config
        .output
        .as_ref()
        .and_then(|o| o.checkpoint.as_ref())
        .map(|c| runner::CheckpointPlan {
            path: out_dir.join(&c.file),
            every: c.every.max(1),
        });
    let emergency = plan.as_ref().map_or_else(
        || out_dir.join("emergency.ucchk"),
        |p| p.path.with_extension("emergency.ucchk"),
    );
    let base = ucmd_io::CheckpointMeta {
        spec_version: s.config.spec_version.clone(),
        engine_version: VERSION.into(),
        engine_git_hash: GIT_HASH.into(),
        system_sha256: system.system_sha256.clone(),
        run_config_sha256: fingerprint,
        step: 0,
        time_ps: 0.0,
        thermostat_work_kjmol: 0.0,
        thermostat_rng: None,
        thermostat_state: Vec::new(),
        barostat_work_kjmol: 0.0,
        barostat_rng: None,
    };
    eprintln!(
        "ucmd {VERSION} ({GIT_HASH}): {} atoms, steps {start_step}..{} of {} fs, N_dof = {}{}\n  hardware: {}",
        system.n_atoms(),
        start_step + steps,
        s.config.run.timestep_fs,
        dynamics.degrees_of_freedom(),
        if checkpoint.is_some() {
            " (restart)"
        } else {
            ""
        },
        hardware::describe(s.threads)
    );
    let stop = watch_signals()?;
    let started = Instant::now();
    let outcome = runner::drive(
        &mut dynamics,
        steps,
        &mut observers,
        checkpoint.is_none(),
        plan.as_ref(),
        &emergency,
        &base,
        &|| stop.load(Ordering::Relaxed) != 0,
    );
    for observer in &mut observers {
        observer.finish().map_err(|e| anyhow!("{e}"))?;
    }
    if let runner::Outcome::Stopped { step } = outcome? {
        let sig = stop.load(Ordering::Relaxed);
        let path = plan.as_ref().map_or(&emergency, |p| &p.path);
        eprintln!(
            "stopped by {} after step {step}; the state is in {} (continue with --restart)",
            if sig == SIGINT as usize {
                "SIGINT"
            } else {
                "SIGTERM"
            },
            path.display()
        );
        return Err(Stopped { signal: sig }.into());
    }
    let seconds = started.elapsed().as_secs_f64();
    let ns = steps as f64 * s.config.run.timestep_fs * 1e-6;
    eprintln!(
        "done: {steps} steps in {seconds:.2} s ({:.1} ns/day), final T = {:.2} K",
        if seconds > 0.0 {
            ns / seconds * 86400.0
        } else {
            0.0
        },
        dynamics.temperature()
    );
    Ok(())
}

/// Signals this soon after the first belong to the same request. `timeout` sends SIGTERM twice in
/// a row, to its child and to the process group; the second must not end the run at once.
const SAME_REQUEST: std::time::Duration = std::time::Duration::from_secs(1);

/// A first SIGINT or SIGTERM asks for a graceful stop: finish the step, write the checkpoint,
/// close the outputs. One that comes later than [`SAME_REQUEST`] after it ends the process at
/// once. The returned value is 0, then the number of the first signal.
fn watch_signals() -> Result<Arc<AtomicUsize>> {
    let stop = Arc::new(AtomicUsize::new(0));
    let request = Arc::clone(&stop);
    let mut signals = signal_hook::iterator::Signals::new([SIGINT, SIGTERM])?;
    std::thread::Builder::new()
        .name("signals".into())
        .spawn(move || {
            let mut first: Option<Instant> = None;
            for sig in &mut signals {
                match first {
                    None => {
                        first = Some(Instant::now());
                        request.store(sig as usize, Ordering::Relaxed);
                    }
                    Some(t) if t.elapsed() < SAME_REQUEST => {}
                    Some(_) => signal_hook::low_level::exit(128 + sig),
                }
            }
        })?;
    Ok(stop)
}

/// Current UTC time as RFC 3339 (seconds), without a date library.
fn utc_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let (days, rem) = (secs / 86_400, secs % 86_400);
    // civil-from-days (H. Hinnant)
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

fn export(run_toml: &Path, checkpoint: &Path, out: &Path) -> Result<()> {
    let s = setup(run_toml)?;
    let c = ucmd_io::Checkpoint::read(checkpoint).map_err(|e| anyhow!("{e}"))?;
    if c.meta.system_sha256 != s.package.system.system_sha256 {
        bail!(
            "the checkpoint does not belong to the package of {}",
            run_toml.display()
        );
    }
    if out.exists() {
        bail!("{} exists; choose a new directory", out.display());
    }
    let mut doc: serde_json::Value = serde_json::from_str(&s.system_json)?;
    if let Some(cell) = &c.state.cell {
        doc["cell_nm"] = serde_json::json!(cell.rows().map(|v| v.to_array()));
    }
    let original = doc["provenance"].take();
    doc["provenance"] = serde_json::json!({
        "created_by": format!("ucmd {VERSION} ({GIT_HASH}) export of checkpoint step {}", c.meta.step),
        "created_utc": utc_now(),
        "notes": format!("time {} ps of the run {}", c.meta.time_ps, run_toml.display()),
        "hardware": hardware::describe(s.threads),
        "derived_from": original,
    });
    std::fs::create_dir_all(out)?;
    std::fs::write(
        out.join("system.json"),
        serde_json::to_string_pretty(&doc)? + "\n",
    )?;
    ucmd_io::npy::write_vec3_array(&out.join("positions.npy"), &c.state.positions)?;
    ucmd_io::npy::write_vec3_array(&out.join("velocities.npy"), &c.state.velocities)?;
    read_package(out).map_err(|e| anyhow!("the exported package is invalid: {e}"))?;
    eprintln!("exported step {} to {}", c.meta.step, out.display());
    Ok(())
}

#[cfg(feature = "h5md")]
fn rerun(run_toml: &Path, trajectory: &Path, out: &Path) -> Result<()> {
    use std::io::Write;
    let s = setup(run_toml)?;
    let system = &s.package.system;
    refuse_drude(system, "rerun")?;
    let reader = ucmd_io::H5mdReader::open(trajectory).map_err(|e| anyhow!("{e}"))?;
    if reader.n_atoms() != system.n_atoms() {
        bail!(
            "{} has {} atoms, the package {}",
            trajectory.display(),
            reader.n_atoms(),
            system.n_atoms()
        );
    }
    let mut provider = Guarded::new(registry::make_providers(&s.config, &s.package.state)?);
    provider.initialize(system).map_err(|e| anyhow!("{e}"))?;
    let need_virial = provider.capabilities().virial;
    let mut table = std::io::BufWriter::new(std::fs::File::create(out)?);
    let mut result = ForceResult::default();
    let mut terms: Option<Vec<String>> = None;
    for k in 0..reader.len() {
        let frame = reader.frame(k).map_err(|e| anyhow!("{e}"))?;
        let cell = if system.is_periodic() {
            Some(
                ucmd_core::Cell::new(frame.cell_rows, system.periodicity)
                    .map_err(|e| anyhow!("frame {k}: {e}"))?,
            )
        } else {
            None
        };
        let request = EvalRequest {
            step: frame.step,
            time_ps: frame.time_ps,
            need_energy: true,
            need_virial,
        };
        provider
            .evaluate(&frame.positions, cell.as_ref(), &request, &mut result)
            .map_err(|e| anyhow!("frame {k} (step {}): {e}", frame.step))?;
        if terms.is_none() {
            let names: Vec<String> = result.energy_terms.iter().map(|(n, _)| n.clone()).collect();
            let mut header = String::from("# step\ttime_ps\tpotential_kjmol\tvirial_pressure_bar");
            for name in &names {
                header.push_str(&format!("\tterm:{name}_kjmol"));
            }
            writeln!(table, "{header}")?;
            terms = Some(names);
        }
        let pressure = match (result.virial, cell.as_ref()) {
            (Some(w), Some(c)) => {
                (w.col(0)[0] + w.col(1)[1] + w.col(2)[2]) / (3.0 * c.volume()) * BAR_PER_KJMOL_NM3
            }
            _ => f64::NAN,
        };
        let mut line = format!(
            "{}\t{:.6}\t{:.10e}\t{:.10e}",
            frame.step,
            frame.time_ps,
            result.energy.unwrap_or(f64::NAN),
            pressure
        );
        for name in terms.iter().flatten() {
            let value = result
                .energy_terms
                .iter()
                .find(|(n, _)| n == name)
                .map_or(f64::NAN, |(_, v)| *v);
            line.push_str(&format!("\t{value:.10e}"));
        }
        writeln!(table, "{line}")?;
    }
    table.flush()?;
    eprintln!(
        "rerun: {} frames evaluated, table written to {}",
        reader.len(),
        out.display()
    );
    Ok(())
}

#[cfg(not(feature = "h5md"))]
fn rerun(_: &Path, trajectory: &Path, _: &Path) -> Result<()> {
    bail!(
        "{}: rerun needs H5MD support (feature \"h5md\")",
        trajectory.display()
    )
}
