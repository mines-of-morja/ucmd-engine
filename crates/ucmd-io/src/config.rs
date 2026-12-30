//! Reader for `run.toml` (spec/run-config.md) and the machine profile (§4).
//!
//! Order of checks, stopping at the first error: E_TOML, E_VERSION, E_PATH, E_SCHEMA,
//! E_INCOMPATIBLE; [`RunConfig::check_against_system`] adds the cross-checks with the package.

use crate::error::{ErrorCode, SpecError, non_negative, positive};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use ucmd_core::System;

/// Integrator selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Integrator {
    /// Velocity Verlet with optional thermostat operators.
    VelocityVerlet,
    /// Langevin BAOAB (E2.6).
    LangevinBaoab,
}

/// `[run]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunSection {
    /// Integrator.
    pub integrator: Integrator,
    /// Time step in fs.
    pub timestep_fs: f64,
    /// Number of steps.
    pub steps: u64,
    /// Master seed of every random stream.
    pub seed: u64,
}

/// Velocity generators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VelocityGenerator {
    /// Maxwell–Boltzmann at the given temperature.
    MaxwellBoltzmann,
}

/// `[velocities]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VelocitiesSection {
    /// Generator.
    pub generate: VelocityGenerator,
    /// Temperature in K.
    #[serde(rename = "temperature_K")]
    pub temperature_k: f64,
}

/// `[momentum]`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MomentumSection {
    /// Remove the COM velocity every n steps; 0 = only once at the start.
    #[serde(default)]
    pub remove_com_every: u64,
    /// Remove the angular momentum (non-periodic systems only).
    #[serde(default)]
    pub remove_angular: bool,
}

/// `[thermostat]`, selected by `kind`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum ThermostatSection {
    /// Bussi–Donadio–Parrinello stochastic velocity rescaling.
    Csvr {
        /// Target temperature in K.
        #[serde(rename = "temperature_K")]
        temperature_k: f64,
        /// Coupling time in ps.
        tau_ps: f64,
    },
    /// Nosé–Hoover chains (E2.6).
    NoseHooverChain {
        /// Target temperature in K.
        #[serde(rename = "temperature_K")]
        temperature_k: f64,
        /// Coupling time in ps.
        tau_ps: f64,
        /// Chain length (default 3).
        #[serde(default)]
        chain_length: Option<u32>,
    },
    /// Langevin friction (only with the BAOAB integrator, E2.6).
    Langevin {
        /// Target temperature in K.
        #[serde(rename = "temperature_K")]
        temperature_k: f64,
        /// Friction in ps⁻¹.
        friction_per_ps: f64,
    },
}

/// `[drude]` (spec 0.2.0): the thermostat of the core–Drude motion and the hard wall.
/// The engine reads and checks it, so that the OpenMM backend can be started from the same file;
/// it has no Drude dynamics of its own yet (POL-D3e).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DrudeSection {
    /// Temperature of the core–Drude relative motion in K.
    #[serde(default, rename = "temperature_K")]
    pub temperature_k: Option<f64>,
    /// Coupling time in ps (nose-hoover-chain).
    #[serde(default)]
    pub tau_ps: Option<f64>,
    /// Friction in ps⁻¹ (langevin).
    #[serde(default)]
    pub friction_per_ps: Option<f64>,
    /// Hard wall on the core–Drude distance in nm.
    #[serde(default)]
    pub max_distance_nm: Option<f64>,
}

impl DrudeSection {
    /// The keys must fit the `[thermostat]` (spec 0.2.0, run-config.md).
    fn fits(&self, thermostat: Option<&ThermostatSection>) -> bool {
        let given = (
            self.temperature_k.is_some(),
            self.tau_ps.is_some(),
            self.friction_per_ps.is_some(),
        );
        match thermostat {
            None => given == (false, false, false),
            Some(ThermostatSection::NoseHooverChain { .. }) => given == (true, true, false),
            Some(ThermostatSection::Langevin { .. }) => given == (true, false, true),
            Some(ThermostatSection::Csvr { .. }) => false,
        }
    }
}

/// `[barostat]` (E2.7).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BarostatSection {
    /// Barostat kind; only "c-rescale".
    pub kind: String,
    /// Target pressure in bar.
    pub pressure_bar: f64,
    /// Coupling time in ps.
    pub tau_ps: f64,
    /// Isothermal compressibility in bar⁻¹.
    pub compressibility_per_bar: f64,
    /// Steps between applications.
    #[serde(default)]
    pub every: Option<u64>,
    /// "isotropic" or "anisotropic".
    #[serde(default)]
    pub coupling: Option<String>,
}

/// An output with a file and an interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileOutput {
    /// File name relative to the output directory.
    pub file: String,
    /// Interval in steps.
    pub every: u64,
}

/// `[output.thermo]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThermoOutput {
    /// File name relative to the output directory.
    pub file: String,
    /// Interval in steps.
    pub every: u64,
    /// Spec 0.1.1: also write the six components of the symmetrized pressure tensor in bar.
    /// Not serialized when false, so the restart fingerprint of older runs stays the same.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pressure_tensor: bool,
    /// Spec 0.1.3: also write the molecular pressure in bar. Not serialized when false, for the
    /// same reason.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pressure_molecular: bool,
}

/// `[output.trajectory]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryOutput {
    /// File name relative to the output directory.
    pub file: String,
    /// Interval in steps.
    pub every: u64,
    /// Also write velocities.
    #[serde(default)]
    pub velocities: bool,
    /// Also write forces.
    #[serde(default)]
    pub forces: bool,
    /// "float64" (default) or "float32".
    #[serde(default)]
    pub precision: Option<String>,
}

/// `[output]`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputSection {
    /// Directory relative to run.toml (default "out").
    #[serde(default)]
    pub directory: Option<String>,
    /// Trajectory output.
    #[serde(default)]
    pub trajectory: Option<TrajectoryOutput>,
    /// Thermo table output.
    #[serde(default)]
    pub thermo: Option<ThermoOutput>,
    /// Checkpoint output.
    #[serde(default)]
    pub checkpoint: Option<FileOutput>,
}

/// A parsed and validated `run.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunConfig {
    /// Spec version of the file.
    pub spec_version: String,
    /// Package directory relative to `run.toml`.
    pub system: String,
    /// Free text.
    #[serde(default)]
    pub title: Option<String>,
    /// `[run]`.
    pub run: RunSection,
    /// `[velocities]`.
    #[serde(default)]
    pub velocities: Option<VelocitiesSection>,
    /// `[momentum]`.
    #[serde(default)]
    pub momentum: Option<MomentumSection>,
    /// `[thermostat]`.
    #[serde(default)]
    pub thermostat: Option<ThermostatSection>,
    /// `[drude]` (spec 0.2.0).
    #[serde(default)]
    pub drude: Option<DrudeSection>,
    /// `[barostat]`.
    #[serde(default)]
    pub barostat: Option<BarostatSection>,
    /// `[[providers]]`, each passed to its provider as a table.
    pub providers: Vec<toml::Table>,
    /// `[output]`.
    #[serde(default)]
    pub output: Option<OutputSection>,
    /// Directory containing the run.toml (not part of the file).
    #[serde(skip)]
    pub base_dir: PathBuf,
}

fn bad_path(value: &str) -> bool {
    value.starts_with(['/', '~', '\\']) || value.chars().take(3).any(|c| c == ':')
}

fn schema(message: impl Into<String>, location: impl Into<String>) -> SpecError {
    SpecError::new(ErrorCode::Schema, message, location)
}

/// Read and validate a `run.toml`.
pub fn load_run_config(path: &Path) -> Result<RunConfig, SpecError> {
    let name = path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let text = std::fs::read_to_string(path)
        .map_err(|e| SpecError::new(ErrorCode::Toml, format!("{name} is missing ({e})"), &name))?;
    let table: toml::Table = text.parse().map_err(|e| {
        SpecError::new(
            ErrorCode::Toml,
            format!("{name} is not valid TOML ({e})"),
            &name,
        )
    })?;
    let version = table
        .get("spec_version")
        .and_then(toml::Value::as_str)
        .map(|s| serde_json::Value::String(s.into()));
    let minor = crate::package::check_spec_version(version.as_ref())?;
    let output = table.get("output").and_then(toml::Value::as_table);
    let mut paths: Vec<(String, Option<&str>)> = vec![(
        "system".into(),
        table.get("system").and_then(toml::Value::as_str),
    )];
    if let Some(out) = output {
        paths.push((
            "output.directory".into(),
            out.get("directory").and_then(toml::Value::as_str),
        ));
        for key in ["trajectory", "thermo", "checkpoint"] {
            let file = out
                .get(key)
                .and_then(toml::Value::as_table)
                .and_then(|t| t.get("file"))
                .and_then(toml::Value::as_str);
            paths.push((format!("output.{key}.file"), file));
        }
    }
    for (key, value) in paths {
        if let Some(v) = value
            && bad_path(v)
        {
            return Err(SpecError::new(
                ErrorCode::Path,
                format!("{key} = {v:?}: paths must be relative to the run.toml directory"),
                format!("/{}", key.replace('.', "/")),
            ));
        }
    }
    let mut config: RunConfig = toml::Value::Table(table)
        .try_into()
        .map_err(|e: toml::de::Error| schema(e.to_string(), &name))?;
    if config.drude.is_some() && minor < 2 {
        return Err(schema("[drude] needs spec_version 0.2", "/drude"));
    }
    check_ranges(&config)?;
    if let Some(d) = &config.drude
        && !d.fits(config.thermostat.as_ref())
    {
        return Err(SpecError::new(
            ErrorCode::Incompatible,
            "[drude] needs temperature_K and tau_ps with nose-hoover-chain, temperature_K and friction_per_ps with langevin, none of them without a thermostat; csvr is not supported",
            "/drude",
        ));
    }
    let langevin_thermostat = matches!(config.thermostat, Some(ThermostatSection::Langevin { .. }));
    if langevin_thermostat != (config.run.integrator == Integrator::LangevinBaoab) {
        return Err(SpecError::new(
            ErrorCode::Incompatible,
            "the langevin thermostat and the langevin-baoab integrator require each other",
            "/thermostat",
        ));
    }
    // The energy terms are written under these names: two providers with one name would share a
    // column, and the second one's values would be lost.
    let names: Vec<_> = config.providers.iter().map(provider_name).collect();
    for (k, name) in names.iter().enumerate() {
        if names[..k].contains(name) {
            return Err(SpecError::new(
                ErrorCode::Incompatible,
                format!("two providers are named {name:?}; give each its own name"),
                format!("/providers/{k}"),
            ));
        }
    }
    config.base_dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    Ok(config)
}

/// The name of a provider table: `name`, by default its `kind`.
pub fn provider_name(table: &toml::Table) -> &str {
    table
        .get("name")
        .or_else(|| table.get("kind"))
        .and_then(toml::Value::as_str)
        .unwrap_or_default()
}

/// x > 0 and finite: TOML has `inf` and `nan` as numbers, and no setting may be one.
fn finite_positive(x: f64) -> bool {
    positive(x) && x.is_finite()
}

fn check_ranges(c: &RunConfig) -> Result<(), SpecError> {
    if c.system.is_empty() {
        return Err(schema("system must not be empty", "/system"));
    }
    if !finite_positive(c.run.timestep_fs) {
        return Err(schema("timestep_fs must be > 0", "/run/timestep_fs"));
    }
    if c.velocities
        .as_ref()
        .is_some_and(|v| !(non_negative(v.temperature_k) && v.temperature_k.is_finite()))
    {
        return Err(schema("temperature_K must be >= 0", "/velocities"));
    }
    if let Some(t) = &c.thermostat {
        let ok = match t {
            ThermostatSection::Csvr {
                temperature_k,
                tau_ps,
            } => finite_positive(*temperature_k) && finite_positive(*tau_ps),
            ThermostatSection::NoseHooverChain {
                temperature_k,
                tau_ps,
                chain_length,
            } => {
                finite_positive(*temperature_k)
                    && finite_positive(*tau_ps)
                    && chain_length.is_none_or(|n| (1..=10).contains(&n))
            }
            ThermostatSection::Langevin {
                temperature_k,
                friction_per_ps,
            } => finite_positive(*temperature_k) && finite_positive(*friction_per_ps),
        };
        if !ok {
            return Err(schema("thermostat parameters out of range", "/thermostat"));
        }
    }
    if let Some(d) = &c.drude
        && ![
            d.temperature_k,
            d.tau_ps,
            d.friction_per_ps,
            d.max_distance_nm,
        ]
        .into_iter()
        .flatten()
        .all(finite_positive)
    {
        return Err(schema("[drude] values must be > 0", "/drude"));
    }
    if let Some(b) = &c.barostat {
        let ok = b.kind == "c-rescale"
            && b.pressure_bar.is_finite()
            && finite_positive(b.tau_ps)
            && finite_positive(b.compressibility_per_bar)
            && b.every.is_none_or(|e| e >= 1)
            && b.coupling
                .as_deref()
                .is_none_or(|k| ["isotropic", "anisotropic"].contains(&k));
        if !ok {
            return Err(schema("barostat parameters out of range", "/barostat"));
        }
    }
    if c.providers.is_empty() {
        return Err(schema(
            "at least one [[providers]] table is required",
            "/providers",
        ));
    }
    for (k, p) in c.providers.iter().enumerate() {
        let kind_ok = p
            .get("kind")
            .and_then(toml::Value::as_str)
            .is_some_and(|s| {
                s.chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
                    && s.chars()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
            });
        let name_ok = p.get("name").is_none_or(|n| {
            n.as_str().is_some_and(|s| {
                !s.is_empty()
                    && s.chars()
                        .all(|c| c.is_ascii_alphanumeric() || "_.-".contains(c))
            })
        });
        if !kind_ok || !name_ok {
            return Err(schema(
                "provider needs a kind like \"lennard-jones\" and an optional simple name",
                format!("/providers/{k}"),
            ));
        }
    }
    if let Some(out) = &c.output {
        let every_ok = out.trajectory.as_ref().is_none_or(|t| t.every >= 1)
            && out.thermo.as_ref().is_none_or(|t| t.every >= 1)
            && out.checkpoint.as_ref().is_none_or(|t| t.every >= 1);
        let precision_ok = out
            .trajectory
            .as_ref()
            .and_then(|t| t.precision.as_deref())
            .is_none_or(|p| ["float64", "float32"].contains(&p));
        if !every_ok || !precision_ok {
            return Err(schema(
                "output intervals must be >= 1 and precision float64|float32",
                "/output",
            ));
        }
    }
    Ok(())
}

impl RunConfig {
    /// The package directory.
    pub fn system_dir(&self) -> PathBuf {
        self.base_dir.join(&self.system)
    }

    /// The output directory.
    pub fn output_dir(&self) -> PathBuf {
        let dir = self
            .output
            .as_ref()
            .and_then(|o| o.directory.clone())
            .unwrap_or_else(|| "out".into());
        self.base_dir.join(dir)
    }

    /// Cross-checks with the package (E_INCOMPATIBLE).
    pub fn check_against_system(&self, system: &System) -> Result<(), SpecError> {
        if self.drude.is_some() != (system.n_drude() > 0) {
            return Err(SpecError::new(
                ErrorCode::Incompatible,
                "a [drude] table is required if and only if the package has Drude particles",
                "/drude",
            ));
        }
        if self.barostat.is_some() && !system.periodicity.iter().all(|&p| p) {
            return Err(SpecError::new(
                ErrorCode::Incompatible,
                "a barostat needs a fully periodic system",
                "/barostat",
            ));
        }
        let thermo = self.output.as_ref().and_then(|o| o.thermo.as_ref());
        if thermo.is_some_and(|t| t.pressure_molecular) && !system.periodicity.iter().all(|&p| p) {
            return Err(SpecError::new(
                ErrorCode::Incompatible,
                "the molecular pressure needs a fully periodic system",
                "/output/thermo/pressure_molecular",
            ));
        }
        if thermo.is_some_and(|t| t.pressure_tensor) && !system.periodicity.iter().all(|&p| p) {
            return Err(SpecError::new(
                ErrorCode::Incompatible,
                "the pressure tensor needs a fully periodic system",
                "/output/thermo/pressure_tensor",
            ));
        }
        if self.momentum.as_ref().is_some_and(|m| m.remove_angular) && system.is_periodic() {
            return Err(SpecError::new(
                ErrorCode::Incompatible,
                "remove_angular is not allowed for periodic systems",
                "/momentum/remove_angular",
            ));
        }
        Ok(())
    }

    /// SHA-256 (hex) of the resolved configuration without the run length: a restart may
    /// extend a run, but not change anything else.
    pub fn fingerprint(&self) -> String {
        use sha2::{Digest, Sha256};
        let mut copy = self.clone();
        copy.run.steps = 0;
        Sha256::digest(copy.resolved_toml().as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    /// The fully resolved configuration as TOML, for provenance.
    pub fn resolved_toml(&self) -> String {
        toml::to_string(self)
            .unwrap_or_else(|e| format!("# could not serialize the configuration: {e}\n"))
    }
}

/// Machine-specific settings (spec/run-config.md §4); never part of packages or run.toml.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MachineProfile {
    /// Spec version of the file.
    #[serde(default)]
    pub spec_version: Option<String>,
    /// Threads to use (default: all logical cores).
    #[serde(default)]
    pub threads: Option<usize>,
    /// Scratch directory for external programs.
    #[serde(default)]
    pub scratch_dir: Option<PathBuf>,
    /// Author name written to H5MD files (default "anonymous").
    #[serde(default)]
    pub author_name: Option<String>,
    /// Absolute paths of external programs by name.
    #[serde(default)]
    pub executables: BTreeMap<String, PathBuf>,
    /// The simulation backend (E3.7, ADR 0010): the reference CPU engine by default.
    #[serde(default)]
    pub backend: Option<BackendSection>,
}

/// `[backend]` of the machine profile: which hardware runs `ucmd run` (E3.7, ADR 0010).
///
/// `kind = "reference"` (default) is the engine itself. `kind = "openmm"` hands the run to the
/// external program `[executables] ucmd-openmm` (the OpenMM bridge) after a conformance single
/// point; `platform`, `precision`, `device` and the Drude keys are passed to it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BackendSection {
    /// "reference" or "openmm".
    pub kind: String,
    /// OpenMM platform, e.g. "OpenCL" (default), "CPU", "Reference".
    #[serde(default)]
    pub platform: Option<String>,
    /// "double" (default), "mixed" or "single".
    #[serde(default)]
    pub precision: Option<String>,
    /// Device index on the platform, e.g. "0".
    #[serde(default)]
    pub device: Option<String>,
    /// How the OpenMM backend moves Drude particles: "extended" (its default: Drude particles
    /// with mass and their own thermostat) or "scf" (Born–Oppenheimer: relaxed before every
    /// force kick; one non-periodic molecule, the gas phase of ΔH_vap). Not in the spec: the
    /// interim place of the `[drude]` key proposed in umbrella ADR 0032 (draft). Passed on as
    /// `--drude-dynamics` only when set.
    #[serde(default)]
    pub drude_dynamics: Option<String>,
    /// With `drude_dynamics = "scf"`: the norm of the forces on all Drude particles (kJ/mol/nm)
    /// below which a relaxation has converged. Without it the bridge's default applies (proposed,
    /// pending the author). Passed on as `--drude-scf-tolerance`.
    #[serde(default)]
    pub drude_scf_tolerance_kjmol_nm: Option<f64>,
}

impl MachineProfile {
    /// Load from `$UCMD_MACHINE_PROFILE`, `$XDG_CONFIG_HOME/ucmd/machine.toml` or
    /// `~/.config/ucmd/machine.toml`; defaults if none exists. A profile named by the variable must
    /// exist ([`Self::load_from`]).
    pub fn load() -> Result<Self, SpecError> {
        Self::load_from(
            std::env::var_os("UCMD_MACHINE_PROFILE").map(PathBuf::from),
            std::env::var_os("XDG_CONFIG_HOME").map(|d| PathBuf::from(d).join("ucmd/machine.toml")),
            std::env::var_os("HOME").map(|d| PathBuf::from(d).join(".config/ucmd/machine.toml")),
        )
    }

    /// The search of [`Self::load`]. `named` (the variable; empty counts as unset) must be a readable
    /// profile: skipping it would run another backend than the one asked for (invariant 7). `xdg` and
    /// `home` are optional; without any file the defaults apply.
    pub fn load_from(
        named: Option<PathBuf>,
        xdg: Option<PathBuf>,
        home: Option<PathBuf>,
    ) -> Result<Self, SpecError> {
        if let Some(path) = named.filter(|p| !p.as_os_str().is_empty()) {
            return Self::from_file(&path);
        }
        match [xdg, home].into_iter().flatten().find(|p| p.is_file()) {
            Some(path) => Self::from_file(&path),
            None => Ok(Self::default()),
        }
    }

    /// Load from a given file.
    pub fn from_file(path: &Path) -> Result<Self, SpecError> {
        let location = path.display().to_string();
        let text = std::fs::read_to_string(path)
            .map_err(|e| SpecError::new(ErrorCode::Toml, e.to_string(), &location))?;
        let profile: Self = toml::from_str(&text)
            .map_err(|e| SpecError::new(ErrorCode::Schema, e.to_string(), &location))?;
        if let Some(b) = &profile.backend {
            let ok = ["reference", "openmm"].contains(&b.kind.as_str())
                && b.precision
                    .as_deref()
                    .is_none_or(|p| ["double", "mixed", "single"].contains(&p));
            if !ok {
                return Err(SpecError::new(
                    ErrorCode::Schema,
                    "backend: kind must be \"reference\" or \"openmm\", precision \"double\", \"mixed\" or \"single\"",
                    &location,
                ));
            }
        }
        if let Some(b) = &profile.backend {
            check_drude_dynamics(b, &location)?;
        }
        if let Some((name, exe)) = profile.executables.iter().find(|(_, p)| !p.is_absolute()) {
            return Err(SpecError::new(
                ErrorCode::Path,
                format!(
                    "executable {name} must be an absolute path, got {}",
                    exe.display()
                ),
                &location,
            ));
        }
        Ok(profile)
    }
}

/// The Drude keys of `[backend]`: only for the OpenMM backend (the reference backend runs no
/// Drude dynamics, and a key it would ignore must not pass silently, invariant 7), a known mode,
/// and a tolerance only with "scf", finite and positive.
fn check_drude_dynamics(b: &BackendSection, location: &str) -> Result<(), SpecError> {
    if b.drude_dynamics.is_none() && b.drude_scf_tolerance_kjmol_nm.is_none() {
        return Ok(());
    }
    let mode = b.drude_dynamics.as_deref();
    let ok = b.kind == "openmm"
        && mode.is_none_or(|m| ["extended", "scf"].contains(&m))
        && b.drude_scf_tolerance_kjmol_nm
            .is_none_or(|t| mode == Some("scf") && finite_positive(t));
    if ok {
        return Ok(());
    }
    Err(SpecError::new(
        ErrorCode::Schema,
        "backend: drude_dynamics (\"extended\" or \"scf\") and drude_scf_tolerance_kjmol_nm (> 0, with \"scf\") are keys of kind = \"openmm\"",
        location,
    ))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::{FileOutput, MachineProfile, ThermoOutput};
    use std::path::PathBuf;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ucmd-io-profile-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    const GPU: &str = "[backend]\nkind = \"openmm\"\nplatform = \"HIP\"\nprecision = \"mixed\"\n";

    /// Invariant 7: a profile named by `$UCMD_MACHINE_PROFILE` that does not exist is an error. Before, the search
    /// skipped it and fell back to the per-user profile, so a mistyped path ran a GPU job on the CPU reference backend
    /// without a word (found in V-3, 2026-11-28).
    #[test]
    fn a_named_profile_that_does_not_exist_is_an_error() {
        let d = scratch("missing");
        let home = d.join("home.toml");
        std::fs::write(&home, "").unwrap();
        let err =
            MachineProfile::load_from(Some(d.join("typo.toml")), None, Some(home)).unwrap_err();
        assert!(err.to_string().contains("typo.toml"), "{err}");
    }

    #[test]
    fn a_named_profile_wins_and_the_per_user_files_are_optional() {
        let d = scratch("search");
        let named = d.join("gpu.toml");
        std::fs::write(&named, GPU).unwrap();
        let home = d.join("home.toml");
        std::fs::write(&home, "").unwrap();
        let p =
            MachineProfile::load_from(Some(named), Some(d.join("nope.toml")), Some(home.clone()))
                .unwrap();
        assert_eq!(p.backend.unwrap().kind, "openmm");
        // an empty variable counts as unset; a missing XDG file is skipped
        let p =
            MachineProfile::load_from(Some(PathBuf::new()), Some(d.join("nope.toml")), Some(home))
                .unwrap();
        assert!(p.backend.is_none());
        let p = MachineProfile::load_from(None, None, Some(d.join("nope.toml"))).unwrap();
        assert!(p.backend.is_none());
    }

    /// The Drude keys of `[backend]` (umbrella ADR 0032 draft): read when they make sense,
    /// refused otherwise; a profile without them reads as before.
    #[test]
    fn the_drude_keys_of_the_backend_are_checked() {
        let d = scratch("drude");
        let read = |text: &str| {
            let path = d.join("p.toml");
            std::fs::write(&path, text).unwrap();
            MachineProfile::from_file(&path)
        };
        let openmm = "[backend]\nkind = \"openmm\"\n";
        let b = read(openmm).unwrap().backend.unwrap();
        assert_eq!(b.drude_dynamics, None);
        assert_eq!(b.drude_scf_tolerance_kjmol_nm, None);
        let text =
            format!("{openmm}drude_dynamics = \"scf\"\ndrude_scf_tolerance_kjmol_nm = 1e-5\n");
        let b = read(&text).unwrap().backend.unwrap();
        assert_eq!(b.drude_dynamics.as_deref(), Some("scf"));
        assert_eq!(b.drude_scf_tolerance_kjmol_nm, Some(1e-5));
        assert!(read(&format!("{openmm}drude_dynamics = \"extended\"\n")).is_ok());
        for wrong in [
            format!("{openmm}drude_dynamics = \"bo\"\n"),
            format!("{openmm}drude_scf_tolerance_kjmol_nm = 1e-3\n"),
            format!("{openmm}drude_dynamics = \"extended\"\ndrude_scf_tolerance_kjmol_nm = 1e-3\n"),
            format!("{openmm}drude_dynamics = \"scf\"\ndrude_scf_tolerance_kjmol_nm = nan\n"),
            format!("{openmm}drude_dynamics = \"scf\"\ndrude_scf_tolerance_kjmol_nm = 0.0\n"),
            "[backend]\nkind = \"reference\"\ndrude_dynamics = \"scf\"\n".to_string(),
        ] {
            let err = read(&wrong).unwrap_err();
            assert!(err.to_string().contains("drude_dynamics"), "{wrong}: {err}");
        }
    }

    /// Spec 0.1.1 added `pressure_tensor` to `[output.thermo]`, 0.1.3 `pressure_molecular`. Without them the resolved
    /// configuration must serialize exactly as before, or the restart fingerprint of every run
    /// started before the change would differ and its restart would be refused.
    #[test]
    fn thermo_without_the_optional_columns_serializes_as_before() {
        let old = FileOutput {
            file: "thermo.tsv".into(),
            every: 10,
        };
        let new = ThermoOutput {
            file: "thermo.tsv".into(),
            every: 10,
            pressure_tensor: false,
            pressure_molecular: false,
        };
        assert_eq!(
            toml::to_string(&old).unwrap(),
            toml::to_string(&new).unwrap()
        );
        let with = ThermoOutput {
            pressure_tensor: true,
            pressure_molecular: true,
            ..new
        };
        let text = toml::to_string(&with).unwrap();
        assert!(text.contains("pressure_tensor = true"));
        assert!(text.contains("pressure_molecular = true"));
    }
}
