//! The provider registry: the only place that knows the concrete force providers
//! (PLAN.md §2.7, CLAUDE.md invariant 1).

use anyhow::{Context, Result, bail};
use ucmd_core::{State, Vec3};
use ucmd_force::{Composite, ForceProvider};
use ucmd_io::RunConfig;
use ucmd_providers_classical::{
    Bonded, ForceField, HarmonicTether, LennardJones, LennardJonesConfig, Nonbonded,
    NonbondedConfig,
};
use ucmd_providers_ff::{UcmdFf, UcmdFfConfig};
use ucmd_providers_ipi::{IpiProvider, IpiProviderConfig};

/// The provider kinds this build knows.
pub const KINDS: [&str; 7] = [
    "bonded",
    "force-field",
    "harmonic-tether",
    "i-pi",
    "lennard-jones",
    "nonbonded",
    "ucmd-ff",
];

/// Build one provider from its `[[providers]]` table.
///
/// `initial` is the package's start state. It is the same for a run and every restart of it, so
/// what providers take from it (tether anchors, the cell of the automatic PME grid) is too
/// (invariant 8).
pub fn make_provider(table: &toml::Table, initial: &State) -> Result<Box<dyn ForceProvider>> {
    let kind = table
        .get("kind")
        .and_then(toml::Value::as_str)
        .unwrap_or_default();
    let mut keys = table.clone();
    keys.remove("kind");
    keys.remove("name");
    let value = toml::Value::Table(keys);
    match kind {
        "force-field" | "nonbonded" => {
            let config: NonbondedConfig = value
                .try_into()
                .with_context(|| format!("[[providers]] kind = \"{kind}\""))?;
            let grid_cell = initial.cell.clone();
            Ok(if kind == "force-field" {
                Box::new(ForceField::new(kind, config).with_grid_cell(grid_cell))
            } else {
                Box::new(Nonbonded::new(kind, config).with_grid_cell(grid_cell))
            })
        }
        "ucmd-ff" => {
            let config: UcmdFfConfig = value
                .try_into()
                .context("[[providers]] kind = \"ucmd-ff\"")?;
            Ok(Box::new(UcmdFf::new(kind, config)))
        }
        "bonded" => {
            if value.as_table().is_some_and(|t| !t.is_empty()) {
                bail!("[[providers]] kind = \"bonded\" takes no keys besides kind and name");
            }
            Ok(Box::new(Bonded::new(kind)))
        }
        "lennard-jones" => {
            let config: LennardJonesConfig = value
                .try_into()
                .context("[[providers]] kind = \"lennard-jones\"")?;
            Ok(Box::new(LennardJones::new(config)))
        }
        "i-pi" | "ipi" | "ipi-socket" => {
            let config: IpiProviderConfig =
                value.try_into().context("[[providers]] kind = \"i-pi\"")?;
            Ok(Box::new(IpiProvider::new(config)))
        }
        "harmonic-tether" => {
            #[derive(serde::Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Tether {
                k_kjmol_nm2: f64,
                #[serde(default)]
                anchor: Option<String>,
            }
            let t: Tether = value
                .try_into()
                .context("[[providers]] kind = \"harmonic-tether\"")?;
            let anchors = match t.anchor.as_deref().unwrap_or("origin") {
                "origin" => vec![Vec3::ZERO; initial.n_atoms()],
                "initial" => initial.positions.clone(),
                other => bail!(
                    "harmonic-tether: anchor must be \"origin\" or \"initial\", got {other:?}"
                ),
            };
            Ok(Box::new(HarmonicTether::new(t.k_kjmol_nm2, anchors)))
        }
        other => bail!(
            "unknown provider kind {other:?}; this build knows {}",
            KINDS.join(", ")
        ),
    }
}

/// All providers of a run: a single provider as is, several as a composite. `initial` is the
/// package's start state, as in [`make_provider`].
pub fn make_providers(config: &RunConfig, initial: &State) -> Result<Box<dyn ForceProvider>> {
    if config.providers.len() == 1 {
        return make_provider(&config.providers[0], initial);
    }
    let mut composite = Composite::new("providers");
    for table in &config.providers {
        let kind = table
            .get("kind")
            .and_then(toml::Value::as_str)
            .unwrap_or_default();
        let name = table
            .get("name")
            .and_then(toml::Value::as_str)
            .unwrap_or(kind)
            .to_string();
        composite.push(name, make_provider(table, initial)?);
    }
    Ok(Box::new(composite))
}
