//! Drude oscillators: spring, Thole screening and Tang–Toennies damping (spec 0.2.0 proposal,
//! system-package.md §5.4; the form of OPLS&Pol, Wang & Wu, npj Comput. Mater. 12, 248 (2026),
//! SI Eqs. 9–24).
//!
//! **Particles.** A package's Drude particles follow its atoms (the extended order of the spec):
//! particle i < N is atom i (the core), particle N + k is the Drude particle of the k-th
//! polarizable atom. The core carries q′ − q_DP, the Drude particle q_DP. [`crate::nonbonded`]
//! computes the *plain* Coulomb energy of all these charges with its usual method (direct, Ewald
//! or PME); a Drude particle inherits its atom's exclusions and 1-4 scaling, and a core and its
//! own Drude particle are excluded. This module adds, per pair of particles of two *different
//! polarizable* atoms closer than `thole_cutoff_nm`:
//!
//! - **Thole** (SI Eqs. 15, 16): k_e δ_a δ_b (S(r) − w)/r with the dipole charges δ (−q_DP on the
//!   core, +q_DP on the Drude particle), S(r) = 1 − (1 + s r/2) e^{−s r},
//!   s = ½(a_a + a_b)/(α_a α_b)^{1/6}. w is the Coulomb weight of the atom pair (0, the 1-4 scale
//!   or 1), so the dipole–dipole part of *every* pair, excluded or not, becomes k_e δδ S(r)/r.
//! - **Tang–Toennies** (SI Eq. 17), when at least one of the two atoms is of a damped type:
//!   k_e w (q′_a δ_b + δ_a q′_b)(f(r) − 1)/r, f(r) = 1 − c e^{−b r} Σ_{n≤N} (b r)ⁿ/n!, where a
//!   Drude particle has q′ = 0.
//!
//! and the springs ½ k_D d². Both corrections are written without the difference S − w of nearly
//! equal numbers, so they lose no digits where they are small.

use crate::neighbor::NeighborList;
use crate::topology::PairTopology;
use ucmd_core::units::COULOMB_KJMOL_NM_E2;
use ucmd_core::{Cell, Mat3, System, Vec3};
use ucmd_force::{ForceError, outer};

/// Names of the energy terms, in the order of [`DrudeTerms::evaluate`].
pub const TERMS: [&str; 3] = ["drude_spring", "thole", "tang_toennies"];

/// Thole's screening function S(r) = 1 − (1 + s r/2) e^{−s r} (dimensionless); r in nm, s in nm⁻¹.
pub fn thole_screening(r_nm: f64, s_per_nm: f64) -> f64 {
    let x = s_per_nm * r_nm;
    1.0 - (1.0 + 0.5 * x) * libm::exp(-x)
}

/// Tang–Toennies damping f(r) = 1 − c e^{−b r} Σ_{n=0}^{order} (b r)ⁿ/n! (dimensionless); r in
/// nm, b in nm⁻¹.
pub fn tang_toennies(r_nm: f64, b_per_nm: f64, c: f64, order: u32) -> f64 {
    let x = b_per_nm * r_nm;
    1.0 - c * libm::exp(-x) * tt_sum(x, order).0
}

/// Σ_{n=0}^{order} xⁿ/n! and its last term.
fn tt_sum(x: f64, order: u32) -> (f64, f64) {
    let (mut term, mut sum) = (1.0, 1.0);
    for n in 1..=order {
        term *= x / f64::from(n);
        sum += term;
    }
    (sum, term)
}

/// The expansion of a system's atoms into cores and Drude particles.
pub(crate) struct Particles {
    /// Charge per particle in e: q′ (− q_DP) on the atoms, q_DP on the Drude particles.
    pub charges: Vec<f64>,
    /// Exclusions and 1-4 pairs of the particles, each core with its own Drude particle excluded.
    pub topology: PairTopology,
}

impl Particles {
    /// The particles of `system` (a plain copy of the atoms without Drude particles).
    pub fn new(system: &System, atom_charges: &[f64]) -> Self {
        let mut charges = atom_charges.to_vec();
        let mut drude_of = vec![None; system.n_atoms()];
        for (k, site) in system.drude_sites().iter().enumerate() {
            charges[site.atom] -= site.params.charge_e;
            drude_of[site.atom] = Some(system.n_atoms() + k);
        }
        charges.extend(system.drude_sites().iter().map(|s| s.params.charge_e));
        let atoms = PairTopology::new(system);
        let topology = if system.n_drude() == 0 {
            atoms
        } else {
            atoms.with_drude_particles(&drude_of, system.n_particles())
        };
        Self { charges, topology }
    }
}

/// What the pair terms need of one particle of a polarizable atom.
#[derive(Debug, Clone, Copy)]
struct Site {
    particle: usize,
    atom: usize,
    /// Dipole charge δ in e: −q_DP on the core, q_DP on the Drude particle.
    dipole: f64,
    /// Permanent charge q′ in e on the core, 0 on the Drude particle.
    permanent: f64,
    /// α^{1/6} in nm^{1/2}.
    alpha_sixth: f64,
    thole_a: f64,
    damped: bool,
}

#[derive(Debug, Clone, Copy)]
struct Damping {
    b: f64,
    c: f64,
    order: u32,
}

/// Energies of the Drude terms in kJ/mol.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct DrudeEnergy {
    pub spring: f64,
    pub thole: f64,
    pub tang_toennies: f64,
}

impl DrudeEnergy {
    /// In the order of [`TERMS`].
    pub fn terms(&self) -> [f64; 3] {
        [self.spring, self.thole, self.tang_toennies]
    }
}

/// One pair term: Thole and Tang–Toennies energy, and the force factor −(dE/dr)/r.
struct PairTerm {
    thole: f64,
    tt: f64,
    f_over_r: f64,
}

/// Springs, Thole screening and Tang–Toennies damping of a system with Drude particles.
pub(crate) struct DrudeTerms {
    /// (core, Drude particle, k in kJ mol⁻¹ nm⁻²).
    springs: Vec<(usize, usize, f64)>,
    /// Cores and Drude particles of the polarizable atoms; `list` runs over this array.
    sites: Vec<Site>,
    /// Excluded and 1-4 pairs of sites of different atoms, with their Coulomb weight.
    special: Vec<(usize, usize, f64)>,
    damping: Option<Damping>,
    cutoff: f64,
    skin: f64,
    list: NeighborList,
    scratch: Vec<Vec3>,
}

impl DrudeTerms {
    /// The Drude terms of `system`, or `None` without Drude particles. `particles` is its
    /// particle topology.
    pub fn new(
        system: &System,
        topology: &PairTopology,
        skin_nm: f64,
    ) -> Result<Option<Self>, ForceError> {
        if system.n_drude() == 0 {
            return Ok(None);
        }
        let missing = |what: &str| ForceError::InvalidInput(format!("Drude particles need {what}"));
        let ff = system
            .forcefield
            .as_ref()
            .ok_or_else(|| missing("a parameterized package"))?;
        let settings = ff
            .drude
            .as_ref()
            .ok_or_else(|| missing("forcefield.drude"))?;
        let charges = system.charges().ok_or_else(|| missing("charges"))?;
        let types = system.atom_types().ok_or_else(|| missing("atom types"))?;
        let n_atoms = system.n_atoms();
        let mut site_of = vec![usize::MAX; system.n_particles()];
        let (mut sites, mut springs) = (Vec::new(), Vec::new());
        for (k, d) in system.drude_sites().iter().enumerate() {
            let p = d.params;
            let core = Site {
                particle: d.atom,
                atom: d.atom,
                dipole: -p.charge_e,
                permanent: charges[d.atom],
                alpha_sixth: libm::cbrt(p.alpha_nm3().sqrt()),
                thole_a: p.thole_a,
                damped: settings
                    .damping
                    .iter()
                    .any(|t| t.core_types.contains(&types[d.atom])),
            };
            let drude = Site {
                particle: n_atoms + k,
                dipole: p.charge_e,
                permanent: 0.0,
                ..core
            };
            for site in [core, drude] {
                site_of[site.particle] = sites.len();
                sites.push(site);
            }
            springs.push((d.atom, n_atoms + k, p.k_kjmol_nm2));
        }
        let mut special = Vec::new();
        for (pairs, weight) in [
            (&topology.excluded, 0.0),
            (&topology.pairs14, ff.scale_14_coulomb),
        ] {
            for &[a, b] in pairs {
                let (a, b) = (site_of[a as usize], site_of[b as usize]);
                if a != usize::MAX && b != usize::MAX && sites[a].atom != sites[b].atom {
                    special.push((a, b, weight));
                }
            }
        }
        Ok(Some(Self {
            springs,
            sites,
            special,
            // all entries carry the same parameters (checked by ucmd-core)
            damping: settings.damping.first().map(|t| Damping {
                b: t.b_per_nm,
                c: t.c,
                order: t.order,
            }),
            cutoff: settings.thole_cutoff_nm,
            skin: skin_nm,
            list: NeighborList::new(settings.thole_cutoff_nm, skin_nm),
            scratch: Vec::new(),
        }))
    }

    /// Thole and Tang–Toennies terms of two sites at distance r, with Coulomb weight w.
    fn pair(&self, a: &Site, b: &Site, w: f64, r: f64) -> PairTerm {
        let r2 = r * r;
        // k_e δδ (S − w)/r = k_e δδ [(1 − w) − (1 + x/2) e^{−x}]/r, x = s r; derivative
        // k_e δδ [−(1 − w) + (1 + x + x²/2) e^{−x}]/r²
        let s = 0.5 * (a.thole_a + b.thole_a) / (a.alpha_sixth * b.alpha_sixth);
        let x = s * r;
        let ex = libm::exp(-x);
        let dd = COULOMB_KJMOL_NM_E2 * a.dipole * b.dipole;
        let thole = dd * ((1.0 - w) - (1.0 + 0.5 * x) * ex) / r;
        let mut de_dr = dd * (-(1.0 - w) + (1.0 + x + 0.5 * x * x) * ex) / r2;
        let mut tt = 0.0;
        if let Some(d) = self.damping
            && (a.damped || b.damped)
        {
            // −k_e w qδ c e^{−y} P(y)/r, y = b r; since d(e^{−y}P)/dr = −b e^{−y} y^N/N!, the
            // derivative is k_e w qδ c e^{−y} [P + y·y^N/N!]/r²
            let cross = COULOMB_KJMOL_NM_E2 * w * (a.permanent * b.dipole + a.dipole * b.permanent);
            let y = d.b * r;
            let (sum, last) = tt_sum(y, d.order);
            let scale = cross * d.c * libm::exp(-y);
            tt = -scale * sum / r;
            de_dr += scale * (sum + y * last) / r2;
        }
        PairTerm {
            thole,
            tt,
            f_over_r: -de_dr / r,
        }
    }

    /// Add the forces (kJ mol⁻¹ nm⁻¹) and the virial (kJ/mol) of the Drude terms; returns their
    /// energies. `positions` are all particles (nm, extended order), `topology` the particles'.
    pub fn evaluate(
        &mut self,
        positions: &[Vec3],
        cell: Option<&Cell>,
        topology: &PairTopology,
        forces: &mut [Vec3],
        virial: &mut Mat3,
    ) -> Result<DrudeEnergy, ForceError> {
        if let Some(c) = cell
            && self.cutoff + self.skin > c.max_minimum_image_distance()
        {
            return Err(ForceError::InvalidInput(format!(
                "thole_cutoff_nm + skin ({} nm) exceeds half the smallest cell height ({} nm)",
                self.cutoff + self.skin,
                c.max_minimum_image_distance()
            )));
        }
        let mut energy = DrudeEnergy::default();
        // a core and its Drude particle are neighbours in unwrapped space: no minimum image
        for &(core, drude, k) in &self.springs {
            let d = positions[core] - positions[drude];
            if cell.is_some_and(|c| d.length() > c.max_minimum_image_distance()) {
                return Err(ForceError::InvalidInput(format!(
                    "the Drude particle of atom {core} is {} nm from its core: positions must be unwrapped, next to each other",
                    d.length()
                )));
            }
            energy.spring += 0.5 * k * d.length_squared();
            let f = d * -k;
            forces[core] += f;
            forces[drude] -= f;
            *virial += outer(d, f);
        }
        self.scratch.clear();
        self.scratch
            .extend(self.sites.iter().map(|s| positions[s.particle]));
        self.list.update(&self.scratch, cell);
        let rc2 = self.cutoff * self.cutoff;
        let mut add = |a: &Site, b: &Site, w: f64, d: Vec3| {
            let r2 = d.length_squared();
            if r2 >= rc2 {
                return;
            }
            let t = self.pair(a, b, w, r2.sqrt());
            energy.thole += t.thole;
            energy.tang_toennies += t.tt;
            let f = d * t.f_over_r;
            forces[a.particle] += f;
            forces[b.particle] -= f;
            *virial += outer(d, f);
        };
        for (i, a) in self.sites.iter().enumerate() {
            for &j in self.list.neighbors(i) {
                let b = &self.sites[j as usize];
                if topology.skips(a.particle, b.particle) {
                    continue; // own pair, or a special pair (below)
                }
                let mut d = positions[a.particle] - positions[b.particle];
                if let Some(c) = cell {
                    d = c.minimum_image(d);
                }
                add(a, b, 1.0, d);
            }
        }
        // pairs within a molecule: molecules are whole, as in the 1-4 loop of `nonbonded`
        for &(i, j, w) in &self.special {
            let (a, b) = (&self.sites[i], &self.sites[j]);
            add(a, b, w, positions[a.particle] - positions[b.particle]);
        }
        Ok(energy)
    }
}
