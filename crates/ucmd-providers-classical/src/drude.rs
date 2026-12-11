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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forcefield::ForceField as FfProvider;
    use crate::nonbonded::{CoulombMethod, Nonbonded, NonbondedConfig};
    use crate::test_util::Rng;
    use ucmd_core::{
        AtomTemplate, AtomType, Bond, BondForm, CombinationRule, DrudeParams, DrudeSettings,
        ForceField, MoleculeType, PairOverride, SpeciesEpsilonScale, TangToennies, TholeScreening,
    };
    use ucmd_force::testkit::{
        FdOptions, determinism_check, energy_terms_check, evaluate_all, fd_force_check,
        fd_virial_check, momentum_check,
    };
    use ucmd_force::{Capabilities, EvalRequest, ForceProvider, ForceResult};

    // OPLS&Pol, SI Note 2: U = K_D d² with K_D = 500 kcal mol⁻¹ Å⁻², so k = 2 K_D in ½ k d².
    const K: f64 = 2.0 * 500.0 * 4.184 * 100.0;
    const A: f64 = 2.6;
    const B: f64 = 45.0;
    const C: f64 = 1.0;
    const ORDER: u32 = 4;

    fn drude(q: f64) -> Option<DrudeParams> {
        Some(DrudeParams {
            charge_e: q,
            k_kjmol_nm2: K,
            mass_amu: 0.4,
            thole_a: A,
        })
    }

    fn atom(q: f64, atom_type: usize, drude: Option<DrudeParams>) -> AtomTemplate {
        AtomTemplate {
            name: "X".into(),
            element: 0,
            mass_amu: 12.0,
            charge_e: Some(q),
            atom_type: Some(atom_type),
            drude,
        }
    }

    fn molecule(name: &str, atoms: Vec<AtomTemplate>, bonds: &[[usize; 2]]) -> MoleculeType {
        MoleculeType {
            name: name.into(),
            formal_charge_e: 0,
            atoms,
            bonds: bonds
                .iter()
                .map(|&atoms| Bond {
                    atoms,
                    form: Some(BondForm::Harmonic {
                        r0_nm: 0.15,
                        k_kjmol_nm2: 2.0e5,
                    }),
                })
                .collect(),
            angles: vec![],
            dihedrals: vec![],
            impropers: vec![],
            constraints: vec![],
        }
    }

    /// Test numbers, not a force field: types 0 and 1 for molecules, 2 the damped cation.
    fn force_field() -> ForceField {
        let t = |name: &str, sigma_nm, epsilon_kjmol| AtomType {
            name: name.into(),
            sigma_nm,
            epsilon_kjmol,
        };
        ForceField {
            name: "test".into(),
            combination_rule: CombinationRule::Geometric,
            scale_14_lj: 0.5,
            scale_14_coulomb: 0.5,
            atom_types: vec![t("a", 0.33, 0.4), t("h", 0.25, 0.12), t("li", 0.15, 0.69)],
            pair_overrides: vec![],
            drude: Some(DrudeSettings {
                thole_screening: TholeScreening::AllDrudePairs,
                thole_cutoff_nm: 1.2,
                damping: vec![TangToennies {
                    core_types: vec![2],
                    b_per_nm: B,
                    c: C,
                    order: ORDER,
                }],
            }),
            lj_species_scale: vec![
                SpeciesEpsilonScale {
                    molecule_types: [0, 0],
                    epsilon_scale: 0.7,
                },
                SpeciesEpsilonScale {
                    molecule_types: [2, 0],
                    epsilon_scale: 0.4,
                },
            ],
        }
    }

    /// Type 0: a five-atom chain, four polarizable atoms and one that is not, with excluded and
    /// 1-4 pairs; type 1: a polarizable, damped cation; type 2: a polarizable anion.
    fn types() -> Vec<MoleculeType> {
        vec![
            molecule(
                "chain",
                vec![
                    atom(0.35, 0, drude(-1.5)),
                    atom(-0.55, 0, drude(-1.3)),
                    atom(0.2, 0, drude(-1.735)),
                    atom(-0.15, 0, drude(-1.1)),
                    atom(0.15, 1, None),
                ],
                &[[0, 1], [1, 2], [2, 3], [3, 4]],
            ),
            molecule("cation", vec![atom(1.0, 2, drude(-0.24))], &[]),
            molecule("anion", vec![atom(-1.0, 0, drude(-1.6))], &[]),
        ]
    }

    fn system(counts: [usize; 3], periodic: bool, ff: ForceField) -> System {
        let components: Vec<_> = counts.into_iter().enumerate().collect();
        System::new("drude", types(), &components, Some(ff), [periodic; 3]).unwrap()
    }

    /// Molecules on a grid, the Drude particles up to 0.01 nm from their cores.
    fn positions(system: &System, seed: u64) -> Vec<Vec3> {
        let mut rng = Rng(seed | 1);
        let mut jitter = |scale: f64| {
            (Vec3::new(rng.uniform(), rng.uniform(), rng.uniform()) - Vec3::splat(0.5)) * scale
        };
        let mut x = Vec::new();
        for (k, instance) in system.instances.iter().enumerate() {
            let origin = Vec3::new(
                0.3 + 0.75 * (k % 3) as f64,
                0.3 + 0.45 * (k / 3 % 3) as f64,
                0.3 + 0.45 * (k / 9) as f64,
            );
            let n = system.molecule_types[instance.molecule_type].atoms.len();
            for a in 0..n {
                let up = if a % 2 == 0 { 0.04 } else { -0.04 };
                x.push(origin + Vec3::new(0.125 * a as f64, up, 0.03 * a as f64) + jitter(0.04));
            }
        }
        // the cations 0.2 nm below an atom of a chain: inside the range of the damping
        let cations = system.instances.iter().filter(|i| i.molecule_type == 1);
        for (k, cation) in cations.enumerate() {
            x[cation.first_atom] = x[5 * k + 1] + Vec3::new(0.02, 0.01, -0.2);
        }
        for d in system.drude_sites() {
            x.push(x[d.atom] + jitter(0.02));
        }
        x
    }

    fn cell() -> Cell {
        Cell::new(
            [[3.2, 0.0, 0.0], [0.3, 3.1, 0.0], [-0.2, 0.4, 3.15]],
            [true; 3],
        )
        .unwrap()
    }

    fn nonbonded(system: &System, config: NonbondedConfig) -> Nonbonded {
        let mut p = Nonbonded::new("nonbonded", config);
        p.initialize(system).unwrap();
        p
    }

    fn pme() -> NonbondedConfig {
        NonbondedConfig {
            cutoff_nm: Some(1.1),
            coulomb: Some(CoulombMethod::Pme),
            pme_grid: Some([30, 30, 30]),
            ..NonbondedConfig::default()
        }
    }

    fn term(out: &ForceResult, name: &str) -> f64 {
        out.energy_terms
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("no term {name}"))
            .1
    }

    fn close(got: f64, expected: f64, tolerance: f64) {
        assert!(
            (got - expected).abs() <= tolerance * expected.abs(),
            "{got:.15e} vs {expected:.15e}"
        );
    }

    // --- closed forms -------------------------------------------------------------------------

    #[test]
    fn damping_functions_have_their_known_values() {
        // S(x = 2) = 1 − 2 e⁻²; f_TT(y = 1, N = 4) = 1 − (65/24)/e; both → 0 at r = 0
        close(
            thole_screening(0.1, 20.0),
            1.0 - 2.0 * (-2.0f64).exp(),
            1e-15,
        );
        close(
            tang_toennies(1.0 / 45.0, 45.0, 1.0, 4),
            1.0 - 65.0 / 24.0 * (-1.0f64).exp(),
            1e-12,
        );
        assert_eq!(thole_screening(0.0, 20.0), 0.0);
        assert_eq!(tang_toennies(0.0, 45.0, 1.0, 4), 0.0);
    }

    /// Two polarizable ions, no LJ: the energy written out, SI Eqs. 9 and 20, 21, 24.
    fn two_ions(types: [usize; 2]) -> (ForceResult, f64, f64) {
        let mut ff = force_field();
        ff.atom_types.iter_mut().for_each(|t| t.epsilon_kjmol = 0.0);
        let (q, qd) = ([1.0, -1.0], [0.24, 1.6]); // q′ and q_D of cation, anion (types 1, 2)
        let mut counts = [0; 3];
        types.iter().for_each(|&t| counts[t] += 1);
        let system = system(counts, false, ff);
        // along a line, so every distance is exact by hand: cores 0.2 apart, Drude particles
        // 0.004 and 0.007 towards +x
        let (r, d1, d2) = (0.2, 0.004, 0.007);
        let x = [0.0, r, d1, r + d2].map(|x| Vec3::new(x, 0.0, 0.0));
        let out = evaluate_all(
            &mut nonbonded(&system, NonbondedConfig::default()),
            &x,
            None,
        )
        .unwrap();
        let [q1, q2] = types.map(|t| q[t - 1]);
        let [qd1, qd2] = types.map(|t| qd[t - 1]);
        let alpha = |qd: f64| COULOMB_KJMOL_NM_E2 * qd * qd / K;
        let s = A / (alpha(qd1) * alpha(qd2)).powf(1.0 / 6.0);
        let big_s = |r: f64| 1.0 - (1.0 + s * r / 2.0) * (-s * r).exp();
        let damped = types.contains(&1);
        let f = |r: f64| {
            let y = B * r;
            let sum = 1.0 + y + y * y / 2.0 + y * y * y / 6.0 + y * y * y * y / 24.0;
            if damped {
                1.0 - C * (-y).exp() * sum
            } else {
                1.0
            }
        };
        let (r_dd, r_kn, r_nk) = (r + d2 - d1, r + d2, r - d1);
        let electrostatic = COULOMB_KJMOL_NM_E2
            * ((q1 * q2 + f(r) * (q1 * qd2 + qd1 * q2) + big_s(r) * qd1 * qd2) / r
                + big_s(r_dd) * qd1 * qd2 / r_dd
                + (f(r_kn) * q1 * -qd2 - big_s(r_kn) * qd1 * qd2) / r_kn
                + (f(r_nk) * q2 * -qd1 - big_s(r_nk) * qd1 * qd2) / r_nk);
        let spring = 0.5 * K * (d1 * d1 + d2 * d2);
        (out, electrostatic, spring)
    }

    #[test]
    fn thole_pair_matches_its_closed_form() {
        // anion–anion: not damped, so the Thole screening alone
        let (out, electrostatic, spring) = two_ions([2, 2]);
        close(term(&out, "drude_spring"), spring, 1e-14);
        assert_eq!(term(&out, "tang_toennies"), 0.0);
        assert!(term(&out, "thole").abs() > 1e-3);
        close(
            term(&out, "coulomb") + term(&out, "thole"),
            electrostatic,
            1e-13,
        );
        close(out.energy.unwrap(), electrostatic + spring, 1e-13);
    }

    #[test]
    fn tang_toennies_pair_matches_its_closed_form() {
        // cation–anion: both corrections
        let (out, electrostatic, spring) = two_ions([1, 2]);
        assert!(term(&out, "tang_toennies").abs() > 1e-3);
        assert!(term(&out, "thole").abs() > 1e-6);
        close(out.energy.unwrap(), electrostatic + spring, 1e-13);
    }

    /// The whole model of the spec draft (§5.4, §5.5), written down literally over charge sites:
    /// no real/reciprocal split, no corrections. Non-periodic. (U_elec, U_LJ, U_spring).
    fn literal_energy(system: &System, x: &[Vec3]) -> (f64, f64, f64) {
        let n = system.n_atoms();
        let ff = system.forcefield.as_ref().unwrap();
        let (q, types) = (system.charges().unwrap(), system.atom_types().unwrap());
        // per atom: sites (position, charge) of the induced dipole, α
        let mut dipole: Vec<Vec<(Vec3, f64)>> = vec![vec![]; n];
        let mut alpha = vec![0.0; n];
        let mut spring = 0.0;
        for (k, d) in system.drude_sites().iter().enumerate() {
            let p = d.params;
            dipole[d.atom] = vec![(x[d.atom], -p.charge_e), (x[n + k], p.charge_e)];
            alpha[d.atom] = p.alpha_nm3();
            spring += 0.5 * p.k_kjmol_nm2 * (x[n + k] - x[d.atom]).length_squared();
        }
        let (mut elec, mut lj) = (0.0, 0.0);
        for i in 0..n {
            for j in i + 1..n {
                let (mi, mj) = (system.molecule_index()[i], system.molecule_index()[j]);
                let (ti, tj) = (
                    system.instances[mi as usize].molecule_type,
                    system.instances[mj as usize].molecule_type,
                );
                let (w, w_lj) = match (mi == mj, j - i) {
                    (true, 1 | 2) => (0.0, 0.0),
                    (true, 3) => (ff.scale_14_coulomb, ff.scale_14_lj),
                    _ => (1.0, 1.0),
                };
                let (sigma, epsilon) = ff.pair(types[i], types[j]);
                let s6 = (sigma / (x[i] - x[j]).length()).powi(6);
                lj += w_lj * ff.species_epsilon_scale(ti, tj) * 4.0 * epsilon * (s6 * s6 - s6);
                let both = !dipole[i].is_empty() && !dipole[j].is_empty();
                let f = |r: f64| {
                    if both && (types[i] == 2 || types[j] == 2) && r < 1.2 {
                        tang_toennies(r, B, C, ORDER)
                    } else {
                        1.0
                    }
                };
                let mut sum = w * q[i] * q[j] / (x[i] - x[j]).length();
                for &(p, qp) in &dipole[j] {
                    let r = (x[i] - p).length();
                    sum += w * f(r) * q[i] * qp / r;
                }
                for &(p, qp) in &dipole[i] {
                    let r = (x[j] - p).length();
                    sum += w * f(r) * q[j] * qp / r;
                }
                let s = A / (alpha[i] * alpha[j]).powf(1.0 / 6.0);
                for &(pi, qi) in &dipole[i] {
                    for &(pj, qj) in &dipole[j] {
                        let r = (pi - pj).length();
                        let g = if r < 1.2 { thole_screening(r, s) } else { w };
                        sum += g * qi * qj / r;
                    }
                }
                elec += COULOMB_KJMOL_NM_E2 * sum;
            }
        }
        (elec, lj, spring)
    }

    /// Exclusions, 1-4 weights, Thole at full weight on excluded pairs, TT on cation pairs only,
    /// undamped pairs with the non-polarizable atom, and K_LJ: against the literal sum.
    #[test]
    fn direct_energies_match_the_literal_sum_over_charge_sites() {
        let system = system([4, 2, 2], false, force_field());
        let x = positions(&system, 11);
        let mut p = nonbonded(&system, NonbondedConfig::default());
        let out = evaluate_all(&mut p, &x, None).unwrap();
        let (elec, lj, spring) = literal_energy(&system, &x);
        close(
            term(&out, "coulomb") + term(&out, "thole") + term(&out, "tang_toennies"),
            elec,
            1e-11,
        );
        close(term(&out, "lj") + term(&out, "lj14"), lj, 1e-12);
        close(term(&out, "drude_spring"), spring, 1e-13);
        close(out.energy.unwrap(), elec + lj + spring, 1e-11);
    }

    /// The Ewald split must not change the energy: own pairs (core and Drude particle, also
    /// when they coincide), excluded and 1-4 pairs, and self energies of all particles.
    #[test]
    fn ewald_energy_with_drude_particles_does_not_depend_on_alpha() {
        let system = system([3, 2, 2], true, force_field());
        let mut x = positions(&system, 3);
        let n = system.n_atoms();
        x[n] = x[0]; // exactly on its core
        x[n + 1] = x[1] + Vec3::new(1e-7, 0.0, 0.0); // within the series of the own-pair term
        let cell = Cell::new(
            [[3.4, 0.0, 0.0], [0.0, 3.4, 0.0], [0.0, 0.0, 3.4]],
            [true; 3],
        );
        let cell = cell.unwrap();
        let coulomb = |alpha: f64| {
            let config = NonbondedConfig {
                cutoff_nm: Some(1.45),
                coulomb: Some(CoulombMethod::Ewald),
                ewald_alpha_per_nm: Some(alpha),
                ewald_tolerance: 1e-14,
                ..NonbondedConfig::default()
            };
            let out = evaluate_all(&mut nonbonded(&system, config), &x, Some(&cell)).unwrap();
            (term(&out, "coulomb"), out.forces)
        };
        let (e1, f1) = coulomb(4.0);
        let (e2, f2) = coulomb(4.6);
        close(e1, e2, 1e-9);
        for (a, b) in f1.iter().zip(&f2) {
            assert!((*a - *b).length() < 1e-4, "{a} vs {b}");
        }
    }

    // --- finite differences -------------------------------------------------------------------

    #[derive(Clone, Copy, Debug)]
    enum Which {
        Spring,
        Thole,
        TangToennies,
    }

    /// One Drude term alone, as a provider for the test kit.
    struct One {
        which: Which,
        topology: PairTopology,
        terms: DrudeTerms,
    }

    impl One {
        fn new(system: &System, which: Which) -> Self {
            let topology = Particles::new(system, system.charges().unwrap()).topology;
            let terms = DrudeTerms::new(system, &topology, 0.1).unwrap().unwrap();
            let mut one = Self {
                which,
                topology,
                terms,
            };
            match which {
                Which::Spring => one.terms.sites.iter_mut().for_each(|s| {
                    s.dipole = 0.0;
                    s.permanent = 0.0;
                }),
                // δδ = 0 for every pair would also remove TT, so TT is the difference below
                Which::Thole => {
                    one.terms.springs.clear();
                    one.terms.damping = None;
                }
                Which::TangToennies => one.terms.springs.clear(),
            }
            one
        }

        fn eval(&mut self, x: &[Vec3], cell: Option<&Cell>) -> (DrudeEnergy, Vec<Vec3>, Mat3) {
            let (mut f, mut w) = (vec![Vec3::ZERO; x.len()], Mat3::ZERO);
            let e = self
                .terms
                .evaluate(x, cell, &self.topology, &mut f, &mut w)
                .unwrap();
            (e, f, w)
        }
    }

    impl ForceProvider for One {
        fn name(&self) -> &str {
            "one"
        }
        fn capabilities(&self) -> Capabilities {
            Capabilities {
                periodic: true,
                virial: true,
                energy_terms: false,
                deterministic: true,
            }
        }
        fn initialize(&mut self, _: &System) -> Result<(), ForceError> {
            Ok(())
        }
        fn evaluate(
            &mut self,
            x: &[Vec3],
            cell: Option<&Cell>,
            _: &EvalRequest,
            out: &mut ForceResult,
        ) -> Result<(), ForceError> {
            let (e, mut f, mut w) = self.eval(x, cell);
            let energy = match self.which {
                Which::Spring => e.spring,
                Which::Thole => e.thole,
                Which::TangToennies => {
                    let damping = self.terms.damping.take();
                    let (_, f0, w0) = self.eval(x, cell);
                    self.terms.damping = damping;
                    f.iter_mut().zip(&f0).for_each(|(a, b)| *a -= *b);
                    w -= w0;
                    e.tang_toennies
                }
            };
            assert!(energy.abs() > 1e-3, "{:?} does nothing here", self.which);
            out.energy = Some(energy);
            out.forces = f;
            out.virial = Some(w);
            Ok(())
        }
    }

    #[test]
    fn every_term_passes_finite_differences() {
        let cell = cell();
        // The terms are sums of pair energies of up to 1e3 kJ/mol that largely cancel, so a
        // central difference of step 1e-5 nm carries about 1e-8 to 1e-7 kJ/mol/nm of rounding.
        // Components below 1 kJ/mol/nm (the largest are above 1e3) are therefore compared
        // absolutely, to 1e-6 kJ/mol/nm.
        let options = FdOptions {
            min_force: 1.0,
            ..FdOptions::default()
        };
        for (periodic, cell) in [(false, None), (true, Some(&cell))] {
            let system = system([3, 2, 2], periodic, force_field());
            let mut x = positions(&system, 21);
            if let Some(c) = cell {
                // a cation and its Drude particle in the next cell: their pairs with the other
                // molecules need the minimum image
                let d = system
                    .drude_sites()
                    .iter()
                    .position(|d| d.params.charge_e == -0.24);
                let (atom, d) = (system.drude_sites()[d.unwrap()].atom, d.unwrap());
                for p in [atom, system.n_atoms() + d] {
                    x[p] += c.rows()[0];
                }
            }
            for which in [Which::Spring, Which::Thole, Which::TangToennies] {
                let mut p = One::new(&system, which);
                let f = fd_force_check(&mut p, &x, cell, &options).unwrap();
                assert!(f.max_rel_error < 1e-6, "{which:?}: {f:?}");
                let w = fd_virial_check(&mut p, &x, cell, 1e-6).unwrap();
                assert!(
                    w.max_rel_error < 1e-6 && w.asymmetry < 1e-12,
                    "{which:?}: {w:?}"
                );
                assert!(momentum_check(&mut p, &x, cell).unwrap() < 1e-12);
                let out = evaluate_all(&mut p, &x, cell).unwrap();
                println!(
                    "{which:?} periodic={periodic}: E {:.3}, max |F| {:.1}, errors: forces {:.1e}, virial {:.1e}",
                    out.energy.unwrap(),
                    out.forces.iter().map(|f| f.length()).fold(0.0, f64::max),
                    f.max_rel_error,
                    w.max_rel_error
                );
            }
        }
    }

    #[test]
    fn the_complete_model_passes_the_test_kit() {
        // non-periodic, direct
        let open = system([3, 2, 2], false, force_field());
        let x = positions(&open, 8);
        let mut p = FfProvider::new("force-field", NonbondedConfig::default());
        p.initialize(&open).unwrap();
        let f = fd_force_check(&mut p, &x, None, &FdOptions::default()).unwrap();
        assert!(f.max_rel_error < 1e-6, "{f:?}");
        let w = fd_virial_check(&mut p, &x, None, 1e-6).unwrap();
        assert!(w.max_rel_error < 1e-6, "{w:?}");
        println!(
            "direct: forces {:.1e}, virial {:.1e}",
            f.max_rel_error, w.max_rel_error
        );
        assert!(momentum_check(&mut p, &x, None).unwrap() < 1e-10);
        assert!(energy_terms_check(&mut p, &x, None).unwrap() < 1e-12);
        // periodic, PME, triclinic
        let system = system([3, 2, 2], true, force_field());
        let cell = cell();
        let x = positions(&system, 8);
        let mut p = FfProvider::new("force-field", pme());
        p.initialize(&system).unwrap();
        let f = fd_force_check(&mut p, &x, Some(&cell), &FdOptions::default()).unwrap();
        assert!(f.max_rel_error < 1e-6, "{f:?}");
        let w = fd_virial_check(&mut p, &x, Some(&cell), 1e-6).unwrap();
        assert!(w.max_rel_error < 1e-6, "{w:?}");
        println!(
            "pme: forces {:.1e}, virial {:.1e}",
            f.max_rel_error, w.max_rel_error
        );
        assert!(determinism_check(&mut p, &x, Some(&cell)).unwrap());
        assert!(energy_terms_check(&mut p, &x, Some(&cell)).unwrap() < 1e-12);
    }

    // --- the species ε scale ------------------------------------------------------------------

    fn lj_terms(ff: ForceField, dispersion_correction: bool) -> (f64, f64) {
        let system = system([6, 2, 2], true, ff);
        let x = positions(&system, 5);
        let config = NonbondedConfig {
            dispersion_correction,
            ..pme()
        };
        let out = evaluate_all(&mut nonbonded(&system, config), &x, Some(&cell())).unwrap();
        (term(&out, "lj"), term(&out, "lj14"))
    }

    fn scaled(entries: &[([usize; 2], f64)]) -> ForceField {
        ForceField {
            lj_species_scale: entries
                .iter()
                .map(|&(molecule_types, epsilon_scale)| SpeciesEpsilonScale {
                    molecule_types,
                    epsilon_scale,
                })
                .collect(),
            ..force_field()
        }
    }

    #[test]
    fn a_scale_on_every_pair_scales_lj_lj14_and_the_tail() {
        let all = [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]];
        for tail in [false, true] {
            let (lj, lj14) = lj_terms(scaled(&[]), tail);
            let (lj_k, lj14_k) = lj_terms(scaled(&all.map(|p| (p, 0.6))), tail);
            close(lj_k, 0.6 * lj, 1e-12);
            close(lj14_k, 0.6 * lj14, 1e-12);
        }
        // the tail alone
        let tail = |ff: &ForceField| lj_terms(ff.clone(), true).0 - lj_terms(ff.clone(), false).0;
        let plain = tail(&scaled(&[]));
        assert!(plain < -1e-2);
        close(tail(&scaled(&all.map(|p| (p, 0.6)))), 0.6 * plain, 1e-9);
    }

    #[test]
    fn a_scale_acts_on_its_pair_of_species_only() {
        let (lj, lj14) = lj_terms(scaled(&[]), true);
        // ε linear in K: E(K) = E(1) + (K − 1) E_pair, so E_pair from K = 0, then K = 0.4
        for pair in [[0, 0], [2, 0], [1, 2]] {
            let (zero, zero14) = lj_terms(scaled(&[(pair, 0.0)]), true);
            let (k, k14) = lj_terms(scaled(&[(pair, 0.4)]), true);
            close(k, lj + (0.4 - 1.0) * (lj - zero), 1e-12);
            assert!((lj - zero).abs() > 1e-6, "{pair:?} has no LJ here");
            // intramolecular 1-4 pairs belong to the pair (A, A)
            if pair == [0, 0] {
                assert_eq!(zero14, 0.0);
                close(k14, 0.4 * lj14, 1e-12);
            } else {
                assert_eq!(k14, lj14);
            }
        }
        // and all species pairs together make up the whole
        let sum: f64 = [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]]
            .map(|p| lj - lj_terms(scaled(&[(p, 0.0)]), true).0)
            .iter()
            .sum();
        close(sum, lj, 1e-9);
    }

    #[test]
    fn a_scale_multiplies_pair_overrides_too() {
        let with_override = |entries: &[([usize; 2], f64)]| {
            let mut ff = scaled(entries);
            ff.pair_overrides.push(PairOverride {
                types: [0, 0],
                sigma_nm: 0.3,
                epsilon_kjmol: 0.9,
            });
            lj_terms(ff, false).1
        };
        close(
            with_override(&[([0, 0], 0.5)]),
            0.5 * with_override(&[]),
            1e-12,
        );
    }

    // --- threads, errors ----------------------------------------------------------------------

    #[test]
    fn results_do_not_depend_on_the_thread_count() {
        let system = system([6, 3, 3], true, force_field());
        let (x, cell) = (positions(&system, 2), cell());
        let run = |threads| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let out = pool
                .install(|| evaluate_all(&mut nonbonded(&system, pme()), &x, Some(&cell)).unwrap());
            let forces: Vec<_> = out
                .forces
                .iter()
                .flat_map(|f| f.to_array().map(f64::to_bits))
                .collect();
            (forces, out.energy.map(f64::to_bits))
        };
        assert!(run(1) == run(8));
    }

    #[test]
    fn bad_input_is_an_error() {
        let system = system([3, 1, 1], true, force_field());
        let (x, cell) = (positions(&system, 2), cell());
        let mut p = nonbonded(&system, pme());
        // atoms only: the Drude positions are missing
        let atoms = &x[..system.n_atoms()];
        let error = evaluate_all(&mut p, atoms, Some(&cell)).unwrap_err();
        assert!(matches!(error, ForceError::InvalidInput(_)), "{error}");
        // a Drude particle wrapped to the other side of the cell
        let mut wrapped = x.clone();
        wrapped[system.n_atoms()] += cell.rows()[0];
        let error = evaluate_all(&mut p, &wrapped, Some(&cell)).unwrap_err();
        assert!(error.to_string().contains("unwrapped"), "{error}");
        // the Thole cutoff does not fit into the cell
        let mut ff = force_field();
        ff.drude.as_mut().unwrap().thole_cutoff_nm = 1.5;
        let system = System::new("d", types(), &[(0, 3), (1, 1), (2, 1)], Some(ff), [true; 3]);
        let error = evaluate_all(&mut nonbonded(&system.unwrap(), pme()), &x, Some(&cell));
        assert!(error.unwrap_err().to_string().contains("thole_cutoff_nm"));
    }
}
