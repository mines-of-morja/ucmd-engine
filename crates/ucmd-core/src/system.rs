//! The immutable system: molecule types, their instances, per-atom properties and optional
//! force-field parameters (spec/system-package.md). Built once by `ucmd-io`; never changed
//! during a run (CLAUDE.md invariant 5).
//!
//! **Drude particles** (spec 0.2.0 proposal, POL-D3e) are auxiliary sites, not atoms: an atom
//! with a [`DrudeParams`] block carries one Drude particle. Atom count, canonical atom order and
//! every per-atom array ([`System::masses`], [`System::charges`]) stay cores-only; `charges`
//! are the permanent charges q′ and `masses` the total atomic masses. Kernels that model the
//! Drude particles append them after the atoms ([`System::n_particles`], [`System::drude_sites`]).

/// Lennard-Jones combination rule (spec/system-package.md §5.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CombinationRule {
    /// σ_ij = √(σ_i σ_j), ε_ij = √(ε_i ε_j) (OPLS).
    Geometric,
    /// σ_ij = (σ_i + σ_j)/2, ε_ij = √(ε_i ε_j).
    LorentzBerthelot,
}

impl CombinationRule {
    /// Pair parameters (σ_ij in nm, ε_ij in kJ/mol) from the parameters of two atom types.
    pub fn combine(self, a: &AtomType, b: &AtomType) -> (f64, f64) {
        let epsilon = (a.epsilon_kjmol * b.epsilon_kjmol).sqrt();
        let sigma = match self {
            Self::Geometric => (a.sigma_nm * b.sigma_nm).sqrt(),
            Self::LorentzBerthelot => 0.5 * (a.sigma_nm + b.sigma_nm),
        };
        (sigma, epsilon)
    }
}

/// Lennard-Jones parameters of one atom type.
#[derive(Debug, Clone, PartialEq)]
pub struct AtomType {
    /// Type name from the package.
    pub name: String,
    /// σ in nm.
    pub sigma_nm: f64,
    /// ε in kJ/mol.
    pub epsilon_kjmol: f64,
}

/// The Drude oscillator of one atom (spec 0.2.0 proposal).
///
/// The atom keeps its permanent charge q′ (`AtomTemplate::charge_e`) and its total mass. The
/// core carries the charge q′ − q_DP and the mass m − m_D; the Drude particle carries q_DP and
/// m_D and is bound to the core by U = ½ k_D d², d the core–Drude distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrudeParams {
    /// Charge q_DP of the Drude particle in e (non-zero; negative in OPLS&Pol).
    pub charge_e: f64,
    /// Spring constant k_D of U = ½ k_D d², in kJ mol⁻¹ nm⁻².
    pub k_kjmol_nm2: f64,
    /// Mass m_D of the Drude particle in amu, taken from the atom's mass.
    pub mass_amu: f64,
    /// Thole damping parameter a (dimensionless); pairs use the mean of their two values.
    pub thole_a: f64,
}

impl DrudeParams {
    /// Isotropic polarizability α = k_e q_DP² / k_D in nm³ (k_e the Coulomb constant).
    pub fn alpha_nm3(&self) -> f64 {
        crate::units::COULOMB_KJMOL_NM_E2 * self.charge_e * self.charge_e / self.k_kjmol_nm2
    }
}

/// Which Drude dipole pairs get Thole screening.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TholeScreening {
    /// Every pair of Drude dipoles on different atoms within the Thole cutoff, regardless of
    /// connectivity (OPLS&Pol, Wang & Wu 2026, SI Eq. 15–16): the dipole–dipole part of the
    /// pair's Coulomb energy becomes S(r)·k_e q_i q_j / r with weight 1, also for excluded and
    /// 1-4 pairs (LAMMPS `pair_style thole`; OpenMM `DrudeForce` screened pairs).
    AllDrudePairs,
}

/// Tang–Toennies damping of the permanent-charge–dipole interactions of some atom types
/// (OPLS&Pol SI Eq. 17, for Li⁺): f(r) = 1 − c·exp(−b r)·Σ_{n=0}^{order} (b r)ⁿ/n!.
#[derive(Debug, Clone, PartialEq)]
pub struct TangToennies {
    /// Atom types whose Drude pairs are damped, as indices into [`ForceField::atom_types`].
    pub core_types: Vec<usize>,
    /// b in nm⁻¹.
    pub b_per_nm: f64,
    /// c (dimensionless).
    pub c: f64,
    /// Highest power N of the sum.
    pub order: u32,
}

/// Global settings of the Drude model (`forcefield.drude`, spec 0.2.0 proposal).
#[derive(Debug, Clone, PartialEq)]
pub struct DrudeSettings {
    /// Thole screening rule.
    pub thole_screening: TholeScreening,
    /// Cutoff of the Thole and Tang–Toennies pair terms in nm, applied to the distance of each
    /// pair of particles.
    pub thole_cutoff_nm: f64,
    /// Tang–Toennies damping entries; an atom type appears in at most one, every atom of a
    /// damped type has a Drude particle, and all entries have the same b, c and order.
    pub damping: Vec<TangToennies>,
}

/// A scale of the LJ well depth ε for every pair of atoms of two molecule types (OPLS&Pol's
/// pair-specific K_LJ, SI Eq. 14; `forcefield.lj_species_scale`, spec 0.2.0 proposal).
#[derive(Debug, Clone, PartialEq)]
pub struct SpeciesEpsilonScale {
    /// The two molecule types (indices into [`System::molecule_types`]); unordered, may be equal.
    pub molecule_types: [usize; 2],
    /// Factor on ε (dimensionless, ≥ 0).
    pub epsilon_scale: f64,
}

/// Global force-field settings of a parameterized package.
#[derive(Debug, Clone, PartialEq)]
pub struct ForceField {
    /// Name, e.g. "OPLS-AA (source …)".
    pub name: String,
    /// Mixing rule for Lennard-Jones pairs.
    pub combination_rule: CombinationRule,
    /// Factor for 1-4 Lennard-Jones interactions (dimensionless).
    pub scale_14_lj: f64,
    /// Factor for 1-4 Coulomb interactions (dimensionless).
    pub scale_14_coulomb: f64,
    /// Atom types, referenced by index from [`AtomTemplate::atom_type`].
    pub atom_types: Vec<AtomType>,
    /// Lennard-Jones parameters for single type pairs that replace the combination rule
    /// (spec 0.1.2, system-package.md §5.2). Each unordered pair appears at most once.
    pub pair_overrides: Vec<PairOverride>,
    /// Drude model settings; present if and only if some atom has a Drude particle.
    pub drude: Option<DrudeSettings>,
    /// ε scales by pair of molecule types; each unordered pair at most once. Pairs not listed
    /// keep ε. Applies to every LJ pair between the two types (normal, 1-4 and the tail).
    pub lj_species_scale: Vec<SpeciesEpsilonScale>,
}

/// Lennard-Jones parameters of one pair of atom types, instead of the combination rule.
#[derive(Debug, Clone, PartialEq)]
pub struct PairOverride {
    /// The two atom types, as indices into [`ForceField::atom_types`]; unordered.
    pub types: [usize; 2],
    /// σ_ij in nm.
    pub sigma_nm: f64,
    /// ε_ij in kJ/mol.
    pub epsilon_kjmol: f64,
}

fn check_pair_overrides(ff: &ForceField) -> Result<(), SystemError> {
    for (index, o) in ff.pair_overrides.iter().enumerate() {
        let bad = |what: String| SystemError::BadPairOverride { index, what };
        if o.types.iter().any(|&t| t >= ff.atom_types.len()) {
            return Err(bad(format!(
                "atom types {:?}, but there are {}",
                o.types,
                ff.atom_types.len()
            )));
        }
        let [a, b] = o.types;
        if ff.pair_overrides[..index]
            .iter()
            .any(|p| p.types == [a, b] || p.types == [b, a])
        {
            return Err(bad(format!("repeats the pair {:?}", o.types)));
        }
    }
    Ok(())
}

impl ForceField {
    /// Pair parameters (σ_ij in nm, ε_ij in kJ/mol) of atom types `a` and `b`: the override if
    /// there is one, else the combination rule. This applies to every LJ pair, 1-4 pairs
    /// included (before `scale_14_lj`).
    ///
    /// # Panics
    /// If `a` or `b` is not an index into `atom_types`.
    pub fn pair(&self, a: usize, b: usize) -> (f64, f64) {
        self.pair_overrides
            .iter()
            .find(|o| o.types == [a, b] || o.types == [b, a])
            .map(|o| (o.sigma_nm, o.epsilon_kjmol))
            .unwrap_or_else(|| {
                self.combination_rule
                    .combine(&self.atom_types[a], &self.atom_types[b])
            })
    }

    /// The ε scale (dimensionless) of LJ pairs between atoms of molecule types `a` and `b`;
    /// 1 if the pair is not listed.
    pub fn species_epsilon_scale(&self, a: usize, b: usize) -> f64 {
        self.lj_species_scale
            .iter()
            .find(|s| s.molecule_types == [a, b] || s.molecule_types == [b, a])
            .map_or(1.0, |s| s.epsilon_scale)
    }
}

/// One atom of a molecule type.
#[derive(Debug, Clone, PartialEq)]
pub struct AtomTemplate {
    /// Atom name.
    pub name: String,
    /// Atomic number; 0 for pseudo-particles without an element.
    pub element: u8,
    /// Mass in amu (g/mol).
    pub mass_amu: f64,
    /// Partial charge in e, if the package has charges.
    pub charge_e: Option<f64>,
    /// Index into [`ForceField::atom_types`], if parameterized.
    pub atom_type: Option<usize>,
    /// The atom's Drude oscillator, if it is polarizable (spec 0.2.0 proposal).
    pub drude: Option<DrudeParams>,
}

/// Bond energy term (spec/system-package.md §5.3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BondForm {
    /// E = ½ k (r − r₀)², r₀ in nm, k in kJ mol⁻¹ nm⁻².
    Harmonic {
        /// Equilibrium length in nm.
        r0_nm: f64,
        /// Force constant in kJ mol⁻¹ nm⁻².
        k_kjmol_nm2: f64,
    },
}

/// Angle energy term.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AngleForm {
    /// E = ½ k (θ − θ₀)².
    Harmonic {
        /// Equilibrium angle in rad.
        theta0_rad: f64,
        /// Force constant in kJ mol⁻¹ rad⁻².
        k_kjmol_rad2: f64,
    },
}

/// Dihedral or improper energy term (angles in rad, energies in kJ/mol).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TorsionForm {
    /// E = k [1 + cos(nφ − φ₀)].
    Periodic {
        /// Amplitude in kJ/mol.
        k_kjmol: f64,
        /// Multiplicity.
        n: u32,
        /// Phase in rad.
        phi0_rad: f64,
    },
    /// E = ½[V₁(1+cos φ) + V₂(1−cos 2φ) + V₃(1+cos 3φ) + V₄(1−cos 4φ)], V in kJ/mol.
    OplsFourier {
        /// V₁ … V₄ in kJ/mol.
        v_kjmol: [f64; 4],
    },
    /// E = Σₙ Cₙ cosⁿψ with ψ = φ − π, C in kJ/mol.
    RyckaertBellemans {
        /// C₀ … C₅ in kJ/mol.
        c_kjmol: [f64; 6],
    },
    /// E = ½ k (ξ − ξ₀)², improper only.
    Harmonic {
        /// Equilibrium angle in rad.
        xi0_rad: f64,
        /// Force constant in kJ mol⁻¹ rad⁻².
        k_kjmol_rad2: f64,
    },
}

/// Two bonded atoms (indices within the molecule type).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bond {
    /// Atom indices within the molecule type.
    pub atoms: [usize; 2],
    /// Energy term; `None` in unparameterized packages.
    pub form: Option<BondForm>,
}

/// An angle i-j-k (indices within the molecule type).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Angle {
    /// Atom indices; j is the vertex.
    pub atoms: [usize; 3],
    /// Energy term; `None` in unparameterized packages.
    pub form: Option<AngleForm>,
}

/// A dihedral or improper i-j-k-l (indices within the molecule type).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Torsion {
    /// Atom indices.
    pub atoms: [usize; 4],
    /// Energy term; `None` in unparameterized packages.
    pub form: Option<TorsionForm>,
}

/// A fixed distance that belongs to the model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Constraint {
    /// Atom indices within the molecule type.
    pub atoms: [usize; 2],
    /// Distance in nm.
    pub length_nm: f64,
}

/// A molecule type (template); instantiated `count` times by the components.
#[derive(Debug, Clone, PartialEq)]
pub struct MoleculeType {
    /// Name from the package.
    pub name: String,
    /// Ionic charge number z (e).
    pub formal_charge_e: i32,
    /// Atoms in template order.
    pub atoms: Vec<AtomTemplate>,
    /// Bonds (connectivity, optionally with parameters).
    pub bonds: Vec<Bond>,
    /// Angles.
    pub angles: Vec<Angle>,
    /// Proper dihedrals.
    pub dihedrals: Vec<Torsion>,
    /// Impropers.
    pub impropers: Vec<Torsion>,
    /// Model constraints.
    pub constraints: Vec<Constraint>,
}

/// One molecule of the system: its type and the global index of its first atom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Instance {
    /// Index into [`System::molecule_types`].
    pub molecule_type: usize,
    /// Global index of the first atom (canonical order).
    pub first_atom: usize,
}

/// Inconsistencies found while assembling a [`System`].
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SystemError {
    /// A component names a molecule type that does not exist.
    #[error(
        "component {component} refers to molecule type {molecule_type}, but there are {available}"
    )]
    UnknownMoleculeType {
        /// Component index.
        component: usize,
        /// Requested type index.
        molecule_type: usize,
        /// Number of molecule types.
        available: usize,
    },
    /// An interaction uses an atom index outside its molecule type, or repeats one.
    #[error("molecule type {molecule_type:?}: {what}")]
    BadIndex {
        /// Molecule type name.
        molecule_type: String,
        /// Description.
        what: String,
    },
    /// Some atoms have charges and others do not.
    #[error("charges must be given for all atoms or for none")]
    PartialCharges,
    /// An atom refers to an atom type that does not exist.
    #[error("atom {atom} of {molecule_type:?} refers to a missing atom type")]
    UnknownAtomType {
        /// Molecule type name.
        molecule_type: String,
        /// Atom index within the type.
        atom: usize,
    },
    /// The system has no atoms.
    #[error("the system has no atoms")]
    Empty,
    /// A pair override names a missing atom type, or repeats a pair (spec 0.1.2).
    #[error("pair override {index}: {what}")]
    BadPairOverride {
        /// Index into [`ForceField::pair_overrides`].
        index: usize,
        /// Description.
        what: String,
    },
    /// A Drude block of an atom is out of range or lacks what it needs.
    #[error("Drude particle of atom {atom} of {molecule_type:?}: {what}")]
    BadDrude {
        /// Molecule type name.
        molecule_type: String,
        /// Atom index within the type.
        atom: usize,
        /// Description.
        what: String,
    },
    /// `forcefield.drude` is missing, superfluous or out of range.
    #[error("Drude settings: {0}")]
    BadDrudeSettings(String),
    /// An ε scale names a missing molecule type, repeats a pair or is out of range.
    #[error("lj_species_scale {index}: {what}")]
    BadSpeciesScale {
        /// Index into [`ForceField::lj_species_scale`].
        index: usize,
        /// Description.
        what: String,
    },
}

/// A Drude particle of the system: the atom it belongs to and its parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrudeSite {
    /// Global (canonical) index of the core atom.
    pub atom: usize,
    /// Charge, spring, mass and Thole parameter.
    pub params: DrudeParams,
}

fn check_species_scale(ff: &ForceField, n_molecule_types: usize) -> Result<(), SystemError> {
    for (index, s) in ff.lj_species_scale.iter().enumerate() {
        let bad = |what: String| SystemError::BadSpeciesScale { index, what };
        if s.molecule_types.iter().any(|&m| m >= n_molecule_types) {
            return Err(bad(format!(
                "molecule types {:?}, but there are {n_molecule_types}",
                s.molecule_types
            )));
        }
        if !(s.epsilon_scale.is_finite() && s.epsilon_scale >= 0.0) {
            return Err(bad(format!(
                "epsilon_scale must be finite and >= 0, got {}",
                s.epsilon_scale
            )));
        }
        let [a, b] = s.molecule_types;
        if ff.lj_species_scale[..index]
            .iter()
            .any(|p| p.molecule_types == [a, b] || p.molecule_types == [b, a])
        {
            return Err(bad(format!("repeats the pair {:?}", s.molecule_types)));
        }
    }
    Ok(())
}

/// Ranges of every Drude block, and the rule that `forcefield.drude` is present if and only if
/// some atom is polarizable.
fn check_drude(
    molecule_types: &[MoleculeType],
    forcefield: Option<&ForceField>,
    has_charges: bool,
) -> Result<(), SystemError> {
    let mut any = false;
    for mtype in molecule_types {
        for (atom, a) in mtype.atoms.iter().enumerate() {
            let Some(d) = &a.drude else { continue };
            any = true;
            let bad = |what: &str| SystemError::BadDrude {
                molecule_type: mtype.name.clone(),
                atom,
                what: what.into(),
            };
            if !(d.charge_e.is_finite() && d.charge_e != 0.0) {
                return Err(bad("charge_e must be finite and non-zero"));
            }
            if !(d.k_kjmol_nm2.is_finite() && d.k_kjmol_nm2 > 0.0) {
                return Err(bad("k_kjmol_nm2 must be finite and > 0"));
            }
            if !(d.mass_amu.is_finite() && d.mass_amu > 0.0 && d.mass_amu < a.mass_amu) {
                return Err(bad("mass_amu must be > 0 and below the atom's mass"));
            }
            if !(d.thole_a.is_finite() && d.thole_a > 0.0) {
                return Err(bad("thole_a must be finite and > 0"));
            }
            if !has_charges {
                return Err(bad("a polarizable atom needs a charge"));
            }
        }
    }
    let settings = forcefield.and_then(|ff| ff.drude.as_ref());
    let Some(settings) = settings else {
        return if any {
            Err(SystemError::BadDrudeSettings(
                "atoms have Drude particles, but the force field has no drude settings".into(),
            ))
        } else {
            Ok(())
        };
    };
    if !any {
        return Err(SystemError::BadDrudeSettings(
            "drude settings are given, but no atom has a Drude particle".into(),
        ));
    }
    if !(settings.thole_cutoff_nm.is_finite() && settings.thole_cutoff_nm > 0.0) {
        return Err(SystemError::BadDrudeSettings(
            "thole_cutoff_nm must be finite and > 0".into(),
        ));
    }
    let n_types = forcefield.map_or(0, |ff| ff.atom_types.len());
    for (k, tt) in settings.damping.iter().enumerate() {
        let bad = |what: String| SystemError::BadDrudeSettings(format!("damping {k}: {what}"));
        if tt.core_types.is_empty() {
            return Err(bad("core_types is empty".into()));
        }
        if let Some(t) = tt.core_types.iter().find(|&&t| t >= n_types) {
            return Err(bad(format!("atom type {t}, but there are {n_types}")));
        }
        let mut earlier = settings.damping[..k].iter().flat_map(|e| &e.core_types);
        if let Some(t) = earlier.find(|t| tt.core_types.contains(t)) {
            return Err(bad(format!("atom type {t} is in an earlier entry too")));
        }
        if !(tt.b_per_nm.is_finite() && tt.b_per_nm > 0.0 && tt.c.is_finite() && tt.c > 0.0) {
            return Err(bad("b_per_nm and c must be finite and > 0".into()));
        }
        let first = &settings.damping[0];
        if (tt.b_per_nm, tt.c, tt.order) != (first.b_per_nm, first.c, first.order) {
            return Err(bad(
                "entries with different b_per_nm, c or order are not defined".into(),
            ));
        }
        // SI Eq. 20 and 24 damp the q′–dipole terms between two Drude oscillators; an atom of a
        // damped type without a Drude particle would make the entry a silent no-op.
        for mtype in molecule_types {
            for (atom, a) in mtype.atoms.iter().enumerate() {
                if a.atom_type.is_some_and(|t| tt.core_types.contains(&t)) && a.drude.is_none() {
                    return Err(bad(format!(
                        "atom {atom} of {:?} has a damped type but no Drude particle",
                        mtype.name
                    )));
                }
            }
        }
    }
    Ok(())
}

/// The immutable system of a run.
#[derive(Debug, Clone, PartialEq)]
pub struct System {
    /// Package name.
    pub name: String,
    /// Molecule types.
    pub molecule_types: Vec<MoleculeType>,
    /// All molecules in canonical order.
    pub instances: Vec<Instance>,
    /// Force-field settings, if parameterized.
    pub forcefield: Option<ForceField>,
    /// Periodic flags for the a, b, c directions.
    pub periodicity: [bool; 3],
    /// SHA-256 (hex) of the package's system.json, for provenance; empty if unknown.
    pub system_sha256: String,
    masses_amu: Vec<f64>,
    charges_e: Option<Vec<f64>>,
    elements: Vec<u8>,
    atom_types: Option<Vec<usize>>,
    molecule_index: Vec<u32>,
    drude_sites: Vec<DrudeSite>,
}

impl System {
    /// Assemble a system from molecule types and components `(molecule type index, count)`,
    /// expanding all per-atom properties in canonical order.
    pub fn new(
        name: impl Into<String>,
        molecule_types: Vec<MoleculeType>,
        components: &[(usize, usize)],
        forcefield: Option<ForceField>,
        periodicity: [bool; 3],
    ) -> Result<Self, SystemError> {
        if let Some(ff) = &forcefield {
            check_pair_overrides(ff)?;
        }
        for mtype in &molecule_types {
            check_indices(mtype)?;
            if let Some(ff) = &forcefield {
                for (k, atom) in mtype.atoms.iter().enumerate() {
                    if atom.atom_type.is_some_and(|t| t >= ff.atom_types.len()) {
                        return Err(SystemError::UnknownAtomType {
                            molecule_type: mtype.name.clone(),
                            atom: k,
                        });
                    }
                }
            }
        }
        let all_atoms = molecule_types.iter().flat_map(|m| &m.atoms);
        let with_charge = all_atoms.clone().filter(|a| a.charge_e.is_some()).count();
        let total_templates = all_atoms.clone().count();
        if with_charge != 0 && with_charge != total_templates {
            return Err(SystemError::PartialCharges);
        }
        let with_type = all_atoms.filter(|a| a.atom_type.is_some()).count();
        if let Some(ff) = &forcefield {
            check_species_scale(ff, molecule_types.len())?;
        }
        check_drude(&molecule_types, forcefield.as_ref(), with_charge > 0)?;

        let mut instances = Vec::new();
        let (mut masses, mut charges, mut elements, mut types, mut molecule_index) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut drude_sites = Vec::new();
        for (component, &(type_index, count)) in components.iter().enumerate() {
            let mtype = molecule_types
                .get(type_index)
                .ok_or(SystemError::UnknownMoleculeType {
                    component,
                    molecule_type: type_index,
                    available: molecule_types.len(),
                })?;
            for _ in 0..count {
                let molecule = u32::try_from(instances.len()).unwrap_or(u32::MAX);
                instances.push(Instance {
                    molecule_type: type_index,
                    first_atom: masses.len(),
                });
                for atom in &mtype.atoms {
                    if let Some(params) = atom.drude {
                        drude_sites.push(DrudeSite {
                            atom: masses.len(),
                            params,
                        });
                    }
                    masses.push(atom.mass_amu);
                    charges.push(atom.charge_e.unwrap_or(0.0));
                    elements.push(atom.element);
                    types.push(atom.atom_type.unwrap_or(usize::MAX));
                    molecule_index.push(molecule);
                }
            }
        }
        if masses.is_empty() {
            return Err(SystemError::Empty);
        }
        Ok(Self {
            name: name.into(),
            molecule_types,
            instances,
            forcefield,
            periodicity,
            system_sha256: String::new(),
            masses_amu: masses,
            charges_e: (with_charge > 0).then_some(charges),
            elements,
            atom_types: (with_type == total_templates && total_templates > 0).then_some(types),
            molecule_index,
            drude_sites,
        })
    }

    /// Drude particles in the order of their core atoms (canonical order). Drude particle k is
    /// particle `n_atoms() + k` of the extended particle arrays.
    pub fn drude_sites(&self) -> &[DrudeSite] {
        &self.drude_sites
    }

    /// Number of Drude particles.
    pub fn n_drude(&self) -> usize {
        self.drude_sites.len()
    }

    /// Number of particles: the atoms followed by the Drude particles. Equals [`Self::n_atoms`]
    /// for packages without Drude particles.
    pub fn n_particles(&self) -> usize {
        self.masses_amu.len() + self.drude_sites.len()
    }

    /// Number of atoms.
    pub fn n_atoms(&self) -> usize {
        self.masses_amu.len()
    }

    /// Per-atom masses in amu (g/mol).
    pub fn masses(&self) -> &[f64] {
        &self.masses_amu
    }

    /// Per-atom partial charges in e, if the package has charges.
    pub fn charges(&self) -> Option<&[f64]> {
        self.charges_e.as_deref()
    }

    /// Per-atom atomic numbers (0 = none).
    pub fn elements(&self) -> &[u8] {
        &self.elements
    }

    /// Per-atom indices into the force field's atom types, if every atom has a type.
    pub fn atom_types(&self) -> Option<&[usize]> {
        self.atom_types.as_deref()
    }

    /// Per-atom global molecule index.
    pub fn molecule_index(&self) -> &[u32] {
        &self.molecule_index
    }

    /// True if any direction is periodic.
    pub fn is_periodic(&self) -> bool {
        self.periodicity.iter().any(|&p| p)
    }

    /// Total number of model constraints over all molecules.
    pub fn n_constraints(&self) -> usize {
        self.instances
            .iter()
            .map(|i| self.molecule_types[i.molecule_type].constraints.len())
            .sum()
    }

    /// True if any molecule type has bonds.
    pub fn has_bonds(&self) -> bool {
        self.instances
            .iter()
            .any(|i| !self.molecule_types[i.molecule_type].bonds.is_empty())
    }
}

fn check_indices(mtype: &MoleculeType) -> Result<(), SystemError> {
    let n = mtype.atoms.len();
    let bad = |what: String| SystemError::BadIndex {
        molecule_type: mtype.name.clone(),
        what,
    };
    let check = |kind: &str, k: usize, atoms: &[usize]| -> Result<(), SystemError> {
        if let Some(&max) = atoms.iter().max()
            && max >= n
        {
            return Err(bad(format!(
                "{kind}[{k}] uses atom {max}, but the type has {n} atoms"
            )));
        }
        for (i, a) in atoms.iter().enumerate() {
            if atoms[..i].contains(a) {
                return Err(bad(format!("{kind}[{k}] repeats atom {a}")));
            }
        }
        Ok(())
    };
    for (k, b) in mtype.bonds.iter().enumerate() {
        check("bonds", k, &b.atoms)?;
    }
    for (k, a) in mtype.angles.iter().enumerate() {
        check("angles", k, &a.atoms)?;
    }
    for (k, t) in mtype.dihedrals.iter().enumerate() {
        check("dihedrals", k, &t.atoms)?;
    }
    for (k, t) in mtype.impropers.iter().enumerate() {
        check("impropers", k, &t.atoms)?;
    }
    for (k, c) in mtype.constraints.iter().enumerate() {
        check("constraints", k, &c.atoms)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atom(name: &str, mass: f64) -> AtomTemplate {
        AtomTemplate {
            name: name.into(),
            element: 0,
            mass_amu: mass,
            charge_e: None,
            atom_type: None,
            drude: None,
        }
    }

    fn diatomic() -> MoleculeType {
        MoleculeType {
            name: "AB".into(),
            formal_charge_e: 0,
            atoms: vec![atom("A", 1.0), atom("B", 2.0)],
            bonds: vec![Bond {
                atoms: [0, 1],
                form: None,
            }],
            angles: vec![],
            dihedrals: vec![],
            impropers: vec![],
            constraints: vec![],
        }
    }

    #[test]
    fn expands_components_in_canonical_order() {
        let single = MoleculeType {
            name: "C".into(),
            atoms: vec![atom("C", 3.0)],
            bonds: vec![],
            ..diatomic()
        };
        let system = System::new(
            "t",
            vec![diatomic(), single],
            &[(0, 2), (1, 1)],
            None,
            [false; 3],
        )
        .unwrap();
        assert_eq!(system.n_atoms(), 5);
        assert_eq!(system.masses(), &[1.0, 2.0, 1.0, 2.0, 3.0]);
        assert_eq!(system.molecule_index(), &[0, 0, 1, 1, 2]);
        assert_eq!(
            system.instances[2],
            Instance {
                molecule_type: 1,
                first_atom: 4
            }
        );
        assert!(system.charges().is_none() && system.atom_types().is_none());
        assert!(system.has_bonds());
    }

    #[test]
    fn rejects_inconsistent_input() {
        let mut bad = diatomic();
        bad.bonds[0].atoms = [0, 2];
        assert!(matches!(
            System::new("t", vec![bad], &[(0, 1)], None, [false; 3]),
            Err(SystemError::BadIndex { .. })
        ));
        let mut partial = diatomic();
        partial.atoms[0].charge_e = Some(1.0);
        assert_eq!(
            System::new("t", vec![partial], &[(0, 1)], None, [false; 3]),
            Err(SystemError::PartialCharges)
        );
        assert!(matches!(
            System::new("t", vec![diatomic()], &[(3, 1)], None, [false; 3]),
            Err(SystemError::UnknownMoleculeType { .. })
        ));
    }

    #[test]
    fn combination_rules() {
        let a = AtomType {
            name: "a".into(),
            sigma_nm: 0.3,
            epsilon_kjmol: 0.5,
        };
        let b = AtomType {
            name: "b".into(),
            sigma_nm: 0.4,
            epsilon_kjmol: 2.0,
        };
        let (s, e) = CombinationRule::Geometric.combine(&a, &b);
        assert!((s - 0.12f64.sqrt()).abs() < 1e-15 && (e - 1.0).abs() < 1e-15);
        let (s, _) = CombinationRule::LorentzBerthelot.combine(&a, &b);
        assert!((s - 0.35).abs() < 1e-15);
    }

    #[test]
    fn pair_overrides_replace_the_rule_for_their_pair_only() {
        let t = |name: &str, sigma_nm, epsilon_kjmol| AtomType {
            name: name.into(),
            sigma_nm,
            epsilon_kjmol,
        };
        let mut ff = ForceField {
            name: "t".into(),
            combination_rule: CombinationRule::LorentzBerthelot,
            scale_14_lj: 0.5,
            scale_14_coulomb: 0.5,
            atom_types: vec![t("a", 0.3, 0.5), t("b", 0.4, 2.0), t("c", 0.2, 1.0)],
            pair_overrides: vec![],
            drude: None,
            lj_species_scale: vec![],
        };
        let rule = ff.pair(0, 1);
        assert_eq!(rule, (0.35, 1.0));
        ff.pair_overrides.push(PairOverride {
            types: [1, 0],
            sigma_nm: 0.25,
            epsilon_kjmol: 3.0,
        });
        assert_eq!(ff.pair(0, 1), (0.25, 3.0));
        assert_eq!(ff.pair(1, 0), (0.25, 3.0));
        assert_eq!(
            ff.pair(0, 2),
            CombinationRule::LorentzBerthelot.combine(&ff.atom_types[0], &ff.atom_types[2])
        );
        assert_eq!(
            ff.pair(1, 1),
            CombinationRule::LorentzBerthelot.combine(&ff.atom_types[1], &ff.atom_types[1])
        );
    }

    fn drude(charge_e: f64) -> DrudeParams {
        DrudeParams {
            charge_e,
            k_kjmol_nm2: 418_400.0,
            mass_amu: 0.4,
            thole_a: 2.6,
        }
    }

    /// Two-atom molecules whose second atom is polarizable; atom types 0 and 1.
    fn polarizable() -> (MoleculeType, ForceField) {
        let mut m = diatomic();
        for (t, a) in m.atoms.iter_mut().enumerate() {
            (a.charge_e, a.atom_type) = (Some(0.5 - t as f64), Some(t));
        }
        m.atoms[1].drude = Some(drude(-1.5));
        let t = |name: &str| AtomType {
            name: name.into(),
            sigma_nm: 0.3,
            epsilon_kjmol: 0.5,
        };
        let ff = ForceField {
            name: "t".into(),
            combination_rule: CombinationRule::Geometric,
            scale_14_lj: 0.5,
            scale_14_coulomb: 0.5,
            atom_types: vec![t("a"), t("b")],
            pair_overrides: vec![],
            drude: Some(DrudeSettings {
                thole_screening: TholeScreening::AllDrudePairs,
                thole_cutoff_nm: 1.2,
                damping: vec![TangToennies {
                    core_types: vec![1],
                    b_per_nm: 45.0,
                    c: 1.0,
                    order: 4,
                }],
            }),
            lj_species_scale: vec![SpeciesEpsilonScale {
                molecule_types: [0, 0],
                epsilon_scale: 0.5,
            }],
        };
        (m, ff)
    }

    fn build(m: MoleculeType, ff: ForceField) -> Result<System, SystemError> {
        System::new("t", vec![m], &[(0, 3)], Some(ff), [false; 3])
    }

    #[test]
    fn drude_particles_are_not_atoms() {
        let (m, ff) = polarizable();
        let system = build(m, ff).unwrap();
        assert_eq!((system.n_atoms(), system.n_drude()), (6, 3));
        assert_eq!(system.n_particles(), 9);
        let atoms: Vec<usize> = system.drude_sites().iter().map(|d| d.atom).collect();
        assert_eq!(atoms, [1, 3, 5]);
        // masses and charges are those of the atoms: total mass, permanent charge
        assert_eq!(system.masses(), &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
        assert_eq!(
            system.charges().unwrap(),
            &[0.5, -0.5, 0.5, -0.5, 0.5, -0.5]
        );
    }

    /// spec/units.md §5 (0.2.0 proposal): α = 1 Å³ with k = 418 400 is |q| = 1.735359 e.
    #[test]
    fn polarizability_follows_from_charge_and_spring() {
        assert!((drude(-1.735359).alpha_nm3() - 1.0e-3).abs() < 1e-9);
    }

    #[test]
    fn the_species_scale_is_symmetric_and_defaults_to_one() {
        let (_, mut ff) = polarizable();
        ff.lj_species_scale = vec![SpeciesEpsilonScale {
            molecule_types: [2, 0],
            epsilon_scale: 0.3,
        }];
        assert_eq!(ff.species_epsilon_scale(0, 2), 0.3);
        assert_eq!(ff.species_epsilon_scale(2, 0), 0.3);
        assert_eq!(ff.species_epsilon_scale(0, 0), 1.0);
    }

    #[test]
    fn bad_drude_data_is_refused() {
        let nan = f64::NAN;
        for bad in [
            drude(0.0),
            drude(nan),
            DrudeParams {
                k_kjmol_nm2: nan,
                ..drude(1.0)
            },
            DrudeParams {
                k_kjmol_nm2: 0.0,
                ..drude(1.0)
            },
            DrudeParams {
                mass_amu: 2.0,
                ..drude(1.0)
            }, // the whole atom
            DrudeParams {
                mass_amu: nan,
                ..drude(1.0)
            },
            DrudeParams {
                thole_a: -1.0,
                ..drude(1.0)
            },
        ] {
            let (mut m, ff) = polarizable();
            m.atoms[1].drude = Some(bad);
            let error = build(m, ff).unwrap_err();
            assert!(matches!(error, SystemError::BadDrude { .. }), "{error}");
        }
        let edit = |f: &dyn Fn(&mut MoleculeType, &mut ForceField)| {
            let (mut m, mut ff) = polarizable();
            f(&mut m, &mut ff);
            build(m, ff).unwrap_err()
        };
        let settings = |f: fn(&mut DrudeSettings)| edit(&|_, ff| f(ff.drude.as_mut().unwrap()));
        for error in [
            edit(&|_, ff| ff.drude = None),
            edit(&|m, _| m.atoms[1].drude = None),
            settings(|d| d.thole_cutoff_nm = f64::NAN),
            settings(|d| d.damping[0].core_types = vec![0]), // not polarizable
            settings(|d| d.damping[0].core_types = vec![7]),
            settings(|d| d.damping[0].core_types = vec![]),
            settings(|d| d.damping[0].b_per_nm = 0.0),
            settings(|d| d.damping[0].c = f64::NAN),
            settings(|d| d.damping.push(d.damping[0].clone())),
        ] {
            assert!(matches!(error, SystemError::BadDrudeSettings(_)), "{error}");
        }
        for error in [
            edit(&|_, ff| ff.lj_species_scale[0].molecule_types = [0, 1]),
            edit(&|_, ff| ff.lj_species_scale[0].epsilon_scale = -0.1),
            edit(&|_, ff| ff.lj_species_scale[0].epsilon_scale = f64::NAN),
            edit(&|_, ff| ff.lj_species_scale.push(ff.lj_species_scale[0].clone())),
        ] {
            assert!(
                matches!(error, SystemError::BadSpeciesScale { .. }),
                "{error}"
            );
        }
    }
}
