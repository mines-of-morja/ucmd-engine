//! Settings and cells the nonbonded providers must refuse or handle: partially periodic systems
//! (ucmd-engine#15), Ewald parameters out of range (#16) and skewed cells (#22).

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests may panic

use std::f64::consts::PI;
use ucmd_core::{
    AtomTemplate, AtomType, Cell, CombinationRule, ForceField, MoleculeType, System, Vec3,
};
use ucmd_force::{EvalRequest, ForceError, ForceProvider, ForceResult};
use ucmd_providers_classical::nonbonded::ewald_kmax;
use ucmd_providers_classical::{
    CoulombMethod, CutoffMode, LennardJones, LennardJonesConfig, Nonbonded, NonbondedConfig,
};

/// Two free ions of charge ±`charge` e; the LJ parameters are test numbers.
fn ions(charge: f64, periodicity: [bool; 3]) -> System {
    let ion = |name: &str, q: f64| MoleculeType {
        name: name.into(),
        formal_charge_e: 0,
        atoms: vec![AtomTemplate {
            name: name.into(),
            element: 0,
            mass_amu: 20.0,
            charge_e: Some(q),
            atom_type: Some(0),
            drude: None,
        }],
        bonds: vec![],
        angles: vec![],
        dihedrals: vec![],
        impropers: vec![],
        constraints: vec![],
    };
    let ff = ForceField {
        name: "test".into(),
        combination_rule: CombinationRule::Geometric,
        scale_14_lj: 0.5,
        scale_14_coulomb: 0.5,
        atom_types: vec![AtomType {
            name: "x".into(),
            sigma_nm: 0.3,
            epsilon_kjmol: 0.5,
        }],
        pair_overrides: vec![],
        drude: None,
        lj_species_scale: vec![],
    };
    let types = vec![ion("P", charge), ion("N", -charge)];
    System::new("ions", types, &[(0, 1), (1, 1)], Some(ff), periodicity).unwrap()
}

fn pme() -> NonbondedConfig {
    NonbondedConfig {
        cutoff_nm: Some(0.9),
        ..NonbondedConfig::default()
    }
}

const SLAB: [bool; 3] = [true, true, false];

#[test]
fn a_slab_gets_no_ewald_sum_and_no_tail_correction() {
    let unsupported = |config: NonbondedConfig, charge: f64| {
        matches!(
            Nonbonded::new("nb", config).initialize(&ions(charge, SLAB)),
            Err(ForceError::Unsupported(_))
        )
    };
    let with = |method| NonbondedConfig {
        coulomb: Some(method),
        ..pme()
    };
    assert!(unsupported(pme(), 1.0), "PME is the default");
    assert!(unsupported(with(CoulombMethod::Pme), 1.0));
    assert!(unsupported(with(CoulombMethod::Ewald), 1.0));
    let tail = NonbondedConfig {
        dispersion_correction: true,
        ..pme()
    };
    assert!(unsupported(tail, 0.0));
    // without charges there is no reciprocal sum, and the pair forces know the open direction
    assert!(!unsupported(pme(), 0.0));
    // three periodic directions stay as they are
    Nonbonded::new("nb", pme())
        .initialize(&ions(1.0, [true; 3]))
        .unwrap();

    for (periodicity, dispersion_correction, ok) in [
        (SLAB, true, false),
        (SLAB, false, true),
        ([true; 3], true, true),
    ] {
        let mut lj = LennardJones::new(LennardJonesConfig {
            cutoff_nm: 0.9,
            cutoff_mode: CutoffMode::Truncate,
            dispersion_correction,
            neighbor_skin_nm: 0.1,
            neighbor_list: true,
        });
        let result = lj.initialize(&ions(0.0, periodicity));
        assert_eq!(result.is_ok(), ok, "{periodicity:?}: {result:?}");
    }
}

#[test]
fn ewald_parameters_out_of_range_are_refused() {
    let initialize = |config| Nonbonded::new("nb", config).initialize(&ions(1.0, [true; 3]));
    for alpha in [0.0, -3.0, f64::NAN, f64::INFINITY] {
        let result = initialize(NonbondedConfig {
            ewald_alpha_per_nm: Some(alpha),
            ..pme()
        });
        assert!(
            matches!(result, Err(ForceError::InvalidInput(_))),
            "alpha {alpha}: {result:?}"
        );
    }
    // from 0.5 on, α = √(−ln(2·tolerance))/r_c is zero or not a number
    for ewald_tolerance in [0.0, 0.5, 0.7, f64::NAN] {
        let result = initialize(NonbondedConfig {
            ewald_tolerance,
            ..pme()
        });
        assert!(
            matches!(result, Err(ForceError::InvalidInput(_))),
            "tolerance {ewald_tolerance}: {result:?}"
        );
    }
    initialize(NonbondedConfig {
        ewald_alpha_per_nm: Some(3.0),
        ewald_tolerance: 0.49,
        ..pme()
    })
    .unwrap();
}

/// The strongest skew the reduced form allows.
fn skewed() -> Cell {
    Cell::new(
        [[2.0, 0.0, 0.0], [1.0, 2.0, 0.0], [1.0, 1.0, 2.0]],
        [true; 3],
    )
    .unwrap()
}

#[test]
fn the_ewald_range_holds_every_k_vector_inside_the_cutoff() {
    let (alpha, tolerance) = (3.0, 1e-5);
    let k_cut = 2.0 * alpha * f64::sqrt(-f64::ln(tolerance));
    let cubic = Cell::new(
        [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
        [true; 3],
    )
    .unwrap();
    for cell in [cubic, skewed()] {
        let kmax = ewald_kmax(&cell, alpha, tolerance);
        let [a, b, c] = cell.rows();
        let volume = a.dot(b.cross(c));
        let reciprocal = [b.cross(c), c.cross(a), a.cross(b)].map(|v| v * (2.0 * PI / volume));
        let mut reached = [0u32; 3];
        for m0 in -40i32..=40 {
            for m1 in -40i32..=40 {
                for m2 in -40i32..=40 {
                    let k = reciprocal[0] * f64::from(m0)
                        + reciprocal[1] * f64::from(m1)
                        + reciprocal[2] * f64::from(m2);
                    if k.length() <= k_cut {
                        for (r, m) in reached.iter_mut().zip([m0, m1, m2]) {
                            *r = (*r).max(m.unsigned_abs());
                        }
                    }
                }
            }
        }
        for d in 0..3 {
            assert!(
                reached[d] <= kmax[d],
                "needs {reached:?}, the range is {kmax:?}"
            );
            assert!(
                kmax[d] <= reached[d] + 2,
                "needs {reached:?}, the range is {kmax:?}"
            );
        }
    }
}

/// Forces with the default range against a range far beyond it, in a skewed cell.
#[test]
fn ewald_forces_in_a_skewed_cell_are_converged() {
    let system = ions(1.0, [true; 3]);
    let x = [Vec3::new(0.1, 0.2, 0.3), Vec3::new(0.9, 0.75, 1.1)];
    let forces = |ewald_kmax| {
        let mut provider = Nonbonded::new(
            "nb",
            NonbondedConfig {
                cutoff_nm: Some(0.65),
                coulomb: Some(CoulombMethod::Ewald),
                ewald_kmax,
                neighbor_skin_nm: 0.05,
                ..NonbondedConfig::default()
            },
        );
        provider.initialize(&system).unwrap();
        let mut out = ForceResult::default();
        provider
            .evaluate(&x, Some(&skewed()), &EvalRequest::everything(), &mut out)
            .unwrap();
        out.forces
    };
    let (default, converged) = (forces(None), forces(Some([40; 3])));
    for (a, b) in default.iter().zip(&converged) {
        let error = (*a - *b).length() / b.length();
        assert!(error < 1e-6, "relative force error {error:e}");
    }
}
