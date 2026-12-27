//! ucmd-engine#20: a provider that breaks the contract is an error inside a `Composite` as well.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests may panic

use ucmd_core::{AtomTemplate, Cell, Mat3, MoleculeType, System, Vec3};
use ucmd_force::{
    Capabilities, Composite, EvalRequest, ForceError, ForceProvider, ForceResult, Guarded,
};

#[derive(Clone, Copy, Debug)]
enum Fault {
    None,
    NoEnergy,
    NoVirial,
    ShortForces,
}

struct Fake(Fault);

impl ForceProvider for Fake {
    fn name(&self) -> &str {
        "fake"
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
        _: Option<&Cell>,
        _: &EvalRequest,
        out: &mut ForceResult,
    ) -> Result<(), ForceError> {
        out.reset(x.len());
        out.energy = Some(5.0);
        out.virial = Some(Mat3::IDENTITY);
        match self.0 {
            Fault::None => {}
            Fault::NoEnergy => out.energy = None,
            Fault::NoVirial => out.virial = None,
            Fault::ShortForces => out.forces.truncate(1),
        }
        Ok(())
    }
}

#[test]
fn a_child_that_breaks_the_contract_is_named_and_refused() {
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
    let system = System::new("t", vec![molecule], &[(0, 3)], None, [false; 3]).unwrap();
    let evaluate = |fault| {
        let mut sum = Composite::new("providers");
        sum.push("good", Box::new(Fake(Fault::None)));
        sum.push("bad", Box::new(Fake(fault)));
        let mut guarded = Guarded::new(sum);
        guarded.initialize(&system).unwrap();
        let mut out = ForceResult::default();
        guarded
            .evaluate(
                &[Vec3::ZERO, Vec3::X, Vec3::Y],
                None,
                &EvalRequest::everything(),
                &mut out,
            )
            .map(|()| out.energy)
    };
    assert_eq!(evaluate(Fault::None).unwrap(), Some(10.0));
    for fault in [Fault::NoEnergy, Fault::NoVirial, Fault::ShortForces] {
        match evaluate(fault) {
            Err(ForceError::Contract(what)) => assert!(what.contains("bad"), "{fault:?}: {what}"),
            other => panic!("{fault:?}: {other:?}"),
        }
    }
}
