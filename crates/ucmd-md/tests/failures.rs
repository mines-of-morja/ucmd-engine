//! What must hold when a step goes wrong or a system is awkward: the displacement limit of the
//! minimizer (ucmd-engine#12), the state after a failed step (#13), and the force projection of
//! rigid molecules (#21).

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests may panic

use rand::{Rng, RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use ucmd_core::{AtomTemplate, Cell, Mat3, MoleculeType, State, System, Vec3};
use ucmd_force::{Capabilities, EvalRequest, ForceError, ForceProvider, ForceResult};
use ucmd_md::minimize::{FireConfig, minimize};
use ucmd_md::random::{STREAM_BAROSTAT, STREAM_THERMOSTAT, stream};
use ucmd_md::{
    CRescale, CRescaleConfig, Constraints, Csvr, Dynamics, DynamicsConfig, Langevin,
    NoseHooverChain, Thermostat,
};

fn unit_cube<R: Rng>(rng: &mut R) -> Vec3 {
    Vec3::new(rng.random(), rng.random(), rng.random())
}

fn cubic(l: f64) -> Cell {
    Cell::new([[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]], [true; 3]).unwrap()
}

/// Lennard-Jones (σ = 0.34 nm, ε = 1 kJ/mol, nearest images) that keeps every configuration.
struct Recorder {
    cell: Cell,
    seen: Vec<Vec<Vec3>>,
}

impl ForceProvider for Recorder {
    fn name(&self) -> &str {
        "recorder"
    }
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            periodic: true,
            virial: false,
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
        self.seen.push(x.to_vec());
        out.reset(x.len());
        let mut energy = 0.0;
        for i in 0..x.len() {
            for j in 0..i {
                let d = self.cell.minimum_image(x[i] - x[j]);
                let r2 = d.length_squared();
                let s6 = (0.34f64 * 0.34 / r2).powi(3);
                energy += 4.0 * (s6 * s6 - s6);
                let f = d * (24.0 * (2.0 * s6 * s6 - s6) / r2);
                out.forces[i] += f;
                out.forces[j] -= f;
            }
        }
        out.energy = Some(energy);
        Ok(())
    }
}

/// `max_step_nm` limits every move of an atom. From one evaluation to the next the minimizer
/// makes one move, after an uphill move also the step back over half of that move: at most 1.5
/// times the limit in all. The step back used to ignore the limit and threw atoms by nanometres
/// when it followed a shortened move.
#[test]
fn the_minimizer_keeps_the_displacement_limit_when_it_steps_back() {
    for seed in 0..4 {
        let (n, l) = (200, 2.2);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut x: Vec<Vec3> = (0..n).map(|_| unit_cube(&mut rng) * l).collect();
        let mut provider = Recorder {
            cell: cubic(l),
            seen: Vec::new(),
        };
        let config = FireConfig {
            max_steps: 400,
            max_force_kjmol_nm: 1.0,
            ..FireConfig::default()
        };
        minimize(
            &mut provider,
            &vec![40.0; n],
            &mut x,
            Some(&cubic(l)),
            &Constraints::from_pairs(vec![]),
            &config,
            |_, _, _| {},
        )
        .unwrap();
        let largest = provider
            .seen
            .windows(2)
            .flat_map(|w| w[0].iter().zip(&w[1]).map(|(a, b)| (*b - *a).length()))
            .fold(0.0, f64::max);
        assert!(
            largest <= 1.5 * config.max_step_nm * (1.0 + 1e-9),
            "seed {seed}: an atom moved {largest} nm, the limit is {}",
            config.max_step_nm
        );
    }
}
