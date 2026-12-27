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
/// makes one move, after an uphill move also the step back over at most half of that move: at most
/// 1.5 times the limit in all. The step back used to ignore the limit and threw atoms by nanometres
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

/// FIRE 2.0 as published (Guénolé et al. 2020, semi-implicit Euler), without a displacement limit
/// and without constraints. Returns the configurations it evaluates, the number of uphill moves
/// after the initial delay, and the largest move of an atom.
fn published_fire(
    provider: &mut Recorder,
    masses: &[f64],
    mut x: Vec<Vec3>,
    c: &FireConfig,
) -> (Vec<Vec<Vec3>>, usize, f64) {
    let mut forces = |x: &[Vec3], step| {
        let mut out = ForceResult::default();
        let request = EvalRequest {
            step,
            ..EvalRequest::everything()
        };
        provider.evaluate(x, None, &request, &mut out).unwrap();
        out.forces
    };
    let norm = |v: &[Vec3]| v.iter().map(|v| v.length_squared()).sum::<f64>().sqrt();
    let mut v = vec![Vec3::ZERO; x.len()];
    let mut f = forces(&x, 0);
    let (mut dt, mut alpha) = (c.dt_start_ps, c.alpha_start);
    let (mut downhill, mut uphill_moves, mut largest) = (0, 0, 0.0f64);
    let mut seen = vec![x.clone()];
    for step in 1..=c.max_steps {
        if f.iter().zip(&v).map(|(f, v)| f.dot(*v)).sum::<f64>() > 0.0 {
            downhill += 1;
            if downhill > c.n_delay {
                dt = (dt * c.f_inc).min(c.dt_max_factor * c.dt_start_ps);
                alpha *= c.f_alpha;
            }
        } else {
            downhill = 0;
            if step >= c.n_delay {
                uphill_moves += 1;
                if dt * c.f_dec >= c.dt_min_factor * c.dt_start_ps {
                    dt *= c.f_dec;
                }
                alpha = c.alpha_start;
            }
            for (x, v) in x.iter_mut().zip(&mut v) {
                *x -= 0.5 * dt * *v; // with the Δt of the line above
                *v = Vec3::ZERO;
            }
        }
        for ((v, f), m) in v.iter_mut().zip(&f).zip(masses) {
            *v += (dt / m) * *f;
        }
        let (v_norm, f_norm) = (norm(&v), norm(&f));
        for ((v, f), x) in v.iter_mut().zip(&f).zip(&mut x) {
            *v = (1.0 - alpha) * *v + (alpha * v_norm / f_norm) * *f;
            *x += dt * *v;
            largest = largest.max(dt * v.length());
        }
        f = forces(&x, step);
        seen.push(x.clone());
    }
    (seen, uphill_moves, largest)
}

/// The displacement limit must not change a minimization that never reaches it: every
/// configuration is that of the published algorithm, bit for bit, also after uphill moves.
#[test]
fn the_minimizer_is_the_published_fire_where_the_limit_is_not_reached() {
    let (cells, a) = (5, 0.38);
    let l = f64::from(cells) * a;
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let mut start = Vec::new();
    for i in 0..cells {
        for j in 0..cells {
            for k in 0..cells {
                let site = Vec3::new(f64::from(i), f64::from(j), f64::from(k)) * a;
                start.push(site + (unit_cube(&mut rng) - Vec3::ONE * 0.5) * 0.02);
            }
        }
    }
    let masses = vec![40.0; start.len()];
    let recorder = || Recorder {
        cell: cubic(l),
        seen: Vec::new(),
    };
    let config = FireConfig {
        max_steps: 1500,
        max_force_kjmol_nm: 1e-12,
        ..FireConfig::default()
    };
    let (expected, uphill, largest) =
        published_fire(&mut recorder(), &masses, start.clone(), &config);
    assert!(uphill >= 3, "only {uphill} uphill moves: nothing is tested");
    assert!(
        largest < config.max_step_nm,
        "a move of {largest} nm reaches the limit"
    );
    let mut provider = recorder();
    minimize(
        &mut provider,
        &masses,
        &mut start,
        Some(&cubic(l)),
        &Constraints::from_pairs(vec![]),
        &config,
        |_, _, _| {},
    )
    .unwrap();
    assert_eq!(provider.seen.len(), expected.len());
    for (step, (ours, published)) in provider.seen.iter().zip(&expected).enumerate() {
        assert!(ours == published, "step {step} differs");
    }
}

/// Harmonic tethers to the origin with a virial; fails when it evaluates step `fail_at`.
struct Tether {
    fail_at: Option<u64>,
}

impl ForceProvider for Tether {
    fn name(&self) -> &str {
        "tether"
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
        request: &EvalRequest,
        out: &mut ForceResult,
    ) -> Result<(), ForceError> {
        if self.fail_at == Some(request.step) {
            return Err(ForceError::NotConverged("test".into()));
        }
        out.reset(x.len());
        for (f, r) in out.forces.iter_mut().zip(x) {
            *f = -1000.0 * *r;
        }
        out.energy = Some(500.0 * x.iter().map(|r| r.length_squared()).sum::<f64>());
        out.virial = Some(Mat3::IDENTITY * -10.0);
        Ok(())
    }
}

/// Invariant 8: after a failed step the thermostat, the barostat and their generators are those
/// of the last good state, and going on from there gives the uninterrupted run bit for bit.
#[test]
fn a_failed_step_leaves_no_trace() {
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
    let system = System::new("t", vec![molecule], &[(0, 8)], None, [true; 3]).unwrap();
    let state = || {
        let x = (0..8).map(|k| Vec3::new(0.01 * f64::from(k), 0.02, -0.01 * f64::from(k)));
        let v = (0..8).map(|k| Vec3::new(0.3, -0.1 * f64::from(k), 0.2));
        State::new(x.collect(), Some(v.collect()), Some(cubic(2.0)))
    };
    let thermostat = |name: &str| -> Option<Box<dyn Thermostat>> {
        let rng = stream(1, STREAM_THERMOSTAT);
        match name {
            "csvr" => Some(Box::new(Csvr::new(300.0, 0.1, rng))),
            "nose-hoover-chain" => Some(Box::new(NoseHooverChain::new(300.0, 0.1, 3))),
            "langevin" => Some(Box::new(Langevin::new(300.0, 1.0, rng))),
            _ => None,
        }
    };
    let barostat = || {
        let config = CRescaleConfig {
            pressure_bar: 1.0,
            tau_ps: 0.5,
            compressibility_per_bar: 1e-5,
            every: 1,
            temperature_k: 300.0,
        };
        CRescale::new(config, stream(1, STREAM_BAROSTAT)).unwrap()
    };
    for (name, pressure) in [
        ("none", false),
        ("csvr", false),
        ("nose-hoover-chain", false),
        ("langevin", false),
        ("csvr", true),
        ("nose-hoover-chain", true),
    ] {
        let start = |fail_at| {
            let md = Dynamics::new(
                &system,
                Tether { fail_at },
                state(),
                DynamicsConfig::nve(0.001),
                thermostat(name),
            )
            .unwrap();
            if pressure {
                md.with_barostat(barostat()).unwrap()
            } else {
                md
            }
        };
        let mut whole = start(None);
        let mut broken = start(Some(7));
        for _ in 0..6 {
            whole.step().unwrap();
            broken.step().unwrap();
        }
        let case = format!("{name}, barostat {pressure}");
        assert!(broken.step().is_err(), "{case}");
        assert_eq!(broken.state(), whole.state(), "{case}: state");
        assert_eq!(
            broken.thermostat_state(),
            whole.thermostat_state(),
            "{case}: chain"
        );
        assert_eq!(
            broken.thermostat_work(),
            whole.thermostat_work(),
            "{case}: work"
        );
        let generator = |md: &Dynamics<Tether>| {
            (
                md.thermostat().and_then(|t| t.rng().cloned()),
                md.barostat().map(|b| b.rng().clone()),
            )
        };
        assert_eq!(generator(&broken), generator(&whole), "{case}: generators");
    }
}

/// Every force on a rigid water can be projected, and nothing is left along a constraint. A force
/// along the symmetry axis (as in a crystal) used to be refused nearly always, a random one now and
/// then: where a constraint's own terms cancel, the residual cannot reach a tolerance relative to
/// them alone.
#[test]
fn forces_on_a_rigid_water_are_projected() {
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let (r_oh, half) = (0.1012f64, 113.24f64.to_radians() / 2.0);
    let w = [15.9994, 1.008, 1.008].map(|m: f64| 1.0 / m);
    let direction = |rng: &mut ChaCha8Rng| (2.0 * unit_cube(rng) - Vec3::ONE).normalize();
    for k in 0..20_000 {
        let a = direction(&mut rng);
        let t = direction(&mut rng);
        let b = (t - a * a.dot(t)).normalize();
        let x = [
            Vec3::ZERO,
            r_oh * (half.cos() * a + half.sin() * b),
            r_oh * (half.cos() * a - half.sin() * b),
        ];
        let pairs = vec![(0, 1, r_oh), (0, 2, r_oh), (1, 2, (x[1] - x[2]).length())];
        let constraints = Constraints::from_pairs(pairs.clone());
        // every second force lies along the symmetry axis, as in a crystal
        let f = if k % 2 == 0 {
            [a * 1e3, a * -500.0, a * -500.0]
        } else {
            [(); 3].map(|()| direction(&mut rng) * 1e3)
        };
        let projected = constraints
            .project_forces(&x, &f, &w, None)
            .unwrap_or_else(|e| panic!("force {k}: {e}"));
        let largest = f.iter().map(|f| f.length()).fold(0.0, f64::max);
        for &(i, j, d) in &pairs {
            let along = (x[i] - x[j]).dot(projected[i] * w[i] - projected[j] * w[j]);
            assert!(
                along.abs() <= 1e-8 * d * largest,
                "force {k}: {along:e} along {i}-{j}"
            );
        }
    }
}
