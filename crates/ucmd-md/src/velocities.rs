//! Initial velocities.

use crate::constraints::Constraints;
use crate::dynamics::RunError;
use crate::kinetics::{
    center_of_mass, kinetic_energy, remove_angular_momentum, remove_com_velocity, temperature,
};
use crate::random::standard_normal;
use rand_chacha::ChaCha8Rng;
use ucmd_core::units::BOLTZMANN_KJMOL_K;
use ucmd_core::{Cell, Mat3, Vec3};

/// Maxwell–Boltzmann velocities at `temperature_k` (nm/ps).
///
/// Each component is drawn from N(0, k_B T/m); then the centre-of-mass velocity is removed if
/// `remove_com` and all velocities are rescaled so the kinetic temperature with `dof` degrees of
/// freedom is exactly `temperature_k` (deterministic for a given generator state).
pub fn maxwell_boltzmann(
    masses: &[f64],
    temperature_k: f64,
    dof: f64,
    remove_com: bool,
    rng: &mut ChaCha8Rng,
) -> Vec<Vec3> {
    let mut v: Vec<Vec3> = masses
        .iter()
        .map(|&m| {
            let sigma = (BOLTZMANN_KJMOL_K * temperature_k / m).sqrt();
            let mut g = || standard_normal(rng) * sigma;
            Vec3::new(g(), g(), g())
        })
        .collect();
    if remove_com {
        remove_com_velocity(&mut v, masses);
    }
    scale_to_temperature(&mut v, masses, temperature_k, dof);
    v
}

/// Scale all velocities so that the kinetic temperature with `dof` degrees of freedom is
/// `temperature_k`; nothing happens if either temperature is zero.
fn scale_to_temperature(v: &mut [Vec3], masses: &[f64], temperature_k: f64, dof: f64) {
    let current = temperature(kinetic_energy(v, masses), dof);
    if current > 0.0 && temperature_k > 0.0 {
        let scale = (temperature_k / current).sqrt();
        v.iter_mut().for_each(|x| *x *= scale);
    }
}

/// Smallest det(I)/(tr(I)/3)³ of the inertia tensor I that counts as a non-linear arrangement.
const LINEAR_TOLERANCE: f64 = 1e-10;

/// True if all atoms lie on one line (or there is only one): no rotation about it exists.
fn is_linear(positions: &[Vec3], masses: &[f64]) -> bool {
    let com = center_of_mass(positions, masses);
    let inertia: Mat3 = positions
        .iter()
        .zip(masses)
        .map(|(&r, &m)| {
            let d = r - com;
            (Mat3::IDENTITY * d.length_squared() - ucmd_force::outer(d, d)) * m
        })
        .sum();
    let mean = (inertia.x_axis.x + inertia.y_axis.y + inertia.z_axis.z) / 3.0;
    let det = inertia.determinant();
    det.is_nan() || det <= LINEAR_TOLERANCE * mean * mean * mean
}

/// Make start velocities agree with what the run holds at zero besides the centre-of-mass
/// momentum: with `remove_angular` the angular momentum, and the velocity along every constraint.
/// With `target` = (temperature in K, degrees of freedom of the run) the velocities are scaled
/// afterwards, so that the start has exactly that temperature.
///
/// The centre-of-mass momentum must already be zero; neither step changes it. Without
/// constraints and without `remove_angular` the velocities are left bit for bit unchanged.
/// `positions` (nm) are not changed: their projection onto the constraints, as the run does it,
/// is used internally. `remove_angular` is refused for atoms on one line, which have only two
/// rotational degrees of freedom.
pub fn prepare_start_velocities(
    positions: &[Vec3],
    velocities: &mut [Vec3],
    masses: &[f64],
    cell: Option<&Cell>,
    constraints: &Constraints,
    remove_angular: bool,
    target: Option<(f64, f64)>,
) -> Result<(), RunError> {
    if !remove_angular && constraints.is_empty() {
        return Ok(());
    }
    let inverse_masses: Vec<f64> = masses.iter().map(|m| 1.0 / m).collect();
    let fail = |source| RunError::Constraint { step: 0, source };
    let mut x = positions.to_vec();
    let mut scratch = vec![Vec3::ZERO; x.len()];
    constraints
        .shake(&mut x, &mut scratch, positions, &inverse_masses, cell, 1.0)
        .map_err(fail)?;
    if remove_angular {
        if is_linear(&x, masses) {
            return Err(RunError::Setup(
                "remove_angular needs atoms that are not all on one line".into(),
            ));
        }
        remove_angular_momentum(&x, velocities, masses);
    }
    // rigid rotation lies along the constraint surface and constraint impulses carry no momentum,
    // so neither operation undoes the other
    constraints
        .rattle(&x, velocities, masses, &inverse_masses, cell, 1.0)
        .map_err(fail)?;
    if let Some((temperature_k, dof)) = target {
        scale_to_temperature(velocities, masses, temperature_k, dof);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kinetics::{center_of_mass, degrees_of_freedom};
    use crate::random::{STREAM_VELOCITIES, stream};

    #[test]
    fn exact_temperature_zero_momentum_and_reproducible() {
        let masses: Vec<f64> = (0..500).map(|i| 1.0 + f64::from(i % 7)).collect();
        let dof = degrees_of_freedom(500, 0, true, false);
        let v = maxwell_boltzmann(
            &masses,
            300.0,
            dof,
            true,
            &mut stream(42, STREAM_VELOCITIES),
        );
        assert!((temperature(kinetic_energy(&v, &masses), dof) - 300.0).abs() < 1e-10);
        assert!(center_of_mass(&v, &masses).length() < 1e-12);
        let again = maxwell_boltzmann(
            &masses,
            300.0,
            dof,
            true,
            &mut stream(42, STREAM_VELOCITIES),
        );
        assert_eq!(v, again);
        let other = maxwell_boltzmann(
            &masses,
            300.0,
            dof,
            true,
            &mut stream(43, STREAM_VELOCITIES),
        );
        assert_ne!(v, other);
    }

    #[test]
    fn preparing_leaves_a_free_system_untouched() {
        let masses = [1.0, 16.0, 12.0];
        let x = [Vec3::ZERO, Vec3::X * 0.1, Vec3::Y * 0.1];
        let before =
            maxwell_boltzmann(&masses, 300.0, 6.0, true, &mut stream(1, STREAM_VELOCITIES));
        let mut v = before.clone();
        let none = Constraints::from_pairs(vec![]);
        prepare_start_velocities(&x, &mut v, &masses, None, &none, false, Some((300.0, 6.0)))
            .unwrap();
        assert_eq!(v, before);
    }

    /// Constraints and angular removal together: zero momenta, no velocity along a constraint
    /// and exactly the requested temperature.
    #[test]
    fn prepared_velocities_have_the_temperature_and_nothing_removed_left() {
        let masses = [16.0, 1.0, 1.0, 16.0, 1.0, 1.0];
        let x = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.1, 0.0, 0.0),
            Vec3::new(0.0, 0.1, 0.0),
            Vec3::new(0.4, 0.1, 0.2),
            Vec3::new(0.4, 0.2, 0.2),
            Vec3::new(0.4, 0.1, 0.3),
        ];
        let pairs: Vec<(usize, usize, f64)> = [0, 3]
            .iter()
            .flat_map(|&o| [(o, o + 1), (o, o + 2), (o + 1, o + 2)])
            .map(|(i, j)| (i, j, (x[i] - x[j]).length()))
            .collect();
        let constraints = Constraints::from_pairs(pairs.clone());
        let dof = degrees_of_freedom(6, 6, true, true);
        let mut v = maxwell_boltzmann(&masses, 300.0, dof, true, &mut stream(9, STREAM_VELOCITIES));
        prepare_start_velocities(
            &x,
            &mut v,
            &masses,
            None,
            &constraints,
            true,
            Some((300.0, dof)),
        )
        .unwrap();
        assert!((temperature(kinetic_energy(&v, &masses), dof) - 300.0).abs() < 1e-9);
        assert!(center_of_mass(&v, &masses).length() < 1e-9);
        let com = center_of_mass(&x, &masses);
        let angular: Vec3 = (0..6).map(|i| masses[i] * (x[i] - com).cross(v[i])).sum();
        assert!(angular.length() < 1e-8, "{angular}");
        for (i, j, d) in pairs {
            assert!((x[i] - x[j]).dot(v[i] - v[j]).abs() < 1e-8 * d);
        }
    }

    #[test]
    fn remove_angular_is_refused_for_atoms_on_one_line() {
        let masses = [1.0, 2.0, 3.0];
        let none = Constraints::from_pairs(vec![]);
        for x in [
            vec![Vec3::ZERO, Vec3::X * 0.1, Vec3::X * 0.3],
            vec![
                Vec3::ZERO,
                Vec3::new(0.1, 0.2, 0.3),
                Vec3::new(0.2, 0.4, 0.6),
            ],
        ] {
            let mut v = vec![Vec3::Y; 3];
            let result = prepare_start_velocities(&x, &mut v, &masses, None, &none, true, None);
            assert!(matches!(result, Err(RunError::Setup(m)) if m.contains("one line")));
        }
    }
}
