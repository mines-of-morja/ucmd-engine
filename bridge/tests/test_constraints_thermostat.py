"""The Nosé–Hoover chain with constraints holds the target temperature (E2.5 §2)."""

from __future__ import annotations

import numpy as np
import openmm as mm

from ucmd_bridge.constants import BOLTZMANN_KJMOL_K
from ucmd_bridge.integrators import nose_hoover_chain


def test_the_chain_holds_the_temperature_of_constrained_molecules() -> None:
    """Rigid dimers in traps that pull along the bond, as the engine's test of the same case
    (dynamics.rs). A chain that acts before the last velocity constraint counts velocities along the
    bonds, which are then removed: about 7 % too cold here."""
    n, d, t, k, dt = 64, 0.12, 300.0, 2.0e5, 0.002
    rng = np.random.default_rng(71)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    centre = np.stack([np.arange(n) % 8, np.arange(n) // 8, np.zeros(n)], 1) * 0.5
    x = np.stack([centre + 0.5 * d * u, centre - 0.5 * d * u], 1).reshape(-1, 3)
    sites = np.stack([centre + 0.65 * d * u, centre - 0.65 * d * u], 1).reshape(-1, 3)

    system = mm.System()
    trap = mm.CustomExternalForce(f"0.5*{k}*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    for name in ("x0", "y0", "z0"):
        trap.addPerParticleParameter(name)
    for i, site in enumerate(sites):
        system.addParticle((12.0, 16.0)[i % 2])
        trap.addParticle(i, site.tolist())
    for i in range(n):
        system.addConstraint(2 * i, 2 * i + 1, d)
    system.addForce(trap)

    dof = 5 * n
    integrator = nose_hoover_chain(dt, t, 0.1, 3, dof, constraints=True)
    integrator.setConstraintTolerance(1e-10)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPositions(x)
    context.setVelocitiesToTemperature(t, 7)
    integrator.step(5000)
    temps = []
    for _ in range(8000):  # every 10th of 80 000 steps
        integrator.step(10)
        kinetic = context.getState(getEnergy=True).getKineticEnergy()
        temps.append(2 * kinetic.value_in_unit(mm.unit.kilojoule_per_mole))
    temps = np.array(temps) / (dof * BOLTZMANN_KJMOL_K)
    blocks = temps.reshape(20, -1).mean(1)
    mean, error = blocks.mean(), blocks.std(ddof=1) / np.sqrt(20)
    print(f"constrained dimers, Nosé–Hoover chain: T {mean:.2f} ± {error:.2f} K (target {t})")
    assert error < 1.5, f"the run is too short, ± {error} K"
    assert abs(mean - t) < 4 * error + 0.5, f"T {mean} ± {error} K, target {t}"
