"""Born–Oppenheimer dynamics of a Drude package in the gas phase (umbrella ADR 0032, draft).

The Drude particles carry no inertia: before every force kick they are moved to the minimum of
the energy with the atoms held fixed, and each atom moves with its full mass on that surface
(U_BO(x_atoms) = min over the Drude positions). With Langevin BAOAB on the atoms this samples the
atoms' configurations canonically at the thermostat's temperature, as the fixed-charge gas phase
does (ADR 0020 item 1), which is what ⟨U_gas⟩ of ΔH_vap needs.

Opt-in, not spec'd yet: `ucmd-openmm run --drude-dynamics scf`, which `ucmd run` passes on from the
machine profile's `[backend] drude_dynamics = "scf"`. Only for non-periodic packages.

The integrator (`scf_integrator`) is the bridge's BAOAB or velocity Verlet (integrators.py) with
the relaxation after the (second) drift:

- the Drude particles are first moved by their displacement of the previous step (a prediction;
  only the starting point of the relaxation, not its result);
- conjugate gradients on the forces of the Drude particles, preconditioned by their spring
  constants: r = F_D, z = r/k, the product of the Hessian with the search direction p from the
  force difference along p, A p = F_D(x) − F_D(x + p), exact for an energy quadratic in the Drude
  positions (Thole screening makes it slightly non-quadratic; the residual is recomputed from the
  forces after every inner sweep, and the sweep repeats until that residual converges);
- converged when the Euclidean norm of the forces on all Drude particles is below the tolerance.

The relaxation evaluates only the force terms that depend on a Drude position (`DRUDE_GROUP`). The
velocities of the Drude particles stay zero, so they carry no kinetic energy; their mass in the
System stays m_D only because OpenMM's CustomIntegrator needs a mass to move a particle, and
`scf_system` puts each atom's full mass on its core.

On OpenMM's Reference platform a CustomNonbondedForce of a molecule of 25 particles costs about
ten times what the same pairs cost as a bond force, so `scf_system` evaluates the pair kernels of
a non-periodic package as explicit pair lists (`pair_list_force`): the same energy expressions,
the same parameters, the same excluded pairs.
"""

from __future__ import annotations

import numpy as np
import openmm as mm

from .model import ModelError
from .package import Topology

DRUDE_DYNAMICS = ("extended", "scf")
# Proposed defaults, pending the author (umbrella ADR 0032 draft, Q32.2): the norm of the forces on
# all Drude particles after the relaxation (kJ/mol/nm), and the most iterations of one relaxation.
SCF_TOLERANCE_KJMOL_NM = 1e-3
SCF_MAX_ITERATIONS = 100
DRUDE_GROUP = 1  # force group of every term that depends on a Drude position
OTHER_GROUP = 0


class ScfError(ModelError):
    """The relaxation of the Drude particles did not converge, or the model does not allow it."""


def pair_list_force(force: mm.CustomNonbondedForce) -> mm.Force:
    """The same interaction as `force` (NoCutoff, no long-range correction, no interaction groups,
    no switching) as an explicit list of all its non-excluded particle pairs: a CustomBondForce,
    or a two-particle CustomCompoundBondForce if the expression uses tabulated functions. The
    per-particle parameters `name` become the per-bond parameters `name1` and `name2`, which is
    how the original expression refers to them."""
    if force.getNonbondedMethod() != mm.CustomNonbondedForce.NoCutoff:
        raise ValueError("pair_list_force needs a CustomNonbondedForce without a cutoff")
    if force.getNumInteractionGroups() or force.getUseLongRangeCorrection():
        raise ValueError("pair_list_force: interaction groups and tail corrections are not covered")
    if force.getUseSwitchingFunction() or force.getNumEnergyParameterDerivatives():
        raise ValueError("pair_list_force: switching and parameter derivatives are not covered")
    if getattr(force, "getNumComputedValues", lambda: 0)():
        raise ValueError("pair_list_force: computed values are not covered")
    n_params = force.getNumPerParticleParameters()
    names = [force.getPerParticleParameterName(i) for i in range(n_params)]
    expression = force.getEnergyFunction()
    tabulated = force.getNumTabulatedFunctions() > 0
    if tabulated:
        if any(f"{n}{s}" in ("p1", "p2") for n in names for s in ("1", "2")):
            raise ValueError("pair_list_force: a parameter name clashes with the particles p1, p2")
        out = mm.CustomCompoundBondForce(2, f"{expression}; r = distance(p1, p2)")
        for i in range(force.getNumTabulatedFunctions()):
            function = mm.XmlSerializer.deserialize(
                mm.XmlSerializer.serialize(force.getTabulatedFunction(i))
            )
            out.addTabulatedFunction(force.getTabulatedFunctionName(i), function)
    else:
        out = mm.CustomBondForce(expression)
    for i in range(force.getNumGlobalParameters()):
        out.addGlobalParameter(
            force.getGlobalParameterName(i), force.getGlobalParameterDefaultValue(i)
        )
    for suffix in ("1", "2"):
        for name in names:
            out.addPerBondParameter(name + suffix)
    excluded = {
        tuple(sorted(force.getExclusionParticles(k))) for k in range(force.getNumExclusions())
    }
    n = force.getNumParticles()
    params = [list(force.getParticleParameters(i)) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in excluded:
                continue
            if tabulated:
                out.addBond([i, j], params[i] + params[j])
            else:
                out.addBond(i, j, params[i] + params[j])
    out.setUsesPeriodicBoundaryConditions(False)
    out.setForceGroup(force.getForceGroup())
    return out


def _depends_on_drudes(force: mm.Force) -> bool:
    """Forces whose energy depends on Drude positions: Coulomb (the Drude charges), the springs
    and the Thole/Tang–Toennies pair terms (drude.drude_forces, recognized by their Coulomb
    constant `ke`). LJ and the bonded terms act on the atoms only."""
    if isinstance(force, (mm.NonbondedForce, mm.DrudeForce)):
        return True
    text = force.getEnergyFunction() if hasattr(force, "getEnergyFunction") else ""
    return "ke/r" in text


def scf_system(system: mm.System, top: Topology) -> mm.System:
    """A copy of the bridge's System for Born–Oppenheimer dynamics of a non-periodic package:
    every core with its atom's full mass, the Drude-dependent terms in `DRUDE_GROUP` and the rest
    in `OTHER_GROUP`, and the pair kernels as explicit pair lists. The energy is the same function
    of all particle positions (the start-up conformance check runs on this System)."""
    if top.cell_nm is not None:
        raise ScfError("Born–Oppenheimer Drude dynamics is implemented for non-periodic packages")
    out = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    if top.drude is not None:
        for i in top.drude.atom:
            out.setParticleMass(int(i), float(top.masses_amu[int(i)]))
    for k in reversed(range(out.getNumForces())):
        force = out.getForce(k)
        if isinstance(force, mm.CustomNonbondedForce):
            replacement = pair_list_force(force)
            out.removeForce(k)
            out.addForce(replacement)
    for k in range(out.getNumForces()):
        force = out.getForce(k)
        force.setForceGroup(DRUDE_GROUP if _depends_on_drudes(force) else OTHER_GROUP)
    return out


def check_drude_groups(context: mm.Context, top: Topology) -> None:
    """The relaxation sees only `DRUDE_GROUP`: refuse a model in which another term pushes a
    Drude particle (it would relax to the wrong place)."""
    if top.drude is None:
        return
    f = context.getState(getForces=True, groups={OTHER_GROUP}).getForces(asNumpy=True)
    f = np.asarray(f.value_in_unit(mm.unit.kilojoule_per_mole / mm.unit.nanometer))
    if np.abs(f[top.n_atoms :]).max() != 0.0:
        raise ScfError("a force term outside the Drude group acts on Drude particles")


def _relaxation(integ: mm.CustomIntegrator) -> None:
    """Predict, then relax the Drude particles (module docstring). Uses f{DRUDE_GROUP} only."""
    fd = f"f{DRUDE_GROUP}"
    integ.addComputePerDof("xs", "x")
    integ.addComputePerDof("x", "x + 2*dx - dxp")  # second-order prediction (zero for atoms)
    integ.addComputePerDof("r", f"isd*{fd}")
    integ.addComputeSum("rr", "r*r")
    integ.addComputeGlobal("it", "0")
    integ.addComputeGlobal("go", "step(rr - tol2)")
    integ.beginWhileBlock("go > 0.5")  # one sweep of conjugate gradients from the true residual
    integ.addComputePerDof("z", "r/kd")
    integ.addComputeSum("rz", "r*z")
    integ.addComputePerDof("p", "z")
    integ.addComputeGlobal("inner", "1")
    integ.beginWhileBlock("inner > 0.5")
    integ.addComputePerDof("x", "x + p")
    integ.addComputePerDof("ap", f"r - isd*{fd}")
    integ.addComputePerDof("x", "x - p")
    integ.addComputeSum("pap", "p*ap")
    integ.addComputeGlobal("alpha", "rz/pap")
    integ.addComputePerDof("x", "x + alpha*p")
    integ.addComputePerDof("r", "r - alpha*ap")
    integ.addComputeSum("rr", "r*r")
    integ.addComputePerDof("z", "r/kd")
    integ.addComputeSum("rzn", "r*z")
    integ.addComputePerDof("p", "z + (rzn/rz)*p")
    integ.addComputeGlobal("rz", "rzn")
    integ.addComputeGlobal("it", "it + 1")
    # the recursive residual; the true one is checked after the sweep (a tighter inner target,
    # 0.1 of the tolerance, took 14 % more iterations on one EC with no fewer outer sweeps)
    integ.addComputeGlobal("inner", "step(rr - tol2)*step(maxit - 0.5 - it)")
    integ.endBlock()
    integ.addComputePerDof("r", f"isd*{fd}")
    integ.addComputeSum("rr", "r*r")
    integ.addComputeGlobal("go", "step(rr - tol2)*step(maxit - 0.5 - it)")
    integ.endBlock()
    # bookkeeping: NaN counts as not converged (step(NaN) is 0)
    integ.addComputeGlobal("failures", "failures + 1 - step(tol2 - rr)")
    integ.addComputeGlobal("worst", "max(worst, it)")
    integ.addComputeGlobal("iterations", "iterations + it")
    integ.addComputeGlobal("relaxations", "relaxations + 1")
    integ.addComputePerDof("dxp", "dx")
    integ.addComputePerDof("dx", "isd*(x - xs)")


def scf_integrator(
    dt_ps: float,
    temperature_k: float | None = None,
    friction_per_ps: float | None = None,
    tolerance_kjmol_nm: float = SCF_TOLERANCE_KJMOL_NM,
    max_iterations: int = SCF_MAX_ITERATIONS,
) -> mm.CustomIntegrator:
    """Langevin BAOAB (with temperature and friction) or velocity Verlet (NVE), as integrators.py,
    with the Drude particles relaxed before the last kick. Call `set_scf_variables` once the
    Context exists. Without Drude particles (all masks zero) the arithmetic of every update is
    that of integrators.langevin_baoab / velocity_verlet."""
    if (temperature_k is None) != (friction_per_ps is None):
        raise ValueError("BAOAB needs a temperature and a friction; NVE neither")
    if not tolerance_kjmol_nm > 0.0 or max_iterations < 1:
        raise ValueError("the SCF tolerance must be > 0 and the iteration cap ≥ 1")
    integ = mm.CustomIntegrator(dt_ps)
    langevin = temperature_k is not None
    if langevin:
        from .constants import BOLTZMANN_KJMOL_K

        integ.addGlobalVariable("kT", BOLTZMANN_KJMOL_K * temperature_k)
        integ.addGlobalVariable("c", float(np.exp(-friction_per_ps * dt_ps)))
    for name, value in (
        ("tol2", tolerance_kjmol_nm**2), ("maxit", float(max_iterations)), ("rr", 0.0),
        ("rz", 0.0), ("rzn", 0.0), ("pap", 0.0), ("alpha", 0.0), ("it", 0.0), ("go", 0.0),
        ("inner", 0.0), ("failures", 0.0), ("worst", 0.0), ("iterations", 0.0),
        ("relaxations", 0.0),
    ):  # fmt: skip
        integ.addGlobalVariable(name, value)
    for name, value in (("isd", 0.0), ("kd", 1.0), ("r", 0.0), ("z", 0.0), ("p", 0.0),
                        ("ap", 0.0), ("xs", 0.0), ("dx", 0.0), ("dxp", 0.0)):  # fmt: skip
        integ.addPerDofVariable(name, value)
    integ.addUpdateContextState()
    # Drude particles never move by themselves; folded into the kick, because the Reference
    # platform draws random numbers for every computation, and a separate v*(1 - isd) would
    # change the Gaussian numbers of the first step against integrators.langevin_baoab (tests)
    integ.addComputePerDof("v", "(v + 0.5*dt*f/m)*(1 - isd)")
    if langevin:
        integ.addComputePerDof("x", "x + 0.5*dt*v")
        integ.addComputePerDof("v", "(c*v + sqrt((1 - c*c)*kT/m)*gaussian)*(1 - isd)")
        integ.addComputePerDof("x", "x + 0.5*dt*v")
    else:
        integ.addComputePerDof("x", "x + dt*v")
    _relaxation(integ)
    integ.addComputePerDof("v", "v + 0.5*dt*f/m*(1 - isd)")
    return integ


def set_scf_variables(integ: mm.CustomIntegrator, top: Topology, n_particles: int) -> None:
    """The per-particle masks of `scf_integrator`: which degrees of freedom are Drude particles,
    and their spring constants (the preconditioner)."""
    isd = np.zeros((n_particles, 3))
    kd = np.ones((n_particles, 3))
    if top.drude is not None:
        idx = top.n_atoms + np.arange(len(top.drude.atom))
        isd[idx] = 1.0
        kd[idx] = top.drude.k_kjmol_nm2[:, None]
    integ.setPerDofVariableByName("isd", [mm.Vec3(*row) for row in isd])
    integ.setPerDofVariableByName("kd", [mm.Vec3(*row) for row in kd])


def scf_statistics(integ: mm.CustomIntegrator) -> dict:
    """Relaxations so far, their mean and largest number of iterations, and failures."""
    g = integ.getGlobalVariableByName
    n = g("relaxations")
    return {
        "relaxations": int(n),
        "iterations_mean": g("iterations") / n if n else 0.0,
        "iterations_max": int(g("worst")),
        "failures": int(g("failures")),
    }


def check_scf(integ: mm.CustomIntegrator, step: int) -> None:
    """Stop the run if a relaxation since the start did not converge (invariant 7)."""
    g = integ.getGlobalVariableByName
    if g("failures") > 0:
        raise ScfError(
            f"the Drude relaxation did not converge within {int(g('maxit'))} iterations "
            f"(tolerance {g('tol2') ** 0.5:g} kJ/mol/nm) by step {step}"
        )


def zero_drude_velocities(context: mm.Context, top: Topology) -> None:
    """Zero the Drude velocities of a fresh start (the integrator keeps them zero)."""
    if top.drude is None:
        return
    v = context.getState(getVelocities=True).getVelocities(asNumpy=True)
    v = np.asarray(v.value_in_unit(mm.unit.nanometer / mm.unit.picosecond))
    v[top.n_atoms :] = 0.0
    context.setVelocities(v)
