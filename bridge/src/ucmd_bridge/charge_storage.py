"""The energy offset of OpenMM's GPU platforms from their 32-bit charge storage, computed from the
System alone (umbrella docs/decisions/delegated-2026-12-29.md D1; note of 2026-12-31 in ADR 0012).

The common code of the GPU platforms (OpenCL, CUDA, HIP) keeps these numbers as float32 in every
precision mode, "double" included, and computes with them in the mode's own precision:

  - every charge: f(q) (baseParticleParams);
  - the charge product qq of an exception, times ke: f(ke f(qq)) (exceptionParams);
  - under PME, for every exception, the product whose reciprocal-space part is subtracted again:
    f(ke f(q_i) f(q_j)) (exclusionParams, pmeExclusions.cc);
  - the squares in the Ewald self energy: f(f(q)²) (ewaldSelfEnergy, a float times a float).

f() rounds to float32 (platforms/common/src/CommonCalcNonbondedForce.cpp and
kernels/nonbondedParameters.cc; read in OpenMM 8.3.1, 8.5.0 and 8.6.1, the same in all three).
A Drude core and its Drude particle carry up to 3-4 e and PME adds and subtracts millions of
kJ/mol for them. All molecules of a kind round alike, so the errors add up: −0.21 kJ/mol for
200 DMC, 1.5·10⁻⁶ of the conformance energy, with the model exactly right.

Not covered, and not subtracted: 32-bit arithmetic (mixed and single precision, and the CPU
platform, whose pair forces are single precision whatever is asked for), and the bonded and LJ
parameters, which are float32 as well (up to about 2·10⁻⁷ of the energy in the recorded runs,
validation/start-check-float32).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import openmm as mm
from openmm import unit

from .constants import COULOMB_KJMOL_NM_E2

GPU_PLATFORMS = ("OpenCL", "CUDA", "HIP")
DIRECT, RECIPROCAL = 1, 2  # force groups of the evaluation below


@dataclass(frozen=True)
class ChargeStorageOffset:
    """Energy with the stored charges minus energy with the package's, kJ/mol, by the two force
    groups OpenMM can evaluate apart."""

    direct_kjmol: float
    """Direct space, 1-4 pairs and the subtraction for excluded pairs."""
    reciprocal_kjmol: float
    """Reciprocal space with the self energy."""

    @property
    def total_kjmol(self) -> float:
        return self.direct_kjmol + self.reciprocal_kjmol


def predicts_offset(platform: str, precision: str) -> bool:
    """Is the 32-bit charge storage what separates this platform's electrostatics from float64?

    Only for the GPU platforms in double precision. The Reference platform stores float64. The CPU
    platform and the GPU modes "mixed" and "single" also compute pairs in 32 bits, whose larger
    error this module does not describe; they are judged without a correction, as before."""
    return platform in GPU_PLATFORMS and precision == "double"


def _f(values) -> np.ndarray:
    """Rounded to float32, as float64."""
    return np.asarray(values, dtype=np.float32).astype(np.float64)


def charge_storage_offset(
    system: mm.System, positions_nm: np.ndarray, cell_nm=None
) -> ChargeStorageOffset:
    """The offset of `system`'s NonbondedForce at these positions (every particle; rows of
    `cell_nm` are the box vectors, None without periodicity). No GPU and no measured energy enters.

    OpenMM's Reference platform (float64) evaluates the force twice, with the charges as given and
    as stored. It multiplies stored charges exactly, so the rounding of the products of excluded
    pairs and of q² is added in closed form. A second or so per thousand particles."""
    force = copy.deepcopy(next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce)))
    e2 = unit.elementary_charge**2
    particles = [force.getParticleParameters(k) for k in range(force.getNumParticles())]
    q = np.array([p[0].value_in_unit(unit.elementary_charge) for p in particles])
    if not q.any():
        return ChargeStorageOffset(0.0, 0.0)
    exceptions = [force.getExceptionParameters(k) for k in range(force.getNumExceptions())]
    qq = np.array([e[2].value_in_unit(e2) for e in exceptions])
    ke = COULOMB_KJMOL_NM_E2
    stored = _f(q)

    force.setForceGroup(DIRECT)
    force.setReciprocalSpaceForceGroup(RECIPROCAL)
    alone = mm.System()
    for _ in particles:
        alone.addParticle(1.0)
    alone.addForce(force)
    if cell_nm is not None:
        alone.setDefaultPeriodicBoxVectors(*(mm.Vec3(*row) for row in cell_nm))
    context = mm.Context(
        alone, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
    )
    context.setPositions(positions_nm)

    def energies() -> np.ndarray:
        states = (context.getState(getEnergy=True, groups={g}) for g in (DIRECT, RECIPROCAL))
        return np.array(
            [s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) for s in states]
        )

    given = energies()
    for k, (_, sigma, epsilon) in enumerate(particles):
        force.setParticleParameters(k, float(stored[k]), sigma, epsilon)
    for k in np.flatnonzero(qq):
        i, j, _, sigma, epsilon = exceptions[k]
        force.setExceptionParameters(int(k), i, j, float(_f(ke * _f(qq[k])) / ke), sigma, epsilon)
    force.updateParametersInContext(context)
    direct, reciprocal = energies() - given

    if force.getNonbondedMethod() == mm.NonbondedForce.PME:
        alpha = force.getPMEParametersInContext(context)[0]
        x = np.asarray(positions_nm)
        if exceptions:
            i, j = np.array([e[:2] for e in exceptions]).T
            r = np.linalg.norm(x[i] - x[j], axis=1)
            at_zero = 2.0 * alpha / math.sqrt(math.pi)  # erf(αr)/r for r → 0
            erf_r = np.array([math.erf(alpha * d) / d if d > 0.0 else at_zero for d in r])
            product = ke * (stored[i] * stored[j])
            direct -= float(((_f(product) - product) * erf_r).sum())
        square = stored * stored
        reciprocal -= ke * alpha / math.sqrt(math.pi) * float((_f(square) - square).sum())
    return ChargeStorageOffset(float(direct), float(reciprocal))
