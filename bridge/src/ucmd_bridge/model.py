"""The model of a system package as an OpenMM System (E3.7).

The same terms and conventions as the engine's `force-field` provider (spec/system-package.md
§5): harmonic bonds and angles, periodic / Ryckaert–Bellemans / OPLS-Fourier dihedrals, periodic
and harmonic impropers, Lennard-Jones with the package's combination rule (plain cutoff or
potential shift, optional tail correction counted as the engine counts it), Coulomb with PME,
scaled 1-4 pairs without cutoff.
PME uses the engine's α and grid (OpenMM's tolerance rules, computed here explicitly so that the
GPU platform cannot choose a different grid).

Spec 0.2 (proposal): Drude particles, Thole screening of all Drude pairs, Tang–Toennies damping
of the Li⁺ core and K_LJ; see `drude.py`. Without them the System is the one built before.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import openmm as mm

from .constants import COULOMB_KJMOL_NM_E2
from .drude import (
    drude_description,
    drude_forces,
    excluded_particle_pairs,
    particle_charges,
    particles_of_atoms,
)
from .package import Topology

DRUDE_LJ_KEY = ("drude",)  # LJ class of the Drude particles (σ 1, ε 0: no LJ)


class ModelError(ValueError):
    """The provider configuration asks for something this backend does not implement."""


@dataclass(frozen=True)
class NonbondedSettings:
    cutoff_nm: float | None
    lj_cutoff_mode: str = "truncate"
    dispersion_correction: bool = False
    coulomb: str | None = None
    ewald_tolerance: float = 1e-5
    ewald_alpha_per_nm: float | None = None
    pme_grid: tuple[int, int, int] | None = None
    pme_order: int = 5

    @classmethod
    def from_provider(cls, p: dict) -> NonbondedSettings:
        kind = p.get("kind")
        if kind not in ("force-field", "nonbonded"):
            raise ModelError(f'the OpenMM backend runs kind = "force-field", not {kind!r}')
        known = {
            "kind", "name", "cutoff_nm", "lj_cutoff_mode", "dispersion_correction", "coulomb",
            "ewald_tolerance", "ewald_alpha_per_nm", "pme_grid", "pme_order", "neighbor_skin_nm",
        }  # fmt: skip
        unknown = set(p) - known
        if unknown:
            raise ModelError(f"provider keys the OpenMM backend does not know: {sorted(unknown)}")
        s = cls(
            cutoff_nm=p.get("cutoff_nm"),
            lj_cutoff_mode=p.get("lj_cutoff_mode", "truncate"),
            dispersion_correction=bool(p.get("dispersion_correction", False)),
            coulomb=p.get("coulomb"),
            ewald_tolerance=float(p.get("ewald_tolerance", 1e-5)),
            ewald_alpha_per_nm=p.get("ewald_alpha_per_nm"),
            pme_grid=tuple(p["pme_grid"]) if "pme_grid" in p else None,
            pme_order=int(p.get("pme_order", 5)),
        )
        if s.pme_order != 5:
            raise ModelError("OpenMM's PME has B-spline order 5; pme_order must be 5")
        if s.coulomb == "ewald":
            raise ModelError(
                'coulomb = "ewald" is not implemented in the OpenMM backend; use "pme"'
            )
        # the engine's ranges; `not (…)` so that NaN is refused too
        if not 0.0 < s.ewald_tolerance < 0.5:
            raise ModelError(f"0 < ewald_tolerance < 0.5, not {s.ewald_tolerance}")
        alpha = s.ewald_alpha_per_nm
        if alpha is not None and not (alpha > 0.0 and math.isfinite(alpha)):
            raise ModelError(f"ewald_alpha_per_nm must be > 0, not {alpha}")
        if s.dispersion_correction and s.lj_cutoff_mode != "truncate":
            raise ModelError("the tail correction is implemented with lj_cutoff_mode = truncate")
        return s


def legal_size(n: int) -> int:
    """Smallest product of 2, 3, 5 and 7 that is ≥ n (OpenMM's and the engine's rule)."""
    m = max(n, 1)
    while True:
        r = m
        for f in (2, 3, 5, 7):
            while r % f == 0:
                r //= f
        if r == 1:
            return m
        m += 1


def pme_parameters(cell_nm, s: NonbondedSettings) -> tuple[float, int, int, int]:
    """α (nm⁻¹) and grid as the engine chooses them: α = √(−ln 2δ)/r_c and
    n_d = legal(⌈2α·h_d / (3δ^{1/5})⌉) with h_d the diagonal of the reduced cell."""
    assert s.cutoff_nm is not None
    alpha = s.ewald_alpha_per_nm
    if alpha is None:
        alpha = math.sqrt(-math.log(2.0 * s.ewald_tolerance)) / s.cutoff_nm
    if s.pme_grid is not None:
        return (alpha, *s.pme_grid)
    scale = 2.0 * alpha / (3.0 * s.ewald_tolerance**0.2)
    grid = [legal_size(math.ceil(scale * cell_nm[d][d])) for d in range(3)]
    return (alpha, *grid)


def _mix(top: Topology, i: int, j: int) -> tuple[float, float]:
    """σ_ij, ε_ij of atoms i, j: the pair override if there is one, else the rule."""
    if top.pairs is not None:
        a, b = top.pairs.type_index[i], top.pairs.type_index[j]
        return float(top.pairs.sigma_nm[a, b]), float(top.pairs.epsilon_kjmol[a, b])
    si, sj = top.sigma_nm[i], top.sigma_nm[j]
    sigma = math.sqrt(si * sj) if top.combination_rule == "geometric" else 0.5 * (si + sj)
    return sigma, math.sqrt(top.epsilon_kjmol[i] * top.epsilon_kjmol[j])


def tail_weights(top: Topology) -> tuple[list[int], list[float], float]:
    """Per atom its LJ class and that class's diagonal weight, and the off-diagonal weight, which
    make OpenMM's long-range correction equal the engine's tail (2026-11-21).

    The engine's tail is 2π/V Σ_ab n_a n_b ∫_rc^∞ r² u_ab(r) dr over the LJ types, with N²/2
    pairs (Allen & Tildesley). OpenMM (CustomNonbondedForceImpl::calcLongRangeCorrection) counts
    each pair of classes once, a class with itself n(n+1)/2 times, and scales the mean over
    N(N+1)/2 pairs of all N atoms by N². Both agree for one type with LJ on every atom (argon)
    and differ by O(1/N) otherwise: for SPC/Fw water, 1.3·10⁻³ of the tail (0.17 kJ/mol for 500
    molecules, 6·10⁻⁶ of the conformance energy). Weights w_aa = n_a (N+1) / (N (n_a+1)) and
    w_ab = (N+1)/N on the integrand of the class pair turn OpenMM's sum into the engine's.
    Classes are distinct (σ, ε); the engine's formula does not change when types with equal
    parameters are merged. With pair overrides (spec 0.1.2) the classes are the atom types: a
    type's pairs may differ from another's with the same σ and ε, and OpenMM groups the particles
    by their per-particle parameters, which are then the types."""
    if top.pairs is not None:
        keys: list[tuple] = [(int(t), 0.0) for t in top.pairs.type_index]
    else:
        keys = list(zip(top.sigma_nm.tolist(), top.epsilon_kjmol.tolist(), strict=True))
    if top.species_scale is not None:  # K_LJ: a class is also one species row
        keys = [(*k, int(g)) for k, g in zip(keys, top.species_scale.group, strict=True)]
    if top.drude is not None:
        # Drude particles: one more class without LJ; N counts every particle of the force
        # (OpenMM's normalization), the integrand of their class pairs is zero
        keys += [DRUDE_LJ_KEY] * len(top.drude.atom)
    index: dict[tuple, int] = {}
    cls = [index.setdefault(k, len(index)) for k in keys]
    counts = [0] * len(index)
    for c in cls:
        counts[c] += 1
    n = len(cls)
    diagonal = [counts[c] * (n + 1) / (n * (counts[c] + 1)) for c in cls]
    return cls, diagonal, (n + 1) / n


def _lj_force(top: Topology, shift: str, tail: bool) -> mm.CustomNonbondedForce:
    """LJ between non-excluded pairs: per-particle mixing, or per-type tables with overrides.

    Without overrides the expression is the one used before spec 0.1.2, so existing runs do not
    change. With them, σ_ij and ε_ij come from Discrete2DFunction tables (OpenMM's usual NBFIX
    route), which keeps the cutoff, the shift and the long-range correction. With the tail
    correction, OpenMM's integral beyond the cutoff carries the class-pair weights of
    `tail_weights`; inside the cutoff the factor is exactly 1.
    """
    energy = f"4*eps*((sig/r)^12-(sig/r)^6){shift}"
    if top.species_scale is not None:  # K_LJ on ε, shift included
        energy = f"kscale(g1, g2)*({energy})"
    if tail:
        energy = f"({energy})*(1 + step(r - rc)*(w - 1)); w = select(delta(cls1 - cls2), wd1, wo)"
    if top.pairs is None:
        mix = (
            "sig=sqrt(sig1*sig2); eps=sqrt(eps1*eps2)"
            if top.combination_rule == "geometric"
            else "sig=0.5*(sig1+sig2); eps=sqrt(eps1*eps2)"
        )
        lj = mm.CustomNonbondedForce(f"{energy}; {mix}")
        lj.addPerParticleParameter("sig")
        lj.addPerParticleParameter("eps")
        values = [
            [float(sg), float(ep)] for sg, ep in zip(top.sigma_nm, top.epsilon_kjmol, strict=True)
        ]
        extra = [1.0, 0.0]  # a Drude particle: σ 1 nm, ε 0
    else:
        n = len(top.pairs.sigma_nm)
        sig_t, eps_t = top.pairs.sigma_nm, top.pairs.epsilon_kjmol
        if top.drude is not None:  # one more row: the Drude particles, σ 1 nm, ε 0
            sig_t = np.pad(sig_t, ((0, 1), (0, 1)), constant_values=1.0)
            eps_t = np.pad(eps_t, ((0, 1), (0, 1)), constant_values=0.0)
            n += 1
        lj = mm.CustomNonbondedForce(f"{energy}; sig=sigt(t1, t2); eps=epst(t1, t2)")
        # Discrete2DFunction values run with the first index fastest; the tables are symmetric.
        lj.addTabulatedFunction("sigt", mm.Discrete2DFunction(n, n, sig_t.T.ravel().tolist()))
        lj.addTabulatedFunction("epst", mm.Discrete2DFunction(n, n, eps_t.T.ravel().tolist()))
        lj.addPerParticleParameter("t")
        values = [[float(t)] for t in top.pairs.type_index]
        extra = [float(n - 1)]
    if top.drude is not None:
        values += [list(extra) for _ in top.drude.atom]
    if top.species_scale is not None:
        k = top.species_scale.k
        lj.addTabulatedFunction(
            "kscale", mm.Discrete2DFunction(len(k), len(k), k.T.ravel().tolist())
        )
        lj.addPerParticleParameter("g")
        groups = [*top.species_scale.group.tolist(), *([0] * (len(values) - top.n_atoms))]
        values = [[*v, float(g)] for v, g in zip(values, groups, strict=True)]
    if tail:
        lj.addPerParticleParameter("cls")
        lj.addPerParticleParameter("wd")
        cls, diagonal, off_diagonal = tail_weights(top)
        lj.addGlobalParameter("wo", off_diagonal)
        values = [[*v, float(c), wd] for v, c, wd in zip(values, cls, diagonal, strict=True)]
    for v in values:
        lj.addParticle(v)
    return lj


def tail_virial_v(top: Topology, s: NonbondedSettings) -> float:
    """V·W_tail (kJ/mol·nm³) of the engine's LJ tail, virial route: each diagonal element of the
    tail virial is this divided by the volume (ucmd-providers-classical, nonbonded.rs):
    (16π/3) Σ_ab N_a N_b ε_ab σ_ab³ (2x⁹/3 − x³), x = σ_ab/r_c, over ordered type pairs.

    Not the strain derivative of the tail energy E_tail = (8π/3V) Σ N_a N_b ε σ³ (x⁹/3 − x³):
    the two differ by (8π/3V) Σ N_a N_b ε σ³ (x⁹ − x³), the impulsive term of the truncation
    with g(r_c) = 1. Types with the same σ and ε are merged; the sum does not change.

    Spec 0.2: the sum runs over the atoms (Drude particles have no LJ), and with K_LJ over the
    classes (type, species row) with ε_ab,eff = K ε_ab, as the engine's LJ classes (POL-D3p)."""
    if not (s.dispersion_correction and s.cutoff_nm):
        return 0.0
    if top.species_scale is not None:
        return _tail_virial_v_scaled(top, s.cutoff_nm)
    if top.pairs is not None:
        index = np.asarray(top.pairs.type_index)
        types = sorted(set(index.tolist()))
        counts = np.array([np.count_nonzero(index == t) for t in types], dtype=float)
        sig = top.pairs.sigma_nm[np.ix_(types, types)]
        eps = top.pairs.epsilon_kjmol[np.ix_(types, types)]
    else:
        keys = list(zip(top.sigma_nm.tolist(), top.epsilon_kjmol.tolist(), strict=True))
        uniq = sorted(set(keys))
        counts = np.array([keys.count(k) for k in uniq], dtype=float)
        si = np.array([k[0] for k in uniq])
        ei = np.array([k[1] for k in uniq])
        if top.combination_rule == "geometric":
            sig = np.sqrt(np.outer(si, si))
        else:
            sig = 0.5 * (si[:, None] + si[None, :])
        eps = np.sqrt(np.outer(ei, ei))
    x3 = (sig / s.cutoff_nm) ** 3
    w = np.outer(counts, counts) * eps * sig**3 * (2.0 * x3**3 / 3.0 - x3)
    return float(16.0 * math.pi / 3.0 * w.sum())


def _tail_virial_v_scaled(top: Topology, cutoff_nm: float) -> float:
    """`tail_virial_v` with K_LJ: classes are (atom type or (σ, ε), species row) of the atoms."""
    scale = top.species_scale
    assert scale is not None
    if top.pairs is not None:
        base: list[tuple] = [(int(t),) for t in top.pairs.type_index]
    else:
        base = list(zip(top.sigma_nm.tolist(), top.epsilon_kjmol.tolist(), strict=True))
    keys = [(*b, int(g)) for b, g in zip(base, scale.group.tolist(), strict=True)]
    uniq = sorted(set(keys))
    first = {k: keys.index(k) for k in uniq}  # an atom of each class
    counts = np.array([keys.count(k) for k in uniq], dtype=float)
    n = len(uniq)
    sig = np.zeros((n, n))
    eps = np.zeros((n, n))
    for a, ka in enumerate(uniq):
        for b, kb in enumerate(uniq):
            i, j = first[ka], first[kb]
            sig[a, b], e = _mix(top, i, j)
            eps[a, b] = e * float(scale.k[scale.group[i], scale.group[j]])
    x3 = (sig / cutoff_nm) ** 3
    w = np.outer(counts, counts) * eps * sig**3 * (2.0 * x3**3 / 3.0 - x3)
    return float(16.0 * math.pi / 3.0 * w.sum())


def _real_space_shift(top: Topology, parts, charges, alpha: float, cutoff_nm: float):
    """−k_e q_i q_j erfc(α r_c)/r_c for every pair that PME's real space counts (r < r_c), a
    constant per pair: the real-space Coulomb energy of the probe system then ends at zero, as
    the LJ and Thole energies do, and its strain derivative is the virial of the forces.

    Why only with Drude particles (POL-D3p): the cores and Drude particles carry up to ±2.7 e, so
    a pair crossing r_c under the ±10⁻³ strains changes the energy by up to ~2·10⁻³ kJ/mol and W
    by ~1 kJ/mol; on the fixture the unshifted yy component missed the engine's analytic virial
    by 0.10 bar. Plain packages keep the probe they had (unchanged results; the same, smaller
    effect remains there)."""
    shift = mm.CustomNonbondedForce("-c*q1*q2")
    shift.addGlobalParameter("c", COULOMB_KJMOL_NM_E2 * math.erfc(alpha * cutoff_nm) / cutoff_nm)
    shift.addPerParticleParameter("q")
    for q in charges:
        shift.addParticle([float(q)])
    for a, b in excluded_particle_pairs(top, parts):
        shift.addExclusion(a, b)
    shift.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    shift.setCutoffDistance(cutoff_nm)
    shift.setUseLongRangeCorrection(False)
    return shift


def build_system(
    top: Topology, s: NonbondedSettings, for_virial: bool = False
) -> tuple[mm.System, dict]:
    """The OpenMM System and a description of the electrostatics, for provenance.

    `for_virial` builds the system of the pressure-tensor probe (pressure.py): the same forces,
    but a truncated LJ energy shifted by −u_ab(r_c) inside the cutoff, so that the energy is
    continuous at r_c and its strain derivative is the virial of the forces (a truncated energy
    jumps where a pair crosses r_c, and its finite differences pick up those jumps), and no tail
    correction (the probe adds the engine's virial-route tail, `tail_virial_v`). With Drude
    particles the Thole/Tang–Toennies pair kernel is shifted at thole_cutoff_nm in the same way
    (drude.drude_forces)."""
    periodic = top.cell_nm is not None
    if periodic and s.cutoff_nm is None:
        raise ModelError("a periodic package needs cutoff_nm")
    if periodic and s.coulomb not in (None, "pme"):
        raise ModelError(f"coulomb = {s.coulomb!r} for a periodic package; use pme")
    system = mm.System()
    masses = np.array(top.masses_amu, dtype=float)
    if top.drude is not None:  # the core moves with m − m_D, the Drude particle with m_D
        masses[top.drude.atom] -= top.drude.mass_amu
    for mass in masses:
        system.addParticle(float(mass))
    if top.drude is not None:
        for mass in top.drude.mass_amu:
            system.addParticle(float(mass))
    parts = particles_of_atoms(top)
    if periodic:
        system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*row) for row in top.cell_nm))
    for i, j, length in top.constraints:
        system.addConstraint(i, j, length)

    bonds = mm.HarmonicBondForce()
    for i, j, r0, k in top.bonds:
        bonds.addBond(i, j, r0, k)
    angles = mm.HarmonicAngleForce()
    for i, j, k, theta0, kk in top.angles:
        angles.addAngle(i, j, k, theta0, kk)
    dihedrals = mm.PeriodicTorsionForce()
    for i, j, k, m, n, phase, kk in top.periodic:
        dihedrals.addTorsion(i, j, k, m, n, phase, kk)
    rb = mm.RBTorsionForce()
    for i, j, k, m, c in top.rb:
        rb.addTorsion(i, j, k, m, *c)
    impropers = mm.PeriodicTorsionForce()
    for i, j, k, m, n, phase, kk in top.improper_periodic:
        impropers.addTorsion(i, j, k, m, n, phase, kk)
    harmonic = mm.CustomTorsionForce(
        "0.5*k*d^2; d = theta - xi0 - 2*pi*floor((theta - xi0 + pi)/(2*pi)); pi = 3.141592653589793"
    )
    harmonic.addPerTorsionParameter("xi0")
    harmonic.addPerTorsionParameter("k")
    for i, j, k, m, xi0, kk in top.improper_harmonic:
        harmonic.addTorsion(i, j, k, m, [xi0, kk])

    coulomb = mm.NonbondedForce()
    charges = particle_charges(top)
    for q in charges:
        coulomb.addParticle(float(q), 1.0, 0.0)
    # every particle of an excluded (1-4) atom pair is excluded (scaled) as the atoms are: the
    # Drude particle inherits its core's exclusions (OPLS&Pol's LAMMPS `fix drude`)
    for i, j in top.excluded:
        for a in parts[i]:
            for b in parts[j]:
                coulomb.addException(a, b, 0.0, 1.0, 0.0)
    for i, j in top.pairs14:
        for a in parts[i]:
            for b in parts[j]:
                qq = top.scale_14_coulomb * charges[a] * charges[b]
                coulomb.addException(a, b, float(qq), 1.0, 0.0)
    if top.drude is not None:  # a core and its own Drude particle: the spring only
        for i in top.drude.atom:
            coulomb.addException(int(parts[i][0]), int(parts[i][1]), 0.0, 1.0, 0.0)
    shift = " - 4*eps*((sig/rc)^12-(sig/rc)^6)" if s.lj_cutoff_mode == "potential-shift" else ""
    if s.dispersion_correction and not periodic:
        raise ModelError("the tail correction needs a periodic package")
    tail = s.dispersion_correction and not for_virial
    if for_virial and periodic and s.lj_cutoff_mode == "truncate":
        # potential shift: continuous at r_c, the same forces (a constant inside the cutoff)
        shift = " - 4*eps*((sig/rc)^12-(sig/rc)^6)"
    lj = _lj_force(top, shift, tail)
    for a, b in excluded_particle_pairs(top, parts):
        lj.addExclusion(a, b)
    lj.setUseLongRangeCorrection(tail)
    info: dict = {"coulomb": "direct"}
    if periodic:
        alpha, nx, ny, nz = pme_parameters(top.cell_nm, s)
        coulomb.setNonbondedMethod(mm.NonbondedForce.PME)
        coulomb.setCutoffDistance(s.cutoff_nm)
        coulomb.setPMEParameters(alpha, nx, ny, nz)
        coulomb.setUseDispersionCorrection(False)
        lj.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
        lj.setCutoffDistance(s.cutoff_nm)
        lj.addGlobalParameter("rc", s.cutoff_nm)
        info = {"coulomb": "pme", "alpha_per_nm": alpha, "pme_grid": [nx, ny, nz]}
        if for_virial and top.drude is not None:
            system.addForce(_real_space_shift(top, parts, charges, alpha, s.cutoff_nm))
    else:
        coulomb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
        lj.setNonbondedMethod(mm.CustomNonbondedForce.NoCutoff)
        if s.lj_cutoff_mode != "truncate":
            raise ModelError("potential-shift needs a cutoff")
    lj14 = mm.CustomBondForce("4*eps*((sig/r)^12-(sig/r)^6)")
    lj14.addPerBondParameter("sig")
    lj14.addPerBondParameter("eps")
    scale = top.species_scale
    for i, j in top.pairs14:
        sigma, epsilon = _mix(top, i, j)
        if scale is not None:  # K_LJ on every LJ pair of the two species, 1-4 included
            epsilon *= float(scale.k[scale.group[i], scale.group[j]])
        lj14.addBond(i, j, [sigma, top.scale_14_lj * epsilon])
    lj14.setUsesPeriodicBoundaryConditions(periodic)
    for force in (bonds, angles, dihedrals, rb, impropers, harmonic, coulomb, lj, lj14):
        system.addForce(force)
    if top.drude is not None:
        for force in drude_forces(top, parts, s.cutoff_nm if periodic else None, for_virial):
            system.addForce(force)
        info["drude"] = drude_description(top)
    return system, info
