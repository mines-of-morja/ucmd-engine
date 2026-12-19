"""Drude polarization of the OPLS&Pol form (Wang & Wu, npj Comput. Mater. 12, 248 (2026), SI
Eqs. 9-24) on OpenMM, for a spec 0.2 package (proposal; docs/design/polarizability.md §3).

Particles (model.particles_of_atoms): every atom is a core at its canonical index; the Drude
particles follow all atoms, in the order of their cores. A core carries q' − q_DP and m − m_D, its
Drude particle q_DP and m_D.

The energy beyond the bonded and LJ terms, with ke = e²N_A/(4πε₀) and per particle
- qd: the dipole charge, −q_DP on a core with a Drude particle, q_DP on the Drude particle, 0 else;
- qp: the permanent charge q' on a core with a Drude particle or of a damped core type, 0 else
  (0 on Drude particles);
- α = ke q_DP²/k on both particles of a Drude pair (k the spring, U = ½ k d²), a the Thole a:

  1. NonbondedForce (PME): plain Coulomb of all particle charges. Exclusions and 1-4 scaling of
     an atom pair apply to every combination of its cores and Drude particles; a core and its own
     Drude particle are excluded (they interact through the spring only).
  2. DrudeForce: the springs ½ k d² (its own screened pairs are not used).
  3. Thole screening of every pair of Drude dipoles (DC–DC, DC–DP, DP–DP; SI Eqs. 15, 16, 20,
     21, 24, "regardless of connectivity"): ke qd₁ qd₂ (S(r) − 1)/r, with
     S(r) = 1 − (1 + s r/2) exp(−s r) and s = ½(a₁ + a₂)/(α₁ α₂)^{1/6},
     as a CustomNonbondedForce up to `thole_cutoff_nm` over the non-excluded pairs. On the
     excluded and 1-4 pairs, with special-bond weight w (0 or scale_14_coulomb), a CustomBondForce
     adds ke qd₁ qd₂ (S(r) − w)/r: the dipole-dipole term is then S(r) at full weight whatever the
     connectivity. That is how the SI describes it and how LAMMPS' `pair_style thole` (the paper's
     program) treats special bonds: it replaces the special-bond factor by S. It is the "screened"
     reading of tools/ffcheck/li_binding_drude.py (M4-0); the literal Eqs. 20-24, with w on every
     term, would exclude the 1-2 and 1-3 dipoles.
  4. Tang–Toennies damping of the damped cores (Li⁺; SI Eq. 17):
     ke t (qp₁ qd₂ + qd₁ qp₂)(f_TT(r) − 1)/r, t = 1 if either particle belongs to a damped atom,
     f_TT = 1 − c exp(−b r) Σ_{N=0}^{order} (b r)^N/N!. It damps q' of the Li⁺ core against the
     dipole charges of the other polarizable atoms, and Li⁺'s own dipole charge (if it has a Drude
     particle) against their q'. Atoms without a Drude particle (H) are left undamped (SI Eqs. 22,
     23). On excluded and 1-4 pairs the term carries the weight w, as LAMMPS' `coul/tt`.

Every term is a pair term in the particles' own distances, so forces are exact derivatives.
"""

from __future__ import annotations

import math

import numpy as np
import openmm as mm

from .constants import BOLTZMANN_KJMOL_K, COULOMB_KJMOL_NM_E2
from .package import Topology

RELAX_FORCE_KJMOL_NM = 10.0  # RMS force at which the Drude start counts as relaxed (OpenMM's)


def tt_polynomial(order: int, x: str = "br") -> str:
    """Σ_{N=0}^{order} x^N/N! as an OpenMM expression."""
    return " + ".join(["1", *(f"{x}^{n}/{math.factorial(n)}" for n in range(1, order + 1))])


def particles_of_atoms(top: Topology) -> list[tuple[int, ...]]:
    """OpenMM particles of each atom: (core,) or (core, Drude particle). The cores keep the
    canonical atom indices; the Drude particles follow all atoms, in the order of their cores."""
    parts: list[tuple[int, ...]] = [(i,) for i in range(top.n_atoms)]
    if top.drude is not None:
        for k, i in enumerate(top.drude.atom):
            parts[int(i)] = (int(i), top.n_atoms + k)
    return parts


def particle_charges(top: Topology) -> np.ndarray:
    """Per particle: q' − q_DP on a core, q_DP on its Drude particle, q' on any other atom."""
    q = np.array(top.charges_e, dtype=float)
    if top.drude is None:
        return q
    q[top.drude.atom] -= top.drude.charge_e
    return np.concatenate([q, top.drude.charge_e])


def excluded_particle_pairs(top: Topology, parts) -> list[tuple[int, int]]:
    """Particle pairs without pair kernels: those of the excluded and 1-4 atom pairs (all
    combinations of their cores and Drude particles), and each core with its own Drude."""
    out = [(a, b) for i, j in (*top.excluded, *top.pairs14) for a in parts[i] for b in parts[j]]
    out += [(p[0], p[1]) for p in parts if len(p) == 2]
    return out


def drude_description(top: Topology) -> str:
    d = top.drude
    assert d is not None
    return (
        f"{len(d.atom)} Drude particles (DrudeForce springs); Thole screening of all Drude pairs "
        f"within {d.thole_cutoff_nm} nm (CustomNonbondedForce) and of the excluded and 1-4 pairs "
        "at full weight (CustomBondForce); "
        + (
            f"Tang–Toennies damping (b {d.tt_b_per_nm} nm⁻¹, c {d.tt_c}, order {d.tt_order}) "
            f"of {int(d.damped.sum())} cores"
            if d.tt_b_per_nm is not None
            else "no Tang–Toennies damping"
        )
    )


def particle_parameters(top: Topology) -> np.ndarray:
    """Per particle (qd, qp, α^{1/6}, a, damped) of the module docstring; non-polarizable
    particles get α^{1/6} = 1 and a = 0 (their qd = 0 removes every Thole term)."""
    d = top.drude
    assert d is not None
    n = top.n_atoms
    out = np.zeros((n + len(d.atom), 5))
    out[:, 2] = 1.0
    damped = d.damped.astype(float)
    out[:n, 4] = damped
    out[:n, 1] = np.where(d.damped, top.charges_e, 0.0)
    alpha = COULOMB_KJMOL_NM_E2 * d.charge_e**2 / d.k_kjmol_nm2
    for k, i in enumerate(d.atom):
        core, dp = int(i), n + k
        out[core, 0] = -d.charge_e[k]
        out[core, 1] = top.charges_e[i]
        out[dp, 0] = d.charge_e[k]
        out[[core, dp], 2] = alpha[k] ** (1.0 / 6.0)
        out[[core, dp], 3] = d.thole_a[k]
        out[dp, 4] = damped[i]
    return out


def drude_forces(
    top: Topology, parts, cutoff_nm: float | None, shifted: bool = False
) -> list[mm.Force]:
    """DrudeForce, the Thole/TT pair kernel and its excluded-pair complement (module docstring).
    `cutoff_nm` is the provider cutoff of a periodic package (None without periodicity).

    `shifted` (the pressure-tensor probe, model.build_system(for_virial=True)): the pair kernel's
    energy minus its value at thole_cutoff_nm, so that it is continuous where it ends. The forces
    are the same; the strain derivative of the energy is then the virial of the forces, without
    the jumps of pairs that cross thole_cutoff_nm (as for the LJ cutoff, POL-D3p)."""
    d = top.drude
    assert d is not None
    periodic = top.cell_nm is not None
    params = particle_parameters(top)
    tt = d.tt_b_per_nm is not None

    springs = mm.DrudeForce()
    for k, i in enumerate(d.atom):
        alpha = COULOMB_KJMOL_NM_E2 * d.charge_e[k] ** 2 / d.k_kjmol_nm2[k]
        # DrudeForce derives its spring k = ke q²/α from charge and polarizability
        springs.addParticle(top.n_atoms + k, int(i), -1, -1, -1, float(d.charge_e[k]), alpha, 1, 1)
    springs.setUsesPeriodicBoundaryConditions(periodic)

    def kernel(r: str, br: str) -> str:  # Thole and TT of one pair at the distance r
        thole = f"qd1*qd2*(-(1 + 0.5*s*{r})*exp(-s*{r}))"
        damping = (
            f"t*(qp1*qd2 + qd1*qp2)*(-ctt*exp(-{br})*({tt_polynomial(d.tt_order, br)}))"
            if tt
            else "0"
        )
        return f"({thole} + {damping})"

    if shifted:  # u(r) − u(rt), zero beyond rt
        energy = f"step(rt - r)*(ke/r*{kernel('r', 'br')} - ke/rt*{kernel('rt', 'brt')})"
        energy += "; brt = btt*rt"
    else:
        energy = f"ke/r*step(rt - r)*{kernel('r', 'br')}"
    pair = mm.CustomNonbondedForce(
        f"{energy}; s = 0.5*(a1 + a2)/(ap1*ap2); t = dmp1 + dmp2 - dmp1*dmp2; br = btt*r"
    )
    pair.addGlobalParameter("rt", d.thole_cutoff_nm)
    pair.addGlobalParameter("ke", COULOMB_KJMOL_NM_E2)
    pair.addGlobalParameter("btt", d.tt_b_per_nm if tt else 1.0)
    pair.addGlobalParameter("ctt", d.tt_c if tt else 0.0)
    for name in ("qd", "qp", "ap", "a", "dmp"):
        pair.addPerParticleParameter(name)
    for row in params:
        pair.addParticle(row.tolist())
    for a, b in excluded_particle_pairs(top, parts):
        pair.addExclusion(a, b)
    # OpenMM's pair kernels share one cutoff, neighbour list and exclusion set on the CPU and GPU
    # platforms, so this force takes the provider's cutoff and ends at thole_cutoff_nm by itself
    if cutoff_nm is None:
        pair.setNonbondedMethod(mm.CustomNonbondedForce.NoCutoff)
    else:
        if d.thole_cutoff_nm > cutoff_nm:
            raise ValueError(
                f"thole_cutoff_nm {d.thole_cutoff_nm} beyond the provider's cutoff_nm {cutoff_nm} "
                "is not implemented"
            )
        pair.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
        pair.setCutoffDistance(cutoff_nm)
    pair.setUseLongRangeCorrection(False)

    special = mm.CustomBondForce(
        "ke/r*(qq*(1 - w - (1 + 0.5*s*r)*exp(-s*r))"
        + (f" - w*tq*ctt*exp(-br)*({tt_polynomial(d.tt_order)}))" if tt else ")")
        + "; br = btt*r"
    )
    special.addGlobalParameter("ke", COULOMB_KJMOL_NM_E2)
    special.addGlobalParameter("btt", d.tt_b_per_nm if tt else 1.0)
    special.addGlobalParameter("ctt", d.tt_c if tt else 0.0)
    for name in ("qq", "tq", "s", "w"):
        special.addPerBondParameter(name)
    weighted = [(i, j, 0.0) for i, j in top.excluded]
    weighted += [(i, j, top.scale_14_coulomb) for i, j in top.pairs14]
    for i, j, w in weighted:
        for a in parts[i]:
            for b in parts[j]:
                qd1, qp1, ap1, a1, t1 = params[a]
                qd2, qp2, ap2, a2, t2 = params[b]
                qq = qd1 * qd2
                tq = (t1 + t2 - t1 * t2) * (qp1 * qd2 + qd1 * qp2)
                if qq == 0.0 and tq == 0.0:
                    continue
                s = 0.5 * (a1 + a2) / (ap1 * ap2)
                special.addBond(a, b, [qq, tq, s, w])
    special.setUsesPeriodicBoundaryConditions(periodic)
    return [springs, pair, special]


def split_drude_pairs(top: Topology, molecules) -> list[int]:
    """The cores whose Drude particle is not in their OpenMM molecule (`Context.getMolecules()`);
    empty for a sound model.

    OpenMM's MonteCarloBarostat scales the molecule centres and moves each molecule rigidly, and
    its computeCurrentPressure differentiates under that scaling. OpenMM forms molecules from the
    forces' bonded pairs, DrudeForce's included, so a core and its Drude particle share one: the
    barostat never stretches a core–Drude spring, and the molecular pressure counts the Drude
    particle in its atom's group (units.md §4). The bridge refuses a run if this is not empty."""
    d = top.drude
    assert d is not None
    of = np.empty(top.n_atoms + len(d.atom), dtype=np.int64)
    for m, members in enumerate(molecules):
        of[list(members)] = m
    return [int(i) for k, i in enumerate(d.atom) if of[int(i)] != of[top.n_atoms + k]]


def barostat_scales_particles(barostat) -> bool:
    """True if `barostat` scales every particle on its own instead of moving molecules rigidly.

    OpenMM ≥ 8.6 has `MonteCarloBarostat.setScaleMoleculesAsRigid` (default true). Set to false,
    it would scale every core–Drude vector, and its acceptance would count each Drude particle
    as a degree of freedom at the barostat's temperature although the Drude thermostat holds it
    near 1 K. For a polarizable ideal gas that doubles the volume (umbrella
    `docs/research/barostat-drude`, issue #75). Older OpenMM has no such switch and always moves
    molecules rigidly."""
    get = getattr(barostat, "getScaleMoleculesAsRigid", None)
    return get is not None and not get()


def start_positions(top: Topology, positions_nm: np.ndarray) -> np.ndarray:
    """All particle positions from the atom positions, each Drude particle on its core."""
    return np.vstack([positions_nm, positions_nm[top.drude.atom]])


def relax_drudes(system: mm.System, top: Topology, positions: np.ndarray, platform: str = "CPU",
                 box=None) -> np.ndarray:  # fmt: skip
    """Drude particles moved from `positions` to their energy minimum, the atoms held fixed:
    L-BFGS in a copy of the system in which every atom is massless, which OpenMM's minimizer
    keeps in place. On the CPU (or Reference) platform also for a GPU run, so that no GPU
    reordering of identical molecules can relabel atoms.

    Why a run needs it: from the cores (zero separation, what the 0.2.0 proposal says) the Drude
    particles fall into their field, the relative motion reaches about 80 K within 1 fs, and with
    3708 Drude particles OpenMM's 1 K Nosé–Hoover chain (length 3, 0.05 ps) drives itself to NaN
    within 22 steps (validation/pol-d3-drude). Relaxed, it starts below 1 K and runs.
    """
    n = top.n_atoms
    fixed = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    for i in range(n):
        fixed.setParticleMass(i, 0.0)
    for k in reversed(range(fixed.getNumForces())):  # no barostat or COM remover in a minimizer
        if isinstance(fixed.getForce(k), (mm.MonteCarloBarostat, mm.CMMotionRemover)):
            fixed.removeForce(k)
    context = mm.Context(
        fixed, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform)
    )  # fmt: skip
    if box is not None:
        context.setPeriodicBoxVectors(*(mm.Vec3(*row) for row in box))
    start = np.asarray(positions)
    context.setPositions(start)
    mm.LocalEnergyMinimizer.minimize(context, RELAX_FORCE_KJMOL_NM, 500)
    out = context.getState(getPositions=True).getPositions(asNumpy=True)
    out = np.asarray(out.value_in_unit(mm.unit.nanometer))
    if not np.isfinite(out).all() or np.abs(out[:n] - start[:n]).max() > 1e-5:
        raise RuntimeError("the Drude relaxation moved an atom or diverged")
    return np.vstack([start[:n], start[top.drude.atom] + out[n:] - out[top.drude.atom]])


def start_velocities(top: Topology, atom_velocities_nm_ps: np.ndarray) -> np.ndarray:
    """All particle velocities from the atoms': each Drude particle moves with its core."""
    return np.vstack([atom_velocities_nm_ps, atom_velocities_nm_ps[top.drude.atom]])


def core_drude_distances(top: Topology, positions: np.ndarray) -> np.ndarray:
    """|x_core − x_Drude| (nm) of every Drude pair; positions of all particles, unwrapped as
    OpenMM keeps them (a pair is never split by the periodic image: both move together)."""
    d = top.drude
    assert d is not None
    n = top.n_atoms
    x = np.asarray(positions)
    return np.linalg.norm(x[n : n + len(d.atom)] - x[d.atom], axis=1)


def atom_velocities(top: Topology, masses: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Per atom the velocity of its centre of mass (core and Drude particle), canonical order.
    `masses` are the particle masses of the System."""
    d = top.drude
    n = top.n_atoms
    out = np.array(v[:n], dtype=float)
    if d is None:
        return out
    dp = n + np.arange(len(d.atom))
    p = masses[d.atom, None] * v[d.atom] + masses[dp, None] * v[dp]
    out[d.atom] = p / (masses[d.atom] + masses[dp])[:, None]
    return out


def atom_forces(top: Topology, f: np.ndarray) -> np.ndarray:
    """Per atom the total force on it (core plus Drude particle), canonical order."""
    d = top.drude
    n = top.n_atoms
    out = np.array(f[:n], dtype=float)
    if d is not None:
        out[d.atom] += f[n + np.arange(len(d.atom))]
    return out


def kinetic_parts(top: Topology, masses: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """(K of the atoms' centres of mass, K of the core–Drude relative motion), kJ/mol."""
    d = top.drude
    n = top.n_atoms
    k_total = 0.5 * float((masses[:, None] * v**2).sum())
    if d is None:
        return k_total, 0.0
    dp = n + np.arange(len(d.atom))
    mc, md = masses[d.atom], masses[dp]
    rel = v[dp] - v[d.atom]
    k_rel = 0.5 * float(((mc * md / (mc + md))[:, None] * rel**2).sum())
    return k_total - k_rel, k_rel


def drude_temperature(top: Topology, k_relative_kjmol: float) -> float:
    """Temperature (K) of the core–Drude relative motion, three degrees of freedom per pair."""
    return 2.0 * k_relative_kjmol / (3 * len(top.drude.atom) * BOLTZMANN_KJMOL_K)
