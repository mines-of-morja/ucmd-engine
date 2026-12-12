"""POL-D3: the Drude model of the bridge (spec 0.2.0, OPLS&Pol form) on OpenMM.

Model tests: energies against an independent NumPy evaluation of system-package.md §5.4-5.5 and
against closed forms, forces against finite differences, NVE of the extended system. Run tests:
`ucmd-openmm run` on a Drude package. Nothing here needs the `ucmd` binary.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import h5py
import numpy as np
import openmm as mm
import pytest

from ucmd_bridge.constants import COULOMB_KJMOL_NM_E2 as KE
from ucmd_bridge.drude import (
    atom_velocities,
    drude_temperature,
    kinetic_parts,
    relax_drudes,
    start_positions,
    start_velocities,
)
from ucmd_bridge.integrators import velocity_verlet
from ucmd_bridge.model import NonbondedSettings, build_system, tail_virial_v
from ucmd_bridge.openmm_backend import FORCE_TOLERANCE, main
from ucmd_bridge.package import Topology, load
from ucmd_bridge.pressure import PressureProbe, TensorProbe, bonded_groups

DATA = Path(__file__).parent / "data"
FIXTURE = DATA / "drude-ec2-lipf6.ucsys"  # Li+, PF6-, EC, EC: 28 atoms, 20 Drude particles
PERIODIC = NonbondedSettings(cutoff_nm=1.4, dispersion_correction=True, coulomb="pme")
CLUSTER = NonbondedSettings(cutoff_nm=None)
N_PER = {"Li": 1, "PF6": 7, "EC": 10}


# -- helpers --------------------------------------------------------------------------------------


def package(tmp: Path, keep: tuple[int, ...] = (0, 1, 2, 3), periodic: bool = False, edit=None):
    """A package with the fixture's molecules `keep` (0 Li+, 1 PF6-, 2 and 3 EC)."""
    doc = json.loads((FIXTURE / "system.json").read_text())
    x = np.load(FIXTURE / "positions.npy")
    names = ["Li", "PF6", "EC", "EC"]
    starts = np.cumsum([0, *(N_PER[n] for n in names)])
    x = np.vstack([x[starts[k] : starts[k + 1]] for k in keep])
    kept = [names[k] for k in keep]
    doc["components"] = [{"molecule_type": n, "count": kept.count(n)} for n in dict.fromkeys(kept)]
    doc["atom_count"] = len(x)
    if not periodic:
        doc["cell_nm"], doc["periodicity"] = None, [False] * 3
    if edit is not None:
        edit(doc)
    out = tmp / "system.ucsys"
    out.mkdir(parents=True)
    (out / "system.json").write_text(json.dumps(doc))
    np.save(out / "positions.npy", x)
    return out


def displaced(top: Topology, sigma_nm: float = 0.002, seed: int = 5) -> np.ndarray:
    """A start with every particle moved off it: the Drude springs stretched, no symmetry left."""
    x = start_positions(top, top.positions_nm)
    return x + np.random.default_rng(seed).normal(size=x.shape) * sigma_nm


def context(system: mm.System, x: np.ndarray, platform: str = "Reference") -> mm.Context:
    c = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform))
    c.setPositions(x)
    return c


def energy(c: mm.Context, groups: int = -1) -> float:
    return c.getState(getEnergy=True, groups=groups).getPotentialEnergy()._value


def forces(c: mm.Context, groups: int = -1) -> np.ndarray:
    return np.asarray(c.getState(getForces=True, groups=groups).getForces(asNumpy=True)._value)


POLARIZATION, LJ = 1 << 10, 1 << 11


def grouped(top: Topology, settings: NonbondedSettings) -> mm.System:
    """The model with its electrostatics and springs in one force group, its LJ in another."""
    system, _ = build_system(top, settings)
    for k in range(system.getNumForces()):
        f = system.getForce(k)
        text = f.getEnergyFunction() if hasattr(f, "getEnergyFunction") else ""
        if isinstance(f, (mm.NonbondedForce, mm.DrudeForce)) or "ke/r" in text:
            f.setForceGroup(10)
        elif "sig/r" in text:
            f.setForceGroup(11)
        else:
            f.setForceGroup(0)
    return system


def finite_difference_forces(c: mm.Context, x: np.ndarray, h: float, groups: int) -> np.ndarray:
    out = np.zeros_like(x)
    for i, k in np.ndindex(*x.shape):
        e = []
        for sign in (1.0, -1.0):
            y = x.copy()
            y[i, k] += sign * h
            c.setPositions(y)
            e.append(energy(c, groups))
        out[i, k] = (e[1] - e[0]) / (2 * h)
    return out


def thole(r: float, s: float) -> float:
    return 1.0 - (1.0 + 0.5 * s * r) * math.exp(-s * r)


def tang_toennies(r: float, b: float, c: float, order: int) -> float:
    return 1.0 - c * math.exp(-b * r) * sum(
        (b * r) ** n / math.factorial(n) for n in range(order + 1)
    )


def reference_polarization_energy(top: Topology, x: np.ndarray) -> tuple[float, float]:
    """U_spring + U_elec of system-package.md §5.4 without periodicity: the sum over atom pairs
    and their charge sites (permanent, core dipole, Drude dipole), as the spec writes it. Also
    the sum of the bare Coulomb terms' magnitudes, the scale of the rounding error."""
    d, n = top.drude, top.n_atoms
    drude_of = {int(i): k for k, i in enumerate(d.atom)}
    alpha = KE * d.charge_e**2 / d.k_kjmol_nm2
    weight = {tuple(sorted(p)): 0.0 for p in top.excluded}
    weight |= {tuple(sorted(p)): top.scale_14_coulomb for p in top.pairs14}
    total = magnitude = 0.0
    for k, i in enumerate(d.atom):
        total += 0.5 * d.k_kjmol_nm2[k] * float(((x[n + k] - x[i]) ** 2).sum())

    def dipole_sites(i: int):
        if i not in drude_of:
            return []
        k = drude_of[i]
        return [(x[i], -d.charge_e[k]), (x[n + k], d.charge_e[k])]

    def distance(a, b) -> float:
        return float(np.linalg.norm(a - b))

    for i in range(n):
        for j in range(i + 1, n):
            w = weight.get((i, j), 1.0)
            qi, qj = top.charges_e[i], top.charges_e[j]
            both = i in drude_of and j in drude_of
            damped = both and (d.damped[i] or d.damped[j])
            f = (lambda r: tang_toennies(r, d.tt_b_per_nm, d.tt_c, d.tt_order)) if damped else (
                lambda r: 1.0
            )  # fmt: skip
            u = w * qi * qj / distance(x[i], x[j])
            for rb, qb in dipole_sites(j):
                r = distance(x[i], rb)
                u += w * f(r) * qi * qb / r
            for ra, qa in dipole_sites(i):
                r = distance(ra, x[j])
                u += w * f(r) * qa * qj / r
            if both:
                a, b = drude_of[i], drude_of[j]
                s = 0.5 * (d.thole_a[a] + d.thole_a[b]) / (alpha[a] * alpha[b]) ** (1 / 6)
                for ra, qa in dipole_sites(i):
                    for rb, qb in dipole_sites(j):
                        r = distance(ra, rb)
                        u += (thole(r, s) if r < d.thole_cutoff_nm else w) * qa * qb / r
            total += KE * u
            sites_i = [(x[i], qi), *dipole_sites(i)]
            sites_j = [(x[j], qj), *dipole_sites(j)]
            magnitude += KE * sum(
                abs(qa * qb) / distance(ra, rb) for ra, qa in sites_i for rb, qb in sites_j
            )
    return total, magnitude


# -- the package and the System ---------------------------------------------------------------


def test_the_system_has_cores_then_drude_particles() -> None:
    top = load(FIXTURE)
    d = top.drude
    assert (top.n_atoms, len(d.atom)) == (28, 20)
    system, info = build_system(top, PERIODIC)
    assert system.getNumParticles() == 48
    masses = np.array([system.getParticleMass(i)._value for i in range(48)])
    assert np.allclose(masses[28:], 0.4)
    atoms = masses[:28].copy()
    atoms[d.atom] += masses[28:]
    np.testing.assert_allclose(atoms, top.masses_amu, rtol=1e-12)  # the atom's mass is the total
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    q = np.array([nb.getParticleParameters(i)[0]._value for i in range(48)])
    permanent = q[:28].copy()
    permanent[d.atom] += q[28:]
    np.testing.assert_allclose(permanent, top.charges_e, atol=1e-12)
    assert list(d.damped).index(True) == 0 and d.damped.sum() == 1  # Li+
    assert "20 Drude particles" in info["drude"]
    # OpenMM must keep a core and its Drude particle in one molecule (barostat, reordering)
    molecules = [sorted(m) for m in context(system, displaced(top)).getMolecules()]
    assert sorted(len(m) for m in molecules) == [2, 14, 16, 16]


def test_a_package_without_drude_particles_gets_no_drude_forces(tmp_path: Path) -> None:
    def strip(doc: dict) -> None:
        doc["spec_version"] = "0.1.0"
        for mt in doc["molecule_types"].values():
            for atom in mt["atoms"]:
                atom.pop("drude", None)
        del doc["forcefield"]["drude"], doc["forcefield"]["lj_species_scale"]

    top = load(package(tmp_path, edit=strip))
    assert top.drude is None and top.species_scale is None
    system, info = build_system(top, CLUSTER)
    assert system.getNumParticles() == 28 and system.getNumForces() == 9 and "drude" not in info


def _set(path: str, value):
    def edit(doc: dict) -> None:
        *head, last = path.split("/")
        node = doc
        for key in head:
            node = node[int(key) if isinstance(node, list) else key]
        node[int(last) if isinstance(node, list) else last] = value

    return edit


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_set("spec_version", "0.1.3"), "0.2"),
        (_set("forcefield/drude/thole_screening", "bonded-pairs"), "all-drude-pairs"),
        (_set("molecule_types/EC/atoms/0/drude/mass_amu", 16.0), "E_DRUDE"),
        (_set("molecule_types/EC/atoms/0/drude/charge_e", 0.0), "non-zero"),
        (_set("molecule_types/EC/atoms/0/drude/thole_a", 0.0), "thole_a"),
        (_set("forcefield/drude/damping/0/core_types", ["EC.H21"]), "E_DRUDE"),
        (_set("forcefield/drude/damping/0/core_types", ["Na"]), "unknown atom type"),
        (_set("forcefield/lj_species_scale/0/molecule_types", ["EC", "EC"]), "twice"),
        (_set("forcefield/lj_species_scale/0/molecule_types", ["EC", "DMC"]), "unknown molecule"),
        (lambda doc: doc["forcefield"].pop("drude"), "forcefield.drude is missing"),
    ],
)  # fmt: skip
def test_broken_drude_packages_are_refused(tmp_path: Path, edit, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load(package(tmp_path, edit=edit))


# -- energies -----------------------------------------------------------------------------------


@pytest.mark.parametrize("platform", ["Reference", "CPU"])
@pytest.mark.parametrize("keep", [(0, 1, 2, 3), (0, 2), (2, 3), (0, 1)])
def test_the_polarization_energy_is_the_specs(tmp_path: Path, keep, platform: str) -> None:
    """Springs, Coulomb, Thole on every Drude pair (excluded ones too), Li+ damping."""
    top = load(package(tmp_path, keep))
    x = displaced(top)
    e = energy(context(grouped(top, CLUSTER), x, platform), POLARIZATION)
    expected, magnitude = reference_polarization_energy(top, x)
    if platform == "Reference":
        assert e == pytest.approx(expected, rel=1e-10)
    else:  # pair terms in single precision, and they cancel to 1/1000 of their size
        assert abs(e - expected) < 0.1 * np.finfo(np.float32).eps * magnitude


def test_two_drude_dipoles_have_the_thole_energy_in_closed_form(tmp_path: Path) -> None:
    """Two P atoms' Drude oscillators on a line, permanent charges zero."""

    def two_atoms(doc: dict) -> None:
        p = doc["molecule_types"]["PF6"]
        p["atoms"], p["bonds"], p["angles"] = p["atoms"][:1], [], []
        for key in ("dihedrals", "impropers", "constraints"):
            p.pop(key, None)
        p["atoms"][0]["charge_e"] = 0.0
        doc["components"], doc["atom_count"] = [{"molecule_type": "PF6", "count": 2}], 2
        del doc["forcefield"]["drude"]["damping"]

    path = package(tmp_path, edit=two_atoms)
    r, d1, d2 = 0.3, 0.004, -0.006
    np.save(path / "positions.npy", np.array([[0.0, 0.0, 0.0], [r, 0.0, 0.0]]))
    top = load(path)
    q, k = top.drude.charge_e[0], top.drude.k_kjmol_nm2[0]
    s = 2.6 / (KE * q**2 / k) ** (1 / 3)  # equal α: (α²)^(1/6) = α^(1/3)
    x = start_positions(top, top.positions_nm)
    x[2, 0] += d1
    x[3, 0] += d2
    e = energy(context(grouped(top, CLUSTER), x), POLARIZATION)

    def v(distance: float) -> float:
        return thole(distance, s) / distance

    expected = 0.5 * k * (d1**2 + d2**2)
    expected += KE * q * q * (v(r) - v(r + d2) - v(r - d1) + v(r + d2 - d1))
    assert e == pytest.approx(expected, rel=1e-12)
    # and far apart the pair is the bare one: two point dipoles -2 k_e mu1 mu2 / r^3
    far = 1.1
    x[1, 0] = far
    x[3, 0] = far + d2
    e = energy(context(grouped(top, CLUSTER), x), POLARIZATION) - 0.5 * k * (d1**2 + d2**2)
    assert e == pytest.approx(-2 * KE * (q * d1) * (q * d2) / far**3, rel=0.05)


def test_the_lj_energy_carries_the_species_scale(tmp_path: Path) -> None:
    """K_LJ on every LJ pair of the two molecule types, 1-4 and the tail included; none on the
    Drude particles. The tail is the engine's formula (model.tail_weights)."""

    def overrides(doc: dict) -> None:  # a pair override is scaled as a mixed ε is
        doc["forcefield"]["pair_overrides"] = [
            {"types": ["EC.O22", "PF6.FP"], "sigma_nm": 0.31, "epsilon_kjmol": 0.5}
        ]

    for k, edit in enumerate((None, overrides)):
        top = load(package(tmp_path / str(k), periodic=True, edit=edit))
        assert (top.pairs is not None) == (edit is not None)
        x = displaced(top)
        e = energy(context(grouped(top, PERIODIC), x), LJ)
        n, rc, box = top.n_atoms, 1.4, 3.0
        names = ["Li", "PF6", "EC", "EC"]
        scale = {frozenset(("EC",)): 0.4518, frozenset(("EC", "PF6")): 0.3669}
        excluded = {tuple(sorted(p)) for p in top.excluded}
        pairs14 = {tuple(sorted(p)) for p in top.pairs14}
        expected = 0.0
        for i in range(n):
            for j in range(n):
                sigma = math.sqrt(top.sigma_nm[i] * top.sigma_nm[j])
                epsilon = math.sqrt(top.epsilon_kjmol[i] * top.epsilon_kjmol[j])
                if edit is not None and {top.atom_type[i], top.atom_type[j]} == {
                    "EC.O22",
                    "PF6.FP",
                }:
                    sigma, epsilon = 0.31, 0.5
                species = frozenset((names[top.molecule_index[i]], names[top.molecule_index[j]]))
                epsilon *= scale.get(species, 1.0)
                cube = (sigma / rc) ** 3  # ordered pairs, i = j included: the tail
                expected += (
                    8 * math.pi / 3 / box**3 * epsilon * sigma**3 * (cube**3 / 3 - cube)
                )  # fmt: skip
                if j <= i or (i, j) in excluded:
                    continue
                r = x[i] - x[j]
                r -= box * np.round(r / box)
                r = float(np.linalg.norm(r))
                w = top.scale_14_lj if (i, j) in pairs14 else 1.0
                if r < rc or (i, j) in pairs14:
                    expected += w * 4 * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6)
        assert e == pytest.approx(expected, rel=1e-7)  # OpenMM integrates the tail numerically


def test_a_lithium_ethylene_carbonate_complex_agrees_with_the_m4_0_assembly(tmp_path: Path) -> None:
    """Energy and forces of validation/pol-d3-drude: tools/ffcheck/li_binding_drude.py of the
    umbrella repo, an independent assembly, at the same geometry (all terms, K_LJ = 1)."""
    oracle = json.loads((DATA / "drude_oracle.json").read_text())

    def no_scale(doc: dict) -> None:
        del doc["forcefield"]["lj_species_scale"]

    top = load(package(tmp_path, (0, 2), edit=no_scale))
    system, _ = build_system(top, CLUSTER)
    c = context(system, np.array(oracle["positions_nm"]))
    assert energy(c) == pytest.approx(oracle["energy_kjmol"], rel=1e-9)
    f = np.array(oracle["forces_kjmol_nm"])
    assert np.abs(forces(c) - f).max() < 1e-8 * np.abs(f).max()


# -- forces --------------------------------------------------------------------------------------


@pytest.mark.parametrize("groups", [-1, POLARIZATION, LJ])
@pytest.mark.parametrize("periodic", [True, False])
def test_forces_are_the_energys_derivative(tmp_path: Path, periodic: bool, groups: int) -> None:
    top = load(package(tmp_path, periodic=periodic))
    c = context(grouped(top, PERIODIC if periodic else CLUSTER), displaced(top))
    f = forces(c, groups)
    if groups == -1:  # Newton's third law (PME's mesh breaks it by about 1e-3 kJ/mol/nm)
        assert np.abs(f.sum(0)).max() < (2e-2 if periodic else 1e-6)
    numeric = finite_difference_forces(c, displaced(top), 1e-5, groups)
    assert np.abs(numeric - f).max() < 1e-7 * np.abs(f).max()


def test_the_cpu_platform_agrees_with_reference() -> None:
    """Forces within ADR 0012's tolerance for single-precision forces; the CPU platform has no
    double-precision pair forces."""
    top = load(FIXTURE)
    x = displaced(top)
    system, _ = build_system(top, PERIODIC)
    a, b = context(system, x), context(system, x, "CPU")
    f = forces(a)
    assert np.abs(forces(b) - f).max() < FORCE_TOLERANCE["mixed"] * np.abs(f).max()


# -- dynamics -------------------------------------------------------------------------------------


def masses_of(system: mm.System) -> np.ndarray:
    return np.array([system.getParticleMass(i)._value for i in range(system.getNumParticles())])


def test_the_relaxed_start_is_the_drude_minimum_at_fixed_atoms() -> None:
    top = load(FIXTURE)
    system, _ = build_system(top, PERIODIC)
    start = start_positions(top, top.positions_nm)
    x = relax_drudes(system, top, start, "Reference", top.cell_nm)
    assert np.array_equal(x[:28], top.positions_nm)
    before, after = context(system, start), context(system, x)
    assert energy(after) < energy(before)
    rms = math.sqrt((forces(after)[28:] ** 2).mean())
    assert rms < 10.0 < math.sqrt((forces(before)[28:] ** 2).mean())


def test_nve_of_the_extended_system_conserves_energy(tmp_path: Path) -> None:
    """Velocity Verlet of cores and Drude particles, thermostats off. A consistent model gives an
    energy error of second order in the step; the error must also be small against the kinetic
    energy's own fluctuation."""
    top = load(package(tmp_path))
    system, _ = build_system(top, CLUSTER)
    masses = masses_of(system)
    x = relax_drudes(system, top, start_positions(top, top.positions_nm), "Reference")
    rng = np.random.default_rng(3)
    v = rng.normal(size=(top.n_atoms, 3)) * np.sqrt(8.314e-3 * 300 / top.masses_amu)[:, None]
    v = start_velocities(top, v - (top.masses_amu[:, None] * v).sum(0) / top.masses_amu.sum())
    deviation = {}
    for dt in (0.0005, 0.00025):
        integrator = velocity_verlet(dt)
        c = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
        c.setPositions(x)
        c.setVelocities(v)
        rows = []
        for _ in range(400):
            integrator.step(round(0.0025 / dt))
            s = c.getState(getEnergy=True)
            k = s.getKineticEnergy()._value
            rows.append((k, k + s.getPotentialEnergy()._value))
        k, e = np.array(rows).T
        deviation[dt] = e.std()
        assert e.std() < 2e-3 * k.std()
        slope = np.polyfit(np.arange(len(e)) * 0.0025, e, 1)[0]  # over 1 ps
        assert abs(slope) < 2e-3 * k.mean()
    assert 3.0 < deviation[0.0005] / deviation[0.00025] < 5.0
    end = np.asarray(c.getState(getVelocities=True).getVelocities(asNumpy=True)._value)
    atoms, relative = kinetic_parts(top, masses, end)
    assert atoms + relative == pytest.approx(k[-1], rel=1e-9)


def test_kinetic_energy_splits_into_atoms_and_relative_motion() -> None:
    top = load(FIXTURE)
    system, _ = build_system(top, PERIODIC)
    masses = masses_of(system)
    v = np.random.default_rng(0).normal(size=(48, 3))
    atoms, relative = kinetic_parts(top, masses, v)
    assert atoms + relative == pytest.approx(0.5 * float((masses[:, None] * v**2).sum()))
    com = atom_velocities(top, masses, v)
    assert atoms == pytest.approx(0.5 * float((top.masses_amu[:, None] * com**2).sum()))
    cold = start_velocities(top, com)
    assert kinetic_parts(top, masses, cold)[1] == pytest.approx(0.0, abs=1e-12)
    assert drude_temperature(top, 1.5 * 20 * 8.31446261815324e-3) == pytest.approx(1.0)


# -- `ucmd-openmm run` -----------------------------------------------------------------------------

RUN = """\
spec_version = "0.2.0"
system = "system.ucsys"

[run]
integrator = "velocity-verlet"
timestep_fs = 1.0
steps = {steps}
seed = 7

[velocities]
generate = "maxwell-boltzmann"
temperature_K = 300.0

[momentum]
remove_com_every = 100

[thermostat]
kind = "nose-hoover-chain"
temperature_K = 300.0
tau_ps = 0.1

[drude]
temperature_K = 1.0
tau_ps = 0.05

[[providers]]
kind = "force-field"
cutoff_nm = 1.4
coulomb = "pme"
dispersion_correction = true

[output]
directory = "out"

[output.thermo]
file = "thermo.tsv"
every = 10

[output.trajectory]
file = "trajectory.h5"
every = 20
velocities = true
forces = true

[output.checkpoint]
file = "checkpoint.ucchk"
every = 20
"""
NVT = '[thermostat]\nkind = "nose-hoover-chain"\ntemperature_K = 300.0\ntau_ps = 0.1\n'
DRUDE = "[drude]\ntemperature_K = 1.0\ntau_ps = 0.05\n"


def setup_run(tmp: Path, text: str, periodic: bool = True) -> None:
    if periodic:
        shutil.copytree(FIXTURE, tmp / "system.ucsys")
    else:
        package(tmp)
        text = text.replace('cutoff_nm = 1.4\ncoulomb = "pme"\ndispersion_correction = true\n',
                            'coulomb = "direct"\n')  # fmt: skip
    (tmp / "run.toml").write_text(text)


def ucmd_openmm(tmp: Path, *args: str, platform: str = "CPU") -> int:
    return main(["run", str(tmp / "run.toml"), "--platform", platform, *args])


def reference(
    tmp: Path, extended: bool, shift: float = 0.0, settings: NonbondedSettings = PERIODIC
) -> Path:
    """The reference single point `ucmd run` writes: every particle, or the atoms only."""
    top = load(tmp / "system.ucsys")
    x = displaced(top)
    c = context(build_system(top, settings)[0], x)
    n = len(x) if extended else top.n_atoms
    out = tmp / "ref"
    out.mkdir()
    np.save(out / "positions.npy", x[:n])
    np.save(out / "forces.npy", forces(c)[:n])
    (out / "reference.json").write_text(
        json.dumps({"energy_kjmol": energy(c) + shift,
                    "cell_nm": None if top.cell_nm is None else top.cell_nm.tolist(),
                    "tolerance_energy_relative": 1e-6, "tolerance_force_relative": 1e-5,
                    "engine": "test"})
    )  # fmt: skip
    return out


def checked_run(tmp: Path, *args: str, periodic: bool = True, platform: str = "CPU") -> int:
    """`ucmd_openmm` with the reference single point that a Drude run needs."""
    ref = tmp / "ref"
    if not ref.exists():
        reference(tmp, extended=True, settings=PERIODIC if periodic else CLUSTER)
    return ucmd_openmm(tmp, "--reference", str(ref), *args, platform=platform)


def thermo(tmp: Path) -> tuple[list[str], np.ndarray]:
    with (tmp / "out/thermo.tsv").open() as fh:
        return fh.readline().lstrip("# ").strip().split("\t"), np.loadtxt(fh, ndmin=2)


def test_a_drude_run_writes_cores_only(tmp_path: Path, capsys) -> None:
    setup_run(tmp_path, RUN.format(steps=40))
    assert checked_run(tmp_path, platform="Reference") == 0
    err = capsys.readouterr().err
    assert "conformance with" in err
    assert "largest core–Drude distance" in err
    names, rows = thermo(tmp_path)
    assert names[-2:] == ["drude_temperature_K", "drude_max_distance_nm"]
    assert rows[:, 0].tolist() == [0, 10, 20, 30, 40]
    # the start: at rest relative to the cores and relaxed, so the relative motion stays cold
    # (from the cores it reaches about 40 K here, and NaN in a system of 10 000 particles)
    assert rows[0, -2] == pytest.approx(0.0, abs=1e-6)
    assert rows[:, -2].max() < 3.0
    assert rows[:, -1].min() > 1e-3 and rows[:, -1].max() < 0.03
    top = load(FIXTURE)
    with h5py.File(tmp_path / "out/trajectory.h5") as f:
        for name in ("position", "velocity", "force"):
            assert f[f"particles/all/{name}/value"].shape == (3, 28, 3)
        np.testing.assert_allclose(f["particles/all/mass"], top.masses_amu)
        np.testing.assert_allclose(f["particles/all/charge"], top.charges_e)
        attrs = dict(f["parameters/ucmd/backend"].attrs)
        # the force on an atom is the one on its core and its Drude particle (spec §5.4)
        np.testing.assert_allclose(f["particles/all/position/value"][0], top.positions_nm)
        system = build_system(top, PERIODIC)[0]
        x = relax_drudes(system, top, start_positions(top, top.positions_nm), box=top.cell_nm)
        full = forces(context(system, x))
        expected = full[:28].copy()
        expected[top.drude.atom] += full[28:]
        got = f["particles/all/force/value"][0]
        assert np.abs(got - expected).max() < 1e-4 * np.abs(expected).max()
    assert attrs["drude_conformance"] == "checked"
    assert "max Drude distance 0.0 nm" in attrs["drude_dynamics"]


def test_a_drude_run_restarts_from_its_checkpoint(tmp_path: Path) -> None:
    for name, steps in (("a", 40), ("b", 20)):
        (tmp_path / name).mkdir()
        setup_run(tmp_path / name, RUN.format(steps=steps), periodic=False)
        assert checked_run(tmp_path / name, periodic=False, platform="Reference") == 0
    (tmp_path / "b/run.toml").write_text((tmp_path / "a/run.toml").read_text())
    restart = str(tmp_path / "b/out/checkpoint.ucchk")
    run_b = checked_run(tmp_path / "b", "--restart", restart, periodic=False, platform="Reference")
    assert run_b == 0
    np.testing.assert_allclose(thermo(tmp_path / "b")[1], thermo(tmp_path / "a")[1], rtol=1e-9)
    with (
        h5py.File(tmp_path / "a/out/trajectory.h5") as a,
        h5py.File(tmp_path / "b/out/trajectory.h5") as b,
    ):
        for name in ("position", "velocity", "force"):
            key = f"particles/all/{name}/value"
            np.testing.assert_allclose(b[key][()], a[key][()], rtol=1e-7, atol=1e-7)


def test_the_drude_thermostat_holds_one_kelvin(tmp_path: Path) -> None:
    setup_run(tmp_path, RUN.format(steps=4000), periodic=False)
    assert checked_run(tmp_path, periodic=False, platform="Reference") == 0
    names, rows = thermo(tmp_path)
    late = rows[rows[:, 1] > 1.0]  # the start on the cores has relaxed after 1 ps
    t = dict(zip(names, late.mean(0), strict=True))
    assert 0.8 < t["drude_temperature_K"] < 1.2
    assert 240.0 < t["temperature_K"] < 360.0
    assert late[:, names.index("drude_max_distance_nm")].max() < 0.03


def test_nve_with_drude_particles_runs(tmp_path: Path) -> None:
    text = RUN.format(steps=200).replace(NVT, "").replace(DRUDE, "[drude]\n")
    text = text.replace("timestep_fs = 1.0", "timestep_fs = 0.25")
    setup_run(tmp_path, text, periodic=False)
    assert checked_run(tmp_path, periodic=False, platform="Reference") == 0
    names, rows = thermo(tmp_path)
    e, k = (rows[:, names.index(x)] for x in ("conserved_energy_kjmol", "kinetic_kjmol"))
    assert np.ptp(e) < 0.02 * np.ptp(k)
    assert np.allclose(e, rows[:, names.index("total_kjmol")])


# -- POL-D3p: pressure tensor and NPT --------------------------------------------------------------

SHIFTED = NonbondedSettings(
    cutoff_nm=1.4, lj_cutoff_mode="potential-shift", coulomb="pme"
)  # continuous LJ, no tail: the two pressure routes then differ by rounding only


def test_the_virial_tail_carries_the_species_scale(tmp_path: Path) -> None:
    """V*W_tail of the engine, with K_LJ: a literal sum over ordered atom pairs of epsilon*K."""
    names = ["Li", "PF6", "EC", "EC"]
    scale = {frozenset(("EC",)): 0.4518, frozenset(("EC", "PF6")): 0.3669}
    top = load(package(tmp_path, periodic=True))
    assert top.species_scale is not None and top.drude is not None
    rc, total = 1.4, 0.0
    for i in range(top.n_atoms):
        for j in range(top.n_atoms):
            sigma = math.sqrt(top.sigma_nm[i] * top.sigma_nm[j])
            epsilon = math.sqrt(top.epsilon_kjmol[i] * top.epsilon_kjmol[j])
            epsilon *= scale.get(
                frozenset((names[top.molecule_index[i]], names[top.molecule_index[j]])), 1.0
            )
            x3 = (sigma / rc) ** 3
            total += epsilon * sigma**3 * (2 * x3**3 / 3 - x3)
    assert tail_virial_v(top, PERIODIC) == pytest.approx(16 * math.pi / 3 * total, rel=1e-12)
    assert tail_virial_v(top, CLUSTER) == 0.0


def drude_state(top: Topology, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Displaced positions of every particle and Maxwell velocities at 300 K (cores and Drude)."""
    system, _ = build_system(top, SHIFTED)
    m = masses_of(system)
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(len(m), 3)) * np.sqrt(2.494 / m)[:, None]
    return displaced(top), v


def test_the_atomic_tensor_of_a_drude_package_equals_the_molecular_pressure(
    tmp_path: Path,
) -> None:
    """units.md §4: p_mol is the atomic tensor with the molecule centres as kinetic part, and the
    MonteCarloBarostat's estimate is conjugate to the scaling of the same molecule centres. A
    Drude particle is in the group of its atom (and OpenMM's molecule)."""
    top = load(package(tmp_path, periodic=True))
    x, v = drude_state(top)
    box = [mm.Vec3(*row) for row in top.cell_nm]
    system, _ = build_system(top, SHIFTED)
    barostat = mm.MonteCarloBarostat(1.0, 300.0, 0)
    system.addForce(barostat)
    platform = mm.Platform.getPlatformByName("Reference")
    p_mol = PressureProbe(system, barostat, platform, {})(x, v, box)
    probe_system, _ = build_system(top, SHIFTED, for_virial=True)
    tensor = TensorProbe(probe_system, platform, {}, tail_virial_v(top, SHIFTED))
    links = [(i, j) for i, j, *_ in top.bonds]
    groups = bonded_groups(top.n_atoms, links)
    groups = np.concatenate([groups, groups[top.drude.atom]])
    p, extra = tensor.with_diagnostics(x, v, top.cell_nm, groups)
    assert np.trace(extra["molecular_sym"]) / 3.0 == pytest.approx(p_mol, rel=2e-3, abs=2.0)
    assert np.allclose(p, p.T, rtol=1e-6, atol=1e-6 * np.abs(p).max())
    assert abs(np.trace(p) / 3.0 - p_mol) > 1e-6  # the atomic and molecular readings differ


def test_a_drude_run_writes_the_pressure_tensor(tmp_path: Path) -> None:
    text = RUN.format(steps=10).replace("every = 10\n", "every = 5\npressure_tensor = true\n", 1)
    setup_run(tmp_path, text)
    assert checked_run(tmp_path, platform="Reference") == 0
    names, rows = thermo(tmp_path)
    cols = [names.index(f"pressure_{c}_bar") for c in ("xx", "yy", "zz")]
    assert np.isfinite(rows[:, cols]).all()
    trace = rows[:, cols].sum(1) / 3.0
    np.testing.assert_allclose(rows[:, names.index("pressure_bar")], trace, rtol=1e-9)


def test_an_npt_run_with_drude_particles_keeps_core_and_drude_together(tmp_path: Path) -> None:
    text = (
        RUN.format(steps=10)
        .replace(
            "[momentum]",
            '[barostat]\nkind = "c-rescale"\npressure_bar = 1000.0\ntau_ps = 1.0\nevery = 2\n'
            "\n[momentum]",
        )
        .replace("every = 10\n", "every = 2\n", 1)
    )
    setup_run(tmp_path, text)
    assert checked_run(tmp_path, platform="Reference") == 0
    names, rows = thermo(tmp_path)
    volume = rows[:, names.index("volume_nm3")]
    assert np.ptp(volume) > 0.0 and np.isfinite(volume).all()  # pressure_bar is NaN: no probe
    assert rows[:, names.index("drude_max_distance_nm")].max() < 0.03
    assert rows[:, names.index("drude_temperature_K")].max() < 5.0


# -- refusals --------------------------------------------------------------------------------------


@pytest.mark.parametrize("flags", [[], ["--no-conformance"], ["atoms-only"]])
def test_a_drude_run_without_a_reference_fails_closed(tmp_path: Path, capsys, flags) -> None:
    setup_run(tmp_path, RUN.format(steps=10))
    if flags == ["atoms-only"]:
        flags = ["--reference", str(reference(tmp_path, extended=False))]
    assert ucmd_openmm(tmp_path, *flags) == 2
    err = capsys.readouterr().err
    assert "extended order" in err and "`ucmd run`" in err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(("shift", "status"), [(0.0, 0), (1.0, 2)])
def test_a_drude_run_is_checked_against_an_extended_reference(
    tmp_path: Path, capsys, shift: float, status: int
) -> None:
    setup_run(tmp_path, RUN.format(steps=10))
    ref = reference(tmp_path, extended=True, shift=shift)
    assert ucmd_openmm(tmp_path, "--reference", str(ref), platform="Reference") == status
    err = capsys.readouterr().err
    assert "NOT checked" not in err
    assert ("conformance with" if status == 0 else "conformance check failed") in err


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (DRUDE, "", "E_INCOMPATIBLE"),
        ("tau_ps = 0.05", "tau_ps = 0.05\nmax_distance_nm = 0.02", "cannot be counted"),
        ("tau_ps = 0.05", "friction_per_ps = 20.0", "needs temperature_K and tau_ps"),
        ("tau_ps = 0.05\n", "", "needs temperature_K and tau_ps"),
        ("temperature_K = 1.0", "temperature_K = 0.0", "must be > 0"),
        ("tau_ps = 0.05", "tau_ps = 0.05\nbridge_only = true", "unknown keys"),
        ("tau_ps = 0.05", "tau_ps = 0.05\nwall = 1", "unknown keys"),
        (NVT, "", "no [thermostat]"),
        ('kind = "nose-hoover-chain"', 'kind = "csvr"', "CSVR"),
        ('spec_version = "0.2.0"', 'spec_version = "0.1.0"', "needs spec_version 0.2"),
    ],
)  # fmt: skip
def test_drude_runs_the_backend_does_not_support_are_refused(
    tmp_path: Path, capsys, old: str, new: str, message: str
) -> None:
    text = RUN.format(steps=10)
    assert old in text
    setup_run(tmp_path, text.replace(old, new))
    assert ucmd_openmm(tmp_path) == 2
    assert message in capsys.readouterr().err


def test_a_drude_table_without_drude_particles_is_refused(tmp_path: Path, capsys) -> None:
    def strip(doc: dict) -> None:
        for mt in doc["molecule_types"].values():
            for atom in mt["atoms"]:
                atom.pop("drude", None)
        del doc["forcefield"]["drude"]

    package(tmp_path, periodic=True, edit=strip)
    (tmp_path / "run.toml").write_text(RUN.format(steps=10))
    assert ucmd_openmm(tmp_path) == 2
    assert "E_INCOMPATIBLE" in capsys.readouterr().err
