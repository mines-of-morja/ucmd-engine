"""Born–Oppenheimer dynamics of Drude packages in the gas phase (`--drude-dynamics scf`, umbrella
ADR 0032 draft).

Model and integrator tests on OpenMM's Reference platform: the pair lists equal the pair kernels,
the relaxation reaches the Drude minimum, NVE on the Born–Oppenheimer surface conserves energy to
second order in the step, BAOAB samples the configurational temperature, and without Drude
particles the integrator is the bridge's BAOAB and velocity Verlet. Run tests: `ucmd-openmm run
--drude-dynamics scf` on one molecule, refusals, restarts, a relaxation that fails. Nothing here
needs the `ucmd` binary (test_openmm_backend.py has the test through `ucmd run`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import openmm as mm
import pytest

from ucmd_bridge.constants import BOLTZMANN_KJMOL_K
from ucmd_bridge.drude import relax_drudes, start_positions
from ucmd_bridge.drude_scf import (
    DRUDE_GROUP,
    check_drude_groups,
    pair_list_force,
    scf_integrator,
    scf_statistics,
    scf_system,
    set_scf_variables,
)
from ucmd_bridge.integrators import langevin_baoab, velocity_verlet
from ucmd_bridge.model import NonbondedSettings, build_system
from ucmd_bridge.openmm_backend import main, read_checkpoint
from ucmd_bridge.package import Topology, load

DATA = Path(__file__).parent / "data"
FIXTURE = DATA / "drude-ec2-lipf6.ucsys"  # Li+, PF6-, EC, EC: 28 atoms, 20 Drude particles
CLUSTER = NonbondedSettings(cutoff_nm=None, coulomb="direct")
N_PER = {"Li": 1, "PF6": 7, "EC": 10}
REFERENCE = mm.Platform.getPlatformByName("Reference")


def package(tmp: Path, keep: tuple[int, ...] = (2,), drude: bool = True, name: str = "system"):
    """A non-periodic package of the fixture's molecules `keep` (0 Li+, 1 PF6-, 2 and 3 EC),
    centred; without Drude particles if `drude` is false (the fixed-charge twin)."""
    doc = json.loads((FIXTURE / "system.json").read_text())
    x = np.load(FIXTURE / "positions.npy")
    names = ["Li", "PF6", "EC", "EC"]
    starts = np.cumsum([0, *(N_PER[n] for n in names)])
    x = np.vstack([x[starts[k] : starts[k + 1]] for k in keep])
    kept = [names[k] for k in keep]
    doc["components"] = [{"molecule_type": n, "count": kept.count(n)} for n in dict.fromkeys(kept)]
    doc["atom_count"] = len(x)
    doc["cell_nm"], doc["periodicity"] = None, [False] * 3
    if not drude:
        for mt in doc["molecule_types"].values():
            for atom in mt["atoms"]:
                atom.pop("drude", None)
        del doc["forcefield"]["drude"]
    out = tmp / f"{name}.ucsys"
    out.mkdir(parents=True)
    (out / "system.json").write_text(json.dumps(doc))
    np.save(out / "positions.npy", x - x.mean(0))
    return out


def energy_forces(system: mm.System, x: np.ndarray, groups: int = -1) -> tuple[float, np.ndarray]:
    c = mm.Context(system, mm.VerletIntegrator(0.001), REFERENCE)
    c.setPositions(x)
    s = c.getState(getEnergy=True, getForces=True, groups=groups)
    return s.getPotentialEnergy()._value, np.asarray(s.getForces(asNumpy=True)._value)


def scf_context(top: Topology, integ: mm.CustomIntegrator, system: mm.System | None = None):
    system = system or scf_system(build_system(top, CLUSTER)[0], top)
    c = mm.Context(system, integ, REFERENCE)
    set_scf_variables(integ, top, system.getNumParticles())
    x = start_positions(top, top.positions_nm) if top.drude is not None else top.positions_nm
    if top.drude is not None:
        x = relax_drudes(system, top, x, "Reference")
    c.setPositions(x)
    return c, system


def thermal_velocities(top: Topology, n_particles: int, seed: int = 3) -> np.ndarray:
    """Maxwell velocities of the atoms at 300 K (centre of mass at rest), Drude particles at
    rest."""
    rng = np.random.default_rng(seed)
    sigma = np.sqrt(BOLTZMANN_KJMOL_K * 300 / top.masses_amu)
    v = rng.normal(size=(top.n_atoms, 3)) * sigma[:, None]
    v -= (top.masses_amu[:, None] * v).sum(0) / top.masses_amu.sum()
    return np.vstack([v, np.zeros((n_particles - top.n_atoms, 3))])


class DrudeMinimum:
    """The Drude minimum at fixed atoms from OpenMM's L-BFGS, converged far below the SCF
    tolerance: an independent reference for the relaxation. One Context for many calls."""

    def __init__(self, system: mm.System, top: Topology) -> None:
        fixed = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
        for i in range(top.n_atoms):
            fixed.setParticleMass(i, 0.0)
        self.context = mm.Context(fixed, mm.VerletIntegrator(0.001), REFERENCE)

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        """Relaxed positions, energy and forces."""
        self.context.setPositions(x)
        mm.LocalEnergyMinimizer.minimize(self.context, 1e-7, 100000)
        s = self.context.getState(getPositions=True, getEnergy=True, getForces=True)
        return (
            np.asarray(s.getPositions(asNumpy=True)._value),
            s.getPotentialEnergy()._value,
            np.asarray(s.getForces(asNumpy=True)._value),
        )


# -- the System --------------------------------------------------------------------------------


@pytest.mark.parametrize("keep", [(2,), (0, 1, 2, 3)])
@pytest.mark.parametrize("drude", [True, False])
def test_pair_lists_give_the_energy_and_forces_of_the_pair_kernels(
    tmp_path: Path, keep, drude: bool
) -> None:
    """K_LJ (a tabulated function), Thole and Tang–Toennies (Li+) as explicit pairs."""
    top = load(package(tmp_path, keep, drude))
    system, _ = build_system(top, CLUSTER)
    x = start_positions(top, top.positions_nm) if drude else top.positions_nm
    x = x + np.random.default_rng(4).normal(size=x.shape) * 3e-3
    e0, f0 = energy_forces(system, x)
    converted = scf_system(system, top)
    kinds = {type(converted.getForce(k)).__name__ for k in range(converted.getNumForces())}
    assert "CustomNonbondedForce" not in kinds
    e1, f1 = energy_forces(converted, x)
    assert e1 == pytest.approx(e0, rel=1e-12, abs=1e-10)
    assert np.abs(f1 - f0).max() <= 1e-12 * np.abs(f0).max()


def test_a_pair_list_refuses_a_cutoff() -> None:
    force = mm.CustomNonbondedForce("r")
    force.setNonbondedMethod(mm.CustomNonbondedForce.CutoffNonPeriodic)
    with pytest.raises(ValueError, match="without a cutoff"):
        pair_list_force(force)


def test_the_scf_system_puts_the_atom_mass_on_the_core_and_groups_the_drude_terms(
    tmp_path: Path,
) -> None:
    top = load(package(tmp_path))
    system = scf_system(build_system(top, CLUSTER)[0], top)
    for i in top.drude.atom:
        assert system.getParticleMass(int(i))._value == pytest.approx(top.masses_amu[i])
    x = relax_drudes(system, top, start_positions(top, top.positions_nm), "Reference")
    c = mm.Context(system, mm.VerletIntegrator(0.001), REFERENCE)
    c.setPositions(x)
    check_drude_groups(c, top)  # nothing outside the Drude group pushes a Drude particle
    _, f_all = energy_forces(system, x)
    _, f_drude = energy_forces(system, x, groups=1 << DRUDE_GROUP)
    np.testing.assert_allclose(f_drude[top.n_atoms :], f_all[top.n_atoms :], rtol=0, atol=1e-9)


def test_a_periodic_package_is_refused_by_the_scf_system() -> None:
    top = load(FIXTURE)
    system, _ = build_system(top, NonbondedSettings(cutoff_nm=1.4, coulomb="pme"))
    with pytest.raises(Exception, match="non-periodic"):
        scf_system(system, top)


# -- the relaxation ----------------------------------------------------------------------------


@pytest.mark.parametrize("keep", [(2,), (0, 1, 2, 3)])
def test_the_relaxation_reaches_the_drude_minimum(tmp_path: Path, keep) -> None:
    """After every step the Drude forces are below the tolerance, and the Drude positions and
    the energy are those of an independent, tightly converged minimization at the same atoms."""
    top = load(package(tmp_path, keep))
    tol = 1e-3
    integ = scf_integrator(0.0005, 300.0, 5.0, tolerance_kjmol_nm=tol)
    integ.setRandomNumberSeed(11)
    c, system = scf_context(top, integ)
    c.setVelocities(thermal_velocities(top, system.getNumParticles()))
    minimum = DrudeMinimum(system, top)
    for _ in range(5):
        integ.step(20)
        state = c.getState(getPositions=True, getEnergy=True, getForces=True)
        x = np.asarray(state.getPositions(asNumpy=True)._value)
        f = np.asarray(state.getForces(asNumpy=True)._value)
        assert np.linalg.norm(f[top.n_atoms :]) < tol
        ref, e_ref, _ = minimum(x)
        np.testing.assert_array_equal(ref[: top.n_atoms], x[: top.n_atoms])
        assert np.abs(ref[top.n_atoms :] - x[top.n_atoms :]).max() < 1e-7
        assert state.getPotentialEnergy()._value == pytest.approx(e_ref, abs=1e-8)
    stats = scf_statistics(integ)
    assert stats["failures"] == 0 and stats["relaxations"] == 100
    assert stats["iterations_max"] < 30


def test_drude_particles_stay_at_rest(tmp_path: Path) -> None:
    top = load(package(tmp_path))
    integ = scf_integrator(0.001, 300.0, 5.0)
    integ.setRandomNumberSeed(2)
    c, system = scf_context(top, integ)
    c.setVelocities(thermal_velocities(top, system.getNumParticles()))
    integ.step(50)
    v = np.asarray(c.getState(getVelocities=True).getVelocities(asNumpy=True)._value)
    assert not v[top.n_atoms :].any()
    assert np.abs(v[: top.n_atoms]).max() > 0.1


# -- dynamics ------------------------------------------------------------------------------------


def nve_energy_spread(top: Topology, dt: float, tol: float) -> tuple[float, float, float, float]:
    """Velocity Verlet on the Born–Oppenheimer surface for 1 ps: the standard deviation and the
    slope (per ps) of E = K + U, the standard deviation and mean of K."""
    integ = scf_integrator(dt, tolerance_kjmol_nm=tol)
    c, system = scf_context(top, integ)
    c.setVelocities(thermal_velocities(top, system.getNumParticles()))
    rows = []
    for _ in range(400):
        integ.step(round(0.0025 / dt))
        s = c.getState(getEnergy=True)
        k = s.getKineticEnergy()._value
        rows.append((k, k + s.getPotentialEnergy()._value))
    assert scf_statistics(integ)["failures"] == 0
    k, e = np.array(rows).T
    slope = np.polyfit(np.arange(len(e)) * 0.0025, e, 1)[0]
    return e.std(), slope, k.std(), k.mean()


@pytest.mark.parametrize("tol", [1e-5, 1e-3])
def test_nve_on_the_born_oppenheimer_surface_conserves_energy(tmp_path: Path, tol: float) -> None:
    """The criteria of test_drude.py's NVE test of the extended system: an error of second order
    in the step, small against the kinetic energy's fluctuation, no drift. With the default
    tolerance (10⁻³ kJ/mol/nm) as well as far below it."""
    top = load(package(tmp_path, (0, 1, 2, 3)))
    spread = {}
    for dt in (0.0005, 0.00025):
        e_std, slope, k_std, k_mean = nve_energy_spread(top, dt, tol)
        spread[dt] = e_std
        assert e_std < 2e-3 * k_std
        assert abs(slope) < 2e-3 * k_mean
    assert 3.0 < spread[0.0005] / spread[0.00025] < 5.0


def bo_laplacian(minimum: DrudeMinimum, top: Topology, x: np.ndarray, h: float = 1e-5) -> float:
    """∇²U of the Born–Oppenheimer surface over the atoms at `x`: a central difference of the
    force on each core, each displaced configuration relaxed again."""
    laplacian = 0.0
    for i in range(top.n_atoms):
        for d in range(3):
            df = []
            for sign in (1.0, -1.0):
                y = x.copy()
                y[i, d] += sign * h
                df.append(minimum(y)[2][i, d])
            laplacian -= (df[0] - df[1]) / (2 * h)
    return laplacian


def test_baoab_on_the_born_oppenheimer_surface_holds_the_configurational_temperature(
    tmp_path: Path,
) -> None:
    """One EC at 298.15 K, 1 fs, γ = 5 ps⁻¹, 800 frames 0.1 ps apart: the configurational
    temperature of the atoms, k_B T = ⟨|∇U|²⟩/⟨∇²U⟩ on the Born–Oppenheimer surface (∇U is
    minus the force on the cores at relaxed Drude particles, as ∂U/∂x_D = 0), equals the target
    within three standard errors (20 blocks), and that error is small enough (< 3 %) for the test
    to mean something. ∇²U, costly and steady (0.8 % from frame to frame against 40 % for
    |∇U|²), on every 40th frame. This is the temperature ⟨U_gas⟩ is taken at (ADR 0020 item 1);
    BAOAB's kinetic temperature at the full step is not (2 % low here)."""
    top = load(package(tmp_path))
    t0 = 298.15
    integ = scf_integrator(0.001, t0, 5.0)
    integ.setRandomNumberSeed(20261230)
    c, system = scf_context(top, integ)
    c.setVelocitiesToTemperature(t0, 5)
    v = np.asarray(c.getState(getVelocities=True).getVelocities(asNumpy=True)._value)
    v[top.n_atoms :] = 0.0
    c.setVelocities(v)
    integ.step(2000)
    minimum = DrudeMinimum(system, top)
    grad2, laplacian = [], []
    for frame in range(800):
        integ.step(100)
        x = np.asarray(c.getState(getPositions=True).getPositions(asNumpy=True)._value)
        grad2.append(float((minimum(x)[2][: top.n_atoms] ** 2).sum()))
        if frame % 40 == 0:
            laplacian.append(bo_laplacian(minimum, top, x))
    kt_block = np.reshape(grad2, (20, 40)).mean(1) / np.mean(laplacian)
    t_conf = np.mean(grad2) / np.mean(laplacian) / BOLTZMANN_KJMOL_K
    se = kt_block.std(ddof=1) / math.sqrt(len(kt_block)) / BOLTZMANN_KJMOL_K
    assert se < 0.03 * t0
    assert abs(t_conf - t0) < 3 * se, (t_conf, se)


@pytest.mark.parametrize(
    ("temperature", "steps"), [(None, 300), (0.0, 300), (300.0, 1)]
)  # fmt: skip
def test_without_drude_particles_the_integrator_is_the_bridges(
    tmp_path: Path, temperature: float | None, steps: int
) -> None:
    """A fixed-charge molecule: the same System, the same start, the same trajectory, bit for
    bit, as integrators.velocity_verlet (temperature None) or langevin_baoab. At a finite
    temperature only for the first step: the Reference platform draws from its random stream for
    every computation of a step, so the relaxation's computations shift the Gaussian numbers of
    the next step (the friction at 0 K carries BAOAB's arithmetic over 300 steps)."""
    top = load(package(tmp_path, (0, 1, 2, 3), drude=False))
    system, _ = build_system(top, CLUSTER)
    x = top.positions_nm
    v = thermal_velocities(top, top.n_atoms)
    if temperature is None:
        pair = (scf_integrator(0.001), velocity_verlet(0.001))
    else:
        pair = (scf_integrator(0.001, temperature, 5.0), langevin_baoab(0.001, temperature, 5.0))
    out = []
    for integ in pair:
        integ.setRandomNumberSeed(9)
        c = mm.Context(system, integ, REFERENCE)
        if integ.getNumPerDofVariables():
            set_scf_variables(integ, top, top.n_atoms)
        c.setPositions(x)
        c.setVelocities(v)
        integ.step(steps)
        s = c.getState(getPositions=True, getVelocities=True)
        out.append(
            (np.asarray(s.getPositions(asNumpy=True)._value),
             np.asarray(s.getVelocities(asNumpy=True)._value))
        )  # fmt: skip
    assert np.abs(out[0][0] - x).max() > 1e-4  # it moved
    np.testing.assert_array_equal(out[0][0], out[1][0])
    np.testing.assert_array_equal(out[0][1], out[1][1])


# -- `ucmd-openmm run --drude-dynamics scf` -----------------------------------------------------

RUN = """\
spec_version = "0.2.0"
system = "system.ucsys"

[run]
integrator = "langevin-baoab"
timestep_fs = 1.0
steps = {steps}
seed = 7

[velocities]
generate = "maxwell-boltzmann"
temperature_K = 298.15

[thermostat]
kind = "langevin"
temperature_K = 298.15
friction_per_ps = 5.0

[drude]
temperature_K = 1.0
friction_per_ps = 20.0

[[providers]]
kind = "force-field"
coulomb = "direct"

[output]
directory = "out"

[output.thermo]
file = "thermo.tsv"
every = 10

[output.checkpoint]
file = "checkpoint.ucchk"
every = 20
"""
LANGEVIN = '[thermostat]\nkind = "langevin"\ntemperature_K = 298.15\nfriction_per_ps = 5.0\n'
DRUDE = "[drude]\ntemperature_K = 1.0\nfriction_per_ps = 20.0\n"
NHC = (
    '[thermostat]\nkind = "nose-hoover-chain"\ntemperature_K = 298.15\ntau_ps = 0.2\n\n'
    "[drude]\ntemperature_K = 1.0\ntau_ps = 0.05\n"
)
NVE = ('integrator = "velocity-verlet"', LANGEVIN, "[drude]\n")


def setup_run(tmp: Path, text: str, drude: bool = True) -> Path:
    package(tmp, drude=drude)
    if not drude:
        text = text.replace(DRUDE, "")
    (tmp / "run.toml").write_text(text)
    top = load(tmp / "system.ucsys")
    system, _ = build_system(top, CLUSTER)
    x = start_positions(top, top.positions_nm) if drude else top.positions_nm
    x = x + np.random.default_rng(5).normal(size=x.shape) * 0.002
    e, f = energy_forces(system, x)
    ref = tmp / "ref"
    ref.mkdir()
    np.save(ref / "positions.npy", x)
    np.save(ref / "forces.npy", f)
    (ref / "reference.json").write_text(
        json.dumps({"energy_kjmol": e, "cell_nm": None, "tolerance_energy_relative": 1e-6,
                    "tolerance_force_relative": 1e-5, "engine": "test"})
    )  # fmt: skip
    return ref


def ucmd_openmm(tmp: Path, *args: str) -> int:
    return main(
        ["run", str(tmp / "run.toml"), "--platform", "Reference", "--reference", str(tmp / "ref"),
         *args]
    )  # fmt: skip


def thermo(tmp: Path) -> tuple[list[str], np.ndarray]:
    with (tmp / "out/thermo.tsv").open() as fh:
        return fh.readline().lstrip("# ").strip().split("\t"), np.loadtxt(fh, ndmin=2)


def test_an_scf_gas_run_has_cold_drude_columns_and_says_what_it_does(
    tmp_path: Path, capsys
) -> None:
    setup_run(tmp_path, RUN.format(steps=200))
    assert ucmd_openmm(tmp_path, "--drude-dynamics", "scf") == 0
    err = capsys.readouterr().err
    assert "conformance with test" in err
    assert "drude dynamics: scf" in err and "friction_per_ps are not used" in err
    assert "drude scf: 200 relaxations" in err and "0 not converged" in err
    names, rows = thermo(tmp_path)
    assert names[-2:] == ["drude_temperature_K", "drude_max_distance_nm"]
    assert (rows[:, names.index("drude_temperature_K")] == 0.0).all()
    d = rows[:, names.index("drude_max_distance_nm")]
    assert d.min() > 1e-3 and d.max() < 0.01
    k = rows[:, names.index("kinetic_kjmol")]
    t = rows[:, names.index("temperature_K")]
    # 3N, no Drude degrees of freedom; temperature_K is written with six decimals
    np.testing.assert_allclose(t, 2 * k / (30 * BOLTZMANN_KJMOL_K), rtol=0, atol=5e-7)
    meta, _ = read_checkpoint(tmp_path / "out/checkpoint.ucchk")
    assert meta["drude_dynamics"] == "scf"


def test_a_fixed_charge_molecule_runs_the_scf_path(tmp_path: Path, capsys) -> None:
    setup_run(tmp_path, RUN.format(steps=100), drude=False)
    assert ucmd_openmm(tmp_path, "--drude-dynamics", "scf") == 0
    err = capsys.readouterr().err
    assert "drude scf: 100 relaxations, 0.00 iterations" in err


def test_nve_runs_with_scf_and_conserves_the_total_energy(tmp_path: Path) -> None:
    setup_run(tmp_path, nve_text(400, 0.25))
    assert ucmd_openmm(tmp_path, "--drude-dynamics", "scf", "--drude-scf-tolerance", "1e-5") == 0
    names, rows = thermo(tmp_path)
    e, k = (rows[:, names.index(x)] for x in ("conserved_energy_kjmol", "kinetic_kjmol"))
    assert np.ptp(e) < 0.02 * np.ptp(k)


def nve_text(steps: int, dt_fs: float = 1.0) -> str:
    """RUN as NVE: velocity Verlet, no thermostat, an empty [drude] table (valid in both modes)."""
    old, thermostat, drude = NVE
    text = RUN.format(steps=steps).replace('integrator = "langevin-baoab"', old)
    text = text.replace(thermostat, "").replace(DRUDE, drude)
    return text.replace("timestep_fs = 1.0", f"timestep_fs = {dt_fs}")


def test_an_scf_checkpoint_restarts_the_same_trajectory(tmp_path: Path) -> None:
    for name, steps in (("a", 40), ("b", 20)):
        (tmp_path / name).mkdir()
        setup_run(tmp_path / name, RUN.format(steps=steps))
        assert ucmd_openmm(tmp_path / name, "--drude-dynamics", "scf") == 0
    (tmp_path / "b/run.toml").write_text((tmp_path / "a/run.toml").read_text())
    restart = str(tmp_path / "b/out/checkpoint.ucchk")
    assert ucmd_openmm(tmp_path / "b", "--restart", restart, "--drude-dynamics", "scf") == 0
    np.testing.assert_allclose(thermo(tmp_path / "b")[1], thermo(tmp_path / "a")[1], rtol=1e-9)


@pytest.mark.parametrize(("first", "then"), [("scf", "extended"), ("extended", "scf")])
def test_a_checkpoint_resumes_only_with_the_drude_dynamics_that_wrote_it(
    tmp_path: Path, capsys, first: str, then: str
) -> None:
    setup_run(tmp_path, nve_text(20))
    assert ucmd_openmm(tmp_path, "--drude-dynamics", first) == 0
    (tmp_path / "run.toml").write_text(nve_text(40))
    capsys.readouterr()
    restart = str(tmp_path / "out/checkpoint.ucchk")
    assert ucmd_openmm(tmp_path, "--restart", restart, "--drude-dynamics", then) == 2
    assert f"written with --drude-dynamics {first}" in capsys.readouterr().err


def test_a_relaxation_that_does_not_converge_stops_the_run(tmp_path: Path, capsys) -> None:
    setup_run(tmp_path, RUN.format(steps=100))
    status = ucmd_openmm(
        tmp_path, "--drude-dynamics", "scf", "--drude-scf-tolerance", "1e-9",
        "--drude-scf-max-iterations", "2",
    )  # fmt: skip
    assert status == 1
    err = capsys.readouterr().err
    assert "did not converge within 2 iterations" in err
    assert (tmp_path / "out/checkpoint.emergency.ucchk").is_file()


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("[output]", "[momentum]\nremove_com_every = 10\n\n[output]", "remove_com_every"),
        (LANGEVIN + "\n" + DRUDE, NHC, "with the nose-hoover-chain thermostat"),
        ('[drude]', '[barostat]\nkind = "c-rescale"\npressure_bar = 1.0\ntau_ps = 1.0\n\n[drude]',
         "a barostat"),
        ("friction_per_ps = 20.0", "tau_ps = 0.05", "needs temperature_K and friction_per_ps"),
    ],
)  # fmt: skip
def test_what_the_scf_mode_refuses(
    tmp_path: Path, capsys, old: str, new: str, message: str
) -> None:
    text = RUN.format(steps=10)
    if new == NHC:
        text = text.replace('"langevin-baoab"', '"velocity-verlet"')
    assert old in text
    setup_run(tmp_path, text.replace(old, new))
    assert ucmd_openmm(tmp_path, "--drude-dynamics", "scf") == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "option",
    [("--drude-scf-tolerance", "nan"), ("--drude-scf-tolerance", "0"),
     ("--drude-scf-max-iterations", "0")],
)  # fmt: skip
def test_a_tolerance_that_cannot_converge_is_refused(tmp_path: Path, capsys, option) -> None:
    setup_run(tmp_path, RUN.format(steps=10))
    assert ucmd_openmm(tmp_path, "--drude-dynamics", "scf", *option) == 2
    assert "must be a finite number > 0" in capsys.readouterr().err


def test_without_the_option_langevin_with_drude_particles_is_still_refused(
    tmp_path: Path, capsys
) -> None:
    setup_run(tmp_path, RUN.format(steps=10))
    assert ucmd_openmm(tmp_path) == 2
    assert "this backend runs Drude particles with nose-hoover-chain" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
