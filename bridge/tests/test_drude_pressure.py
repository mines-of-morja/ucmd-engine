"""POL-D3p: NPT and the pressure tensor with Drude particles (spec 0.2.0, units.md §4).

- The tensor of a Drude package is the atomic one of the extended system (all particles), from the
  strain probe of pressure.py. It is checked component by component against the exact virial of
  the forces (cluster, W = Σ r_i ⊗ F_i), against the Rust engine's analytic virial (PME, K_LJ, LJ
  tail; tests/data/drude_engine_virial.json), and its trace against OpenMM's own atomic and
  molecular pressures (MonteCarloBarostat.computeCurrentPressure, a numerical dE/dV).
- NPT: OpenMM's MonteCarloBarostat scales molecules as rigid bodies; a Drude particle is in the
  molecule of its core, so a barostat move never changes a core–Drude vector.
- Packages without Drude particles: the systems and tensors are those of `main` before this task
  (fingerprints recorded at b3ad7b4 with OpenMM 8.6.1).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import openmm as mm
import pytest
from openmm import unit
from test_drude import FIXTURE, RUN, package, reference
from test_pressure_tensor import CUBIC, SETTINGS, TRICLINIC, dimer_package

from ucmd_bridge.drude import (
    barostat_scales_particles,
    excluded_particle_pairs,
    particle_parameters,
    particles_of_atoms,
    relax_drudes,
    split_drude_pairs,
    start_positions,
)
from ucmd_bridge.model import NonbondedSettings, _mix, build_system, tail_virial_v
from ucmd_bridge.openmm_backend import main
from ucmd_bridge.package import load
from ucmd_bridge.pressure import BAR_PER_KJMOL_NM3, TensorDiagnostics, TensorProbe

DATA = Path(__file__).parent / "data"
REFERENCE = mm.Platform.getPlatformByName("Reference")
PME = NonbondedSettings(cutoff_nm=1.2, coulomb="pme", dispersion_correction=True)
CLUSTER = NonbondedSettings(cutoff_nm=None)
TOLERANCE_BAR = 0.1  # as the plain model's tensor tests (test_pressure_tensor.py)


def displaced(top, sigma_nm: float = 0.003, seed: int = 11) -> np.ndarray:
    x = start_positions(top, top.positions_nm)
    return x + np.random.default_rng(seed).normal(scale=sigma_nm, size=x.shape)


def velocities(masses: np.ndarray, seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(len(masses), 3)) * np.sqrt(2.5 / masses)[:, None]


def probe_of(top, settings: NonbondedSettings) -> TensorProbe:
    system, _ = build_system(top, settings, for_virial=True)
    return TensorProbe(system, REFERENCE, {}, tail_virial_v(top, settings))


def openmm_pressure(top, settings, x, v, cell, rigid: bool) -> float:
    """OpenMM's own pressure of the probe system (continuous energy, no LRC): atomic
    (scaleMoleculesAsRigid false) or molecular (true), numerical dE/dV plus kinetic part."""
    system, _ = build_system(top, settings, for_virial=True)
    barostat = mm.MonteCarloBarostat(1.0, 300.0, 0)
    barostat.setScaleMoleculesAsRigid(rigid)
    system.addForce(barostat)
    ctx = mm.Context(system, mm.VerletIntegrator(1e-9), REFERENCE)
    ctx.setPeriodicBoxVectors(*(mm.Vec3(*row) for row in cell))
    ctx.setPositions(x)
    ctx.setVelocities(v)
    ctx.getState(getEnergy=True)
    p = barostat.computeCurrentPressure(ctx)
    return float(p.value_in_unit(unit.bar) if hasattr(p, "unit") else p)


def thole_cutoff(value: float):
    def edit(doc: dict) -> None:
        doc["forcefield"]["drude"]["thole_cutoff_nm"] = value

    return edit


# -- packages without Drude particles: unchanged --

RECORDED_WITH = "8.6.1"  # the OpenMM version of the XML fingerprints
FINGERPRINT = {
    "cubic": {
        "xml": ("7248a173d6f597bab96f0b63d63b706430fb4fa26901cb829a0f710020c48a25",
                "ffc28ff195faa75e235e4c479c51c18d3547db15fdea8e67f80810713d778fd5"),
        "tail": -219.41240873197057,
        "tensor": [[-1147.3671958118173, 148.39894606712906, -697.7754559676516],
                   [148.3989460671291, -618.7943860838377, -543.7441317935544],
                   [-697.7754559676516, -543.7441317935544, -212.1020065031556]],
    },
    "triclinic": {
        "xml": ("59077fcdd8a7f29ac1af0127207469d83119035aa5a03e0c6da39bbc9fdc5264",
                "3f4f84f71cf7244893144ba78163f5842318917b95badfd1d81f51dc9aab1b89"),
        "tail": -219.41240873197057,
        "tensor": [[-1273.6315216390824, 162.64316204123034, -771.5247630369474],
                   [162.64316204123034, -690.1771205581422, -605.3927801930352],
                   [-771.5247630369474, -605.3927801930352, -240.82731341165038]],
    },
    "charged": {
        "xml": ("7320f4c2c4740bab80e69f85ec7baff347e0d7b882eb6981f8ee25ee0bc8b21c",
                "aad57dc5757b6cc9dd604b94fe08e74199c42d537e18c388978e6638ea45ee14"),
        "tail": -219.41240873197057,
        "tensor": [[-1150.4502457439735, 150.4203861305614, -698.5528470363961],
                   [150.42038613056144, -609.1524026746995, -536.3077547757189],
                   [-698.5528470363961, -536.3077547757189, -213.14319840332877]],
    },
}  # fmt: skip
# the model system of the Drude fixture (PERIODIC of test_drude.py) at b3ad7b4
DRUDE_MODEL_XML = "931c7550dd1f157ddab575f0e2acd05cad9dbc534e19c8d1d4e9858d4516c800"


def sha(system: mm.System) -> str:
    return hashlib.sha256(mm.XmlSerializer.serialize(system).encode()).hexdigest()


@pytest.mark.parametrize("case", ["cubic", "triclinic", "charged"])
def test_packages_without_drude_particles_are_unchanged(tmp_path: Path, case: str) -> None:
    cell = TRICLINIC if case == "triclinic" else CUBIC
    pkg = dimer_package(tmp_path, cell)
    if case == "charged":  # PME with something in it
        doc = json.loads((pkg / "system.json").read_text())
        for atom, q in zip(doc["molecule_types"]["D2"]["atoms"], (0.4, -0.4), strict=True):
            atom["charge_e"] = q
        (pkg / "system.json").write_text(json.dumps(doc))
    top = load(pkg)
    want = FINGERPRINT[case]
    if mm.__version__ == RECORDED_WITH:  # the XML text depends on OpenMM's serializer
        for for_virial, digest in zip((False, True), want["xml"], strict=True):
            assert sha(build_system(top, SETTINGS, for_virial=for_virial)[0]) == digest
    assert tail_virial_v(top, SETTINGS) == want["tail"]
    probe = probe_of(top, SETTINGS)
    got = probe.tensor(top.positions_nm, top.velocities_nm_ps, cell)
    # The XML above is the identity of the model; the tensor values carry the rounding of the
    # machine's FFT and sums, divided by the strain 10⁻³: the CI runner differed from the
    # workstation by 1.9·10⁻¹² relative (charged case, same OpenMM 8.6.1, 2026-12-12).
    np.testing.assert_allclose(got, want["tensor"], rtol=1e-10, atol=0)


def test_the_drude_model_system_is_unchanged() -> None:
    """Only the probe system of a Drude package changes (the shifted Thole kernel)."""
    if mm.__version__ != RECORDED_WITH:
        pytest.skip(f"XML fingerprint recorded with OpenMM {RECORDED_WITH}")
    top = load(FIXTURE)
    settings = NonbondedSettings(cutoff_nm=1.4, dispersion_correction=True, coulomb="pme")
    assert sha(build_system(top, settings)[0]) == DRUDE_MODEL_XML


# -- the tensor of a Drude package --


def thole_pair_at_its_cutoff(top, x: np.ndarray) -> float:
    """A Thole cutoff just beyond the distance of a strongly coupled Drude pair that the pair
    kernel counts, so that the ±10⁻³ strains move that pair across it."""
    params = particle_parameters(top)
    excluded = {frozenset(p) for p in excluded_particle_pairs(top, particles_of_atoms(top))}
    best, rt = 0.0, None
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            r = float(np.linalg.norm(x[i] - x[j]))
            coupling = abs(params[i, 0] * params[j, 0])
            if 0.3 < r < 0.5 and frozenset((i, j)) not in excluded and coupling > best:
                best, rt = coupling, r
    assert rt is not None
    return rt * (1.0 + 2e-4)


@pytest.mark.parametrize("at_pair", [False, True], ids=["thole-1.2nm", "thole-at-a-pair"])
def test_each_component_is_the_virial_of_the_forces_in_a_cluster(tmp_path: Path, at_pair) -> None:
    """Without periodicity W = Σ_i r_i ⊗ F_i exactly (translation and rotation invariance), with
    F from OpenMM: every Drude term (springs, Coulomb of cores and Drude particles, Thole of all
    pairs and of the excluded ones, Tang–Toennies), LJ with K_LJ. With the Thole cutoff just
    beyond a pair, the strains move it across: the unshifted kernel would jump there."""
    x = displaced(load(package(tmp_path / "a")))
    rt = thole_pair_at_its_cutoff(load(tmp_path / "a/system.ucsys"), x) if at_pair else 1.2
    top = load(package(tmp_path / "b", edit=thole_cutoff(rt)))
    cell = np.eye(3) * 3.0  # only the volume of P; the cluster's energy ignores the cell
    probe = probe_of(top, CLUSTER)
    w = probe.virial(x, cell)
    ctx = probe.context
    ctx.setPositions(x)
    f = np.asarray(ctx.getState(getForces=True).getForces(asNumpy=True)._value)
    exact = x.T @ f
    print(f"rt {rt:.5f}: max |W| {np.abs(exact).max():.1f}, max |ΔW| {np.abs(w - exact).max():.2e}")
    assert np.abs(exact).max() > 100.0
    plain, _ = build_system(top, CLUSTER)
    jumps = np.abs(TensorProbe(plain, REFERENCE, {}).virial(x, cell) - exact).max()
    print(f"unshifted: max |ΔW| {jumps:.2e}")
    if not at_pair:
        np.testing.assert_allclose(w, exact, rtol=0, atol=1e-5 * np.abs(exact).max())
    else:  # the jump of that pair, u(rt)/2ε, dominates the unshifted differences; shifted,
        # only the kink (force at rt times the strained distance) is left
        assert jumps > 10 * np.abs(w - exact).max()


def test_the_probe_system_has_the_forces_of_the_drude_model(tmp_path: Path) -> None:
    top = load(package(tmp_path, periodic=True, edit=thole_cutoff(0.35)))
    x = displaced(top)
    out = []
    for for_virial in (False, True):
        system, _ = build_system(top, PME, for_virial=for_virial)
        ctx = mm.Context(system, mm.VerletIntegrator(0.001), REFERENCE)
        ctx.setPositions(x)
        out.append(np.asarray(ctx.getState(getForces=True).getForces(asNumpy=True)._value))
    np.testing.assert_allclose(out[1], out[0], rtol=0, atol=1e-9 * np.abs(out[0]).max())


@pytest.mark.parametrize("tail", [True, False], ids=["tail", "no-tail"])
def test_the_tensor_is_the_engines_virial(tail: bool) -> None:
    """Component by component against the Rust engine's analytic virial of the same package and
    positions (PME, cutoff 1.2 nm, K_LJ of EC–EC and EC–PF₆⁻, all Drude terms)."""
    ref = json.loads((DATA / "drude_engine_virial.json").read_text())
    case = ref["cases"][f"tail_{'true' if tail else 'false'}"]
    top = load(FIXTURE)
    settings = NonbondedSettings(**case["settings"])
    x = np.array(ref["positions_nm"])
    cell = np.asarray(top.cell_nm)
    w = probe_of(top, settings).virial(x, cell)
    want = np.array(case["virial_kjmol"])
    to_bar = BAR_PER_KJMOL_NM3 / abs(np.linalg.det(cell))
    print(f"max |W| {np.abs(want).max():.1f} kJ/mol, max |ΔW| {np.abs(w - want).max():.2e} kJ/mol "
          f"= {np.abs(w - want).max() * to_bar:.2e} bar")  # fmt: skip
    np.testing.assert_allclose(w * to_bar, want * to_bar, rtol=0, atol=TOLERANCE_BAR)


def test_the_tail_with_drude_particles_and_k_lj_is_the_atom_pair_sum() -> None:
    """(16π/3) Σ_ij ε_ij,eff σ_ij³ (2x⁹/3 − x³) over all ordered atom pairs (spec §5.5: the
    correction uses K_LJ ε); Drude particles have no LJ."""
    top = load(FIXTURE)
    assert top.drude is not None and top.species_scale is not None
    n, rc = top.n_atoms, PME.cutoff_nm
    k = top.species_scale
    total = 0.0
    for i in range(n):
        for j in range(n):
            sigma, epsilon = _mix(top, i, j)
            epsilon *= k.k[k.group[i], k.group[j]]
            x3 = (sigma / rc) ** 3
            total += epsilon * sigma**3 * (2.0 * x3**3 / 3.0 - x3)
    assert tail_virial_v(top, PME) == pytest.approx(16.0 * math.pi / 3.0 * total, rel=1e-12)
    unscaled = dataclasses.replace(top, species_scale=None)
    assert tail_virial_v(unscaled, PME) != pytest.approx(tail_virial_v(top, PME), rel=1e-3)


def test_the_trace_is_openmms_atomic_pressure() -> None:
    """tr(P)/3 of the strain probe against MonteCarloBarostat.computeCurrentPressure with atomic
    scaling (every particle, Drude particles included), PME."""
    top = load(FIXTURE)
    settings = NonbondedSettings(cutoff_nm=1.2, coulomb="pme")
    x = displaced(top)
    probe = probe_of(top, settings)
    v = velocities(probe.masses)
    cell = np.asarray(top.cell_nm)
    got = float(np.trace(probe.tensor(x, v, cell))) / 3.0
    want = openmm_pressure(top, settings, x, v, cell, rigid=False)
    print(f"atomic: probe {got:.4f} bar, OpenMM {want:.4f} bar")
    assert got == pytest.approx(want, abs=TOLERANCE_BAR)


def molecular_pressure(probe, x, v, cell, groups, weights) -> float:
    """tr(P_mol)/3 in bar (units.md §4) with group centres weighted by `weights`: the masses (the
    spec's centre of mass) or ones (the geometric centre)."""
    w = probe.virial(x, cell)
    ctx = probe.context
    ctx.setPeriodicBoxVectors(*(mm.Vec3(*row) for row in cell))
    ctx.setPositions(x)
    f = np.asarray(ctx.getState(getForces=True).getForces(asNumpy=True)._value)
    m = probe.masses
    total = np.bincount(groups, weights=weights)
    centre = np.stack([np.bincount(groups, weights=weights * x[:, k]) for k in range(3)], 1)
    w_mol = w - (x - (centre / total[:, None])[groups]).T @ f
    p = np.stack([np.bincount(groups, weights=m * v[:, k]) for k in range(3)], 1)
    k_mol = p.T @ (p / np.bincount(groups, weights=m)[:, None])
    return float(np.trace(k_mol + w_mol)) / 3.0 / abs(np.linalg.det(cell)) * BAR_PER_KJMOL_NM3


def test_the_molecular_trace_is_openmms_molecular_pressure(tmp_path: Path) -> None:
    """OpenMM's molecular pressure (molecules scaled about their centres) against the probe's
    virial with the bridge's molecular groups, a Drude particle in its atom's group (units.md §4,
    TensorDiagnostics). OpenMM scales molecules about their geometric centres, Drude particles
    counted like atoms; the spec's molecular pressure uses centres of mass. The two agree in
    the mean, not on one configuration: the bridge's pressure_molecular_bar is OpenMM's."""
    top = load(FIXTURE)
    settings = NonbondedSettings(cutoff_nm=1.2, coulomb="pme")
    x = displaced(top)
    probe = probe_of(top, settings)
    v = velocities(probe.masses)
    cell = np.asarray(top.cell_nm)
    diagnostics = TensorDiagnostics(tmp_path / "d.tsv", top, append=False)
    diagnostics.close()
    groups = diagnostics.groups
    assert len(groups) == len(x) and groups.max() + 1 == 4
    geometric = molecular_pressure(probe, x, v, cell, groups, np.ones(len(x)))
    com = molecular_pressure(probe, x, v, cell, groups, probe.masses)
    _, extra = probe.with_diagnostics(x, v, cell, groups)
    want = openmm_pressure(top, settings, x, v, cell, rigid=True)
    atomic = openmm_pressure(top, settings, x, v, cell, rigid=False)
    print(f"molecular: probe {geometric:.4f} bar (geometric centres), {com:.4f} bar (centres of "
          f"mass), OpenMM {want:.4f} bar; atomic {atomic:.1f} bar")  # fmt: skip
    assert geometric == pytest.approx(want, abs=TOLERANCE_BAR)
    assert float(np.trace(extra["molecular_sym"])) / 3.0 == pytest.approx(com, abs=1e-9)
    assert abs(com - want) > 1.0 and abs(want - atomic) > 10.0  # three different numbers


# -- NPT --


def test_every_drude_particle_is_in_its_cores_molecule() -> None:
    top = load(FIXTURE)
    system, _ = build_system(top, PME)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), REFERENCE)
    molecules = ctx.getMolecules()
    assert len(molecules) == 4  # Li+, PF6-, EC, EC: each with its Drude particles
    assert split_drude_pairs(top, molecules) == []
    # a library that left the Drude particles alone would be caught
    n = top.n_atoms
    alone = [[i for i in m if i < n] for m in molecules]
    alone += [[n + k] for k in range(len(top.drude.atom))]
    assert split_drude_pairs(top, alone) == [int(i) for i in top.drude.atom]


def test_a_barostat_that_scales_every_particle_is_caught() -> None:
    """OpenMM ≥ 8.6 can scale every particle (scaleMoleculesAsRigid false), core–Drude vectors
    included; the bridge refuses that barostat for Drude packages (issue #75). The default and
    older OpenMM move molecules rigidly."""
    barostat = mm.MonteCarloBarostat(1.0, 300.0, 10)
    assert not barostat_scales_particles(barostat)
    if not hasattr(barostat, "setScaleMoleculesAsRigid"):
        pytest.skip(f"OpenMM {mm.__version__} has no scaleMoleculesAsRigid")
    barostat.setScaleMoleculesAsRigid(False)
    assert barostat_scales_particles(barostat)


def barostat_moves(top, integrator, frequency: int):
    """Positions before and after 20 steps of `integrator` (time step 10⁻⁹ ps, at rest: the
    dynamics frozen) with a MonteCarloBarostat far from the box's pressure, and the volume."""
    system, _ = build_system(top, PME)
    barostat = mm.MonteCarloBarostat(5000.0, 300.0, frequency)
    barostat.setRandomNumberSeed(3)
    system.addForce(barostat)
    ctx = mm.Context(system, integrator, REFERENCE)
    cell = np.asarray(top.cell_nm)
    ctx.setPeriodicBoxVectors(*(mm.Vec3(*row) for row in cell))
    x0 = relax_drudes(system, top, start_positions(top, top.positions_nm), "Reference", cell)
    ctx.setPositions(x0)
    ctx.setVelocitiesToTemperature(0.0)
    integrator.step(20)
    state = ctx.getState(getPositions=True, enforcePeriodicBox=False)
    x = np.asarray(state.getPositions(asNumpy=True)._value)
    volume = abs(np.linalg.det(np.asarray(state.getPeriodicBoxVectors(asNumpy=True)._value)))
    return x0, x, volume, ctx.getMolecules()


def test_a_barostat_move_keeps_every_core_drude_vector() -> None:
    """Accepted MonteCarloBarostat moves: the volume shrinks, every molecule moves rigidly, so
    every core–Drude vector stays (to rounding)."""
    top = load(FIXTURE)
    n = top.n_atoms
    x0, x, volume, molecules = barostat_moves(top, mm.VerletIntegrator(1e-9), 1)
    assert volume < 0.99 * abs(np.linalg.det(top.cell_nm))  # moves were accepted
    assert np.abs(x - x0).max() > 0.01  # the centres moved
    d0 = x0[n:] - x0[top.drude.atom]
    np.testing.assert_allclose(x[n:] - x[top.drude.atom], d0, rtol=0, atol=1e-12)
    for members in molecules:
        m = list(members)
        np.testing.assert_allclose(x[m] - x[m[0]], x0[m] - x0[m[0]], rtol=0, atol=1e-12)


def test_the_barostat_acts_with_the_drude_integrator() -> None:
    """The same with OpenMM's DrudeNoseHooverIntegrator, which the bridge's Drude runs use: the
    barostat is applied, and the core–Drude vectors change no more than with the barostat off
    (that integrator moves them by ~10⁻⁸ nm even in this frozen setting)."""
    top = load(FIXTURE)
    n = top.n_atoms
    moved = []
    for frequency in (0, 1):
        integrator = mm.DrudeNoseHooverIntegrator(300.0, 10.0, 1.0, 20.0, 1e-9, 3)
        integrator.setMaxDrudeDistance(0.0)
        x0, x, volume, _ = barostat_moves(top, integrator, frequency)
        d0 = x0[n:] - x0[top.drude.atom]
        moved.append(np.abs(x[n:] - x[top.drude.atom] - d0).max())
        if frequency:
            assert volume < 0.99 * abs(np.linalg.det(top.cell_nm))
    print(f"core–Drude vectors changed by {moved[0]:.1e} nm (no barostat), {moved[1]:.1e} nm")
    assert moved[1] < 1e-7 and moved[1] < 2.0 * moved[0]


NPT = '[barostat]\nkind = "c-rescale"\npressure_bar = 1.0\ntau_ps = 1.0\n' \
      'compressibility_per_bar = 4.5e-5\nevery = 5\n'  # fmt: skip


def test_an_npt_run_with_drude_particles_writes_the_tensor(tmp_path: Path, capsys) -> None:
    """`ucmd-openmm run` of the Drude fixture with a barostat and the pressure tensor: the volume
    moves, the Drude particles stay cold and near their cores, pressure_bar is the tensor's
    trace / 3, and the run log says how the barostat treats the pairs."""
    text = RUN.format(steps=200).replace("[[providers]]", NPT + "\n[[providers]]")
    thermo = "every = 10\npressure_tensor = true\npressure_molecular = true\n"
    text = text.replace("every = 10\n", thermo, 1)
    text = text.replace("cutoff_nm = 1.4", "cutoff_nm = 1.2")
    shutil.copytree(FIXTURE, tmp_path / "system.ucsys")
    (tmp_path / "run.toml").write_text(text)
    ref = reference(tmp_path, extended=True, settings=PME)
    status = main(["run", str(tmp_path / "run.toml"), "--platform", "Reference", "--reference",
                   str(ref), "--pressure-every", "10"])  # fmt: skip
    assert status == 0, capsys.readouterr().err
    with (tmp_path / "out/thermo.tsv").open() as fh:
        names = fh.readline().lstrip("# ").strip().split("\t")
        rows = np.loadtxt(fh, ndmin=2)
    col = {name: rows[:, k] for k, name in enumerate(names)}
    trace = (col["pressure_xx_bar"] + col["pressure_yy_bar"] + col["pressure_zz_bar"]) / 3.0
    np.testing.assert_allclose(col["pressure_bar"], trace, rtol=1e-9)  # %.10g columns
    assert np.all(np.isfinite(col["pressure_molecular_bar"]))
    assert np.ptp(col["volume_nm3"]) > 0.0
    assert col["drude_temperature_K"].max() < 3.0
    assert col["drude_max_distance_nm"].max() < 0.03
    import h5py

    with h5py.File(tmp_path / "out/trajectory.h5") as f:
        barostat = dict(f["parameters/ucmd/backend"].attrs)["barostat"]
    assert "core–Drude vectors are not scaled" in barostat
