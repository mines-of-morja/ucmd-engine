"""The start check knows the energy offset of OpenMM's 32-bit charge storage (UnitcellMD
delegated-2026-12-29 D1, note of 2026-12-31 in ADR 0012).

No test here has a GPU. `kernel_energy` below evaluates what OpenMM's GPU kernels evaluate, term by
term, with NumPy float32 where they store float32: it is the independent side of the prediction,
which `charge_storage.py` takes from OpenMM's Reference platform. The GPU itself is recorded in
validation/start-check-float32/REPORT.md.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import h5py
import numpy as np
import openmm as mm
import pytest
from openmm import unit
from test_drude import (
    CLUSTER,
    PERIODIC,
    RUN,
    displaced,
    package,
    reference,
    setup_run,
    ucmd_openmm,
)

from ucmd_bridge import openmm_backend
from ucmd_bridge.charge_storage import (
    ChargeStorageOffset,
    charge_storage_offset,
    predicts_offset,
)
from ucmd_bridge.constants import COULOMB_KJMOL_NM_E2 as KE
from ucmd_bridge.model import ModelError, build_system
from ucmd_bridge.openmm_backend import conformance
from ucmd_bridge.package import Topology, load

ENERGY_LIMIT, FORCE_LIMIT = 1e-6, 1e-5  # ADR 0010; `ucmd run` writes them into the reference
EC = (2, 3)  # the fixture's two EC molecules


def nonbonded(system: mm.System) -> mm.NonbondedForce:
    return next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))


def kernel_energy(system: mm.System, x: np.ndarray, cell: np.ndarray | None, store) -> np.ndarray:
    """(direct space with exclusions and 1-4 pairs, reciprocal space with self energy) in kJ/mol of
    the NonbondedForce, as the kernels of OpenMM's common GPU platform write it (names in comments)
    with every stored charge or charge product of the type `store` and all else in float64. The
    reciprocal space is the exact Ewald sum, not the mesh."""
    force = nonbonded(system)
    e2 = unit.elementary_charge**2
    n = force.getNumParticles()
    q = np.array(
        [force.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(n)],
        dtype=store,
    )  # baseParticleParams
    exceptions = [force.getExceptionParameters(k) for k in range(force.getNumExceptions())]
    alpha = 0.0 if cell is None else force.getPMEParameters()[0].value_in_unit(unit.nanometer**-1)
    excluded = np.eye(n, dtype=bool)
    direct = 0.0
    for i, j, qq, *_ in exceptions:
        excluded[i, j] = excluded[j, i] = True
        r = math.dist(x[i], x[j])
        product = store(KE * float(store(qq.value_in_unit(e2))))  # exceptionParams
        direct += float(product) / r
        if cell is not None:  # exclusionParams, pmeExclusions.cc
            direct -= float(store(KE * (float(q[i]) * float(q[j])))) * math.erf(alpha * r) / r
    for i, j in zip(*np.nonzero(np.triu(~excluded)), strict=True):  # coulombLennardJones.cc
        d = x[i] - x[j]
        if cell is not None:
            d = d - cell @ np.round(np.linalg.solve(cell, d))  # a cubic cell: symmetric
        r = float(np.linalg.norm(d))
        if cell is None or r < force.getCutoffDistance().value_in_unit(unit.nanometer):
            direct += KE * float(q[i]) * float(q[j]) * math.erfc(alpha * r) / r
    if cell is None:
        return np.array([direct, 0.0])
    # ewaldSelfEnergy: a stored charge times itself in the same type, then float64
    own = -KE * alpha / math.sqrt(math.pi) * float(np.sum((q * q).astype(float)))
    volume = float(np.linalg.det(cell))
    m = np.stack(np.meshgrid(*[np.arange(-14, 15)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    k = 2.0 * math.pi * m[np.any(m != 0, axis=1)] @ np.linalg.inv(cell)
    k2 = (k**2).sum(1)
    structure = np.exp(1j * (k @ x.T)) @ q.astype(float)
    waves = 2.0 * math.pi * KE / volume * np.exp(-k2 / (4 * alpha**2)) / k2 * np.abs(structure) ** 2
    return np.array([direct, own + float(waves.sum())])


def direct_offset(system: mm.System, x: np.ndarray, cell: np.ndarray | None) -> np.ndarray:
    """What the 32-bit storage changes, (direct, reciprocal) kJ/mol, from `kernel_energy`."""
    stored, exact = (kernel_energy(system, x, cell, t) for t in (np.float32, np.float64))
    return stored - exact


# -- the prediction --------------------------------------------------------------------------------


@pytest.mark.parametrize("keep", [(0, 1, 2, 3), EC])
@pytest.mark.parametrize("periodic", [True, False])
def test_the_offset_is_that_of_a_direct_float32_evaluation(
    tmp_path: Path, keep, periodic: bool
) -> None:
    top = load(package(tmp_path, keep, periodic))
    system, _ = build_system(top, PERIODIC if periodic else CLUSTER)
    x = displaced(top)
    expected = direct_offset(system, x, top.cell_nm)
    got = charge_storage_offset(system, x, top.cell_nm)
    # the mesh of PME against the exact sum: 1e-3 of the offset is far below what the check needs
    accuracy = 1e-3 * np.abs(expected).sum()
    assert np.abs(expected).max() > 1e-5  # a real offset, not rounding of the evaluation
    assert got.direct_kjmol == pytest.approx(expected[0], abs=accuracy)
    assert got.reciprocal_kjmol == pytest.approx(expected[1], abs=accuracy)
    assert got.total_kjmol == pytest.approx(expected.sum(), abs=accuracy)


def test_the_offset_leaves_the_system_alone(tmp_path: Path) -> None:
    top = load(package(tmp_path, periodic=True))
    system, _ = build_system(top, PERIODIC)
    before = mm.XmlSerializer.serialize(system)
    charge_storage_offset(system, displaced(top), top.cell_nm)
    assert mm.XmlSerializer.serialize(system) == before


def test_charges_that_float32_holds_exactly_have_no_offset(tmp_path: Path) -> None:
    """q and q² exact, no exceptions: nothing is rounded, so nothing may be predicted."""
    system = mm.System()
    force = mm.NonbondedForce()
    for q in (0.5, -0.5, 0.25, -0.25):
        system.addParticle(1.0)
        force.addParticle(q, 1.0, 0.0)
    system.addForce(force)
    x = np.random.default_rng(2).normal(size=(4, 3))
    assert charge_storage_offset(system, x, None).total_kjmol == 0.0


@pytest.mark.parametrize(
    ("platform", "precision", "expected"),
    [
        *((p, "double", True) for p in ("HIP", "CUDA", "OpenCL")),
        # 32-bit arithmetic as well: its larger deviation is not this offset and is not excused
        *((p, t, False) for p in ("HIP", "CUDA", "OpenCL") for t in ("mixed", "single")),
        # Reference stores float64; CPU computes pairs in 32 bits whatever the precision says
        *((p, "double", False) for p in ("Reference", "CPU")),
    ],
)
def test_the_offset_is_predicted_only_where_it_is_derived(platform, precision, expected) -> None:
    assert predicts_offset(platform, precision) is expected


# -- the check -------------------------------------------------------------------------------------


class Stored32:
    """A GPU context in double precision, as the kernels define it: the Reference platform plus the
    offset of `direct_offset` (never of the code under test), plus `error_kjmol`."""

    def __init__(self, system: mm.System, cell, error_kjmol: float = 0.0) -> None:
        self.system, self.cell, self.error = system, cell, error_kjmol
        self.context = mm.Context(
            system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
        )
        self.setPeriodicBoxVectors = self.context.setPeriodicBoxVectors

    def setPositions(self, x) -> None:
        self.x = np.asarray(x)
        self.context.setPositions(x)

    def getState(self, **what):
        state = self.context.getState(**what)
        added = float(direct_offset(self.system, self.x, self.cell).sum()) + self.error

        class Shifted:
            def getPotentialEnergy(self):
                return state.getPotentialEnergy() + added * unit.kilojoule_per_mole

            def getForces(self, asNumpy: bool):
                return state.getForces(asNumpy=asNumpy)

        return Shifted()


@pytest.fixture
def ec(tmp_path: Path) -> tuple[Path, Topology, float]:
    """Two EC molecules in a box with their reference single point, whose raw deviation on a GPU is
    above the energy limit: (reference directory, topology, energy limit in kJ/mol)."""
    package(tmp_path, EC, periodic=True)
    ref = reference(tmp_path, extended=True)
    top = load(tmp_path / "system.ucsys")
    energy = json.loads((ref / "reference.json").read_text())["energy_kjmol"]
    return ref, top, ENERGY_LIMIT * abs(energy)


def test_the_check_subtracts_the_offset_and_keeps_its_limit(ec) -> None:
    ref, top, limit = ec
    system, _ = build_system(top, PERIODIC)

    def check(error_kjmol: float, predicted: bool = True) -> dict:
        context = Stored32(system, top.cell_nm, error_kjmol)
        return conformance(context, ref, unit, "double", system if predicted else None)

    result = check(0.0)
    offset = float(direct_offset(system, np.load(ref / "positions.npy"), top.cell_nm).sum())
    assert abs(offset) > limit  # refused as it was, as neat DMC was
    with pytest.raises(ModelError, match="conformance check failed"):
        check(0.0, predicted=False)
    # raw deviation, prediction and rest, each on its own
    assert result["conformance_energy_relative"] == pytest.approx(
        abs(offset) / limit * ENERGY_LIMIT, rel=1e-3
    )
    assert result["conformance_energy_offset_kjmol"] == pytest.approx(offset, rel=1e-3)
    assert result["conformance_energy_rest_relative"] < 1e-2 * ENERGY_LIMIT
    # a real error on top: the limit is where it was, on both sides
    for sign in (1.0, -1.0):
        assert check(sign * 0.95 * limit)["conformance_energy_rest_relative"] < ENERGY_LIMIT
        with pytest.raises(ModelError, match="conformance check failed") as refused:
            check(sign * 1.05 * limit)
        assert "predicted" in str(refused.value) and "rest" in str(refused.value)


def _first_ec_atom_with_a_drude_particle(doc: dict) -> dict:
    return next(a for a in doc["molecule_types"]["EC"]["atoms"] if "drude" in a)


def wrong_charge(doc: dict, factor: float) -> None:
    """The permanent charge of one atom; its neighbour keeps the molecule neutral."""
    a, b = doc["molecule_types"]["EC"]["atoms"][:2]
    change = a["charge_e"] * factor
    a["charge_e"] += change
    b["charge_e"] -= change


def wrong_drude_charge(doc: dict, factor: float) -> None:
    _first_ec_atom_with_a_drude_particle(doc)["drude"]["charge_e"] *= 1.0 + factor


def wrong_spring(doc: dict, factor: float) -> None:
    _first_ec_atom_with_a_drude_particle(doc)["drude"]["k_kjmol_nm2"] *= 1.0 + factor


def wrong_epsilon(doc: dict, factor: float) -> None:
    kind = doc["molecule_types"]["EC"]["atoms"][0]["type"]
    doc["forcefield"]["atom_types"][kind]["epsilon_kjmol"] *= 1.0 + factor


@pytest.mark.parametrize("wrong", [wrong_charge, wrong_drude_charge, wrong_spring, wrong_epsilon])
def test_a_wrong_parameter_is_still_caught(ec, tmp_path: Path, wrong) -> None:
    """The backend runs another parameter than the engine evaluated. The prediction then comes from
    the wrong package too, and must not hide it: refused as soon as the parameter alone moves the
    energy by the limit, accepted at half of it (nothing here is a wider or a narrower check)."""
    ref, _, limit = ec
    x = np.load(ref / "positions.npy")

    def built(factor: float) -> tuple[Topology, mm.System]:
        out = tmp_path / f"wrong-{factor!r}"
        wrong_top = load(package(out, EC, True, lambda doc: wrong(doc, factor)))
        return wrong_top, build_system(wrong_top, PERIODIC)[0]

    def energy(system: mm.System) -> float:
        c = mm.Context(
            system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
        )
        c.setPositions(x)
        return c.getState(getEnergy=True).getPotentialEnergy()._value

    # the relative parameter error that changes the energy by exactly the limit
    probe = 1e-4
    slope = (energy(built(probe)[1]) - energy(built(-probe)[1])) / (2 * probe)
    at_limit = limit / slope
    assert abs(at_limit) < 0.01  # a small error, not another molecule

    def check(factor: float) -> dict:
        wrong_top, system = built(factor)
        return conformance(Stored32(system, wrong_top.cell_nm), ref, unit, "double", system)

    check(0.5 * at_limit)
    for factor in (1.1 * at_limit, -1.1 * at_limit, 10 * at_limit):
        with pytest.raises(ModelError, match="conformance check failed"):
            check(factor)


def test_the_forces_keep_their_own_limit(ec) -> None:
    """The prediction is an energy. A force error is refused whatever the energy says."""
    ref, top, _ = ec
    system, _ = build_system(top, PERIODIC)
    f = np.load(ref / "forces.npy")
    f[0, 0] += 1.5 * FORCE_LIMIT * np.abs(f).max()
    np.save(ref / "forces.npy", f)
    with pytest.raises(ModelError, match="conformance check failed"):
        conformance(Stored32(system, top.cell_nm), ref, unit, "double", system)


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_a_prediction_that_is_not_a_number_fails_the_check(ec, monkeypatch, value) -> None:
    ref, top, _ = ec
    system, _ = build_system(top, PERIODIC)
    monkeypatch.setattr(
        openmm_backend, "charge_storage_offset", lambda *_: ChargeStorageOffset(value, 0.0)
    )
    with pytest.raises(ModelError, match="conformance check failed"):
        conformance(Stored32(system, top.cell_nm), ref, unit, "double", system)


# -- the run ---------------------------------------------------------------------------------------

LINE = re.compile(
    r"conformance with test: energy (?P<judged>\S+), forces \S+ \(relative\); energy deviation "
    r"(?P<raw>\S+) kJ/mol, predicted from the 32-bit charge storage (?P<offset>\S+), "
    r"rest (?P<rest>\S+) \(the relative energy is the rest's\)$",
    re.MULTILINE,
)


@pytest.mark.parametrize("error", [0.0, 1.05])
def test_a_run_prints_and_records_the_three_numbers(
    tmp_path: Path, monkeypatch, capsys, error: float
) -> None:
    """The Reference platform in place of a GPU: `predicts_offset` says yes, and the reference
    energy is lowered by the offset, so that the platform deviates as a GPU would."""
    setup_run(tmp_path, RUN.format(steps=20))
    top = load(tmp_path / "system.ucsys")
    system, _ = build_system(top, PERIODIC)
    ref = reference(tmp_path, extended=True)
    path = ref / "reference.json"
    doc = json.loads(path.read_text())
    offset = float(direct_offset(system, np.load(ref / "positions.npy"), top.cell_nm).sum())
    raw = offset + error * ENERGY_LIMIT * abs(doc["energy_kjmol"])
    path.write_text(json.dumps({**doc, "energy_kjmol": doc["energy_kjmol"] - raw}))
    monkeypatch.setattr(openmm_backend, "predicts_offset", lambda *_: True)
    status = ucmd_openmm(tmp_path, "--reference", str(ref), platform="Reference")
    err = capsys.readouterr().err
    if error:
        assert status == 2 and "conformance check failed" in err
        assert not (tmp_path / "out").exists()
        return
    assert status == 0
    line = LINE.search(err)
    assert line is not None, err
    assert float(line["raw"]) == pytest.approx(raw, abs=2e-6)
    assert float(line["offset"]) == pytest.approx(offset, abs=2e-6)
    assert float(line["rest"]) == pytest.approx(0.0, abs=2e-6)
    with h5py.File(tmp_path / "out/trajectory.h5") as f:
        attrs = dict(f["parameters/ucmd/backend"].attrs)
    assert float(attrs["energy_kjmol"]) - float(attrs["reference_energy_kjmol"]) == pytest.approx(
        raw, abs=1e-9
    )
    assert float(attrs["conformance_energy_offset_kjmol"]) == pytest.approx(offset, rel=1e-3)
    assert float(attrs["conformance_energy_rest_kjmol"]) == pytest.approx(0.0, abs=1e-6)
    assert line["judged"] == f"{float(attrs['conformance_energy_rest_relative']):.1e}"


@pytest.mark.parametrize("platform", ["Reference", "CPU"])
def test_the_cpu_platforms_are_checked_as_before(
    tmp_path: Path, monkeypatch, capsys, platform: str
) -> None:
    """No prediction is made, printed or recorded. The CPU platform's 32-bit pair forces miss the
    energy limit on this box (5e-6 on an AVX2 machine) and may be refused, as before."""

    def never(*_):
        raise AssertionError("no prediction on this platform")

    monkeypatch.setattr(openmm_backend, "charge_storage_offset", never)
    setup_run(tmp_path, RUN.format(steps=20))
    ref = reference(tmp_path, extended=True)
    status = ucmd_openmm(tmp_path, "--reference", str(ref), platform=platform)
    err = capsys.readouterr().err
    assert "predicted" not in err
    if platform == "CPU" and status == 2:
        assert "conformance check failed" in err
        return
    assert status == 0
    line = next(x for x in err.splitlines() if "conformance with" in x)
    assert re.fullmatch(r"  conformance with test: energy \S+, forces \S+ \(relative\)", line)
    with h5py.File(tmp_path / "out/trajectory.h5") as f:
        attrs = dict(f["parameters/ucmd/backend"].attrs)
    assert "conformance_energy_relative" in attrs
    assert not [k for k in attrs if "offset" in k or "rest" in k]
