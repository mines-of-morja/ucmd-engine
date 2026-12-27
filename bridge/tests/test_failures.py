"""What the backend refuses, and what it leaves behind when a run fails or is stopped.

ucmd-engine#11 (signals), #14 (emergency checkpoint), #15 (slabs), #16 (Ewald settings), #17
(centre-of-mass motion), #18 (NaN in the conformance check) and #25 (thermo columns). The runs
call `run()` in this process on two water molecules, without the `ucmd` binary.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
from pathlib import Path

import numpy as np
import pytest

from ucmd_bridge import openmm_backend, outputs
from ucmd_bridge.model import ModelError, NonbondedSettings, pme_parameters
from ucmd_bridge.openmm_backend import SAME_REQUEST_S, Stop, conformance, read_checkpoint, run
from ucmd_bridge.outputs import ThermoWriter
from ucmd_bridge.package import load

SPEC = Path(os.environ.get("UCMD_SPEC_DIR", Path(__file__).resolve().parents[3] / "spec"))
needs_fixtures = pytest.mark.skipif(
    not (SPEC / "fixtures").is_dir(), reason="needs the spec fixtures"
)

RUN = """\
spec_version = "0.1.0"
system = "system.ucsys"

[run]
integrator = "velocity-verlet"
timestep_fs = 0.5
steps = {steps}
seed = 1

[thermostat]
kind = "nose-hoover-chain"
temperature_K = 300.0
tau_ps = 0.05

[[providers]]
kind = "force-field"
coulomb = "direct"

[output]
directory = "out"

[output.thermo]
file = "thermo.tsv"
every = 5
"""
CHECKPOINT = '\n[output.checkpoint]\nfile = "checkpoint.ucchk"\nevery = 10\n'
TRAJECTORY = '\n[output.trajectory]\nfile = "trajectory.h5"\nevery = 30\nvelocities = true\n'


@pytest.fixture(autouse=True)
def restore_signal_handlers():
    """`Stop` installs its handlers for the life of a process, here the test runner's."""
    before = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    yield
    for s, handler in before.items():
        signal.signal(s, handler)


def water(tmp: Path, text: str, velocities: np.ndarray | None = None) -> argparse.Namespace:
    package = tmp / "system.ucsys"
    if not package.is_dir():
        shutil.copytree(SPEC / "fixtures/valid/water-2", package)
    if velocities is not None:
        np.save(package / "velocities.npy", velocities)
    path = tmp / "run.toml"
    path.write_text(text)
    return argparse.Namespace(
        run_toml=str(path), reference=None, no_conformance=True, platform="Reference",
        precision="double", device=None, restart=None, force=False, pressure_every=0,
    )  # fmt: skip


def at_step(monkeypatch: pytest.MonkeyPatch, step: int, action) -> None:
    """Call `action` when the thermo row of `step` is due."""
    write = ThermoWriter.write

    def patched(self, row: dict) -> None:
        if row["step"] == step:
            action()
        write(self, row)

    monkeypatch.setattr(outputs.ThermoWriter, "write", patched)


def fail() -> None:
    raise RuntimeError("Particle coordinate is NaN")


@needs_fixtures
@pytest.mark.parametrize(
    ("tables", "file", "step"),
    [
        (CHECKPOINT, "checkpoint.emergency.ucchk", 90),
        (CHECKPOINT + TRAJECTORY, "checkpoint.emergency.ucchk", 90),
        (TRAJECTORY, "emergency.ucchk", 90),
        ("", "emergency.ucchk", 0),
    ],
)
def test_a_failed_run_leaves_its_last_kept_state(
    tmp_path: Path, monkeypatch, capsys, tables: str, file: str, step: int
) -> None:
    """The newest of the checkpoints and trajectory frames, in every combination of outputs."""
    args = water(tmp_path, RUN.format(steps=200) + tables)
    at_step(monkeypatch, 95, fail)
    assert run(args) == 1
    meta, _blob = read_checkpoint(tmp_path / "out" / file)
    assert meta["step"] == step
    message = capsys.readouterr().err
    assert f"the state of step {step} is in" in message and file in message


@needs_fixtures
def test_a_stopped_run_without_a_checkpoint_table_keeps_its_state(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    args = water(tmp_path, RUN.format(steps=200))
    at_step(monkeypatch, 95, lambda: os.kill(os.getpid(), signal.SIGTERM))
    assert run(args) == 128 + signal.SIGTERM
    stopped = tmp_path / "out/emergency.ucchk"
    assert read_checkpoint(stopped)[0]["step"] == 95
    assert "emergency.ucchk" in capsys.readouterr().err

    rows = (tmp_path / "out/thermo.tsv").read_text()
    args.restart = str(stopped)
    monkeypatch.undo()
    assert run(args) == 0
    assert (tmp_path / "out/thermo.tsv").read_text().startswith(rows)


def test_signals_in_a_row_are_one_request(monkeypatch) -> None:
    """`timeout` sends SIGTERM to its child and then to the process group."""
    now = [100.0]
    monkeypatch.setattr(openmm_backend.time, "monotonic", lambda: now[0])
    stop = Stop()
    signal.raise_signal(signal.SIGTERM)
    now[0] += 0.5 * SAME_REQUEST_S
    signal.raise_signal(signal.SIGTERM)
    assert stop.signal == signal.SIGTERM
    now[0] += SAME_REQUEST_S
    with pytest.raises(SystemExit) as end:
        signal.raise_signal(signal.SIGINT)
    assert end.value.code == 128 + signal.SIGINT


@needs_fixtures
def test_package_velocities_lose_their_centre_of_mass_motion(tmp_path: Path) -> None:
    """The run counts N_dof without the centre of mass, so it must not move (`ucmd` does the
    same). Before, a drift stayed in the run and in its temperature."""
    import h5py

    v = np.random.default_rng(1).normal(scale=0.5, size=(6, 3)) + np.array([2.0, 0.0, 0.0])
    args = water(tmp_path, RUN.format(steps=30) + TRAJECTORY, v)
    assert run(args) == 0
    with h5py.File(tmp_path / "out/trajectory.h5") as fh:
        frames = fh["particles/all/velocity/value"][()]
        m = fh["particles/all/mass"][()]
    drift = (m[None, :, None] * frames).sum(1) / m.sum()
    assert np.abs(drift).max() < 1e-10
    expected = v - (m[:, None] * v).sum(0) / m.sum()
    np.testing.assert_allclose(frames[0], expected, atol=1e-12)


@needs_fixtures
@pytest.mark.parametrize("generated", [False, True], ids=["package", "generated"])
def test_langevin_runs_start_with_the_centre_of_mass_at_rest(tmp_path: Path, generated) -> None:
    """`remove_com_every = 0`, the default, removes the drift once at the start (run-config.md)."""
    import h5py

    text = RUN.format(steps=30).replace("velocity-verlet", "langevin-baoab")
    text = text.replace("nose-hoover-chain", "langevin").replace(
        "tau_ps = 0.05", "friction_per_ps = 1.0"
    )
    if generated:
        text += '\n[velocities]\ngenerate = "maxwell-boltzmann"\ntemperature_K = 300.0\n'
    v = np.random.default_rng(1).normal(scale=0.5, size=(6, 3)) + np.array([2.0, 0.0, 0.0])
    assert run(water(tmp_path, text + TRAJECTORY, None if generated else v)) == 0
    with h5py.File(tmp_path / "out/trajectory.h5") as fh:
        first = fh["particles/all/velocity/value"][0]
        m = fh["particles/all/mass"][()]
    assert np.abs(first).max() > 0.01
    assert np.abs((m[:, None] * first).sum(0) / m.sum()).max() < 1e-10


class _State:
    def __init__(self, energy: float, forces: np.ndarray) -> None:
        self.energy, self.forces = energy, forces

    def getPotentialEnergy(self):
        from openmm import unit

        return self.energy * unit.kilojoule_per_mole

    def getForces(self, asNumpy: bool):
        from openmm import unit

        return self.forces * unit.kilojoule_per_mole / unit.nanometer


class _Context:
    """A context that returns the given energy and forces, whatever the positions."""

    def __init__(self, energy: float, forces: np.ndarray) -> None:
        self.state = _State(energy, forces)

    def setPositions(self, _x) -> None:
        pass

    def getState(self, **_what) -> _State:
        return self.state


def test_nan_does_not_pass_the_conformance_check(tmp_path: Path) -> None:
    from openmm import unit

    reference = {
        "energy_kjmol": -1.0,
        "cell_nm": None,
        "tolerance_energy_relative": 1e-6,
        "tolerance_force_relative": 1e-5,
    }
    (tmp_path / "reference.json").write_text(json.dumps(reference))
    np.save(tmp_path / "positions.npy", np.zeros((4, 3)))
    np.save(tmp_path / "forces.npy", np.ones((4, 3)))
    good = np.ones((4, 3))
    conformance(_Context(-1.0, good), tmp_path, unit, "double")
    one_nan = good.copy()
    one_nan[2, 1] = np.nan
    for energy, forces in [(-1.0, one_nan), (np.nan, good), (-1.1, good), (-1.0, 1.1 * good)]:
        with pytest.raises(ModelError, match="conformance check failed"):
            conformance(_Context(energy, forces), tmp_path, unit, "double")
    # a system without forces has no scale for the relative difference
    none = np.zeros((4, 3))
    np.save(tmp_path / "forces.npy", none)
    assert conformance(_Context(-1.0, none), tmp_path, unit, "double")[
        "conformance_force_relative"
    ] == 0.0  # fmt: skip
    for forces in (1e-3 * good, 0.0 * one_nan):
        with pytest.raises(ModelError, match="conformance check failed"):
            conformance(_Context(-1.0, forces), tmp_path, unit, "double")


@pytest.mark.parametrize(
    "setting",
    [{"ewald_alpha_per_nm": a} for a in (0.0, -3.0, float("nan"), float("inf"))]
    + [{"ewald_tolerance": t} for t in (0.0, 0.5, 0.7, float("nan"))],
)
def test_ewald_settings_out_of_range_are_refused(setting: dict) -> None:
    with pytest.raises(ModelError, match="ewald"):
        NonbondedSettings.from_provider({"kind": "force-field", "cutoff_nm": 0.9, **setting})


def test_ewald_settings_in_range_are_used() -> None:
    provider = {"kind": "force-field", "cutoff_nm": 0.9, "ewald_alpha_per_nm": 3.0}
    assert pme_parameters(3.0 * np.eye(3), NonbondedSettings.from_provider(provider))[0] == 3.0


@needs_fixtures
def test_a_slab_is_refused(tmp_path: Path) -> None:
    package = tmp_path / "slab.ucsys"
    shutil.copytree(SPEC / "fixtures/valid/argon-864", package)
    load(package)
    path = package / "system.json"
    doc = json.loads(path.read_text())
    doc["periodicity"] = [True, True, False]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="partially periodic"):
        load(package)


def test_a_restart_with_other_thermo_columns_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "thermo.tsv"
    writer = ThermoWriter(path, None)
    writer.write({"step": 0, "time_ps": 0.0, "temperature_K": 300.0})
    writer.close()
    text = path.read_text()
    with pytest.raises(ModelError, match="other columns"):
        ThermoWriter(path, 0, pressure_molecular=True)
    assert path.read_text() == text
    ThermoWriter(path, 0).close()
    assert path.read_text() == text
