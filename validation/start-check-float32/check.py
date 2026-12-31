"""The predicted 32-bit charge-storage offset against recorded start checks (REPORT.md). No GPU.

    python validation/start-check-float32/check.py RUN_DIR... [--groups precision_terms.json]

RUN_DIR holds run.toml, out/backend-reference/ and the record of a run in double precision on a
GPU: the energies in out/trajectory.h5 (backend attributes), or the refusal in run.log. Per run it
prints what the bridge predicts, the recorded deviation, the rest, and the rest again after the
other 32-bit parameters (bonded, LJ), which the bridge does not subtract. `--groups` compares the
two PME groups of the first RUN_DIR with the HIP double groups of the umbrella study
2026-12-17_pol-precision-terms.
"""

from __future__ import annotations

import argparse
import json
import re
import tomllib
from pathlib import Path

import h5py
import numpy as np
import openmm as mm
from openmm import unit

from ucmd_bridge.charge_storage import charge_storage_offset, predicts_offset
from ucmd_bridge.model import NonbondedSettings, build_system
from ucmd_bridge.package import load

NUMBER = r"(-?\d+\.\d+)"


def recorded(run: Path) -> tuple[str, float]:
    """(platform and OpenMM version, energy − reference energy in kJ/mol) of the start check."""
    trajectory = run / "out/trajectory.h5"
    if trajectory.exists():
        with h5py.File(trajectory) as f:
            a = dict(f["parameters/ucmd/backend"].attrs)
        if not predicts_offset(a["platform"], a["precision"]):
            raise SystemExit(f"{run}: {a['platform']} {a['precision']}, not a GPU in double")
        where = f"{a['platform']} {a['openmm_version']}"
        return where, float(a["energy_kjmol"]) - float(a["reference_energy_kjmol"])
    m = re.search(
        rf"energy {NUMBER} vs {NUMBER} kJ/mol .*, double\)", (run / "run.log").read_text()
    )
    if m is None:
        raise SystemExit(f"{run}: no start check in double precision in out/trajectory.h5, run.log")
    return "refused", float(m[1]) - float(m[2])


def other_parameters(system: mm.System, x: np.ndarray, cell) -> float:
    """Energy change (kJ/mol) when the bonded, 1-4 LJ and pair LJ parameters are rounded to float32,
    as the GPU platforms store them; evaluated on the Reference platform."""

    def f(v) -> float:
        return float(np.float32(v._value if unit.is_quantity(v) else v))

    small = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    small.setDefaultPeriodicBoxVectors(*(mm.Vec3(*row) for row in cell))

    def is_lj(force) -> bool:
        custom = isinstance(force, (mm.CustomNonbondedForce, mm.CustomBondForce))
        return custom and "sig/r" in force.getEnergyFunction()

    bonded = (mm.HarmonicBondForce, mm.HarmonicAngleForce, mm.PeriodicTorsionForce,
              mm.RBTorsionForce)  # fmt: skip
    for k in reversed(range(small.getNumForces())):
        if not (isinstance(small.getForce(k), bonded) or is_lj(small.getForce(k))):
            small.removeForce(k)
    context = mm.Context(
        small, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
    )
    context.setPositions(x)

    def energy() -> float:
        return context.getState(getEnergy=True).getPotentialEnergy()._value

    before = energy()
    for force in small.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            for k in range(force.getNumBonds()):
                i, j, *p = force.getBondParameters(k)
                force.setBondParameters(k, i, j, *map(f, p))
        elif isinstance(force, mm.HarmonicAngleForce):
            for k in range(force.getNumAngles()):
                i, j, m, *p = force.getAngleParameters(k)
                force.setAngleParameters(k, i, j, m, *map(f, p))
        elif isinstance(force, mm.PeriodicTorsionForce):
            for k in range(force.getNumTorsions()):
                *atoms, n, phase, height = force.getTorsionParameters(k)
                force.setTorsionParameters(k, *atoms, n, f(phase), f(height))
        elif isinstance(force, mm.RBTorsionForce):
            for k in range(force.getNumTorsions()):
                p = force.getTorsionParameters(k)
                force.setTorsionParameters(k, *p[:4], *map(f, p[4:]))
        elif isinstance(force, mm.CustomBondForce):
            for k in range(force.getNumBonds()):
                i, j, p = force.getBondParameters(k)
                force.setBondParameters(k, i, j, [f(v) for v in p])
        else:
            for k in range(force.getNumParticles()):
                force.setParticleParameters(k, [f(v) for v in force.getParticleParameters(k)])
        force.updateParametersInContext(context)
    return energy() - before


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--groups", type=Path)
    args = ap.parse_args()
    print(f"OpenMM {mm.__version__}, Reference platform; kJ/mol")
    print("| run | recorded on | E_ref | deviation | predicted | rest | rest / E_ref "
          "| rest after the other 32-bit parameters |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|")
    for n, run in enumerate(args.runs):
        plan = tomllib.loads((run / "run.toml").read_text())
        settings = NonbondedSettings.from_provider(plan["providers"][0])
        system, _ = build_system(load(run / plan["system"]), settings)
        ref = json.loads((run / "out/backend-reference/reference.json").read_text())
        x = np.load(run / "out/backend-reference/positions.npy")
        offset = charge_storage_offset(system, x, ref["cell_nm"])
        where, deviation = recorded(run)
        rest = deviation - offset.total_kjmol
        others = other_parameters(system, x, ref["cell_nm"])
        name = "/".join(run.parts[-2:])
        print(f"| {name} | {where} | {ref['energy_kjmol']:.0f} | {deviation:+.4f} "
              f"| {offset.total_kjmol:+.4f} | {rest:+.4f} | {abs(rest / ref['energy_kjmol']):.1e} "
              f"| {rest - others:+.4f} |", flush=True)  # fmt: skip
        if n == 0 and args.groups is not None:
            doc = json.loads(args.groups.read_text())
            measured = doc["configs"]["reference"]["HIP:double"]["groups"]
            index = {v: k for k, v in doc["groups"].items()}
            for part, value in (("direct space and exclusion corrections", offset.direct_kjmol),
                                ("reciprocal space", offset.reciprocal_kjmol)):  # fmt: skip
                got = measured[index[f"NonbondedForce: PME {part}"]]["minus_reference_kjmol"]
                print(f"|   PME {part} | HIP {doc['openmm']} | | {got:+.5f} | {value:+.5f} "
                      f"| {got - value:+.5f} | | |")  # fmt: skip


if __name__ == "__main__":
    main()
