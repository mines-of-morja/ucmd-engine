"""V-1: is the engine's analytic virial the strain derivative of its energy, and does OpenMM's energy have the same
derivative? (design §2, §6). Zero velocities, so the tensor is W/V.

    python strain_check.py NAME --out DIR --ucmd UCMD     (after `single_points.py prepare NAME`)

For the xx and yx strains and ε = 1e-5, 1e-6: the engine's tensor (analytic), central differences of the engine's own
energy (single points of `ucmd run` on strained packages), and of OpenMM's energy (Reference platform) for the model
system as run and for the bridge's probe system (LJ shifted inside the cutoff, no tail; plus the virial-route tail).
Units: bar. Writes DIR/NAME/strain_check.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit
from ucmd_bridge.model import NonbondedSettings, build_system, tail_virial_v
from ucmd_bridge.package import load

BAR = 1e25 / 6.02214076e23
COLS = ["pressure_xx_bar", "pressure_yy_bar", "pressure_zz_bar", "pressure_xy_bar", "pressure_xz_bar",
        "pressure_yz_bar"]  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ucmd", type=Path, required=True)
    a = ap.parse_args()
    d = a.out / a.name
    run = (d / "run.toml").read_text()
    doc0 = json.loads((d / "state.ucsys/system.json").read_text())
    x0 = np.load(d / "state.ucsys/positions.npy")
    cell0 = np.array(doc0["cell_nm"])
    vol = abs(np.linalg.det(cell0))

    def engine(x, cell):
        s = d / "strain"
        shutil.rmtree(s, ignore_errors=True)
        shutil.copytree(d / "state.ucsys", s / "state.ucsys")
        doc = dict(doc0, cell_nm=cell.tolist())
        (s / "state.ucsys/system.json").write_text(json.dumps(doc))
        np.save(s / "state.ucsys/positions.npy", x)
        np.save(s / "state.ucsys/velocities.npy", np.zeros_like(x))
        (s / "run.toml").write_text(run)
        env = {**os.environ, "UCMD_MACHINE_PROFILE": str(d / "cpu.toml")}
        r = subprocess.run([str(a.ucmd), "run", "run.toml"], cwd=s, env=env, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stderr)
        with (s / "engine/thermo.tsv").open() as fh:
            names = fh.readline().lstrip("# ").strip().split("\t")
            row = np.loadtxt(fh, ndmin=2)[0]
        return float(row[names.index("potential_kjmol")]), [float(row[names.index(k)]) for k in COLS]

    top = load(d / "state.ucsys")
    provider = json.loads((d / "engine.json").read_text())["provider"]
    settings = NonbondedSettings.from_provider(provider)
    ref = mm.Platform.getPlatformByName("Reference")
    contexts = {}
    for key, fv in (("openmm_model", False), ("openmm_probe", True)):
        system, _ = build_system(top, settings, for_virial=fv)
        contexts[key] = mm.Context(system, mm.VerletIntegrator(0.001), ref)
    tail = tail_virial_v(top, settings)

    def omm(key, x, cell):
        ctx = contexts[key]
        ctx.setPeriodicBoxVectors(*(mm.Vec3(*r) for r in cell))
        ctx.setPositions(x)
        return ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    e0, p0 = engine(x0, cell0)
    out = {"name": a.name, "engine_energy_kjmol": e0, "openmm_model_energy_kjmol": omm("openmm_model", x0, cell0),
           "engine_tensor_bar": p0, "checks": []}  # fmt: skip
    for (i, j), col in (((0, 0), 0), ((1, 0), 3)):
        for eps in (1e-3, 1e-4, 1e-5, 1e-6):
            vals = {"engine": [], "openmm_model": [], "openmm_probe": []}
            for sign in (1.0, -1.0):
                dm = np.eye(3)
                dm[i, j] += sign * eps
                x, cell = x0 @ dm, cell0 @ dm
                vals["engine"].append(engine(x, cell)[0])
                for key in ("openmm_model", "openmm_probe"):
                    vals[key].append(omm(key, x, cell))
            fd = {k: -(v[0] - v[1]) / (2 * eps) / vol * BAR for k, v in vals.items()}
            fd["openmm_probe"] += (tail / vol**2 * BAR) if i == j else 0.0  # W_tail/V, W_tail = tail/V
            row = {"strain": [i, j], "eps": eps, "engine_analytic_bar": p0[col],
                   **{f"{k}_fd_bar": v for k, v in fd.items()}}  # fmt: skip
            out["checks"].append(row)
            print(json.dumps(row), flush=True)
    (d / "strain_check.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
