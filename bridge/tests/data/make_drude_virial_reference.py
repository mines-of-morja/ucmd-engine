"""Write drude_engine_virial.json: the engine's virial of the Drude fixture (POL-D3p).

The reference for the bridge's pressure tensor of a Drude package: `ucmd singlepoint` (the Rust
engine's nonbonded provider with Drude particles, Thole, Tang–Toennies, K_LJ, PME and the
virial-route LJ tail; ucmd-providers-classical, docs/drude.md) evaluates the fixture at displaced
positions, every particle given. Its virial is analytic (pair form and PME reciprocal virial), so
it shares no code with the bridge's finite differences of OpenMM energies.

    python tests/data/make_drude_virial_reference.py PATH/TO/ucmd

Run from bridge/. The positions are stored in the file, so the test does not depend on a
random-number stream.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent
FIXTURE = DATA / "drude-ec2-lipf6.ucsys"
RUN = """spec_version = "0.2.0"
system = "system.ucsys"

[run]
integrator = "velocity-verlet"
timestep_fs = 1.0
steps = 0
seed = 1

[drude]

[[providers]]
kind = "force-field"
cutoff_nm = 1.2
coulomb = "pme"
dispersion_correction = {tail}
"""


def main() -> None:
    ucmd = Path(sys.argv[1]).resolve()
    doc = json.loads((FIXTURE / "system.json").read_text())
    x_atoms = np.load(FIXTURE / "positions.npy")
    drude_atoms = [
        k
        for c in doc["components"]
        for _ in range(c["count"])
        for k, a in enumerate(doc["molecule_types"][c["molecule_type"]]["atoms"])
        if "drude" in a
    ]
    # the global index of every Drude core, in canonical order
    cores, start = [], 0
    for c in doc["components"]:
        atoms = doc["molecule_types"][c["molecule_type"]]["atoms"]
        for _ in range(c["count"]):
            cores += [start + k for k, a in enumerate(atoms) if "drude" in a]
            start += len(atoms)
    assert len(cores) == len(drude_atoms)
    x = np.vstack([x_atoms, x_atoms[cores]])
    x = x + np.random.default_rng(11).normal(scale=0.003, size=x.shape)
    out = {"positions_nm": x.tolist(), "cases": {}}
    for tail in ("true", "false"):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run.toml"
            shutil.copytree(FIXTURE, Path(tmp) / "system.ucsys")
            run.write_text(RUN.format(tail=tail))
            np.save(Path(tmp) / "x.npy", x)
            text = subprocess.run(
                [str(ucmd), "singlepoint", str(run), "--positions", str(Path(tmp) / "x.npy")],
                check=True, capture_output=True, text=True,
            ).stdout  # fmt: skip
        r = json.loads(text)
        out["cases"][f"tail_{tail}"] = {
            "settings": {
                "cutoff_nm": 1.2,
                "coulomb": "pme",
                "dispersion_correction": tail == "true",
            },
            "energy_kjmol": r["energy_kjmol"],
            "virial_kjmol": r["virial_kjmol"],
            "engine": r["engine"],
        }
    (DATA / "drude_engine_virial.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
