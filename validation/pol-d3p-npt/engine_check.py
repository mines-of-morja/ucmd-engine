"""POL-D3p: the bridge's pressure tensor of a Drude package against the Rust engine's virial.

    python engine_check.py UCMD PACKAGE.ucsys X.npy [TENSOR_PRECISION.json K]

X.npy holds all particle positions (atoms, then Drude particles; tensor_precision.py writes
them). The engine (`ucmd singlepoint --positions`, analytic virial) and the bridge's strain probe
on OpenMM's Reference platform (double precision) evaluate the same configuration with the
settings of npt.toml. With a tensor_precision.json the GPU virials of configuration K (HIP double
and mixed) are compared as well. Prints differences in bar (W/V).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import openmm as mm

from ucmd_bridge.constants import BAR_PER_KJMOL_NM3
from ucmd_bridge.model import NonbondedSettings, build_system, tail_virial_v
from ucmd_bridge.package import load
from ucmd_bridge.pressure import TensorProbe

SETTINGS = NonbondedSettings(cutoff_nm=1.4, coulomb="pme", ewald_tolerance=1e-5,
                             dispersion_correction=True)  # fmt: skip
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
cutoff_nm = 1.4
coulomb = "pme"
ewald_tolerance = 1e-5
dispersion_correction = true
"""


def engine_virial(ucmd: Path, package: Path, x: np.ndarray) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(package, Path(tmp) / "system.ucsys")
        (Path(tmp) / "run.toml").write_text(RUN)
        np.save(Path(tmp) / "x.npy", x)
        text = subprocess.run(
            [str(ucmd), "singlepoint", str(Path(tmp) / "run.toml"), "--positions",
             str(Path(tmp) / "x.npy")], check=True, capture_output=True, text=True,
        ).stdout  # fmt: skip
    return np.array(json.loads(text)["virial_kjmol"])


def main() -> None:
    ucmd, package, xfile = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    top = load(package)
    x = np.load(xfile)
    cell = np.asarray(top.cell_nm)
    to_bar = BAR_PER_KJMOL_NM3 / abs(float(np.linalg.det(cell)))
    t0 = time.perf_counter()
    w_engine = engine_virial(ucmd, package, x)
    t1 = time.perf_counter()
    system, _ = build_system(top, SETTINGS, for_virial=True)
    probe = TensorProbe(system, mm.Platform.getPlatformByName("Reference"), {},
                        tail_virial_v(top, SETTINGS))  # fmt: skip
    w_ref = probe.virial(x, cell)
    t2 = time.perf_counter()
    out = {
        "engine_virial_bar": (w_engine * to_bar).tolist(),
        "reference_minus_engine_max_bar": float(np.abs(w_ref - w_engine).max() * to_bar),
        "seconds": {"engine": t1 - t0, "bridge_reference": t2 - t1},
    }
    print(f"W/V of the engine (bar):\n{np.round(w_engine * to_bar, 3)}")
    out["reference_minus_engine_bar"] = ((w_ref - w_engine) * to_bar).tolist()
    print(f"bridge Reference − engine (bar):\n{np.round((w_ref - w_engine) * to_bar, 4)}")
    if len(sys.argv) > 5:
        gpu = json.loads(Path(sys.argv[4]).read_text())["configs"][int(sys.argv[5])]
        for precision in ("double", "mixed"):
            w = np.array(gpu[precision]["virial_kjmol"])
            d = float(np.abs(w - w_engine).max() * to_bar)
            out[f"hip_{precision}_minus_engine_max_bar"] = d
            print(f"bridge HIP {precision} − engine: max {d:.4f} bar")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
