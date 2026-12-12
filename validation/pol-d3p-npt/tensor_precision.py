"""POL-D3p: the pressure tensor of the 7036-atom Drude box in HIP double and mixed precision.

The bridge's tensor is a central difference of energies under ±10⁻³ strains (pressure.py). With
Drude particles the core and Drude charges (up to ±2.7 e) nearly cancel, so single-precision pair
energies lose digits (validation/pol-d3-drude §6). This script evaluates the tensor of the same
configurations with probe contexts in both precisions and writes the configurations, so that the
Rust engine's analytic virial can be compared on the host (`ucmd singlepoint --positions`).

    python tensor_precision.py SYSTEM.ucsys OUT_DIR      (in the HIP image; run_gpu.sh)

Configurations: the package positions with relaxed Drude particles, and two with every particle
displaced by 0.01 nm (seeded), Drude particles relaxed again. Settings of npt.toml.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import openmm as mm

from ucmd_bridge.constants import BAR_PER_KJMOL_NM3
from ucmd_bridge.drude import relax_drudes, start_positions
from ucmd_bridge.model import NonbondedSettings, build_system, tail_virial_v
from ucmd_bridge.package import load
from ucmd_bridge.pressure import TENSOR_STRAIN, TensorProbe

SETTINGS = NonbondedSettings(cutoff_nm=1.4, coulomb="pme", ewald_tolerance=1e-5,
                             dispersion_correction=True)  # fmt: skip


def main() -> None:
    top = load(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    cell = np.asarray(top.cell_nm)
    volume = abs(float(np.linalg.det(cell)))
    model, _ = build_system(top, SETTINGS)
    rng = np.random.default_rng(20261212)
    configs = []
    for k in range(3):
        atoms = top.positions_nm + (
            0.0 if k == 0 else rng.normal(scale=0.01, size=(top.n_atoms, 3))
        )
        x = relax_drudes(model, top, start_positions(top, atoms), "CPU", cell)
        np.save(out / f"x{k}.npy", x)
        configs.append(x)
    platform = mm.Platform.getPlatformByName("HIP")
    result = {"openmm": mm.__version__, "strain": TENSOR_STRAIN, "volume_nm3": volume,
              "configs": []}  # fmt: skip
    probes = {}
    for precision in ("double", "mixed"):
        system, _ = build_system(top, SETTINGS, for_virial=True)
        probes[precision] = TensorProbe(system, platform, {"Precision": precision},
                                        tail_virial_v(top, SETTINGS))  # fmt: skip
    for k, x in enumerate(configs):
        row = {}
        for precision, probe in probes.items():
            t0 = time.perf_counter()
            w = probe.virial(x, cell)
            row[precision] = {"virial_kjmol": w.tolist(), "seconds": time.perf_counter() - t0}
        dw = np.array(row["mixed"]["virial_kjmol"]) - np.array(row["double"]["virial_kjmol"])
        row["max_abs_mixed_minus_double_bar"] = float(np.abs(dw).max() / volume * BAR_PER_KJMOL_NM3)
        print(f"config {k}: |W_mixed − W_double| max {row['max_abs_mixed_minus_double_bar']:.3f} bar; "
              f"{row['double']['seconds']:.2f} s (double), {row['mixed']['seconds']:.2f} s (mixed) "
              "per tensor", flush=True)  # fmt: skip
        result["configs"].append(row)
    (out / "tensor_precision.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
