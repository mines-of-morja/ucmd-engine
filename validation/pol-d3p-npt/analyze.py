"""POL-D3p: summary of the NPT check (run_gpu.sh part A) from its thermo table.

    python analyze.py RUN_DIR [BLOCK_PS]

Per block of BLOCK_PS (default 10 ps): density, temperatures, the largest core–Drude distance,
the pressure (trace of the atomic tensor / 3) and the molecular pressure (OpenMM's, rows where it
was evaluated); the density's linear drift over the run after the first block; the standard
deviations of the off-diagonal tensor components. Density from the package's total mass.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from ucmd_bridge.constants import AVOGADRO_PER_MOL
from ucmd_bridge.package import load


def main() -> None:
    run = Path(sys.argv[1])
    block = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
    mass_amu = float(load(run / "system.ucsys").masses_amu.sum())
    with (run / "out/thermo.tsv").open() as fh:
        names = fh.readline().lstrip("# ").strip().split("\t")
        rows = np.loadtxt(fh, ndmin=2)
    col = {name: rows[:, k] for k, name in enumerate(names)}
    t = col["time_ps"]
    rho = mass_amu / AVOGADRO_PER_MOL / (col["volume_nm3"] * 1e-21)  # g/cm³
    summary = {"blocks": []}
    for start in np.arange(0.0, t.max(), block):
        sel = (t > start) & (t <= start + block)
        if not sel.any():
            continue
        pm = col["pressure_molecular_bar"][sel]
        summary["blocks"].append({
            "ps": [float(start), float(start + block)],
            "density_g_cm3": float(rho[sel].mean()),
            "temperature_K": float(col["temperature_K"][sel].mean()),
            "drude_temperature_K": float(col["drude_temperature_K"][sel].mean()),
            "drude_max_distance_nm": float(col["drude_max_distance_nm"][sel].max()),
            "pressure_bar": float(col["pressure_bar"][sel].mean()),
            "pressure_molecular_bar": float(np.nanmean(pm)) if np.isfinite(pm).any() else None,
        })  # fmt: skip
    late = t > block
    slope = np.polyfit(t[late], rho[late], 1)[0] * 1000.0  # g/cm³ per ns
    summary.update({
        "rows": len(t),
        "density_start_g_cm3": float(rho[0]),
        "density_end_block_g_cm3": summary["blocks"][-1]["density_g_cm3"],
        "density_drift_after_first_block_g_cm3_per_ns": float(slope),
        "drude_temperature_max_K": float(col["drude_temperature_K"].max()),
        "drude_max_distance_nm": float(col["drude_max_distance_nm"].max()),
        "offdiagonal_std_bar": {k: float(col[f"pressure_{k}_bar"][late].std())
                                for k in ("xy", "xz", "yz")},
        "conserved_energy_finite": bool(np.isfinite(col["conserved_energy_kjmol"]).all()),
    })  # fmt: skip
    for b in summary["blocks"]:
        print(f"{b['ps'][0]:5.1f}-{b['ps'][1]:5.1f} ps  ρ {b['density_g_cm3']:.4f} g/cm³  "
              f"T {b['temperature_K']:6.1f} K  T_D {b['drude_temperature_K']:.3f} K  "
              f"d_max {b['drude_max_distance_nm']:.4f} nm  p {b['pressure_bar']:8.1f} bar  "
              f"p_mol {b['pressure_molecular_bar'] or float('nan'):8.1f} bar")  # fmt: skip
    print(json.dumps({k: v for k, v in summary.items() if k != "blocks"}, indent=1))
    (run / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
