"""⟨U_gas⟩ of the runs of run.sh: one molecule, so the potential energy is the energy per molecule.

    python3 validation/drude-gas/analyze.py OUT [--skip-ps 500] [--reference CASE=MEAN,SE ...]

For every OUT/<case>/s<seed>/out/thermo.tsv: the mean potential energy after `--skip-ps`, with a
block standard error (10 blocks). For every case: the mean over its seeds, with the standard
error of that mean (seeds' spread / √n, as the umbrella's EMC baseline) when there are at least
two seeds, else the block error of the one run. A `--reference` is compared in units of the
combined standard error; "agrees" means within two of them. Prints JSON.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

BLOCKS = 10


def run_mean(thermo: Path, skip_ps: float) -> dict:
    with thermo.open() as fh:
        names = fh.readline().lstrip("# ").strip().split("\t")
        rows = np.loadtxt(fh, ndmin=2)
    t = rows[:, names.index("time_ps")]
    u = rows[t >= skip_ps, names.index("potential_kjmol")]
    n = len(u) // BLOCKS * BLOCKS
    if n < BLOCKS:
        raise SystemExit(f"{thermo}: fewer than {BLOCKS} rows after {skip_ps} ps")
    blocks = u[:n].reshape(BLOCKS, -1).mean(1)
    out = {
        "rows": len(u),
        "ps": float(t[-1] - skip_ps),
        "u_kjmol": float(u.mean()),
        "se_block_kjmol": float(blocks.std(ddof=1) / math.sqrt(BLOCKS)),
    }
    if "drude_temperature_K" in names:
        out["drude_temperature_K_max"] = float(rows[:, names.index("drude_temperature_K")].max())
    if "temperature_K" in names:
        out["temperature_K_mean"] = float(rows[t >= skip_ps, names.index("temperature_K")].mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--skip-ps", type=float, default=500.0)
    ap.add_argument("--reference", action="append", default=[], metavar="CASE=MEAN,SE")
    args = ap.parse_args()
    refs = {}
    for item in args.reference:
        case, numbers = item.split("=")
        mean, se = (float(v) for v in numbers.split(","))
        refs[case] = (mean, se)
    result = {"skip_ps": args.skip_ps, "cases": {}}
    for case_dir in sorted(p for p in args.out.iterdir() if p.is_dir()):
        runs = {
            d.name: run_mean(d / "out/thermo.tsv", args.skip_ps)
            for d in sorted(case_dir.glob("s*"))
            if (d / "out/thermo.tsv").is_file()
        }
        if not runs:
            continue
        u = np.array([r["u_kjmol"] for r in runs.values()])
        if len(u) > 1:
            se = float(u.std(ddof=1) / math.sqrt(len(u)))
            how = "spread of the seeds / sqrt(n)"
        else:
            se = next(iter(runs.values()))["se_block_kjmol"]
            how = f"block error, {BLOCKS} blocks"
        entry = {"runs": runs, "u_kjmol": float(u.mean()), "se_kjmol": se, "se_from": how}
        if case_dir.name in refs:
            mean, ref_se = refs[case_dir.name]
            combined = math.hypot(se, ref_se)
            entry["reference"] = {"u_kjmol": mean, "se_kjmol": ref_se}
            entry["difference_kjmol"] = float(u.mean() - mean)
            entry["difference_in_se"] = float((u.mean() - mean) / combined)
            entry["agrees"] = bool(abs(u.mean() - mean) <= 2 * combined)
        result["cases"][case_dir.name] = entry
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
