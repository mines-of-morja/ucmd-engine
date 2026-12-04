"""V-1: the numbers of the GPU validation job (run_gpu.sh) against the criteria of design §3, §4, §6, §7.

    ucmd-analysis/.venv/bin/python gpu_report.py --out out/gpu_report.json     (in this folder)

A. single points: bridge (HIP mixed and double, OpenMM CPU) minus the CPU engine, cost of a tensor, OpenMM's own
   estimators on the same HIP state;
B. sampling: running Green–Kubo integrals of the every-step EMC and 1 M runs subsampled to 2…8 fs against 1 fs;
C. SPC/Fw Green–Kubo (5 blocks, max lag 5 ps, after 200 ps): atomic tensor of the thermo table, the symmetric
   molecular tensor and the half-step kinetic tensor P + Δt²/4 · Σ F⊗F/(mV) of the side file; against Wu 2006 (0.75,
   inaccuracy 0.01) and our CPU run (0.768 ± 0.015).
Units: bar, ms, mPa s.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

from sampling import KB, acf

HERE = Path(__file__).resolve().parent
WU, WU_ERR = 0.75, 0.01  # Wu, Tepper, Voth, J. Chem. Phys. 124, 024503 (2006), periodic perturbation
CPU, CPU_ERR = 0.768, 0.015  # studies/2026-11-20_water-spcfw-viscosity-cpu (design E2.9 P5)
DT_FS = 1.0


def table(path: Path, cols: list[str]) -> np.ndarray:
    with path.open() as fh:
        names = fh.readline().lstrip("# ").strip().split("\t")
    return np.loadtxt(path, usecols=[names.index(k) for k in cols], ndmin=2).T


def shear(xx, yy, zz, xy, xz, yz) -> np.ndarray:
    return np.stack([xy, xz, yz, 0.5 * (xx - yy), 0.5 * (yy - zz)])


def running(s: np.ndarray, dt_ps: float, vol: float, T: float, n_lag: int) -> np.ndarray:
    """mPa s; centred components, as ucmd-analyze viscosity."""
    c = acf(s, n_lag) * 1e10
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (c[1:] + c[:-1]))]) * dt_ps * 1e-12
    return vol * 1e-27 / (KB * T) * integral * 1e3


def blocks_eta(s: np.ndarray, dt_ps: float, vol: float, T: float, max_lag_ps: float, n_blocks: int = 5):
    n_lag = round(max_lag_ps / dt_ps) + 1
    edges = np.linspace(0, s.shape[1], n_blocks + 1).astype(int)
    per = [running(s[:, i:j], dt_ps, vol, T, n_lag)[-1] for i, j in itertools.pairwise(edges)]
    return float(np.mean(per)), float(np.std(per, ddof=1) / math.sqrt(n_blocks))


def part_a(out: Path) -> dict:
    res = {}
    for name in ("water", "m1_1M", "emc"):
        for f in sorted((out / name).glob("bridge_*.json")):
            d = json.loads(f.read_text())
            at = {s["strain"]: s["max_abs_diff_bar"] for s in d["strains"]}
            res[f"{name}/{f.stem}"] = {
                "openmm": d["openmm"], "max_abs_diff_bar_at_1e-3": at.get(1e-3), "by_strain": at,
                "ms_per_tensor": d["ms_per_tensor"]["median"], "repeat_spread_bar": d["repeat_spread_bar"],
                "atomic_trace_over_3_bar": d["atomic_trace_over_3_bar"],
                "molecular_trace_over_3_bar": d["molecular_trace_over_3_bar"],
                "engine_pressure_molecular_bar": d["engine_pressure_molecular_bar"],
                "openmm_flexible_atomic_trace_over_3_bar": float(np.mean(d["openmm_flexible_atomic_bar"][:3])),
                "openmm_flexible_rigid_trace_over_3_bar": float(np.mean(d["openmm_flexible_rigid_bar"][:3])),
                "openmm_scalar_molecular_bar": d["openmm_scalar_molecular_bar"],
                "kinetic_atomic_trace_over_3_bar": float(np.mean(d["kinetic_atomic_bar"][:3])),
                "openmm_flexible_offdiag_minus_kinetic_bar": float(np.abs(
                    np.array(d["openmm_flexible_atomic_bar"][3:]) - np.array(d["kinetic_atomic_bar"][3:])).max()),
            }  # fmt: skip
            if f.stem in ("bridge_Reference_double", "bridge_HIP_double"):  # the CPU platform has float energies
                res[f"{name}/{f.stem}"]["pass_1_bar"] = bool(at.get(1e-3, math.inf) <= 1.0)
    return res


def part_b(out: Path) -> dict:
    res = {}
    for name, T in (("emc_every1", 298.15), ("m1_every1", 293.15)):
        f = out / f"run_{name}/out/thermo.tsv"
        if not f.is_file():
            continue
        cols = ["time_ps", "volume_nm3"] + [f"pressure_{k}_bar" for k in ("xx", "yy", "zz", "xy", "xz", "yz")]
        t, vol, *p = table(f, cols)
        keep = t >= 5.0  # the first ps after the start from fresh velocities
        s_all = shear(*(x[keep] for x in p))
        dt0 = float(np.median(np.diff(t)))
        lag_ps = 2.0
        base = running(s_all, dt0, float(vol.mean()), T, round(lag_ps / dt0) + 1)
        lags = np.arange(base.size) * dt0
        rows = []
        for m in (2, 3, 4, 5, 6, 8):
            sub = running(s_all[:, ::m], dt0 * m, float(vol.mean()), T, round(lag_ps / (dt0 * m)) + 1)
            k = min(sub.size, lags[::m].size)
            sub, at, ref = sub[:k], lags[::m][:k], base[::m][:k]
            sel = at >= 0.5
            rel = float(np.max(np.abs(sub[sel] - ref[sel]) / np.abs(ref[sel])))
            rows.append({"interval_fs": m * dt0 * 1000, "max_rel_diff_lag_0.5_2ps": rel,
                         "eta_at_2ps_mPa_s": float(sub[-1]), "pass_1_percent": rel <= 0.01})  # fmt: skip
        res[name] = {"analysed_ps": float(t[keep][-1] - t[keep][0]), "eta_1fs_at_2ps_mPa_s": float(base[-1]),
                     "intervals": rows}  # fmt: skip
    return res


def part_c(out: Path) -> dict:
    d = out / "run_water_gk_double/out"  # the double-precision run (run_water_gk.sh); else job 5487's
    if not (d / "thermo.tsv").is_file():
        d = out / "run_water_gk/out"
    f = d / "thermo.tsv"
    if not f.is_file():
        return {}
    T = 300.2
    cols = ["time_ps", "volume_nm3"] + [f"pressure_{k}_bar" for k in ("xx", "yy", "zz", "xy", "xz", "yz")]
    t, vol, *p = table(f, cols)
    keep = t >= 200.0
    dt = float(np.median(np.diff(t)))
    v = float(vol.mean())
    res = {"run": d.parent.name, "analysed_ps": float(t[keep][-1] - t[keep][0]) if keep.any() else 0.0, "dt_ps": dt}
    if res["analysed_ps"] < 500:
        return res
    atomic = shear(*(x[keep] for x in p))
    res["atomic"] = blocks_eta(atomic, dt, v, T, 5.0)
    g = d / "diagnostics.tsv"
    if g.is_file():
        names = [f"pmol_{k}_bar" for k in ("xx", "yy", "zz", "xy", "xz", "yz")]
        ff = [f"ff_over_m_{k}_bar_per_ps2" for k in ("xx", "yy", "zz", "xy", "xz", "yz")]
        tg, *q = table(g, ["time_ps", *names, *ff])
        kg = tg >= 200.0
        n = min(int(kg.sum()), atomic.shape[1])
        mol = shear(*(x[kg][:n] for x in q[:6]))
        res["molecular_sym"] = blocks_eta(mol, dt, v, T, 5.0)
        half = [p[k][keep][:n] + (DT_FS * 1e-3) ** 2 / 4.0 * q[6 + k][kg][:n] for k in range(6)]
        res["half_step_kinetic"] = blocks_eta(shear(*half), dt, v, T, 5.0)
    eta, sem = res["atomic"]
    res["pass_wu"] = abs(eta - WU) <= 2 * math.hypot(sem, WU_ERR)
    res["pass_cpu"] = abs(eta - CPU) <= 2 * math.hypot(sem, CPU_ERR)
    if "molecular_sym" in res:
        m, ms = res["molecular_sym"]
        h, _ = res["half_step_kinetic"]
        res["molecular_minus_atomic_mPa_s"] = m - eta
        res["half_step_minus_atomic_rel"] = (h - eta) / eta
        res["keep_atomic"] = abs(m - eta) <= 2 * math.hypot(sem, ms) and abs(h - eta) / eta <= 0.03
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, default=HERE / "out")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = {"A_single_points": part_a(a.dir), "B_sampling": part_b(a.dir), "C_water_gk": part_c(a.dir)}
    text = json.dumps(res, indent=1)
    a.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
