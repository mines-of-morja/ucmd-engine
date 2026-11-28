"""V-1: the bridge's pressure tensor against the CPU engine's on single points (design §6).

Two steps, so that the engine part runs on the host and the bridge part in any OpenMM:

    # host: an equilibrated frame of a trajectory, Maxwell–Boltzmann velocities without total
    # momentum, the engine's single point (row 0 of `ucmd run`, steps = 0)
    python single_points.py prepare NAME --package PKG --trajectory TRAJ.h5 --run-toml RUN \
        --temperature-K T --ucmd UCMD --out DIR
    # the bridge on a platform: the tensor at several strains, its cost, its repeatability, and
    # OpenMM 8.5's own MonteCarloFlexibleBarostat / MonteCarloBarostat on the same state
    python single_points.py bridge NAME --out DIR --platform CPU --precision double

Units: bar, ms, nm. Writes DIR/NAME/*.json; prints a summary. Outputs stay out of git.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import time
import tomllib
from pathlib import Path

import numpy as np

COLUMNS = ["pressure_xx_bar", "pressure_yy_bar", "pressure_zz_bar", "pressure_xy_bar",
           "pressure_xz_bar", "pressure_yz_bar"]  # fmt: skip
KB_KJMOL_K = 1.380649e-23 * 6.02214076e23 / 1000.0  # CODATA 2018, exact
STRAINS = (1e-2, 3e-3, 1e-3, 3e-4, 1e-4)


def provider_toml(run_toml: Path) -> str:
    p = tomllib.loads(run_toml.read_text())["providers"][0]
    lines = ["[[providers]]"] + [f"{k} = {json.dumps(v)}" for k, v in p.items()]
    return "\n".join(lines) + "\n"


def prepare(a) -> int:
    import h5py

    d = a.out / a.name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    pkg = d / "state.ucsys"
    shutil.copytree(a.package, pkg)
    for f in pkg.glob("velocities.npy"):
        f.unlink()
    doc = json.loads((pkg / "system.json").read_text())
    with h5py.File(a.trajectory) as fh:
        x = fh["particles/all/position/value"][a.frame].astype(np.float64)
        cell = fh["particles/all/box/edges/value"][a.frame].astype(np.float64)
        step = int(fh["particles/all/position/step"][a.frame])
        masses = fh["particles/all/mass"][()]
    rng = np.random.default_rng(a.seed)
    v = rng.normal(size=x.shape) * np.sqrt(KB_KJMOL_K * a.temperature_K / masses)[:, None]
    v -= (masses[:, None] * v).sum(0) / masses.sum()  # the engine would remove it at the start
    doc["cell_nm"] = cell.tolist()
    (pkg / "system.json").write_text(json.dumps(doc))
    np.save(pkg / "positions.npy", x)
    np.save(pkg / "velocities.npy", v)
    run = (
        'spec_version = "0.1.3"\nsystem = "state.ucsys"\ntitle = "V-1 single point"\n\n'
        '[run]\nintegrator = "velocity-verlet"\ntimestep_fs = 1.0\nsteps = 0\nseed = 1\n\n'
        + provider_toml(a.run_toml)
        + '\n[output]\ndirectory = "engine"\n\n[output.thermo]\nfile = "thermo.tsv"\nevery = 1\n'
        "pressure_tensor = true\npressure_molecular = true\n"
    )
    (d / "run.toml").write_text(run)
    (d / "cpu.toml").write_text(f"threads = {a.threads}\n")
    env = {**os.environ, "UCMD_MACHINE_PROFILE": str(d / "cpu.toml")}
    t0 = time.perf_counter()
    r = subprocess.run([str(a.ucmd), "run", "run.toml"], cwd=d, env=env, capture_output=True,
                       text=True)  # fmt: skip
    if r.returncode:
        raise SystemExit(r.stderr)
    with (d / "engine/thermo.tsv").open() as fh:
        names = fh.readline().lstrip("# ").strip().split("\t")
        row = np.loadtxt(fh, ndmin=2)[0]
    out = {
        "name": a.name, "package": str(a.package), "trajectory": str(a.trajectory),
        "frame": a.frame, "frame_step": step, "temperature_K": a.temperature_K, "seed": a.seed,
        "n_atoms": int(len(x)), "cell_nm": cell.tolist(),
        "engine": r.stderr.splitlines()[0] if r.stderr else "",
        "engine_seconds": time.perf_counter() - t0,
        "tensor_bar": [float(row[names.index(c)]) for c in COLUMNS],
        "pressure_bar": float(row[names.index("pressure_bar")]),
        "pressure_molecular_bar": float(row[names.index("pressure_molecular_bar")]),
        "provider": tomllib.loads(a.run_toml.read_text())["providers"][0],
    }  # fmt: skip
    (d / "engine.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("name", "tensor_bar", "pressure_molecular_bar")}))
    return 0


def bridge(a) -> int:
    import openmm as mm
    from openmm import unit

    from ucmd_bridge.model import NonbondedSettings, build_system, tail_virial_v
    from ucmd_bridge.package import load
    from ucmd_bridge.pressure import TensorProbe, bonded_groups

    d = a.out / a.name
    ref = json.loads((d / "engine.json").read_text())
    want = np.array(ref["tensor_bar"])
    top = load(d / "state.ucsys")
    settings = NonbondedSettings.from_provider(ref["provider"])
    platform = mm.Platform.getPlatformByName(a.platform)
    props = {"Precision": a.precision} if a.platform in ("OpenCL", "CUDA", "HIP") else {}
    if a.platform == "CPU":
        props = {"Threads": str(a.threads)}
    x, v, cell = top.positions_nm, top.velocities_nm_ps, np.asarray(top.cell_nm)
    probe_system, _ = build_system(top, settings, for_virial=True)
    tail = tail_virial_v(top, settings)
    res = {"name": a.name, "openmm": mm.__version__, "platform": a.platform,
           "precision": a.precision, "engine_tensor_bar": want.tolist(), "strains": []}  # fmt: skip
    probe = None
    for eps in STRAINS:
        probe = TensorProbe(probe_system, platform, props, tail, strain=eps)
        got = probe(x, v, cell)
        res["strains"].append({"strain": eps, "tensor_bar": got.tolist(),
                               "minus_engine_bar": (got - want).tolist(),
                               "max_abs_diff_bar": float(np.abs(got - want).max())})  # fmt: skip
        print(f"{a.name} {a.platform} {a.precision} strain {eps:.0e}: max |bridge − engine| "
              f"{np.abs(got - want).max():.3f} bar", flush=True)  # fmt: skip
    probe = TensorProbe(probe_system, platform, props, tail, strain=1e-3)
    times, values = [], []
    for _ in range(a.calls):
        t0 = time.perf_counter()
        values.append(probe(x, v, cell))
        times.append((time.perf_counter() - t0) * 1e3)
    res["ms_per_tensor"] = {"median": statistics.median(times), "max": max(times)}
    res["repeat_spread_bar"] = float(np.ptp(np.array(values), axis=0).max())
    groups = bonded_groups(top.n_atoms, [(i, j) for i, j, *_ in top.bonds])
    p_atomic, extra = probe.with_diagnostics(x, v, cell, groups)
    res["atomic_trace_over_3_bar"] = float(np.trace(p_atomic) / 3)
    res["molecular_trace_over_3_bar"] = float(np.trace(extra["molecular_sym"]) / 3)
    res["engine_pressure_molecular_bar"] = ref["pressure_molecular_bar"]
    m = top.masses_amu
    vol = abs(float(np.linalg.det(cell)))
    bar = 1e25 / 6.02214076e23
    k_atomic = (v * m[:, None]).T @ v / vol * bar
    res["kinetic_atomic_bar"] = [k_atomic[0, 0], k_atomic[1, 1], k_atomic[2, 2], k_atomic[0, 1],
                                 k_atomic[0, 2], k_atomic[1, 2]]  # fmt: skip
    # OpenMM's own estimators on the same state (the model system, as the bridge runs it)
    model, _ = build_system(top, settings)
    flex_atomic = mm.MonteCarloFlexibleBarostat(1.0, 300.0, 0, False)
    flex_rigid = mm.MonteCarloFlexibleBarostat(1.0, 300.0, 0, True)
    scalar = mm.MonteCarloBarostat(1.0, 300.0, 0)
    for f in (flex_atomic, flex_rigid, scalar):
        model.addForce(f)
    ctx = mm.Context(model, mm.VerletIntegrator(0.001), platform, props)
    ctx.setPeriodicBoxVectors(*(mm.Vec3(*row) for row in cell))
    ctx.setPositions(x)
    ctx.setVelocities(v)
    for key, f in (("openmm_flexible_atomic_bar", flex_atomic),
                   ("openmm_flexible_rigid_bar", flex_rigid)):  # fmt: skip
        ctx.getState(getEnergy=True)
        res[key] = [float(q.value_in_unit(unit.bar)) for q in f.computeCurrentPressure(ctx)]
    ctx.getState(getEnergy=True)
    res["openmm_scalar_molecular_bar"] = float(
        scalar.computeCurrentPressure(ctx).value_in_unit(unit.bar)
    )
    out = d / f"bridge_{a.platform}_{a.precision}.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("ms_per_tensor", "repeat_spread_bar",
                                         "atomic_trace_over_3_bar", "molecular_trace_over_3_bar",
                                         "engine_pressure_molecular_bar",
                                         "openmm_flexible_atomic_bar", "openmm_flexible_rigid_bar",
                                         "openmm_scalar_molecular_bar", "kinetic_atomic_bar")}))  # fmt: skip
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("name")
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--frame", type=int, default=-1)
    p.add_argument("--run-toml", type=Path, required=True)
    p.add_argument("--temperature-K", type=float, required=True)
    p.add_argument("--seed", type=int, default=20261128)
    p.add_argument("--ucmd", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("bridge")
    b.add_argument("name")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--platform", default="CPU")
    b.add_argument("--precision", default="double")
    b.add_argument("--threads", type=int, default=8)
    b.add_argument("--calls", type=int, default=10)
    a = ap.parse_args()
    return prepare(a) if a.cmd == "prepare" else bridge(a)


if __name__ == "__main__":
    raise SystemExit(main())
