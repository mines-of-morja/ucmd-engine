"""POL-D3: what the complete Drude model costs on the GPU, against the plain LJ model.

    python timing.py LJ_PACKAGE DRUDE_PACKAGE --platform HIP --out timing.json

Both models are built by the bridge itself (model.build_system), so this times what a run computes:
- `lj`: the M1 package with the bridge's Nose-Hoover chain, as in production;
- `lj-nh`: the same with OpenMM's own NoseHooverIntegrator, to see the integrator's share;
- `drude`: the complete model: PME over cores and Drude particles, LJ with K_LJ and tail, springs,
  Thole on all Drude pairs, Li+ damping, DrudeNoseHooverIntegrator, no wall;
- `drude-1.2`: the same with OPLS&Pol's 1.2 nm cutoff instead of 1.4 nm.
1 fs, 293.15 K, tau 0.1 ps (Drude particles 1 K, 0.05 ps, the values of SI Note 11).

Rule (AI-2 section 2.1): cost_vs_lj of `drude` at most 4. Each row also says whether the run stayed
finite, its temperatures and the largest core-Drude distance; a timing of a collapsed system
does not count (`valid`).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import openmm as mm

from ucmd_bridge.constants import BOLTZMANN_KJMOL_K
from ucmd_bridge.drude import (
    atom_velocities,
    core_drude_distances,
    drude_temperature,
    kinetic_parts,
    relax_drudes,
    start_positions,
    start_velocities,
)
from ucmd_bridge.integrators import nose_hoover_chain
from ucmd_bridge.model import NonbondedSettings, build_system
from ucmd_bridge.package import load

T_K, TAU_PS, DT_PS, CHAIN = 293.15, 0.1, 0.001, 3
DRUDE_T_K, DRUDE_TAU_PS = 1.0, 0.05
LIMIT = 4.0
RUNAWAY_NM = 0.05  # a Drude particle this far from its core means a collapse
VARIANTS = ("lj", "lj-nh", "drude", "drude-1.2")


def value(q) -> float:
    return float(q._value) if hasattr(q, "_value") else float(q)


def time_variant(name: str, package: Path, args: argparse.Namespace) -> dict:
    top = load(package)
    if (top.drude is not None) != name.startswith("drude"):
        raise SystemExit(f"{package} is not a package for variant {name}")
    cutoff = 1.2 if name.endswith("1.2") else 1.4
    settings = NonbondedSettings(cutoff_nm=cutoff, dispersion_correction=True, coulomb="pme")
    system, _ = build_system(top, settings)
    system.addForce(mm.CMMotionRemover(100))
    masses = np.array([system.getParticleMass(i)._value for i in range(system.getNumParticles())])
    dof = 3 * top.n_atoms - 3
    if top.drude is not None:
        integrator = mm.DrudeNoseHooverIntegrator(
            T_K, 1 / TAU_PS, DRUDE_T_K, 1 / DRUDE_TAU_PS, DT_PS, CHAIN
        )
        integrator.setMaxDrudeDistance(0.0)
    elif name == "lj-nh":
        integrator = mm.NoseHooverIntegrator(T_K, 1 / TAU_PS, DT_PS, CHAIN)
    else:
        integrator = nose_hoover_chain(DT_PS, T_K, TAU_PS, CHAIN, dof, False)
    gpu = args.platform in ("HIP", "OpenCL", "CUDA")
    platform = mm.Platform.getPlatformByName(args.platform)
    context = mm.Context(system, integrator, platform, {"Precision": "mixed"} if gpu else {})
    x = top.positions_nm
    if top.drude is not None:  # as a run starts
        x = relax_drudes(system, top, start_positions(top, x), "CPU", top.cell_nm)
    context.setPositions(x)
    context.setVelocitiesToTemperature(T_K, 20261211)
    if top.drude is not None:
        v = np.asarray(context.getState(getVelocities=True).getVelocities(asNumpy=True)._value)
        context.setVelocities(start_velocities(top, atom_velocities(top, masses, v)))
    integrator.step(args.warmup)  # kernels compiled, neighbour lists built, start relaxed
    context.getState(getEnergy=True)
    t0 = time.perf_counter()
    integrator.step(args.steps)
    energy = value(context.getState(getEnergy=True).getPotentialEnergy())
    wall = time.perf_counter() - t0
    state = context.getState(getPositions=True, getVelocities=True)
    v = np.asarray(state.getVelocities(asNumpy=True)._value)
    k_atoms, k_drude = kinetic_parts(top, masses, v)
    row = {
        "variant": name, "cutoff_nm": cutoff, "steps": args.steps, "wall_s": round(wall, 3),
        "ns_per_day": round(args.steps * DT_PS * 1e-3 / wall * 86400.0, 2),
        "n_particles": len(masses), "potential_kjmol": energy,
        "temperature_K": round(2 * k_atoms / (dof * BOLTZMANN_KJMOL_K), 2),
        "valid": bool(np.isfinite(energy)),
    }  # fmt: skip
    if top.drude is not None:
        d = core_drude_distances(top, np.asarray(state.getPositions(asNumpy=True)._value))
        row["drude_temperature_K"] = round(drude_temperature(top, k_drude), 3)
        row["max_core_drude_nm"] = round(float(d.max()), 5)
        row["valid"] = row["valid"] and float(d.max()) < RUNAWAY_NM
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("lj_package", type=Path)
    ap.add_argument("drude_package", type=Path)
    ap.add_argument("--platform", default="HIP")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for name in args.variants:
        package = args.drude_package if name.startswith("drude") else args.lj_package
        rows.append(time_variant(name, package, args))
        print(json.dumps(rows[-1]), flush=True)
    speed = {r["variant"]: r["ns_per_day"] for r in rows}
    result = {
        "lj_package": str(args.lj_package), "drude_package": str(args.drude_package),
        "platform": args.platform, "openmm": mm.__version__, "rows": rows,
    }  # fmt: skip
    if {"lj", "drude"} <= speed.keys():
        result["cost_vs_lj"] = {
            n: round(speed["lj"] / s, 3) for n, s in speed.items() if n != "lj"
        }  # fmt: skip
        result["within_limit"] = result["cost_vs_lj"]["drude"] <= LIMIT
    result["valid"] = all(r["valid"] for r in rows)
    print(json.dumps({k: result.get(k) for k in ("cost_vs_lj", "within_limit", "valid")}))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    raise SystemExit(0 if result["valid"] else 1)


if __name__ == "__main__":
    main()
