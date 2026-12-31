"""`ucmd-openmm run`: a run.toml on OpenMM, e.g. on a GPU (PLAN.md E3.7, ADR 0010).

    ucmd-openmm run RUN_TOML --reference DIR [--platform OpenCL] [--precision double]
                             [--device 0] [--restart CHECKPOINT] [--force]

`ucmd run` starts this program when the machine profile selects `[backend] kind = "openmm"`.

- **Model identity:** it first evaluates the configuration in `--reference` (written by `ucmd run`
  with the CPU reference backend) and refuses to run unless energy and forces agree within the
  tolerances given there (ADR 0010: 1e-6 and 1e-5 relative), with forces to 2e-4 in mixed or
  single precision (ADR 0012, FORCE_TOLERANCE). On a GPU in double precision the energy offset of
  OpenMM's 32-bit charge storage is computed from the package, printed and subtracted, and the
  same limit holds for the rest (charge_storage.py; note of 2026-12-31 in ADR 0012).
- **The engine's integrators:** velocity Verlet, the Nosé–Hoover chain and Langevin BAOAB run as
  OpenMM CustomIntegrators with the engine's operator splittings and full-step velocities
  (`integrators.py`). OpenMM's own integrators keep half-step velocities, and their thermostat
  would sample a slightly different ensemble at 1 fs.
- **Other algorithms where needed:** C-rescale → MonteCarloBarostat (the same
  isothermal-isobaric ensemble, validated for argon in validation/npt-argon). CSVR: refused.
- **Pressure:** OpenMM has no virial. The thermo column holds the molecular pressure of
  MonteCarloBarostat.computeCurrentPressure every `--pressure-every` steps (a numerical volume
  derivative, about 70 ms each), and nan in between. It is evaluated on the current state in a
  second context that never steps (pressure.py): asked of the stepping GPU context the value
  drifted upward at fixed volume (study 2026-11-23_water-pressure-vs-density). Its mean equals
  the atomic virial pressure in equilibrium; its fluctuations are smaller.
- **Pressure tensor (spec 0.1.1, V-1):** with `[output.thermo] pressure_tensor` every thermo row
  holds the atomic tensor of the engine's definition, from central differences of the energy
  under six affine strains in a third context that never steps (pressure.py, TensorProbe), and
  `pressure_bar` is its trace / 3 there, as the spec requires. The molecular pressure then goes
  only to `pressure_molecular_bar`. Systems with constraints are refused (E_UNSUPPORTED).
- **Drude particles and pressure (POL-D3p):** NPT with Drude particles uses the same
  MonteCarloBarostat, which moves each molecule rigidly; a Drude particle belongs to its core's
  molecule, so the barostat never changes a core–Drude vector (the spec leaves this open). The
  pressure tensor runs over all particles, cores and Drude particles (units.md §4), with the
  Thole/Tang–Toennies kernel shifted at its cutoff in the probe and the LJ tail with K_LJ.
- **Drude particles (spec 0.2.0, POL-D3):** the model of `drude.py` with OpenMM's
  DrudeNoseHooverIntegrator (dual Nosé–Hoover, run.toml `[drude]`), or velocity Verlet without a
  thermostat. The hard wall is off: OpenMM reflects Drude particles without reporting it, and the
  spec refuses a wall that is not counted. A fresh run starts with the Drude particles relaxed
  in the field of the atoms (drude.relax_drudes: from the cores, the Drude thermostat diverges
  in a large system). The conformance check needs a reference single point
  in the extended order (atoms, then Drude particles), as `ucmd run` writes it; without one the
  run is refused.
- **Outputs** in the spec formats (thermo table, H5MD or extended XYZ), restartable from this
  backend's own checkpoint file (OpenMM's checkpoint behind a JSON header). SIGINT/SIGTERM stop
  gracefully with a checkpoint and exit status 128 + signal.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import signal
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import __version__
from .charge_storage import charge_storage_offset, predicts_offset
from .constants import BAR_PER_KJMOL_NM3, BOLTZMANN_KJMOL_K
from .drude import (
    atom_forces,
    atom_velocities,
    barostat_scales_particles,
    core_drude_distances,
    drude_temperature,
    kinetic_parts,
    relax_drudes,
    split_drude_pairs,
    start_positions,
    start_velocities,
)
from .drude_scf import (
    DRUDE_DYNAMICS,
    SCF_MAX_ITERATIONS,
    SCF_TOLERANCE_KJMOL_NM,
    check_drude_groups,
    check_scf,
    scf_integrator,
    scf_statistics,
    scf_system,
    set_scf_variables,
    zero_drude_velocities,
)
from .identity import DEFAULT_MAX_MOVE_NM, Tracker
from .integrators import bath_energy, langevin_baoab, nose_hoover_chain, velocity_verlet
from .model import ModelError, NonbondedSettings, build_system, tail_virial_v
from .package import ATOMIC_NUMBER, Topology
from .package import load as load_package
from .pressure import TENSOR_STRAIN, PressureProbe, TensorDiagnostics, TensorProbe

MAGIC = b"UCMDOMM1\n"
# spec 0.1.1 thermo columns of the symmetrized tensor and their element
TENSOR_COLUMNS = {
    "pressure_xx_bar": (0, 0), "pressure_yy_bar": (1, 1), "pressure_zz_bar": (2, 2),
    "pressure_xy_bar": (0, 1), "pressure_xz_bar": (0, 2), "pressure_yz_bar": (1, 2),
}  # fmt: skip
# V-1 validation only: a file for the molecular tensor and Σ F⊗F/m at every tensor row
DIAGNOSTICS_ENV = "UCMD_BRIDGE_TENSOR_DIAGNOSTICS"
# ADR 0012 (precision tiers): the model-identity check of a mixed-precision run allows larger
# pointwise force differences (single-precision forces: 5.5e-5 measured for the electrolyte);
# mixed precision itself is admitted by a statistical comparison with double precision.
FORCE_TOLERANCE = {"double": None, "mixed": 2e-4, "single": 2e-4}
SYMBOL = {z: s for s, z in ATOMIC_NUMBER.items()}
# Molecule identity (identity.py): positions are read at least every 250 steps, OpenMM's reorder
# interval, so at most one reorder lies between two reads, and at least every 0.025 ps, so that
# two neighbouring identical molecules cannot be confused after a reorder. The time limit matters
# for light, fast molecules (a swap of two water molecules 0.28 nm apart is ambiguous once each
# has moved about 0.15 nm): SPC/Fw water read every 0.25 ps failed the ambiguity check within the
# first ps (2026-11-21), every 0.125 ps ran 250 ps without a label correction, every 0.1 ps ran
# the NPT start of rung W but failed 3 of 3 NVT starts at 2.6, 3.6 and 5.1 ps (2026-11-23).
TRACK_EVERY_STEPS = 250
TRACK_EVERY_PS = 0.025
# The start of a run from a packed and minimized box is violent for a few ps: two of three NVT
# starts of 512 SPC/Fw water failed the ambiguity check at 2.6 and 3.6 ps with reads every
# 0.1 ps (2026-11-23). During the first TRACK_WARMUP_PS the positions are read ten times as
# often (about 500 reads of a few thousand atoms, negligible against the run).
TRACK_WARMUP_PS = 5.0
TRACK_WARMUP_EVERY_PS = 0.01


def track_every_steps(dt_ps: float, time_ps: float | None = None) -> int:
    """Steps between two position reads for identity tracking (≥ 1). With `time_ps` inside the
    warm-up (the first TRACK_WARMUP_PS of the run) the interval is ten times shorter."""
    warm = time_ps is not None and time_ps < TRACK_WARMUP_PS - 1e-9
    every_ps = TRACK_WARMUP_EVERY_PS if warm else TRACK_EVERY_PS
    return max(1, min(TRACK_EVERY_STEPS, int(every_ps / dt_ps + 1e-9)))


class ConfigError(ValueError):
    """The run.toml asks for something this backend does not implement."""


# Every output this backend writes: the tables of run.toml's [output] and their keys (spec
# run-config.md, `directory` besides). Anything else is refused, never ignored (invariant 7):
# `ucmd` checks run.toml against its own spec version and starts the bridge the machine profile
# names, which may be older. UnitcellMD#117: a bridge that did not know `velocities` and
# `forces` ran `velocities = true` to the end with exit status 0 and no velocities.
OUTPUT_KEYS = {
    "trajectory": ("file", "every", "velocities", "forces", "precision"),
    "thermo": ("file", "every", "pressure_tensor", "pressure_molecular"),
    "checkpoint": ("file", "every"),
}


def check_output_keys(output: dict) -> None:
    """Refuse an [output] key or table this backend does not write (E_UNSUPPORTED)."""
    if not isinstance(output, dict):
        raise ConfigError("E_SCHEMA  output must be a table")
    unknown = sorted(set(output) - set(OUTPUT_KEYS) - {"directory"})
    if unknown:
        raise ConfigError(
            f"E_UNSUPPORTED  [output] {', '.join(unknown)}: the OpenMM backend (ucmd-bridge "
            f"{__version__}) does not write this; remove it or use a backend that writes it"
        )
    for table, keys in OUTPUT_KEYS.items():
        given = output.get(table)
        if given is None:
            continue
        if not isinstance(given, dict):
            raise ConfigError(f"E_SCHEMA  [output] {table} must be a table")
        unknown = sorted(set(given) - set(keys))
        if unknown:
            raise ConfigError(
                f"E_UNSUPPORTED  [output.{table}] {', '.join(unknown)}: the OpenMM backend "
                f"(ucmd-bridge {__version__}) does not write this; remove it or use a backend "
                "that writes it"
            )


@dataclass
class Plan:
    run_toml: Path
    raw: dict
    dt_ps: float
    steps: int
    seed: int
    integrator: str
    thermostat: dict | None
    barostat: dict | None
    velocities: dict | None
    remove_com_every: int
    provider: dict
    out_dir: Path
    thermo: dict | None
    trajectory: dict | None
    checkpoint: dict | None
    drude: dict | None  # the `[drude]` table (spec 0.2.0)

    @property
    def temperature_K(self) -> float | None:
        return None if self.thermostat is None else float(self.thermostat["temperature_K"])

    def fingerprint(self) -> str:
        """SHA-256 of the configuration without the run length (as the engine's)."""
        doc = json.loads(json.dumps(self.raw))
        doc.get("run", {}).pop("steps", None)
        return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def check_constraint_start(top: Topology) -> None:
    """As the reference backend (E2.5 design §2): start positions more than 1 % off a constraint
    length mean the package geometry does not fit its constraints."""
    x = np.asarray(top.positions_nm)
    worst = 0.0
    for i, j, length in top.constraints:
        d = x[i] - x[j]
        if top.cell_nm is not None:
            cell = np.asarray(top.cell_nm)
            s = d @ np.linalg.inv(cell)
            d = (s - np.round(s)) @ cell
        worst = max(worst, abs(float(np.linalg.norm(d)) - length) / length)
    if worst > 0.01:
        raise ConfigError(
            f"the start positions miss the constraints by up to {100 * worst:.1f} % of a "
            "constraint length; the package geometry does not fit its constraints"
        )


def read_plan(run_toml: Path, drude_dynamics: str = "extended") -> Plan:
    """run.toml as this backend runs it. `drude_dynamics` is the bridge option of the same name
    (`--drude-dynamics`, umbrella ADR 0032): "extended" (default) or "scf"."""
    with run_toml.open("rb") as fh:
        raw = tomllib.load(fh)
    run = raw["run"]
    providers = raw.get("providers", [])
    if len(providers) != 1:
        raise ConfigError("the OpenMM backend runs exactly one [[providers]] table")
    thermostat = raw.get("thermostat")
    integrator = run["integrator"]
    if thermostat and thermostat["kind"] == "csvr":
        raise ConfigError(
            'CSVR has no OpenMM equivalent; use kind = "nose-hoover-chain" (or the CPU backend)'
        )
    if thermostat and thermostat["kind"] == "langevin" and integrator != "langevin-baoab":
        raise ConfigError('a langevin thermostat needs integrator = "langevin-baoab"')
    if integrator not in ("velocity-verlet", "langevin-baoab"):
        raise ConfigError(f"integrator {integrator!r}")
    barostat = raw.get("barostat")
    if barostat is not None:
        if barostat.get("coupling", "isotropic") != "isotropic":
            raise ConfigError("anisotropic pressure coupling is not implemented")
        if thermostat is None:
            raise ConfigError("a barostat needs a thermostat")
    if raw.get("momentum", {}).get("remove_angular"):
        raise ConfigError("remove_angular is not implemented in the OpenMM backend")
    output = raw.get("output", {})
    check_output_keys(output)
    trajectory = output.get("trajectory") or {}
    if str(trajectory.get("file", "")).endswith(".xyz"):
        for key in ("velocities", "forces"):
            if trajectory.get(key):
                raise ConfigError(
                    f"E_UNSUPPORTED  [output.trajectory] {key}: an .xyz trajectory holds positions "
                    "only; use a .h5 file"
                )
    return Plan(
        run_toml=run_toml,
        raw=raw,
        dt_ps=float(run["timestep_fs"]) / 1000.0,
        steps=int(run["steps"]),
        seed=int(run["seed"]),
        integrator=integrator,
        thermostat=thermostat,
        barostat=barostat,
        velocities=raw.get("velocities"),
        remove_com_every=int(raw.get("momentum", {}).get("remove_com_every", 0)),
        provider=providers[0],
        out_dir=run_toml.parent / output.get("directory", "out"),
        thermo=output.get("thermo"),
        trajectory=output.get("trajectory"),
        checkpoint=output.get("checkpoint"),
        drude=read_drude_table(raw, drude_dynamics),
    )


def read_drude_table(raw: dict, drude_dynamics: str = "extended") -> dict | None:
    """The `[drude]` table of run.toml, checked against spec 0.2.0, run-config.md.

    With `drude_dynamics = "scf"` a langevin thermostat is accepted with the keys the spec
    requires for it (`temperature_K`, `friction_per_ps`); the Born–Oppenheimer dynamics do not use
    them (no Drude thermostat), which the run log and the provenance say (ADR 0032, item 3:
    the spec key that would replace them is proposed, not made)."""
    table = raw.get("drude")
    if table is None:
        return None
    if str(raw.get("spec_version", "")).split(".")[:2] != ["0", "2"]:
        raise ConfigError("E_SCHEMA  [drude] needs spec_version 0.2")
    known = {"temperature_K", "tau_ps", "friction_per_ps", "max_distance_nm"}
    if set(table) - known:
        raise ConfigError(f"E_SCHEMA  [drude]: unknown keys {sorted(set(table) - known)}")
    for key in known:
        if key in table and not float(table[key]) > 0.0:
            raise ConfigError(f"E_SCHEMA  [drude] {key} must be > 0")
    if "max_distance_nm" in table:
        raise ConfigError(
            "E_UNSUPPORTED  [drude] max_distance_nm: OpenMM reflects Drude particles at the wall "
            "without reporting it, so the events cannot be counted; remove the key (the thermo "
            "column drude_max_distance_nm shows a runaway)"
        )
    thermostat = raw.get("thermostat")
    kind = None if thermostat is None else thermostat["kind"]
    if kind is None:
        wrong = {"temperature_K", "tau_ps", "friction_per_ps"} & set(table)
        if wrong:
            raise ConfigError(f"[drude] {', '.join(sorted(wrong))}: the run has no [thermostat]")
    elif kind == "nose-hoover-chain":
        missing = {"temperature_K", "tau_ps"} - set(table)
        if missing or "friction_per_ps" in table:
            raise ConfigError("[drude] needs temperature_K and tau_ps with nose-hoover-chain, "
                              "and no friction_per_ps")  # fmt: skip
    elif kind == "langevin" and drude_dynamics == "scf":
        missing = {"temperature_K", "friction_per_ps"} - set(table)
        if missing or "tau_ps" in table:
            raise ConfigError("[drude] needs temperature_K and friction_per_ps with langevin, "
                              "and no tau_ps")  # fmt: skip
    else:
        raise ConfigError(
            f"E_UNSUPPORTED  [drude] with kind = {kind!r}: this backend runs Drude particles with "
            "nose-hoover-chain"
        )
    return table


def check_drude_run(plan: Plan, top: Topology, drude_dynamics: str = "extended") -> None:
    """What a package with Drude particles asks of run.toml, and what this backend leaves out."""
    if (top.drude is None) != (plan.drude is None):
        raise ConfigError(
            "E_INCOMPATIBLE  a package with Drude particles needs a [drude] table in run.toml, "
            "and [drude] needs such a package"
        )
    if drude_dynamics == "scf":
        check_scf_run(plan, top)
        return
    if top.drude is None:
        return
    if plan.thermostat is not None and plan.thermostat["kind"] != "nose-hoover-chain":
        raise ConfigError("E_UNSUPPORTED  Drude particles run with nose-hoover-chain")
    if plan.thermostat is None and plan.integrator != "velocity-verlet":
        raise ConfigError("E_UNSUPPORTED  Drude particles run with velocity-verlet")
    if top.constraints:
        raise ConfigError("E_UNSUPPORTED  Drude particles together with constraints")


def check_scf_run(plan: Plan, top: Topology) -> None:
    """Born–Oppenheimer Drude dynamics (`--drude-dynamics scf`, ADR 0032) is for one
    molecule in the gas phase: Langevin BAOAB or NVE, nothing that would need more."""
    what = []
    if top.cell_nm is not None:
        what.append("a periodic package")
    if plan.barostat is not None:
        what.append("a barostat")
    if top.constraints:
        what.append("constraints")
    if plan.remove_com_every:
        what.append("remove_com_every > 0")
    kind = None if plan.thermostat is None else plan.thermostat["kind"]
    if kind not in (None, "langevin"):
        what.append(f"the {kind} thermostat")
    if kind is None and plan.integrator != "velocity-verlet":
        what.append(f"integrator {plan.integrator!r} without a thermostat")
    if what:
        raise ConfigError(
            "E_UNSUPPORTED  --drude-dynamics scf (gas phase: one non-periodic molecule, Langevin "
            f"BAOAB or NVE) with {', '.join(what)}"
        )


# POL-D3p: how the barostat treats core–Drude pairs (spec 0.2.0 does not say; ADR 0026 "Not
# covered"). OpenMM's MonteCarloBarostat moves every molecule rigidly with its centre; OpenMM's
# molecules include the DrudeForce pairs, so each Drude particle moves with its core and the
# core–Drude vector is not scaled (checked at start, drude.split_drude_pairs).
DRUDE_BAROSTAT = (
    ", molecules scaled as rigid bodies about their centres; every Drude particle is in its "
    "core's molecule, so core–Drude vectors are not scaled"
)

DRUDE_NO_REFERENCE = (
    "conformance: this package has Drude particles, and the reference single point does not "
    "(it must hold positions and forces in the extended order, atoms then Drude particles). "
    "Without it the model of this run is not checked against the CPU engine: start the run with "
    "`ucmd run`"
)


def reference_has_drudes(reference: Path, n_particles: int) -> bool:
    """Does the reference single point cover every particle, Drude particles included?"""
    return len(np.load(reference / "positions.npy", mmap_mode="r")) == n_particles


def system_path(plan: Plan) -> Path:
    return plan.run_toml.parent / plan.raw["system"]


# -- checkpoints ----------------------------------------------------------------------------


def write_checkpoint(path: Path, meta: dict, blob: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(MAGIC + json.dumps(meta, sort_keys=True).encode() + b"\n" + blob)
        fh.flush()
    tmp.replace(path)


def read_checkpoint(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    if not data.startswith(MAGIC):
        raise ConfigError(f"{path}: not a checkpoint of the OpenMM backend")
    header, blob = data[len(MAGIC) :].split(b"\n", 1)
    return json.loads(header), blob


# -- the run ------------------------------------------------------------------------------


# Signals this soon after the first belong to the same request (as in `ucmd`): `timeout` sends
# SIGTERM twice in a row, to its child and to the process group.
SAME_REQUEST_S = 1.0


class Stop:
    """The first SIGINT or SIGTERM asks for a graceful stop; one that comes later than
    SAME_REQUEST_S after it ends the process at once."""

    def __init__(self) -> None:
        self.signal: int | None = None
        self.since = 0.0
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, self._handle)

    def _handle(self, signum, _frame) -> None:
        now = time.monotonic()
        if self.signal is None:
            self.signal, self.since = signum, now
        elif now - self.since >= SAME_REQUEST_S:
            raise SystemExit(128 + signum)


def environment() -> dict:
    """Software and hardware stack of this run (ADR 0012: environment pinning)."""
    import glob
    import platform as pyplatform

    out = {"python": pyplatform.python_version(), "host_kernel": pyplatform.release()}
    for pattern, key in (
        ("/opt/rocm-venv/lib/python*/site-packages/rocm_sdk_core-*.dist-info", "rocm_sdk"),
    ):
        found = glob.glob(pattern)
        if found:
            out[key] = Path(found[0]).name.split("-")[1].removesuffix(".dist-info")
    for var, key in (("UCMD_OPENMM_IMAGE", "image"), ("UCMD_OPENMM_IMAGE_ID", "image_id")):
        if os.environ.get(var):
            out[key] = os.environ[var]
    return out


def conformance(context, reference: Path, unit, precision: str, stored_in_32_bits=None) -> dict:
    """Evaluate the reference configuration and compare with the CPU reference backend.

    `stored_in_32_bits` is the System of `context` where OpenMM keeps its charges in 32 bits and
    computes in 64 (charge_storage.predicts_offset), else None. The offset of that storage is then
    computed from the System, never from the deviation, and the energy limit applies to what is
    left. No limit changes, and the forces are compared as they are."""
    import openmm as mm

    ref = json.loads((reference / "reference.json").read_text())
    positions = np.load(reference / "positions.npy")
    forces_ref = np.load(reference / "forces.npy")
    if ref.get("cell_nm") is not None:
        context.setPeriodicBoxVectors(*(mm.Vec3(*row) for row in ref["cell_nm"]))
    context.setPositions(positions)
    state = context.getState(getEnergy=True, getForces=True)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    e_ref = float(ref["energy_kjmol"])
    scale = max(abs(e_ref), 1.0)
    de = abs(energy - e_ref) / scale
    worst, largest = np.abs(forces - forces_ref).max(), np.abs(forces_ref).max()
    with np.errstate(divide="ignore"):  # no force in the reference: only the same forces agree
        df = float(worst / largest) if worst != 0.0 else 0.0
    result = {
        "conformance_energy_relative": de,
        "conformance_force_relative": df,
        "conformance_reference_engine": ref.get("engine", "?"),
        "reference_energy_kjmol": e_ref,
        "energy_kjmol": energy,
    }
    judged = de
    if stored_in_32_bits is not None:
        offset = charge_storage_offset(stored_in_32_bits, positions, ref.get("cell_nm")).total_kjmol
        rest = energy - e_ref - offset
        judged = abs(rest) / scale
        result["conformance_energy_offset_kjmol"] = offset
        result["conformance_energy_rest_kjmol"] = rest
        result["conformance_energy_rest_relative"] = judged
    force_tolerance = FORCE_TOLERANCE.get(precision) or ref["tolerance_force_relative"]
    result["conformance_force_tolerance"] = force_tolerance
    # written so that NaN fails: every comparison with it is false
    if not (judged <= ref["tolerance_energy_relative"] and df <= force_tolerance):
        raise ModelError(
            f"conformance check failed: energy {energy:.6f} vs {e_ref:.6f} kJ/mol "
            f"(relative {judged:.1e}, tolerance {ref['tolerance_energy_relative']:.0e}), "
            f"forces max relative {df:.1e} (tolerance {force_tolerance:.0e}, {precision})"
            f"{offset_text(result)}"
        )
    return result


def offset_text(check: dict) -> str:
    """Deviation, prediction and rest in kJ/mol, where a prediction was made; else nothing."""
    if "conformance_energy_offset_kjmol" not in check:
        return ""
    deviation = check["energy_kjmol"] - check["reference_energy_kjmol"]
    return (
        f"; energy deviation {deviation:+.6f} kJ/mol, predicted from the 32-bit charge storage "
        f"{check['conformance_energy_offset_kjmol']:+.6f}, rest "
        f"{check['conformance_energy_rest_kjmol']:+.6f} (the relative energy is the rest's)"
    )


def scf_provenance(plan: Plan, tolerance: float, max_iterations: int) -> dict:
    """Backend attributes of a run with `--drude-dynamics scf` (invariant 9; ADR 0032)."""
    if plan.thermostat is None:
        atoms = "velocity Verlet of the atoms (NVE on the Born–Oppenheimer surface)"
    else:
        atoms = (
            f"Langevin BAOAB of the atoms, {plan.temperature_K} K, friction "
            f"{plan.thermostat['friction_per_ps']} ps⁻¹"
        )
    unused = ""
    if plan.drude and plan.thermostat is not None:
        unused = (
            "; [drude] temperature_K and friction_per_ps of run.toml are not used (no Drude "
            "thermostat; the spec key that would replace them is proposed in ADR 0032)"
        )
    return {
        "drude_dynamics": "scf: Born–Oppenheimer, Drude particles relaxed before every force "
        "kick by preconditioned conjugate gradients to a force norm below "
        f"{tolerance:g} kJ/mol/nm (at most {max_iterations} "
        f"iterations, else the run stops), each atom with its full mass; {atoms}; pair kernels as "
        f"explicit pair lists (bridge option --drude-dynamics scf, ADR 0032){unused}",
        "drude_start": "Drude particles relaxed on the CPU platform with the atoms fixed, at rest",
        "drude_conformance": "checked",
    }


def drude_provenance(plan: Plan, integrator) -> dict:
    """Backend attributes of a Drude run (invariant 9)."""
    if plan.thermostat is None:
        dynamics = "velocity Verlet of cores and Drude particles (NVE of the extended system)"
    else:
        dynamics = (
            f"DrudeNoseHooverIntegrator, atoms {plan.temperature_K} K tau "
            f"{plan.thermostat['tau_ps']} ps, Drude {plan.drude['temperature_K']} K tau "
            f"{plan.drude['tau_ps']} ps, collision frequencies 1/tau, "
            f"max Drude distance {integrator.getMaxDrudeDistance()} (0: no wall)"
        )
    return {
        "drude_dynamics": dynamics,
        "drude_start": "Drude particles relaxed on the CPU platform with the atoms fixed, at rest "
        "relative to their cores",
        "drude_conformance": "checked",
    }


def run(args: argparse.Namespace) -> int:
    import openmm as mm
    from openmm import unit

    from .outputs import H5mdWriter, ThermoWriter, XyzWriter

    started = time.perf_counter()
    # Born–Oppenheimer Drude particles (bridge option, ADR 0032); callers that build their
    # own Namespace without these attributes get today's dynamics
    drude_dynamics = getattr(args, "drude_dynamics", "extended")
    scf_tolerance = getattr(args, "drude_scf_tolerance", SCF_TOLERANCE_KJMOL_NM)
    scf_max_iterations = getattr(args, "drude_scf_max_iterations", SCF_MAX_ITERATIONS)
    scf = drude_dynamics == "scf"
    if not (scf_tolerance > 0.0 and math.isfinite(scf_tolerance)) or scf_max_iterations < 1:
        raise ConfigError(
            "--drude-scf-tolerance must be a finite number > 0, --drude-scf-max-iterations ≥ 1"
        )
    plan = read_plan(Path(args.run_toml), drude_dynamics)
    track_steps = track_every_steps(plan.dt_ps)
    top: Topology = load_package(system_path(plan))
    check_drude_run(plan, top, drude_dynamics)
    n_atoms = top.n_atoms
    settings = NonbondedSettings.from_provider(plan.provider)
    system, electrostatics = build_system(top, settings)
    if scf:
        system = scf_system(system, top)
    masses = np.array([system.getParticleMass(i)._value for i in range(system.getNumParticles())])
    periodic = top.cell_nm is not None
    if (plan.thermo or {}).get("pressure_molecular") and not (periodic and args.pressure_every):
        # spec 0.1.3: refused rather than a column of NaN
        raise ConfigError(
            "E_UNSUPPORTED  [output.thermo] pressure_molecular: needs a periodic system and "
            "--pressure-every > 0"
        )
    want_tensor = bool((plan.thermo or {}).get("pressure_tensor"))
    if want_tensor and not periodic:
        raise ConfigError("E_UNSUPPORTED  [output.thermo] pressure_tensor needs a periodic system")
    if want_tensor and top.constraints:
        # spec 0.1.1: a backend that cannot compute the tensor refuses the run
        raise ConfigError(
            "E_UNSUPPORTED  [output.thermo] pressure_tensor: the OpenMM backend computes the "
            "tensor from energies and has no constraint virial; run on the CPU backend"
        )
    temperature = plan.temperature_K
    if plan.remove_com_every > 0:
        system.addForce(mm.CMMotionRemover(plan.remove_com_every))
    barostat, p0_kjmol_nm3 = None, 0.0
    if plan.barostat is not None:
        p0 = float(plan.barostat["pressure_bar"])
        barostat = mm.MonteCarloBarostat(p0, temperature, int(plan.barostat.get("every", 10)))
        p0_kjmol_nm3 = p0 / BAR_PER_KJMOL_NM3
    elif periodic:
        barostat = mm.MonteCarloBarostat(1.0, temperature or 300.0, 0)  # pressure only
    if barostat is not None:
        barostat.setRandomNumberSeed(plan.seed % 2**31)
        system.addForce(barostat)
    kind = None if plan.thermostat is None else plan.thermostat["kind"]
    langevin = kind == "langevin"
    com_removed = not (langevin and plan.remove_com_every == 0)
    dof = 3 * top.n_atoms - len(top.constraints) - (3 if com_removed else 0)
    chain = int(plan.thermostat.get("chain_length", 3)) if kind == "nose-hoover-chain" else 0
    constrained = bool(top.constraints)
    if constrained:
        check_constraint_start(top)
    if kind == "nose-hoover-chain":
        tau = float(plan.thermostat["tau_ps"])
    if scf:
        friction = float(plan.thermostat["friction_per_ps"]) if langevin else None
        integrator = scf_integrator(
            plan.dt_ps, temperature, friction, scf_tolerance, scf_max_iterations
        )  # fmt: skip
        if langevin:
            integrator.setRandomNumberSeed(plan.seed % 2**31)
    elif top.drude is not None and kind == "nose-hoover-chain":
        integrator = mm.DrudeNoseHooverIntegrator(
            temperature, 1.0 / tau, float(plan.drude["temperature_K"]),
            1.0 / float(plan.drude["tau_ps"]), plan.dt_ps, chain,
        )  # fmt: skip
        integrator.setMaxDrudeDistance(0.0)  # OpenMM's default is a silent wall at 0.02 nm
    elif kind == "nose-hoover-chain":
        integrator = nose_hoover_chain(plan.dt_ps, temperature, tau, chain, dof, constrained)
    elif langevin:
        friction = float(plan.thermostat["friction_per_ps"])
        integrator = langevin_baoab(plan.dt_ps, temperature, friction, constrained)
        integrator.setRandomNumberSeed(plan.seed % 2**31)
    else:
        integrator = velocity_verlet(plan.dt_ps, constrained)
    # RATTLE tolerance as the engine (1e-10 relative); single-precision positions cannot reach it
    constraint_tolerance = 1e-10 if args.precision == "double" else 1e-6
    integrator.setConstraintTolerance(constraint_tolerance)

    if scf and args.precision != "double":
        raise ConfigError("E_UNSUPPORTED  --drude-dynamics scf runs in double precision")
    if args.precision != "double" and plan.thermostat is None:
        raise ConfigError(
            f"{args.precision} precision is for thermostatted production runs (ADR 0012); "
            "NVE and validation runs use double"
        )
    platform = mm.Platform.getPlatformByName(args.platform)
    properties = {}
    if args.platform in ("OpenCL", "CUDA", "HIP"):
        properties["Precision"] = args.precision
        if args.device is not None:
            properties["DeviceIndex"] = args.device
    context = mm.Context(system, integrator, platform, properties)
    if scf:
        set_scf_variables(integrator, top, len(masses))
    if top.drude is not None and periodic:  # the barostat and molecular pressure need pairs
        split = split_drude_pairs(top, context.getMolecules())
        if split:
            raise ModelError(
                f"OpenMM puts {len(split)} Drude particles in another molecule than their cores "
                f"(first core {split[0]}): its barostat would scale core–Drude distances"
            )
        if barostat is not None and barostat_scales_particles(barostat):
            raise ModelError(
                "the MonteCarloBarostat scales every particle (scaleMoleculesAsRigid is false): "
                "it would scale core–Drude distances"
            )
    probe = PressureProbe(system, barostat, platform, properties) if barostat is not None else None
    tensor_probe = None
    diagnostics = None
    if want_tensor:
        probe_system, _ = build_system(top, settings, for_virial=True)
        tensor_probe = TensorProbe(
            probe_system, platform, properties, tail_virial_v(top, settings), TENSOR_STRAIN
        )
        if os.environ.get(DIAGNOSTICS_ENV):  # validation only (V-1), not a spec output
            diagnostics = TensorDiagnostics(
                Path(os.environ[DIAGNOSTICS_ENV]), top, args.restart is not None
            )
    device = ""
    for name in ("DeviceName", "OpenCLPlatformName"):
        with contextlib.suppress(Exception):
            device += context.getPlatform().getPropertyValue(context, name) + " "
    check = {}
    if top.drude is not None and (
        args.reference is None or not reference_has_drudes(Path(args.reference), len(masses))
    ):
        raise ModelError(DRUDE_NO_REFERENCE)
    elif args.reference is not None:
        stored = system if predicts_offset(args.platform, args.precision) else None
        check = conformance(context, Path(args.reference), unit, args.precision, stored)
    elif not args.no_conformance:
        raise ConfigError("--reference is required (written by `ucmd run`); see --no-conformance")

    # start state
    restart_step = None
    restart_slots = None
    if args.restart:
        meta, blob = read_checkpoint(Path(args.restart))
        if meta["system_sha256"] != top.system_sha256 and not args.force:
            raise ConfigError("E_RESTART_MISMATCH  the package differs from the checkpoint's")
        if meta["run_config_sha256"] != plan.fingerprint() and not args.force:
            raise ConfigError("E_RESTART_MISMATCH  the run configuration differs (use --force)")
        if meta.get("drude_dynamics", "extended") != drude_dynamics and not args.force:
            raise ConfigError(
                f"E_RESTART_MISMATCH  the checkpoint was written with --drude-dynamics "
                f"{meta.get('drude_dynamics', 'extended')} (use --force)"
            )
        context.loadCheckpoint(blob)
        restart_step = int(meta["step"])
        restart_slots = meta.get("identity_molecule_slots")  # absent in checkpoints before the fix
    else:
        if periodic:
            context.setPeriodicBoxVectors(*(mm.Vec3(*row) for row in top.cell_nm))
        start = top.positions_nm
        if top.drude is not None:
            cpu = args.platform if args.platform == "Reference" else "CPU"
            start = relax_drudes(system, top, start_positions(top, start), cpu, top.cell_nm)
        context.setPositions(start)
        # The centre of mass starts at rest in every run, also where `remove_com_every = 0` lets
        # Langevin dynamics move it later (run-config.md; `ucmd` does the same).
        if plan.velocities is not None:
            context.setVelocitiesToTemperature(
                float(plan.velocities["temperature_K"]), plan.seed % 2**31
            )
            if top.drude is not None:  # drawn for the atoms, with their total mass: the centre of
                v = context.getState(getVelocities=True).getVelocities(asNumpy=True)  # mass of
                v = np.asarray(v.value_in_unit(unit.nanometer / unit.picosecond))  # each pair
                v = v[:n_atoms] if scf else atom_velocities(top, masses, v)  # scf: core = atom
                v -= (top.masses_amu[:, None] * v).sum(0) / top.masses_amu.sum()
                context.setVelocities(start_velocities(top, v))
            else:
                v = context.getState(getVelocities=True).getVelocities(asNumpy=True)
                v = v.value_in_unit(unit.nanometer / unit.picosecond)
                v -= (top.masses_amu[:, None] * v).sum(0) / top.masses_amu.sum()
                context.setVelocities(v)
        elif top.velocities_nm_ps is not None:
            v = top.velocities_nm_ps
            v = v - (top.masses_amu[:, None] * v).sum(0) / top.masses_amu.sum()
            context.setVelocities(v if top.drude is None else start_velocities(top, v))
        if scf:  # the Drude particles carry no kinetic energy
            zero_drude_velocities(context, top)
        if constrained:  # the start on the constraints, as the reference backend (E2.5)
            context.applyConstraints(constraint_tolerance)
            context.applyVelocityConstraints(constraint_tolerance)
        context.setStepCount(0)
        context.setTime(0.0)
    step = context.getStepCount()
    if scf:  # on the start state: the relaxation must see every force on a Drude particle
        check_drude_groups(context, top)

    # outputs
    plan.out_dir.mkdir(parents=True, exist_ok=True)
    ref_engine = check.get("conformance_reference_engine", "ucmd ?")
    git_hash = ref_engine.split("(")[-1].rstrip(")") if "(" in ref_engine else "unknown"
    provenance = {
        "spec_version": plan.raw.get("spec_version", "0.1.0"),
        "engine_version": f"ucmd-bridge {__version__} (OpenMM {mm.__version__}); {ref_engine}",
        "engine_git_hash": git_hash,
        "system_sha256": top.system_sha256,
        "run_config_toml": plan.run_toml.read_text(),
        "backend": {
            "kind": "openmm",
            "openmm_version": mm.__version__,
            "platform": args.platform,
            "precision": args.precision,
            "device": device.strip(),
            "electrostatics": json.dumps(electrostatics),
            "barostat": ("MonteCarloBarostat" + (DRUDE_BAROSTAT if top.drude is not None else ""))
            if plan.barostat
            else "none",
            "pressure": "molecular, MonteCarloBarostat.computeCurrentPressure in a second context "
            "that never steps (pressure.py)",
            **(
                {
                    "pressure_tensor": "atomic, central differences of the energy under six "
                    f"affine strains (relative strain {TENSOR_STRAIN:g}) in a context that never "
                    "steps; LJ energy shifted inside the cutoff (no cutoff jumps) and the "
                    "engine's virial-route tail added (pressure.py TensorProbe); pressure_bar "
                    "is its trace / 3 on every thermo row"
                }
                if want_tensor
                else {}
            ),
            "constraints": f"{len(top.constraints)}, RATTLE in the CustomIntegrator, relative "
            f"tolerance {constraint_tolerance:g}"
            if constrained
            else "none",
            "identity_tracking": f"positions read every {track_steps} steps (every "
            f"{track_every_steps(plan.dt_ps, 0.0)} during the first {TRACK_WARMUP_PS:g} ps); "
            f"molecules matched by atom RMSD, limit {DEFAULT_MAX_MOVE_NM} nm (identity.py)",
            **(scf_provenance(plan, scf_tolerance, scf_max_iterations) if scf else {}),
            **(drude_provenance(plan, integrator) if top.drude is not None and not scf else {}),
            **environment(),
            **{k: v for k, v in check.items() if isinstance(v, (int, float, str))},
        },
    }
    # per-atom series of the trajectory besides the positions, and how a state returns them
    # (with Drude particles: the velocity of the core, the total force on core and Drude particle)
    vectors = {}
    if plan.trajectory and plan.trajectory.get("velocities"):
        vectors["velocity"] = lambda st: np.asarray(
            st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
        )[:n_atoms]
    if plan.trajectory and plan.trajectory.get("forces"):
        vectors["force"] = lambda st: atom_forces(
            top,
            np.asarray(
                st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
            ),
        )
    thermo = traj = None
    if plan.thermo:
        thermo = ThermoWriter(
            plan.out_dir / plan.thermo["file"], restart_step,
            bool(plan.thermo.get("pressure_molecular")), want_tensor, top.drude is not None,
        )  # fmt: skip
    if plan.trajectory:
        tpath = plan.out_dir / plan.trajectory["file"]
        if tpath.suffix == ".xyz":
            symbols = [SYMBOL.get(int(z), "X") for z in top.species]
            traj = XyzWriter(tpath, symbols, restart_step)
        else:
            traj = H5mdWriter(
                tpath, top, precision=plan.trajectory.get("precision", "float64"),
                provenance=provenance, restart_step=restart_step, vectors=tuple(vectors),
            )  # fmt: skip
            if restart_step is not None:
                traj.record_restart({"step": restart_step, "forced": bool(args.force),
                                     "engine_version": provenance["engine_version"]})  # fmt: skip
    ckpt_path = plan.out_dir / plan.checkpoint["file"] if plan.checkpoint else None
    emergency_path = (  # the names `ucmd` uses
        ckpt_path.with_suffix(".emergency.ucchk")
        if ckpt_path is not None
        else plan.out_dir / "emergency.ucchk"
    )
    every = {
        "thermo": int(plan.thermo["every"]) if plan.thermo else 0,
        "trajectory": int(plan.trajectory["every"]) if plan.trajectory else 0,
        "checkpoint": int(plan.checkpoint["every"]) if plan.checkpoint else 0,
    }
    pressure_every = args.pressure_every
    if every["thermo"] and pressure_every % every["thermo"]:
        pressure_every = max(every["thermo"], pressure_every // every["thermo"] * every["thermo"])

    tracker = Tracker(top.molecule_index, list(top.molecule_type), slots=restart_slots)
    if restart_step is not None:  # seed the labels before the first step (a fresh start does
        seed = context.getState(getPositions=True, enforcePeriodicBox=False)  # it in observe)
        x = np.asarray(seed.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        tracker.update(x[:n_atoms])

    def meta() -> dict:
        return {
            "identity_molecule_slots": tracker.slot.tolist(),
            "step": context.getStepCount(),
            "time_ps": context.getTime().value_in_unit(unit.picosecond),
            "system_sha256": top.system_sha256,
            "run_config_sha256": plan.fingerprint(),
            "platform": args.platform,
            "precision": args.precision,
            "openmm_version": mm.__version__,
            **({"drude_dynamics": "scf"} if scf else {}),
        }

    drude_max = [0.0]  # largest core–Drude distance on the observed rows (nm)

    def observe(s: int, last_good: list) -> None:
        need_traj = bool(every["trajectory"]) and s % every["trajectory"] == 0
        need_p = probe is not None and bool(pressure_every) and s % pressure_every == 0
        need_t = tensor_probe is not None and bool(every["thermo"]) and s % every["thermo"] == 0
        # the identity tracker on the rows it had before the tensor: on tensor-only rows it would
        # cost about 3 ms per read of the 1 M box (V-1), and reading more often adds nothing
        need_track = need_traj or need_p or s % track_every_steps(plan.dt_ps, s * plan.dt_ps) == 0
        need_d = top.drude is not None and bool(every["thermo"]) and s % every["thermo"] == 0
        need_d = need_d or (top.drude is not None and need_traj)  # the atoms' temperature
        need_pos = need_track or need_t or need_d
        state = context.getState(
            getEnergy=True, getPositions=need_pos,
            getVelocities=need_p or need_t or need_d or (need_traj and "velocity" in vectors),
            getForces=need_traj and "force" in vectors, enforcePeriodicBox=False,
        )  # fmt: skip
        k = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
        u = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        t_ps = state.getTime().value_in_unit(unit.picosecond)
        cell = None
        volume = None
        if periodic:
            box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
            cell = np.asarray(box)
            volume = float(abs(np.linalg.det(cell)))
        k_atoms, k_drude = k, 0.0
        if need_d:  # OpenMM's value leaves out the relative motion with its Drude integrator
            v = state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
            k_atoms, k_drude = kinetic_parts(top, masses, np.asarray(v))
            if scf:  # Drude particles at rest: no relative motion, the cores carry the atoms
                k_atoms, k_drude = k, 0.0
            k = k_atoms + k_drude  # units.md §4: K is that of all particles
        conserved = k + u
        if kind == "nose-hoover-chain" and top.drude is not None and s == 0:
            pass  # the chains start at rest; before a step OpenMM 8.6 crashes on the question
        elif kind == "nose-hoover-chain" and top.drude is not None:
            conserved += integrator.computeHeatBathEnergy().value_in_unit(unit.kilojoule_per_mole)
        elif kind == "nose-hoover-chain":
            conserved += bath_energy(integrator, chain)
        if plan.barostat is not None and volume is not None:
            conserved += p0_kjmol_nm3 * volume
        pressure = None
        if need_p:  # in a context that never steps (pressure.py), not in the stepping one
            pressure = probe(
                state.getPositions(asNumpy=True),
                state.getVelocities(asNumpy=True),
                state.getPeriodicBoxVectors(),
            )
        row = {
            "step": s, "time_ps": t_ps, "potential_kjmol": u, "kinetic_kjmol": k,
            "total_kjmol": k + u, "conserved_energy_kjmol": conserved,
            "temperature_K": 2.0 * k_atoms / (dof * BOLTZMANN_KJMOL_K), "pressure_bar": pressure,
            "volume_nm3": volume,
            # spec 0.1.3, written only when asked for: OpenMM's pressure is the molecular one, so
            # on this backend both columns show the same value (without the tensor)
            "pressure_molecular_bar": pressure,
        }  # fmt: skip
        if need_d:
            x = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            d_max = float(core_drude_distances(top, np.asarray(x)).max())
            drude_max[0] = max(drude_max[0], d_max)
            row["drude_temperature_K"] = drude_temperature(top, k_drude)
            row["drude_max_distance_nm"] = d_max
        if need_t:  # spec 0.1.1: the atomic tensor, and pressure_bar its trace / 3
            x_nm = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
            v_nm_ps = np.asarray(
                state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
            )
            if diagnostics is not None:
                groups = diagnostics.groups
                tensor, extra = tensor_probe.with_diagnostics(x_nm, v_nm_ps, cell, groups)
                diagnostics.write(s, t_ps, extra)
            else:
                tensor = tensor_probe.tensor(x_nm, v_nm_ps, cell)
            for name, (a, b) in TENSOR_COLUMNS.items():
                row[name] = float(tensor[a, b])
            row["pressure_bar"] = float(np.trace(tensor) / 3.0)
        if not all(math.isfinite(x) for x in (k, u)):
            raise ModelError(f"non-finite energy at step {s}")
        if thermo and every["thermo"] and s % every["thermo"] == 0:
            thermo.write(row)
        if need_track:
            raw = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            positions = tracker.update(np.asarray(raw)[:n_atoms])  # canonical order (invariant 4)
            if need_traj:
                if vectors:  # from the same state, so the same labels as the positions
                    perm = tracker.perm
                    frame = {name: np.asarray(read(state))[perm] for name, read in vectors.items()}
                    traj.write(s, t_ps, positions, cell, row, frame)
                else:
                    traj.write(s, t_ps, positions, cell, row)
                # for an emergency checkpoint: the state and its own step and labels
                last_good[0] = (meta(), context.createCheckpoint())
        if ckpt_path and every["checkpoint"] and s % every["checkpoint"] == 0 and s > 0:
            if last_good[0][0]["step"] != s:
                last_good[0] = (meta(), context.createCheckpoint())
            write_checkpoint(ckpt_path, *last_good[0])

    print(
        f"ucmd-openmm {__version__} (OpenMM {mm.__version__}, {args.platform} {args.precision}, "
        f"{device.strip()}): {top.n_atoms} atoms, steps {step}..{plan.steps}, N_dof = {dof}"
        + (" (restart)" if restart_step is not None else ""),
        file=sys.stderr, flush=True,
    )  # fmt: skip
    if check:
        judged = check.get("conformance_energy_rest_relative", check["conformance_energy_relative"])
        print(
            f"  conformance with {check['conformance_reference_engine']}: energy "
            f"{judged:.1e}, forces "
            f"{check['conformance_force_relative']:.1e} (relative){offset_text(check)}",
            file=sys.stderr, flush=True,
        )  # fmt: skip
    if scf:
        print(
            f"  drude dynamics: scf (Born–Oppenheimer), relaxed to a force norm below "
            f"{scf_tolerance:g} kJ/mol/nm within {scf_max_iterations} "
            "iterations"
            + ("; [drude] temperature_K and friction_per_ps are not used" if plan.drude and
               plan.thermostat is not None else ""),
            file=sys.stderr, flush=True,
        )  # fmt: skip
    stop = Stop()
    last_good = [(meta(), context.createCheckpoint())]
    first = step
    status = 0
    try:
        if restart_step is None:
            observe(step, last_good)
        events = [e for e in (*every.values(), pressure_every) if e]
        while step < plan.steps and stop.signal is None:
            events_now = [*events, track_every_steps(plan.dt_ps, step * plan.dt_ps)]
            nxt = min([plan.steps, *((step // e + 1) * e for e in events_now)])
            integrator.step(nxt - step)
            step = nxt
            if scf:
                check_scf(integrator, step)
            observe(step, last_good)
    except Exception as exc:  # OpenMM reports NaN coordinates etc. as exceptions
        write_checkpoint(emergency_path, *last_good[0])
        print(
            f"error: the OpenMM backend failed after step {step}: {exc}; the state of step "
            f"{last_good[0][0]['step']} is in {emergency_path}",
            file=sys.stderr,
        )
        status = 1
    # a stopped run always leaves its state, also without an [output.checkpoint] table
    final_path = ckpt_path or (emergency_path if stop.signal is not None else None)
    if status == 0 and final_path is not None:
        write_checkpoint(final_path, meta(), context.createCheckpoint())
    for w in (thermo, traj, diagnostics):
        if w is not None:
            w.close()
    elapsed = time.perf_counter() - started
    done = step - first
    rate = done * plan.dt_ps / elapsed * 86400 / 1000 if elapsed > 0 else 0.0
    if stop.signal is not None and status == 0:
        print(f"stopped by signal after step {step}; the state is in {final_path}", file=sys.stderr)
        return 128 + stop.signal
    print(
        f"identity: {tracker.exchanges} molecule labels corrected (worst match ratio "
        f"{tracker.worst_ratio:.2f})",
        file=sys.stderr,
    )
    if top.drude is not None:
        print(f"drude: largest core–Drude distance on the written rows {drude_max[0]:.5f} nm",
              file=sys.stderr)  # fmt: skip
    if scf:
        st = scf_statistics(integrator)
        print(
            f"drude scf: {st['relaxations']} relaxations, {st['iterations_mean']:.2f} iterations "
            f"on average, at most {st['iterations_max']}, {st['failures']} not converged",
            file=sys.stderr,
        )
    if status == 0:
        print(f"done: {done} steps in {elapsed:.2f} s ({rate:.1f} ns/day)", file=sys.stderr)
    return status


def probe(args: argparse.Namespace) -> int:
    """A short test run on the device: does it compute, and how fast? Exit 0 when it worked.

    Used before long GPU jobs. On 2026-11-18/19 the Radeon VII's compute queue stopped
    answering while a game started on the other card; a probe with a time limit (e.g.
    `timeout 300`) tells that apart from a slow run.
    """
    import openmm as mm

    n_side, spacing = 16, 0.38  # 4096 LJ particles on a lattice, roughly liquid argon
    box = n_side * spacing
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(box, 0, 0), mm.Vec3(0, box, 0), mm.Vec3(0, 0, box))
    lj = mm.NonbondedForce()
    lj.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    lj.setCutoffDistance(1.0)
    positions = []
    for i in range(n_side):
        for j in range(n_side):
            for k in range(n_side):
                system.addParticle(39.948)
                lj.addParticle(0.0, 0.34, 0.996)
                positions.append(mm.Vec3(i, j, k) * spacing)
    system.addForce(lj)
    integrator = mm.VerletIntegrator(0.002)
    platform = mm.Platform.getPlatformByName(args.platform)
    properties = {"Precision": args.precision} if args.platform in ("OpenCL", "CUDA", "HIP") else {}
    if args.device is not None and properties:
        properties["DeviceIndex"] = args.device
    context = mm.Context(system, integrator, platform, properties)
    context.setPositions(positions)
    context.setVelocitiesToTemperature(100.0, 1)
    t0 = time.perf_counter()
    integrator.step(args.steps)
    energy = context.getState(getEnergy=True).getPotentialEnergy()._value
    seconds = time.perf_counter() - t0
    device = ""
    with contextlib.suppress(Exception):
        device = context.getPlatform().getPropertyValue(context, "DeviceName")
    ok = math.isfinite(energy)
    print(json.dumps({"ok": ok, "platform": args.platform, "device": device,
                      "steps": args.steps, "seconds": round(seconds, 3)}))  # fmt: skip
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ucmd-openmm", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="run a run.toml on OpenMM")
    p.add_argument("run_toml")
    p.add_argument("--reference", help="reference single point written by `ucmd run`")
    p.add_argument("--no-conformance", action="store_true", help="tests only: skip the check")
    p.add_argument("--platform", default="OpenCL")
    p.add_argument("--precision", default="double", choices=["double", "mixed", "single"])
    p.add_argument("--device")
    p.add_argument("--restart")
    p.add_argument("--force", action="store_true")
    p.add_argument(
        "--drude-dynamics",
        choices=DRUDE_DYNAMICS,
        default="extended",
        help="extended (default): Drude particles with mass and their own thermostat; scf: "
        "Born–Oppenheimer, relaxed every step, for one molecule in the gas phase (ADR 0032)",
    )
    p.add_argument(
        "--drude-scf-tolerance",
        type=float,
        default=SCF_TOLERANCE_KJMOL_NM,
        help="scf: norm of the forces on all Drude particles after a relaxation, kJ/mol/nm "
        "(default proposed, pending the author)",
    )
    p.add_argument(
        "--drude-scf-max-iterations",
        type=int,
        default=SCF_MAX_ITERATIONS,
        help="scf: iterations of one relaxation before the run stops (default proposed, pending "
        "the author)",
    )
    p.add_argument(
        "--pressure-every",
        type=int,
        default=500,
        help="steps between pressure evaluations (each costs ~2 force evaluations)",
    )
    q = sub.add_parser("probe", help="a short test run on the device (health check)")
    q.add_argument("--platform", default="OpenCL")
    q.add_argument("--precision", default="mixed", choices=["double", "mixed", "single"])
    q.add_argument("--device")
    q.add_argument("--steps", type=int, default=2000)
    args = ap.parse_args(argv)
    if args.command == "probe":
        return probe(args)
    try:
        return run(args)
    except (ConfigError, ModelError, FileNotFoundError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
