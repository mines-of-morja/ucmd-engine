"""The i-PI provider against ASE's real `SocketClient` (PLAN.md E3.1).

ASE's Lennard-Jones over the socket is compared with the engine's own, on the argon fixture,
cubic and sheared. Criteria, fixed before the first run: relative differences of energy, forces
(max over rms) and virial at most 1e-10; runs agree; a client without stress is refused unless
`virial = false`; a killed client gives an error and an emergency checkpoint.

Usage: python check.py UCMD_BINARY SPEC_DIR WORKDIR (needs ASE and NumPy). The same file is the
client: python check.py client PACKAGE (--unix NAME | --port N) [--no-stress] [--die-after N]
"""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

TOLERANCE = 1e-10
# ASE's name `x` is the socket /tmp/ipi_x
SOCKET_NAME = f"ucmd_val_{os.getpid()}"
LJ = '[[providers]]\nkind = "lennard-jones"\ncutoff_nm = 0.85\ncutoff_mode = "potential-shift"\n'


def pin_constants():
    """CODATA 2018 with bohr and hartree as tabulated in spec/units.md §2 (ADR 0007)."""
    import ase.units

    for key, value in ase.units.create_units("2018").items():
        setattr(ase.units, key, value)
    ase.units.Bohr = 0.529177210903
    ase.units.Hartree = ase.units.Ha = 4.3597447222071e-18 / 1.602176634e-19


def client(argv):
    p = argparse.ArgumentParser()
    p.add_argument("package")
    p.add_argument("--unix")
    p.add_argument("--port", type=int)
    p.add_argument("--no-stress", action="store_true")
    p.add_argument("--die-after", type=int)
    a = p.parse_args(argv)
    pin_constants()
    from ase import Atoms, units
    from ase.calculators.lj import LennardJones
    from ase.calculators.socketio import SocketClient

    package = Path(a.package)
    cell = np.array(json.loads((package / "system.json").read_text())["cell_nm"])
    positions = np.load(package / "positions.npy")

    class Counting(LennardJones):
        calls = 0

        def calculate(self, *args, **kwargs):
            type(self).calls += 1
            if a.die_after is not None and self.calls > a.die_after:
                os._exit(1)
            super().calculate(*args, **kwargs)

    atoms = Atoms(f"Ar{len(positions)}", positions=positions * 10, cell=cell * 10, pbc=True)
    atoms.calc = Counting(sigma=3.4, epsilon=120.0 * units.kB, rc=8.5, smooth=False)
    address = {"unixsocket": a.unix} if a.unix else {"host": "127.0.0.1", "port": a.port}
    for _ in range(1000):
        try:
            c = SocketClient(**address)
            break
        except OSError:
            time.sleep(0.01)
    c.run(atoms, use_stress=not a.no_stress)


def run_toml(directory, package, provider, steps=0, extra=""):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "run.toml").write_text(
        f'spec_version = "0.1.0"\nsystem = "{os.path.relpath(package, directory)}"\n'
        f'[run]\nintegrator = "velocity-verlet"\ntimestep_fs = 4.0\nsteps = {steps}\nseed = 11\n'
        '[velocities]\ngenerate = "maxwell-boltzmann"\ntemperature_K = 94.4\n'
        f'{extra}\n{provider}\n[output]\ndirectory = "out"\n'
        '[output.thermo]\nfile = "thermo.tsv"\nevery = 1\n'
        '[output.checkpoint]\nfile = "checkpoint.ucchk"\nevery = 1000\n'
    )
    return directory / "run.toml"


def ipi(address=None, extra=""):
    where = f"port = {address}" if address else f'socket = "/tmp/ipi_{SOCKET_NAME}"'
    return f'[[providers]]\nkind = "i-pi"\n{where}\ntimeout_ms = 20000\n{extra}'


def ucmd_with_client(ucmd, command, package, port=None, client_args=()):
    """Run `ucmd command` with a client beside it; returns the finished ucmd process."""
    server = subprocess.Popen(
        [ucmd, *map(str, command)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    path = Path(f"/tmp/ipi_{SOCKET_NAME}")
    for _ in range(1000):
        if port is not None or path.exists() or server.poll() is not None:
            break
        time.sleep(0.01)
    where = ["--port", str(port)] if port else ["--unix", SOCKET_NAME]
    c = subprocess.Popen(
        [sys.executable, __file__, "client", str(package), *where, *client_args],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    out, err = server.communicate(timeout=600)
    try:
        c.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        c.kill()
    return subprocess.CompletedProcess(command, server.returncode, out, err), c.returncode


def thermo(run):
    lines = (run.parent / "out" / "thermo.tsv").read_text().splitlines()
    names = lines[0].lstrip("# ").split("\t")
    data = np.array([[float(x) for x in ln.split("\t")] for ln in lines[1:]])
    return {n: data[:, k] for k, n in enumerate(names)}


def sheared(package, target):
    """The same fractional coordinates in a cell with b_x = 0.25 a_x."""
    shutil.copytree(package, target)
    doc = json.loads((target / "system.json").read_text())
    cell = np.array(doc["cell_nm"])
    new = cell.copy()
    new[1, 0] = 0.25 * cell[0, 0]
    x = np.load(target / "positions.npy") @ np.linalg.inv(cell) @ new
    np.save(target / "positions.npy", x.astype("<f8"))
    doc["cell_nm"] = new.tolist()
    (target / "system.json").write_text(json.dumps(doc, indent=1))
    return target


def main(ucmd, spec, work):
    work = Path(work).resolve()
    failures = []

    def verdict(name, ok):
        print(f"  -> {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(name)

    cubic = work / "cubic.ucsys"
    shutil.copytree(Path(spec) / "fixtures/valid/argon-864", cubic)
    packages = {"cubic": cubic, "sheared": sheared(cubic, work / "sheared.ucsys")}

    print("== single points: ASE over the socket against the engine's Lennard-Jones")
    for name, package in packages.items():
        reports, forces = {}, {}
        for how, provider in [("engine", LJ), ("socket", ipi())]:
            run = run_toml(work / f"sp_{name}_{how}", package, provider)
            f = run.parent / "forces.npy"
            command = ["singlepoint", run, "--forces", f]
            if how == "engine":
                p = subprocess.run([ucmd, *map(str, command)], capture_output=True, text=True)
            else:
                p, _ = ucmd_with_client(ucmd, command, package)
            assert p.returncode == 0, p.stderr
            reports[how], forces[how] = json.loads(p.stdout), np.load(f)
        a, b = reports["engine"], reports["socket"]
        de = abs(b["energy_kjmol"] / a["energy_kjmol"] - 1)
        rms = np.sqrt(np.mean(forces["engine"] ** 2))
        df = np.abs(forces["socket"] - forces["engine"]).max() / rms
        wa, wb = (
            np.array(
                next(v for k, v in r.items() if k.startswith("virial") and isinstance(v, list))
            )
            for r in (a, b)
        )
        dw = np.abs(wb - wa).max() / np.abs(wa).max()
        print(f"  {name}: energy {de:.1e}, forces {df:.1e}, virial {dw:.1e} (relative)")
        verdict(f"single point {name}", max(de, df, dw) <= TOLERANCE)

    print("== runs: the same trajectory through the socket as in process")
    csvr = '[thermostat]\nkind = "csvr"\ntemperature_K = 94.4\ntau_ps = 0.5\n'
    npt = csvr + (
        '[barostat]\nkind = "c-rescale"\npressure_bar = 100.0\ntau_ps = 1.0\n'
        "compressibility_per_bar = 2e-4\n"
    )
    for name, extra, package in [("nve", "", cubic), ("npt_sheared", npt, packages["sheared"])]:
        results = {}
        for how, provider in [("engine", LJ), ("socket", ipi())]:
            run = run_toml(work / f"{name}_{how}", package, provider, 200, extra)
            if how == "engine":
                p = subprocess.run([ucmd, "run", str(run)], capture_output=True, text=True)
            else:
                p, code = ucmd_with_client(ucmd, ["run", run], package)
                print(f"  {name}: client exit status {code}")
            assert p.returncode == 0, p.stderr
            results[how] = thermo(run)
        columns = ["potential_kjmol", "kinetic_kjmol", "pressure_bar", "volume_nm3"]
        worst = {c: np.abs(results["socket"][c] - results["engine"][c]).max() for c in columns}
        print(
            f"  {name}: 200 steps, max difference "
            + ", ".join(f"{c} {v:.1e}" for c, v in worst.items())
        )
        scale = {c: max(np.abs(results["engine"][c]).max(), 1.0) for c in columns}
        verdict(f"run {name}", all(worst[c] / scale[c] <= 1e-8 for c in columns))

    print("== TCP")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    run = run_toml(work / "tcp", cubic, ipi(port))
    p, _ = ucmd_with_client(ucmd, ["singlepoint", run], cubic, port=port)
    print(f"  singlepoint exit status {p.returncode}")
    verdict("tcp", p.returncode == 0 and "energy_kjmol" in p.stdout)

    print("== a client that computes no stress")
    run = run_toml(work / "nostress", cubic, ipi(), 5)
    p, _ = ucmd_with_client(ucmd, ["run", run], cubic, client_args=["--no-stress"])
    print(f"  exit status {p.returncode}: {p.stderr.strip().splitlines()[-1][:150]}")
    verdict("zero virial refused", p.returncode != 0 and "all-zero virial" in p.stderr)
    run = run_toml(work / "novirial", cubic, ipi(extra="virial = false\n"), 5)
    p, _ = ucmd_with_client(ucmd, ["run", run], cubic, client_args=["--no-stress"])
    nan = p.returncode == 0 and np.isnan(thermo(run)["pressure_bar"]).all()
    print(f"  virial = false: exit status {p.returncode}, pressure column all nan: {nan}")
    verdict("virial = false", bool(nan))

    print("== client killed in the 21st evaluation")
    run = run_toml(work / "killed", cubic, ipi(), 100)
    p, _ = ucmd_with_client(ucmd, ["run", run], cubic, client_args=["--die-after", "20"])
    emergency = run.parent / "out" / "checkpoint.emergency.ucchk"
    print(f"  exit status {p.returncode}: {p.stderr.strip().splitlines()[-1][:200]}")
    print(f"  emergency checkpoint written: {emergency.is_file()}")
    verdict("killed client", p.returncode != 0 and emergency.is_file())

    left = Path(f"/tmp/ipi_{SOCKET_NAME}")
    print(f"== socket removed afterwards: {not left.exists()}")
    verdict("socket removed", not left.exists())
    print("ALL PASS" if not failures else f"FAILED: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    if sys.argv[1] == "client":
        client(sys.argv[2:])
    else:
        sys.exit(main(*sys.argv[1:4]))
