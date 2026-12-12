"""POL-D3p: SHA-256 of the OpenMM systems (model and pressure-tensor probe) and the virial-route
tail of packages, to compare two checkouts of the bridge (`main` before this task and this
branch). Run it with each checkout's environment and diff the outputs.

    python fingerprint.py PACKAGE.ucsys... > hashes.json
"""

from __future__ import annotations

import hashlib
import json
import sys

import openmm as mm

from ucmd_bridge.model import NonbondedSettings, build_system, tail_virial_v
from ucmd_bridge.package import load


def main() -> None:
    out = {"openmm": mm.__version__}
    for path in sys.argv[1:]:
        try:
            top = load(path)
        except ValueError as exc:  # e.g. an unparameterized package
            out[path] = {"not loaded": str(exc)}
            continue
        if top.cell_nm is None:
            settings = NonbondedSettings(cutoff_nm=None)
        else:
            edge = min(top.cell_nm[d][d] for d in range(3))
            settings = NonbondedSettings(cutoff_nm=min(1.4, 0.45 * edge), coulomb="pme",
                                         dispersion_correction=True)  # fmt: skip
        row = {}
        for for_virial in (False, True):
            system, _ = build_system(top, settings, for_virial=for_virial)
            text = mm.XmlSerializer.serialize(system).encode()
            row[f"xml_for_virial_{for_virial}"] = hashlib.sha256(text).hexdigest()
        try:
            row["tail_virial_v"] = tail_virial_v(top, settings)
        except ValueError as exc:  # main before POL-D3p refuses Drude packages and K_LJ here
            row["tail_virial_v"] = f"refused: {exc}"
        out[path] = row
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
