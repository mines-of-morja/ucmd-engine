"""The gas-phase package of a liquid package: its first molecule, non-periodic, centred.

    python3 validation/drude-gas/gas_package.py LIQUID.ucsys OUT.ucsys

As the fixed-charge gas packages of the umbrella's EMC baseline
(studies/2026-11-27_emc-dhvap-baseline/make_packages.py): the same molecule type and force field,
copied, not retyped; the first molecule's coordinates, centred. Drude parameters stay with the
atoms (spec 0.2.0, system-package.md §5.4), so a polarizable liquid gives a polarizable molecule.
Positions hold the atoms only, as in any package. Needs NumPy; check the result with
`ucmd check OUT.ucsys`.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def main(src: Path, out: Path) -> None:
    doc = json.loads((src / "system.json").read_text())
    if len(doc["components"]) != 1:
        raise SystemExit("expected a one-component liquid")
    name = doc["components"][0]["molecule_type"]
    n = len(doc["molecule_types"][name]["atoms"])
    x = np.load(src / "positions.npy")[:n]
    x = x - x.mean(axis=0)
    out.mkdir(parents=True)
    doc.update(name=f"{doc.get('name', name)}_gas", periodicity=[False, False, False],
               cell_nm=None, components=[{"molecule_type": name, "count": 1}],
               atom_count=n)  # fmt: skip
    doc["provenance"] = {
        "created_by": "ucmd-engine validation/drude-gas/gas_package.py",
        "created_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "derived_from": {
            "package": src.name,
            "system_json_sha256": hashlib.sha256((src / "system.json").read_bytes()).hexdigest(),
        },
        "notes": "first molecule of the liquid package, centred; gas phase for the enthalpy of "
        "vaporization",
    }
    (out / "system.json").write_text(json.dumps(doc, indent=1, sort_keys=True))
    np.save(out / "positions.npy", x)
    print(f"{out}: 1 {name}, {n} atoms, not periodic")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
