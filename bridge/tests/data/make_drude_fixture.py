"""Writes drude-ec2-lipf6.ucsys, the Drude test fixture (POL-D3). Test data, not a model choice.

    python make_drude_fixture.py M1_PACKAGE.ucsys OPLS_POL_DIR

- M1_PACKAGE: a 1 M LiPF6 EC:EMC package of the M1 model (study 2026-11-28_box-size-1M-nvt1x,
  minimized system s1). Taken from it: the molecule types Li, PF6 and EC (bonded terms, masses;
  EC: Caleman OPLS-AA, PF6: CL&P) and one Li+ with its nearest PF6- and its two nearest EC.
- OPLS_POL_DIR: docs/research/opls-pol of the umbrella repo (the transcribed tables of Wang & Wu,
  npj Comput. Mater. 12, 248 (2026), SI Tables 7-10 and Fig. 2). Taken from it: charges q',
  polarizabilities, LJ and K_LJ.
- From the same SI: U = K_D d^2 with K_D = 500 kcal/mol/A^2 (so k = 2 K_D in the package's
  U = k d^2 / 2), Drude mass 0.4 amu, Thole a = 2.6 with cutoff 1.2 nm, Tang-Toennies b = 4.5 /A,
  c = 1.0, N = 4 on Li+ (Eqs. 9, 15-17).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from ucmd_bridge.constants import COULOMB_KJMOL_NM_E2

KCAL = 4.184  # thermochemical calorie (exact)
K_SPRING = 2.0 * 500.0 * KCAL * 100.0  # kJ/mol/nm^2
BOX_NM = 3.0
COUNTS = {"Li": 1, "PF6": 1, "EC": 2}
SPECIES = {"Li": "Li+", "PF6": "PF6-", "EC": "EC"}


def labels(name: str, mt: dict) -> list[str]:
    """Table 7/8 label of every template atom, from element and bonding."""
    elements = [a["element"] for a in mt["atoms"]]
    if name != "EC":
        return [{"P": "P", "F": "FP", "Li": "Li"}[e] for e in elements]
    nb: list[list[int]] = [[] for _ in elements]
    for b in mt["bonds"]:
        i, j = b["atoms"]
        nb[i].append(j)
        nb[j].append(i)
    out = []
    for i, e in enumerate(elements):
        carbonyl_c = e == "C" and sum(elements[k] == "O" for k in nb[i]) == 3
        out.append({"H": "H21", "C": "C22" if carbonyl_c else "C21",
                    "O": "O22" if len(nb[i]) == 1 else "O21"}[e])  # fmt: skip
    return out


def main() -> None:
    source, tables = Path(sys.argv[1]), Path(sys.argv[2])
    doc = json.loads((source / "system.json").read_text())
    params = json.loads((tables / "parameters.json").read_text())
    lj = json.loads((tables / "lj.json").read_text())
    x = np.load(source / "positions.npy")
    box = np.diag(np.array(doc["cell_nm"]))

    # one Li+ and its nearest molecules, whole, around the Li+
    start, offset = {}, 0
    for c in doc["components"]:
        start[c["molecule_type"]] = offset
        offset += c["count"] * len(doc["molecule_types"][c["molecule_type"]]["atoms"])
    li = x[start["Li"]]
    picked = {"Li": [li[None, :]]}
    for name in ("PF6", "EC"):
        n = len(doc["molecule_types"][name]["atoms"])
        count = next(c["count"] for c in doc["components"] if c["molecule_type"] == name)
        found = []
        for k in range(count):
            mol = x[start[name] + k * n : start[name] + (k + 1) * n]
            mol = mol - box * np.round((mol - mol[0]) / box)
            mol = mol - box * np.round((mol.mean(0) - li) / box)
            found.append((float(np.linalg.norm(mol - li, axis=1).min()), k, mol))
        found.sort(key=lambda t: t[:2])
        picked[name] = [mol for _, _, mol in found[: COUNTS[name]]]
    positions = np.vstack([mol for name in COUNTS for mol in picked[name]])
    positions += BOX_NM / 2 - positions.mean(0)

    types, molecule_types = {}, {}
    for name in COUNTS:
        mt = doc["molecule_types"][name]
        lab = labels(name, mt)
        table = params["molecules"].get(name) or params["ions"][SPECIES[name]]
        rows = {a["label"]: a for a in table["atoms"]}
        for i, atom in enumerate(mt["atoms"]):
            alpha = rows[lab[i]]["alpha"]
            if alpha is None:  # Li+: only the total polarizability is printed
                alpha = table["A"]
            for b in mt["bonds"]:
                if i in b["atoms"]:
                    other = b["atoms"][1 - b["atoms"].index(i)]
                    if mt["atoms"][other]["element"] == "H":
                        alpha += rows[lab[other]]["alpha"]
            atom["charge_e"] = rows[lab[i]]["q"]
            atom["type"] = f"{name}.{lab[i]}"
            t = lj["types"][lj["sites"][SPECIES[name]][lab[i]]]
            types[atom["type"]] = {
                "epsilon_kjmol": t["epsilon_kcalmol"] * KCAL,
                "sigma_nm": t["sigma_A"] * 0.1,
            }
            if atom["element"] != "H":
                q = -math.sqrt(alpha * 1e-3 * K_SPRING / COULOMB_KJMOL_NM_E2)
                atom["drude"] = {
                    "charge_e": q, "k_kjmol_nm2": K_SPRING, "mass_amu": 0.4, "thole_a": 2.6,
                }  # fmt: skip
        molecule_types[name] = mt
    name_of = {v: k for k, v in SPECIES.items()}
    scale = [
        {"molecule_types": [name_of[p["species_1"]], name_of[p["species_2"]]],
         "epsilon_scale": p["K_LJ"]}
        for p in params["pairs"]
        if "K_LJ" in p and p["species_1"] in name_of and p["species_2"] in name_of
    ]  # fmt: skip
    out_doc = {
        "format": "ucmd-system",
        "spec_version": "0.2.0",
        "name": "drude-ec2-lipf6",
        "description": "Test fixture of the bridge's Drude backend: see make_drude_fixture.py",
        "units": doc["units"],
        "periodicity": doc["periodicity"],
        "cell_nm": (np.eye(3) * BOX_NM).tolist(),
        "atom_count": len(positions),
        "molecule_types": molecule_types,
        "components": [{"molecule_type": k, "count": n} for k, n in COUNTS.items()],
        "forcefield": {
            **{k: doc["forcefield"][k] for k in ("combination_rule", "scale_14_coulomb",
                                                 "scale_14_lj")},
            "name": "test data: OPLS&Pol SI Tables 7-10 and Fig. 2; bonded terms of the M1 package",
            "atom_types": types,
            "drude": {
                "thole_screening": "all-drude-pairs",
                "thole_cutoff_nm": 1.2,
                "damping": [{"form": "tang-toennies", "core_types": ["Li.Li"],
                             "b_per_nm": 45.0, "c": 1.0, "order": 4}],
            },
            "lj_species_scale": scale,
        },
        "provenance": {
            "created_by": "bridge/tests/data/make_drude_fixture.py (test data, not a model)",
            "created_utc": "2026-12-11T00:00:00Z",
            "sources": [
                {"what": "charges q', polarizabilities, K_LJ (SI Tables 7-10), LJ (SI Fig. 2), "
                 "K_D, Drude mass, Thole and Tang-Toennies constants (SI Note 2)",
                 "citation": "C. Wang, Q. Wu, npj Comput. Mater. 12, 248 (2026)",
                 "doi": "10.1038/s41524-026-02118-6"},
                {"what": "bonded terms, masses and start geometry",
                 "citation": "UnitcellMD M1 package (study 2026-11-28_box-size-1M-nvt1x): "
                 + doc["forcefield"]["name"]},
            ],
        },
    }  # fmt: skip
    out = Path(__file__).parent / "drude-ec2-lipf6.ucsys"
    out.mkdir(exist_ok=True)
    (out / "system.json").write_text(json.dumps(out_doc, indent=1) + "\n")
    np.save(out / "positions.npy", positions)
    print(len(positions), "atoms;", scale)


if __name__ == "__main__":
    main()
