"""A Drude package for timing only, from an M1 package. NOT a model and not for production.

    python provisional_package.py UMBRELLA M1_PACKAGE.ucsys OUT.ucsys

The R0 packages come from the builder's source `opls-pol` (POL-D2). Until they exist, this puts
OPLS&Pol's printed charges, polarizabilities, LJ and K_LJ (through tools/ffcheck/li_binding_drude.py
of the umbrella repo) on the molecules and the geometry of an M1 package, so that the timed model
has the real number of Drude particles and the real kernels. It stays provisional because

- K_LJ of PF6-/PF6- is not printed in the paper (SI Table 10); it is left at 1 here;
- the geometry and density are M1's, not equilibrated with this model.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path


def main() -> None:
    umbrella, source, out = (Path(a) for a in sys.argv[1:4])
    sys.path.insert(0, str(umbrella / "tools/ffcheck"))
    import li_binding_drude as m4

    params = m4.load_parameters()
    lj = json.loads(m4.LJ_TABLE.read_text(encoding="utf-8"))
    doc = json.loads((source / "system.json").read_text())
    k = 2.0 * m4.K_D_KJMOL_NM2  # U = K_D d^2 = k d^2 / 2
    species = {"Li": "Li+", "PF6": "PF6-", "EC": "EC", "EMC": "EMC"}
    types: dict[str, dict] = {}
    for name, mt in doc["molecule_types"].items():
        elements = [a["element"] for a in mt["atoms"]]
        bonds = [tuple(b["atoms"]) for b in mt["bonds"]]
        if name in ("Li", "PF6"):
            ion = params["ions"][species[name]]
            rows = {a["label"]: a for a in ion["atoms"]}
            labels = [{"Li": "Li", "P": "P", "F": "FP"}[e] for e in elements]
            sites = [(rows[x]["q"], (rows[x]["alpha"] or ion["A"]) * 1e-3) for x in labels]
        else:
            labels = m4.label_atoms(name, elements, bonds)
            sites = m4.species_sites(name, labels, elements, bonds, params)
        for atom, label, (q, alpha) in zip(mt["atoms"], labels, sites, strict=True):
            t = lj["types"][lj["sites"][species[name]][label]]
            atom["type"] = f"{name}.{label}"
            atom["charge_e"] = q
            types[atom["type"]] = {
                "sigma_nm": t["sigma_A"] * m4.NM_PER_ANGSTROM,
                "epsilon_kjmol": t["epsilon_kcalmol"] * m4.KCAL_IN_KJ,
            }
            if alpha is not None:
                atom["drude"] = {
                    "charge_e": -m4.drude_charge(alpha), "k_kjmol_nm2": k,
                    "mass_amu": m4.DRUDE_MASS_AMU, "thole_a": m4.THOLE_A,
                }  # fmt: skip
    short = {v: name for name, v in species.items()}
    ff = doc["forcefield"]
    ff["atom_types"] = types
    ff["name"] = "PROVISIONAL, timing only: validation/pol-d3-drude/provisional_package.py"
    ff.pop("pair_overrides", None)
    ff["drude"] = {
        "thole_screening": "all-drude-pairs",
        "thole_cutoff_nm": 1.2,
        "damping": [{"form": "tang-toennies", "core_types": ["Li.Li"],
                     "b_per_nm": m4.TT_B_PER_NM, "c": m4.TT_C, "order": 4}],
    }  # fmt: skip
    ff["lj_species_scale"] = [
        {"molecule_types": [short[p["species_1"]], short[p["species_2"]]],
         "epsilon_scale": p["K_LJ"]}
        for p in params["pairs"]
        if "K_LJ" in p and p["species_1"] in short and p["species_2"] in short
    ]  # fmt: skip
    doc["spec_version"] = "0.2.0"
    doc["name"] = "PROVISIONAL-drude-timing"
    doc["description"] = "Timing only (POL-D3), not a model; see provisional_package.py"
    out.mkdir(parents=True, exist_ok=True)
    (out / "system.json").write_text(json.dumps(doc, indent=1) + "\n")
    shutil.copyfile(source / "positions.npy", out / "positions.npy")
    n = sum(
        c["count"] * sum("drude" in a for a in doc["molecule_types"][c["molecule_type"]]["atoms"])
        for c in doc["components"]
    )
    print(f"{out}: {doc['atom_count']} atoms, {n} Drude particles; {ff['lj_species_scale']}")


if __name__ == "__main__":
    main()
