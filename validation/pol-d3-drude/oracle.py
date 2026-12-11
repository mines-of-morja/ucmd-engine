"""Li+-EC energy and forces from the M4-0 assembly, the oracle of the bridge's Drude model.

    UMBRELLA/tools/oracle/.venv/bin/python oracle.py UMBRELLA

tools/ffcheck/li_binding_drude.py of the umbrella repo assembles OPLS&Pol from the transcribed
SI tables with explicit pair lists, independently of the bridge (its code and its numbers: the
charges, polarizabilities, LJ and Drude constants here come from its own tables, not from the
fixture). It is evaluated in its "screened" reading at a fixed geometry: Li+ and the first EC of
bridge/tests/data/drude-ec2-lipf6.ucsys, every particle displaced at random by 0.002 nm (seed 5,
as `displaced` in bridge/tests/test_drude.py). Writes bridge/tests/data/drude_oracle.json.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit

UMBRELLA = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(UMBRELLA / "tools/ffcheck"))
import li_binding_drude as m4  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "bridge/tests/data"
FIXTURE = DATA / "drude-ec2-lipf6.ucsys"


def main() -> None:
    # Li+ and one EC as a spec 0.1 package: topology and bonded terms only
    doc = json.loads((FIXTURE / "system.json").read_text())
    doc["spec_version"] = "0.1.0"
    doc["cell_nm"], doc["periodicity"] = None, [False] * 3
    doc["components"] = [{"molecule_type": t, "count": 1} for t in ("Li", "EC")]
    doc["atom_count"] = 11
    del doc["molecule_types"]["PF6"]
    for key in ("drude", "lj_species_scale"):
        del doc["forcefield"][key]
    for mt in doc["molecule_types"].values():
        for atom in mt["atoms"]:
            atom.pop("drude", None)
    x = np.load(FIXTURE / "positions.npy")
    x = np.vstack([x[:1], x[8:18]])  # Li+ | (PF6-: 1-7) | EC | (EC: 18-27)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "li_ec.ucsys"
        path.mkdir()
        (path / "system.json").write_text(json.dumps(doc))
        np.save(path / "positions.npy", x)
        top = m4.load_topology(path)
    ec = doc["molecule_types"]["EC"]
    elements = [a["element"] for a in ec["atoms"]]
    bonds = [tuple(b["atoms"]) for b in ec["bonds"]]
    params = m4.load_parameters()
    labels = m4.label_atoms("EC", elements, bonds)
    solvent = list(range(1, 11))
    lj = dict(zip(solvent, m4.paper_lj(labels, "EC"), strict=True))
    lj[0] = m4.paper_lj_li()
    li = params["ions"]["Li+"]
    system = m4.build(
        top, solvent_atoms=solvent, li=0, solvent_name="EC",
        sites_params=m4.species_sites("EC", labels, elements, bonds, params),
        li_params=(li["atoms"][0]["q"], li["A"] * m4.NM_PER_ANGSTROM**3),
        decouple=[], exclusion="screened", tt=True, lj_override=lj,
    )  # fmt: skip
    # positions in the extended order of the spec: atoms, then Drude particles by atom
    carriers = sorted(system.drude_of)
    extended = np.vstack([x, x[carriers]])
    extended += np.random.default_rng(5).normal(size=extended.shape) * 0.002
    order = [*range(11), *(system.drude_of[i] for i in carriers)]  # extended -> M4-0 particle
    own = np.empty_like(extended)
    own[order] = extended
    ctx = mm.Context(system.system, mm.VerletIntegrator(0.001),
                     mm.Platform.getPlatformByName("Reference"))  # fmt: skip
    ctx.setPositions(own)
    s = ctx.getState(getEnergy=True, getForces=True)
    energy = s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    f = s.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    out = {
        "source": "validation/pol-d3-drude/oracle.py: tools/ffcheck/li_binding_drude.py, "
        "exclusion=screened, tt=True, paper charges and LJ; OpenMM Reference",
        "openmm": mm.__version__,
        "energy_kjmol": energy,
        "positions_nm": extended.tolist(),
        "forces_kjmol_nm": np.asarray(f)[order].tolist(),
    }
    (DATA / "drude_oracle.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"E = {energy:.10f} kJ/mol, |F|max = {np.abs(f).max():.6f} kJ/mol/nm")


if __name__ == "__main__":
    main()
