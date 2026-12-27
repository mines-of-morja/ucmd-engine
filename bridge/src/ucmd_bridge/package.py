"""A spec v0.1 system package expanded to global atom indices (spec/system-package.md).

Exclusions and 1-4 pairs follow the shortest bond path within a molecule (path length 1-2
excluded, 3 scaled), as in the engine's force-field provider. Units are the spec's.

Spec 0.2 (the 0.2.0 proposal, system-package.md §5.4-5.5): optional Drude sites per atom,
`forcefield.drude` (Thole screening, Li⁺ Tang–Toennies damping) and `forcefield.lj_species_scale`
(K_LJ). A package without them is read
exactly as before. `DrudeSites` and `SpeciesScale` hold them in global indices.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_SYMBOLS = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge "
    "As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe"
)
ATOMIC_NUMBER = {s: z for z, s in enumerate(_SYMBOLS.split())}


@dataclass(frozen=True)
class PairTable:
    """LJ σ_ij (nm) and ε_ij (kJ/mol) per type pair, for packages with `pair_overrides`.

    Spec 0.1.2, system-package.md §5.2: the override where one is given, else the combination
    rule. `type_index[i]` is atom i's row; the tables are symmetric.
    """

    type_index: np.ndarray
    sigma_nm: np.ndarray
    epsilon_kjmol: np.ndarray


def combine(rule: str, s1: float, e1: float, s2: float, e2: float) -> tuple[float, float]:
    """σ_ij, ε_ij by the combination rule (spec §5.2)."""
    sigma = math.sqrt(s1 * s2) if rule == "geometric" else 0.5 * (s1 + s2)
    return sigma, math.sqrt(e1 * e2)


def pair_table(ff: dict, atom_types: list[str]) -> PairTable | None:
    """The type-pair table of a force-field block, or None without overrides."""
    overrides = ff.get("pair_overrides", [])
    if not overrides:
        return None
    names = sorted(ff["atom_types"])
    row = {t: k for k, t in enumerate(names)}
    n = len(names)
    sigma, epsilon = np.zeros((n, n)), np.zeros((n, n))
    for a, ta in enumerate(names):
        for b, tb in enumerate(names):
            la, lb = ff["atom_types"][ta], ff["atom_types"][tb]
            sigma[a, b], epsilon[a, b] = combine(
                ff["combination_rule"],
                la["sigma_nm"],
                la["epsilon_kjmol"],
                lb["sigma_nm"],
                lb["epsilon_kjmol"],
            )
    for k, o in enumerate(overrides):
        if o["types"][0] not in row or o["types"][1] not in row:
            raise ValueError(f"pair override {k} names an unknown atom type: {o['types']}")
        a, b = (row[t] for t in o["types"])
        sigma[a, b] = sigma[b, a] = o["sigma_nm"]
        epsilon[a, b] = epsilon[b, a] = o["epsilon_kjmol"]
    return PairTable(np.array([row[t] for t in atom_types]), sigma, epsilon)


@dataclass(frozen=True)
class DrudeSites:
    """The Drude particles of a package (spec 0.2 proposal), one per drude-carrying atom.

    The atom keeps its permanent charge q' (`charge_e`) and its total mass (`mass_amu`) in the
    package; the model puts q' − q_DP and m − m_D on the core and q_DP and m_D on the Drude
    particle. Arrays run over the Drude particles in canonical order of their cores.
    """

    atom: np.ndarray  # core atom index (int)
    charge_e: np.ndarray  # q_DP, e
    k_kjmol_nm2: np.ndarray  # spring constant k, U = ½ k d², kJ mol⁻¹ nm⁻²
    mass_amu: np.ndarray  # m_D, amu
    thole_a: np.ndarray  # Thole damping parameter a (dimensionless)
    thole_cutoff_nm: float
    damped: np.ndarray  # bool per atom (not per Drude): its type is a damped core type
    tt_b_per_nm: float | None = None  # Tang–Toennies b (nm⁻¹), c and order, if any atom is damped
    tt_c: float | None = None
    tt_order: int | None = None


@dataclass(frozen=True)
class SpeciesScale:
    """K_LJ (spec 0.2 proposal `forcefield.lj_species_scale`): the LJ ε of every pair of atoms in
    molecule types A and B is multiplied by K_AB. `group[i]` is atom i's row in `k`; molecule
    types the package does not list share the last row, with K = 1 to everything."""

    group: np.ndarray
    k: np.ndarray
    names: tuple[str, ...]


@dataclass(frozen=True)
class Topology:
    name: str
    system_json: str
    system_sha256: str
    positions_nm: np.ndarray
    velocities_nm_ps: np.ndarray | None
    cell_nm: np.ndarray | None
    masses_amu: np.ndarray
    charges_e: np.ndarray
    sigma_nm: np.ndarray
    epsilon_kjmol: np.ndarray
    species: np.ndarray
    molecule_index: np.ndarray
    combination_rule: str
    scale_14_lj: float
    scale_14_coulomb: float
    bonds: list
    angles: list
    periodic: list
    rb: list
    improper_periodic: list
    improper_harmonic: list
    excluded: list
    pairs14: list
    constraints: list
    molecule_type: tuple[str, ...] = ()  # per molecule, in canonical order
    pairs: PairTable | None = None  # only with pair overrides (spec 0.1.2)
    atom_type: tuple[str, ...] = ()  # per atom
    drude: DrudeSites | None = None  # spec 0.2 proposal
    species_scale: SpeciesScale | None = None  # spec 0.2 proposal

    @property
    def n_atoms(self) -> int:
        return len(self.masses_amu)


def _graph_distances(n: int, bonds: list[list[int]], limit: int = 3) -> dict[tuple[int, int], int]:
    neighbours: list[list[int]] = [[] for _ in range(n)]
    for i, j in bonds:
        neighbours[i].append(j)
        neighbours[j].append(i)
    out: dict[tuple[int, int], int] = {}
    for start in range(n):
        depth = {start: 0}
        frontier = [start]
        for d in range(1, limit + 1):
            nxt = []
            for a in frontier:
                for b in neighbours[a]:
                    if b not in depth:
                        depth[b] = d
                        nxt.append(b)
            frontier = nxt
        for b, d in depth.items():
            if b > start:
                out[(start, b)] = d
    return out


DRUDE_KEYS = {"charge_e", "k_kjmol_nm2", "mass_amu", "thole_a"}
FF_DRUDE_KEYS = {"thole_screening", "thole_cutoff_nm", "damping"}
DAMPING_KEYS = {"form", "core_types", "b_per_nm", "c", "order"}


def _drude_sites(doc: dict, ff: dict, atoms: list[dict], atom_types: list[str]) -> DrudeSites:
    """`DrudeSites` of the expanded atom list; checks the provisional format strictly."""
    block = ff.get("drude")
    if block is None:
        raise ValueError("atoms carry drude blocks but forcefield.drude is missing")
    if set(block) - FF_DRUDE_KEYS:
        raise ValueError(f"forcefield.drude: unknown keys {sorted(set(block) - FF_DRUDE_KEYS)}")
    if block.get("thole_screening") != "all-drude-pairs":
        raise ValueError(
            'forcefield.drude.thole_screening: the bridge implements "all-drude-pairs" only, '
            f"got {block.get('thole_screening')!r}"
        )
    cutoff = float(block["thole_cutoff_nm"])
    if not cutoff > 0.0:
        raise ValueError("forcefield.drude.thole_cutoff_nm must be > 0")
    damped_types: set[str] = set()
    tt: tuple[float, float, int] | None = None
    for k, d in enumerate(block.get("damping", [])):
        if set(d) - DAMPING_KEYS or d.get("form") != "tang-toennies":
            raise ValueError(f"forcefield.drude.damping[{k}]: only form tang-toennies with keys "
                             f"{sorted(DAMPING_KEYS)}")  # fmt: skip
        this = (float(d["b_per_nm"]), float(d["c"]), int(d["order"]))
        if not (this[0] > 0.0 and this[1] > 0.0 and this[2] >= 0):
            raise ValueError(f"forcefield.drude.damping[{k}]: b_per_nm > 0, c > 0, order ≥ 0")
        if tt is not None and this != tt:
            raise ValueError(
                "forcefield.drude.damping: entries with different (b, c, order) are not "
                "implemented (a pair of two damped cores would need a mixing rule)"
            )
        tt = this
        for t in d["core_types"]:
            if t not in ff["atom_types"]:
                raise ValueError(f"forcefield.drude.damping[{k}]: unknown atom type {t!r}")
            if t in damped_types:
                raise ValueError(f"E_DRUDE  atom type {t!r} appears in two damping entries")
            damped_types.add(t)
    index, q, kk, m, a = [], [], [], [], []
    for i, atom in enumerate(atoms):
        dr = atom.get("drude")
        if dr is None:
            if atom_types[i] in damped_types:
                raise ValueError(f"E_DRUDE  atom {i} is of a damped type but not polarizable")
            continue
        if set(dr) != DRUDE_KEYS:
            raise ValueError(f"atom {i}: a drude block has exactly the keys {sorted(DRUDE_KEYS)}")
        if not (dr["k_kjmol_nm2"] > 0.0 and 0.0 < dr["mass_amu"] < atom["mass_amu"]):
            raise ValueError(f"E_DRUDE  atom {i}: k > 0 and 0 < mass_amu < the atom's mass")
        if not dr["thole_a"] > 0.0:
            raise ValueError(f"atom {i}: thole_a must be > 0")
        if dr["charge_e"] == 0.0:
            raise ValueError(f"atom {i}: a Drude particle needs a non-zero charge")
        index.append(i)
        q.append(dr["charge_e"])
        kk.append(dr["k_kjmol_nm2"])
        m.append(dr["mass_amu"])
        a.append(dr["thole_a"])
    return DrudeSites(
        np.array(index, dtype=np.int64), np.array(q, dtype=float), np.array(kk, dtype=float),
        np.array(m, dtype=float), np.array(a, dtype=float), cutoff,
        np.array([t in damped_types for t in atom_types], dtype=bool),
        *(tt if tt is not None else (None, None, None)),
    )  # fmt: skip


def _species_scale(ff: dict, doc: dict, atom_mtype: list[str]) -> SpeciesScale | None:
    entries = ff.get("lj_species_scale")
    if not entries:
        return None
    names = sorted({n for e in entries for n in e["molecule_types"]})
    for n in names:
        if n not in doc["molecule_types"]:
            raise ValueError(f"lj_species_scale names an unknown molecule type {n!r}")
    row = {n: k for k, n in enumerate(names)}
    rest = len(names)
    k = np.ones((rest + 1, rest + 1))
    seen: set[tuple[int, int]] = set()
    for e in entries:
        if set(e) != {"molecule_types", "epsilon_scale"} or len(e["molecule_types"]) != 2:
            raise ValueError("lj_species_scale entries are {molecule_types: [A, B], epsilon_scale}")
        a, b = (row[n] for n in e["molecule_types"])
        if (min(a, b), max(a, b)) in seen:
            raise ValueError(f"lj_species_scale: the pair {e['molecule_types']} is given twice")
        seen.add((min(a, b), max(a, b)))
        if not e["epsilon_scale"] >= 0.0:
            raise ValueError("lj_species_scale: epsilon_scale must be ≥ 0")
        k[a, b] = k[b, a] = e["epsilon_scale"]
    group = np.array([row.get(n, rest) for n in atom_mtype], dtype=np.int64)
    return SpeciesScale(group, k, tuple(names))


def load(path: Path | str) -> Topology:
    """Read a parameterized spec 0.1 package with all its bonded terms (0.1.2: pair overrides);
    spec 0.2 (proposal): Drude sites, damping and K_LJ."""
    path = Path(path)
    raw = (path / "system.json").read_bytes()
    doc = json.loads(raw)
    version = doc.get("spec_version", "").split(".")[:2]
    if version not in (["0", "1"], ["0", "2"]):
        got = doc.get("spec_version")
        raise ValueError(f"the bridge reads spec 0.1 and 0.2 packages, got {got}")
    if any(doc["periodicity"]) and not all(doc["periodicity"]):
        raise ValueError(
            f"periodicity {doc['periodicity']}: OpenMM has no partially periodic systems (slabs)"
        )
    ff = doc.get("forcefield")
    if ff is None:
        raise ValueError("the OpenMM backend needs a parameterized package")
    if version == ["0", "1"] and ("drude" in ff or "lj_species_scale" in ff):
        raise ValueError("forcefield.drude and lj_species_scale need spec_version 0.2")
    masses, charges, sigma, epsilon, species, molecule, types = ([] for _ in range(7))
    bonds, angles, periodic, rb, imp_p, imp_h, excluded, pairs14, constraints = (
        [] for _ in range(9)
    )
    offset = 0
    molecule_count = 0
    molecule_type: list[str] = []
    atom_records: list[dict] = []
    atom_mtype: list[str] = []
    for component in doc["components"]:
        mtype = doc["molecule_types"][component["molecule_type"]]
        n = len(mtype["atoms"])
        distances = _graph_distances(n, [b["atoms"] for b in mtype["bonds"]])
        for _ in range(component["count"]):
            for atom in mtype["atoms"]:
                lj = ff["atom_types"][atom["type"]]
                types.append(atom["type"])
                masses.append(atom["mass_amu"])
                charges.append(atom.get("charge_e") or 0.0)
                sigma.append(lj["sigma_nm"])
                epsilon.append(lj["epsilon_kjmol"])
                species.append(ATOMIC_NUMBER.get(atom.get("element") or "X", 0))
                molecule.append(molecule_count)
                atom_records.append(atom)
                atom_mtype.append(component["molecule_type"])
            o = offset
            for b in mtype["bonds"]:
                if b["form"] != "harmonic":
                    raise ValueError(f"bond form {b['form']}")
                i, j = b["atoms"]
                bonds.append((o + i, o + j, b["params"]["r0_nm"], b["params"]["k_kjmol_nm2"]))
            for a in mtype.get("angles", []):
                i, j, k = a["atoms"]
                p = a["params"]
                angles.append(
                    (o + i, o + j, o + k, math.radians(p["theta0_deg"]), p["k_kjmol_rad2"])
                )
            for d in mtype.get("dihedrals", []):
                i, j, k, m = (o + x for x in d["atoms"])
                p = d["params"]
                if d["form"] == "periodic":
                    periodic.append(
                        (i, j, k, m, int(p["n"]), math.radians(p["phi0_deg"]), p["k_kjmol"])
                    )
                elif d["form"] == "ryckaert-bellemans":
                    rb.append((i, j, k, m, tuple(p[f"c{c}_kjmol"] for c in range(6))))
                elif d["form"] == "opls-fourier":
                    for nn, key, phase in (
                        (1, "v1_kjmol", 0.0),
                        (2, "v2_kjmol", math.pi),
                        (3, "v3_kjmol", 0.0),
                        (4, "v4_kjmol", math.pi),
                    ):
                        periodic.append((i, j, k, m, nn, phase, 0.5 * p[key]))
                else:
                    raise ValueError(f"dihedral form {d['form']}")
            for d in mtype.get("impropers", []):
                i, j, k, m = (o + x for x in d["atoms"])
                p = d["params"]
                if d["form"] == "periodic":
                    imp_p.append(
                        (i, j, k, m, int(p["n"]), math.radians(p["phi0_deg"]), p["k_kjmol"])
                    )
                elif d["form"] == "harmonic":
                    imp_h.append((i, j, k, m, math.radians(p["xi0_deg"]), p["k_kjmol_rad2"]))
                else:
                    raise ValueError(f"improper form {d['form']}")
            for (i, j), dist in distances.items():
                (excluded if dist <= 2 else pairs14).append((o + i, o + j))
            for c in mtype.get("constraints", []):
                i, j = c["atoms"]
                constraints.append((o + i, o + j, c["length_nm"]))
            offset += n
            molecule_count += 1
            molecule_type.append(component["molecule_type"])
    cell = None if doc["cell_nm"] is None else np.array(doc["cell_nm"], dtype=float)
    vfile = path / "velocities.npy"
    has_drude = any("drude" in a for a in atom_records)
    if has_drude and version != ["0", "2"]:
        raise ValueError("drude blocks need spec_version 0.2")
    if "drude" in ff and not has_drude:
        raise ValueError("forcefield.drude is present but no atom carries a drude block")
    drude = _drude_sites(doc, ff, atom_records, types) if has_drude else None
    return Topology(
        doc["name"],
        raw.decode("utf-8"),
        hashlib.sha256(raw).hexdigest(),
        np.load(path / "positions.npy"),
        np.load(vfile) if vfile.is_file() else None,
        cell,
        np.array(masses),
        np.array(charges),
        np.array(sigma),
        np.array(epsilon),
        np.array(species, dtype=np.int32),
        np.array(molecule, dtype=np.int64),
        ff["combination_rule"],
        float(ff["scale_14_lj"]),
        float(ff["scale_14_coulomb"]),
        bonds,
        angles,
        periodic,
        rb,
        imp_p,
        imp_h,
        excluded,
        pairs14,
        constraints,
        tuple(molecule_type),
        pair_table(ff, types),
        tuple(types),
        drude,
        _species_scale(ff, doc, atom_mtype),
    )
