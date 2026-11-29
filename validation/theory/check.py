"""The equations of docs/theory.md, implemented independently and compared with `ucmd`.

Small synthetic systems; the parameters are arbitrary test values, not a force field.
Usage: python check.py UCMD_BINARY WORKDIR (needs NumPy).
"""

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

UCMD, WORK = sys.argv[1], Path(sys.argv[2])
KB = 1.380649e-23 * 6.02214076e23 / 1000.0
KE = (1.602176634e-19) ** 2 * 6.02214076e23 / (4 * math.pi * 8.8541878128e-12) * 1e6
BAR = 1e25 / 6.02214076e23
ALPHA, RC, KMAX, GRID, ORDER = 3.2, 0.9, 12, (32, 32, 32), 5

# ------------------------------------------------------------------ system
CHAIN = dict(
    mass=[12.0, 14.0, 16.0, 12.0, 15.0],
    q=[0.2, -0.3, 0.1, 0.15, -0.15],
    type=["A", "B", "A", "B", "A"],
    bonds=[(i, i + 1, 0.15, 20000.0) for i in range(4)],
    angles=[(i, i + 1, i + 2, 112.0, 400.0) for i in range(3)],
    dihedrals=[
        (
            (0, 1, 2, 3),
            "opls-fourier",
            dict(v1_kjmol=3.0, v2_kjmol=-1.0, v3_kjmol=2.0, v4_kjmol=0.5),
        ),
        (
            (1, 2, 3, 4),
            "ryckaert-bellemans",
            {f"c{n}_kjmol": c for n, c in enumerate([9.0, 12.0, -13.0, -3.0, 26.0, -31.0])},
        ),
        ((0, 1, 2, 3), "periodic", dict(k_kjmol=4.0, n=3, phi0_deg=30.0)),
    ],
    impropers=[
        ((0, 1, 2, 3), "harmonic", dict(xi0_deg=170.0, k_kjmol_rad2=20.0)),
        ((1, 2, 3, 4), "periodic", dict(k_kjmol=2.0, n=2, phi0_deg=180.0)),
    ],
)
TYPES = {"A": (0.30, 0.40), "B": (0.34, 0.25), "P": (0.25, 0.30), "M": (0.40, 0.50)}
F_LJ, F_C = 0.5, 0.8333
CELL = np.array([[2.5, 0, 0], [0.4, 2.4, 0], [-0.3, 0.5, 2.3]])  # rows a, b, c


def build():
    rng = np.random.default_rng(11)
    base = np.array(
        [[0, 0, 0], [0.12, 0.09, 0], [0.25, 0.01, 0.02], [0.36, 0.10, 0.08], [0.50, 0.04, 0.10]]
    )
    x = [
        base + off + rng.normal(0, 0.006, base.shape)
        for off in ([0.1, 0.1, 0.1], [0.9, 1.2, 0.5], [1.5, 0.4, 1.4])
    ]
    x.append(np.array([[0.6, 0.7, 1.7]]))
    x.append(np.array([[1.9, 1.8, 0.9]]))
    x = np.vstack(x)
    for f in (0, 5, 10):  # bond lengths within 0.3 % of 0.15 nm, so the constrained package starts
        raw = x[f : f + 5].copy()
        for i in range(1, 5):
            u = raw[i] - raw[i - 1]
            x[f + i] = x[f + i - 1] + 0.15 * (1 + rng.normal(0, 0.003)) * u / np.linalg.norm(u)
    mass = np.array(CHAIN["mass"] * 3 + [7.0, 35.0])
    v = rng.normal(0, 1, x.shape) * np.sqrt(KB * 300 / mass)[:, None]
    v -= (mass[:, None] * v).sum(0) / mass.sum()
    return x, v, mass


X0, V0, MASS = build()
N = len(MASS)
Q = np.array(CHAIN["q"] * 3 + [0.5, -0.5])
ATYPE = CHAIN["type"] * 3 + ["P", "M"]
FIRST = [0, 5, 10]


def write_package(name, periodic, constraints=False):
    d = WORK / name
    d.mkdir(parents=True, exist_ok=True)
    els = ["C", "N", "O", "C", "N"]
    chain = {
        "formal_charge_e": 0,
        "atoms": [
            dict(
                name=f"X{i}",
                element=els[i],
                mass_amu=CHAIN["mass"][i],
                charge_e=CHAIN["q"][i],
                type=CHAIN["type"][i],
            )
            for i in range(5)
        ],
        "bonds": [
            dict(atoms=[i, j], form="harmonic", params=dict(r0_nm=r, k_kjmol_nm2=k))
            for i, j, r, k in CHAIN["bonds"]
        ],
        "angles": [
            dict(atoms=[i, j, k], form="harmonic", params=dict(theta0_deg=t, k_kjmol_rad2=c))
            for i, j, k, t, c in CHAIN["angles"]
        ],
        "dihedrals": [dict(atoms=list(a), form=f, params=p) for a, f, p in CHAIN["dihedrals"]],
        "impropers": [dict(atoms=list(a), form=f, params=p) for a, f, p in CHAIN["impropers"]],
    }
    if constraints:
        chain["constraints"] = [dict(atoms=[i, j], length_nm=r) for i, j, r, _ in CHAIN["bonds"]]

    def ion(el, m, q, t):
        return {
            "formal_charge_e": 1 if q > 0 else -1,
            "atoms": [dict(name=el, element=el, mass_amu=m, charge_e=q, type=t)],
            "bonds": [],
        }

    doc = {
        "format": "ucmd-system",
        "spec_version": "0.1.0",
        "name": name,
        "units": dict(
            length="nm",
            time="ps",
            mass="amu",
            energy="kJ/mol",
            charge="e",
            temperature="K",
            angle="deg",
        ),
        "periodicity": [periodic] * 3,
        "cell_nm": CELL.tolist() if periodic else None,
        "molecule_types": {
            "CH": chain,
            "P": ion("Li", 7.0, 0.5, "P"),
            "M": ion("Cl", 35.0, -0.5, "M"),
        },
        "components": [
            dict(molecule_type="CH", count=3),
            dict(molecule_type="P", count=1),
            dict(molecule_type="M", count=1),
        ],
        "atom_count": N,
        "forcefield": dict(
            name="synthetic test values",
            combination_rule="lorentz-berthelot",
            scale_14_lj=F_LJ,
            scale_14_coulomb=F_C,
            atom_types={k: dict(sigma_nm=s, epsilon_kjmol=e) for k, (s, e) in TYPES.items()},
        ),
        "provenance": dict(
            created_by="verify_theory.py",
            created_utc="2026-11-28T00:00:00Z",
            sources=[],
            notes="synthetic",
        ),
    }
    (d / "system.json").write_text(json.dumps(doc, indent=1))
    np.save(d / "positions.npy", X0.astype("<f8"))
    np.save(d / "velocities.npy", V0.astype("<f8"))
    return d


# ------------------------------------------------------------------ potential (theory.md §5, §6)
def mimg(d, h):
    if h is None:
        return d
    for k in (2, 1, 0):
        d = d - h[k] * np.round(d[k] / h[k, k])
    return d


def pairs_by_class():
    excl, p14, normal = [], [], []
    dist = {}
    for f in FIRST:
        for i in range(5):
            for j in range(i + 1, 5):
                dist[(f + i, f + j)] = j - i  # linear chain: path length
    for i in range(N):
        for j in range(i + 1, N):
            d = dist.get((i, j), 99)
            (excl if d <= 2 else p14 if d == 3 else normal).append((i, j))
    return excl, p14, normal


EXCL, P14, NORMAL = pairs_by_class()


def lj_par(i, j):
    (s1, e1), (s2, e2) = TYPES[ATYPE[i]], TYPES[ATYPE[j]]
    return 0.5 * (s1 + s2), math.sqrt(e1 * e2)


def torsion_u(form, p, phi):
    if form == "periodic":
        a = p["n"] * phi - math.radians(p["phi0_deg"])
        return p["k_kjmol"] * (1 + math.cos(a)), -p["k_kjmol"] * p["n"] * math.sin(a)
    if form == "opls-fourier":
        v = [p[f"v{n}_kjmol"] for n in range(1, 5)]
        sg = [1, -1, 1, -1]
        u = 0.5 * sum(v[n] * (1 + sg[n] * math.cos((n + 1) * phi)) for n in range(4))
        du = 0.5 * sum(-v[n] * sg[n] * (n + 1) * math.sin((n + 1) * phi) for n in range(4))
        return u, du
    if form == "ryckaert-bellemans":
        c = [p[f"c{n}_kjmol"] for n in range(6)]
        psi = phi - math.pi
        u = sum(c[n] * math.cos(psi) ** n for n in range(6))
        du = sum(-n * c[n] * math.cos(psi) ** (n - 1) * math.sin(psi) for n in range(1, 6))
        return u, du
    d = phi - math.radians(p["xi0_deg"])
    d = (d + math.pi) % (2 * math.pi) - math.pi
    return 0.5 * p["k_kjmol_rad2"] * d * d, p["k_kjmol_rad2"] * d


def bonded(x, F, W, E, skip_bonds=False):
    for f in FIRST:
        for i, j, r0, k in CHAIN["bonds"]:
            i, j = f + i, f + j
            d = x[j] - x[i]
            r = np.linalg.norm(d)
            E["bond"] += 0.5 * k * (r - r0) ** 2
            fi = k * (r - r0) * d / r
            F[i] += fi
            F[j] -= fi
            W += np.outer(x[i] - x[j], fi)
        for i, j, k, t0, c in CHAIN["angles"]:
            i, j, k = f + i, f + j, f + k
            u, v = x[i] - x[j], x[k] - x[j]
            w = np.cross(u, v)
            nw = np.linalg.norm(w)
            th = math.atan2(nw, u @ v)
            E["angle"] += 0.5 * c * (th - math.radians(t0)) ** 2
            du = c * (th - math.radians(t0))
            fi = du / (nw * (u @ u)) * np.cross(w, u)
            fk = -du / (nw * (v @ v)) * np.cross(w, v)
            F[i] += fi
            F[k] += fk
            F[j] -= fi + fk
            W += np.outer(u, fi) + np.outer(v, fk)
        for key, lst in (("dihedral", CHAIN["dihedrals"]), ("improper", CHAIN["impropers"])):
            for atoms, form, p in lst:
                i, j, k, m4 = [f + a for a in atoms]
                rij, rkj, rkl = x[i] - x[j], x[k] - x[j], x[k] - x[m4]
                m, n = np.cross(rij, rkj), np.cross(rkj, rkl)
                nk = np.linalg.norm(rkj)
                phi = math.atan2(nk * (rij @ n), m @ n)
                u, du = torsion_u(form, p, phi)
                E[key] += u
                fi = -du * nk / (m @ m) * m
                fl = du * nk / (n @ n) * n
                s = (rij @ rkj) / nk**2 * fi - (rkl @ rkj) / nk**2 * fl
                fj, fk = s - fi, -s - fl
                for a, fa in ((i, fi), (j, fj), (k, fk), (m4, fl)):
                    F[a] += fa
                for a, fa in ((i, fi), (k, fk), (m4, fl)):
                    W += np.outer(x[a] - x[j], fa)


def bspline(n, u):
    if n == 2:
        return max(0.0, 1 - abs(u - 1)) if 0 <= u <= 2 else 0.0
    return (u * bspline(n - 1, u) + (n - u) * bspline(n - 1, u - 1)) / (n - 1)


def reciprocal(x, h, method, F, W):
    V = np.linalg.det(h)
    Bm = np.linalg.inv(h.T)  # rows a*_d (h here has lattice vectors as rows)
    if method == "ewald":
        r = range(-KMAX, KMAX + 1)
        n = np.array([(a, b, c) for a in r for b in r for c in r if (a, b, c) != (0, 0, 0)])
        k = 2 * math.pi * n @ Bm
        k2 = (k * k).sum(1)
        g = np.exp(-k2 / (4 * ALPHA**2)) / k2
        ph = np.exp(1j * x @ k.T)
        S = Q @ ph
        Uk = 2 * math.pi * KE / V * g * np.abs(S) ** 2
        F += 4 * math.pi * KE / V * Q[:, None] * ((np.imag(ph * np.conj(S)) * g) @ k)
        W += np.eye(3) * Uk.sum() - 2 * (k.T * (Uk * (1 / k2 + 1 / (4 * ALPHA**2)))) @ k
        return Uk.sum()
    K = np.array(GRID)
    p = ORDER
    s = x @ Bm.T
    u = K * (s - np.floor(s))
    grid = np.zeros(GRID)
    spl = []
    for i in range(N):
        i0 = np.floor(u[i]).astype(int)
        w = u[i] - i0
        th = [np.array([bspline(p, w[d] + j) for j in range(p)]) for d in range(3)]
        dth = [
            np.array([bspline(p - 1, w[d] + j) - bspline(p - 1, w[d] + j - 1) for j in range(p)])
            for d in range(3)
        ]
        idx = [(i0[d] - np.arange(p)) % K[d] for d in range(3)]
        grid[np.ix_(*idx)] += Q[i] * np.einsum("a,b,c->abc", *th)
        spl.append((th, dth, idx))
    Qhat = np.fft.fftn(grid)
    mods = []
    for d in range(3):
        m = np.arange(K[d])
        b2 = (
            np.abs(
                sum(bspline(p, k + 1) * np.exp(2j * math.pi * m * k / K[d]) for k in range(p - 1))
            )
            ** 2
        )
        fixed = b2.copy()
        for k in range(K[d]):
            if b2[k] < 1e-7:
                fixed[k] = 0.5 * (b2[k - 1] + b2[(k + 1) % K[d]])
        mods.append(fixed)
    freq = [
        np.where(np.arange(K[d]) <= K[d] // 2, np.arange(K[d]), np.arange(K[d]) - K[d])
        for d in range(3)
    ]
    n = np.stack(np.meshgrid(*freq, indexing="ij"), -1)
    mv = n @ Bm
    m2 = (mv * mv).sum(-1)
    m2[0, 0, 0] = 1.0
    BC = np.exp(-(math.pi**2) * m2 / ALPHA**2) / m2 / np.einsum("a,b,c->abc", *mods)
    BC[0, 0, 0] = 0.0
    Um = KE / (2 * math.pi * V) * BC * np.abs(Qhat) ** 2
    phi = np.real(np.fft.ifftn(KE / (math.pi * V) * BC * Qhat)) * grid.size
    for i, (th, dth, idx) in enumerate(spl):
        sub = phi[np.ix_(*idx)]
        g = np.array(
            [
                np.einsum("abc,a,b,c->", sub, dth[0], th[1], th[2]),
                np.einsum("abc,a,b,c->", sub, th[0], dth[1], th[2]),
                np.einsum("abc,a,b,c->", sub, th[0], th[1], dth[2]),
            ]
        )
        F[i] -= Q[i] * (g * K) @ Bm
    W += np.eye(3) * Um.sum() - 2 * np.einsum(
        "abc,abci,abcj->ij", Um * (1 / m2 + math.pi**2 / ALPHA**2), mv, mv
    )
    return Um.sum()


def potential(x, h, method, tail=False):
    """method: 'direct' (h None), 'ewald', 'pme'. Returns U-terms, F, W."""
    F, W = np.zeros((N, 3)), np.zeros((3, 3))
    E = dict(bond=0.0, angle=0.0, dihedral=0.0, improper=0.0, lj=0.0, lj14=0.0, coulomb=0.0)
    bonded(x, F, W, E)

    def add(i, j, d, fvec):
        F[i] += fvec
        F[j] -= fvec
        W[:] += np.outer(d, fvec)

    for i, j in NORMAL:
        d = mimg(x[i] - x[j], h)
        r = np.linalg.norm(d)
        if h is not None and r >= RC:
            continue
        s, e = lj_par(i, j)
        X = (s / r) ** 6
        E["lj"] += 4 * e * (X * X - X)
        add(i, j, d, 24 * e * (2 * X * X - X) / r**2 * d)
        qq = Q[i] * Q[j]
        if h is None:
            E["coulomb"] += KE * qq / r
            add(i, j, d, KE * qq / r**3 * d)
        else:
            E["coulomb"] += KE * qq * math.erfc(ALPHA * r) / r
            add(
                i,
                j,
                d,
                KE
                * qq
                * (
                    math.erfc(ALPHA * r) / r
                    + 2 * ALPHA / math.sqrt(math.pi) * math.exp(-((ALPHA * r) ** 2))
                )
                / r**2
                * d,
            )

    def erf_sub(i, j, d):
        r = np.linalg.norm(d)
        qq = Q[i] * Q[j]
        E["coulomb"] += -KE * qq * math.erf(ALPHA * r) / r
        dUdr = (
            -KE
            * qq
            * (
                2 * ALPHA / math.sqrt(math.pi) * math.exp(-((ALPHA * r) ** 2)) * r
                - math.erf(ALPHA * r)
            )
            / r**2
        )
        add(i, j, d, -dUdr * d / r)

    for i, j in P14:
        d = x[i] - x[j]
        r = np.linalg.norm(d)
        s, e = lj_par(i, j)
        X = (s / r) ** 6
        E["lj14"] += F_LJ * 4 * e * (X * X - X)
        add(i, j, d, F_LJ * 24 * e * (2 * X * X - X) / r**2 * d)
        E["coulomb"] += F_C * KE * Q[i] * Q[j] / r
        add(i, j, d, F_C * KE * Q[i] * Q[j] / r**3 * d)
        if h is not None:
            erf_sub(i, j, d)
    if h is not None:
        for i, j in EXCL:
            erf_sub(i, j, x[i] - x[j])
        E["coulomb"] += -KE * ALPHA / math.sqrt(math.pi) * (Q**2).sum()
        E["coulomb"] += reciprocal(x, h, method, F, W)
        if tail:
            V = np.linalg.det(h)
            e_t = w_t = 0.0
            for a in range(N):  # all ordered type pairs, weighted by atom counts
                for b in range(N):
                    s, e = lj_par(a, b)
                    xx = s / RC
                    e_t += e * s**3 * (xx**9 / 3 - xx**3)
                    w_t += e * s**3 * (2 * xx**9 / 3 - xx**3)
            E["lj"] += 8 * math.pi / (3 * V) * e_t
            W += np.eye(3) * 16 * math.pi / (3 * V) * w_t
    return E, F, W


# ------------------------------------------------------------------ dynamics (theory.md §7-§12)
GROUPS = [list(range(f, f + 5)) for f in FIRST]
CONS = [(f + i, f + j, r) for f in FIRST for i, j, r, _ in CHAIN["bonds"]]
IM = 1 / MASS


def shake(x, v, ref, h, dt, cons):
    for _ in range(1000):
        ok = True
        for i, j, d in cons:
            r = mimg(x[i] - x[j], h)
            if abs(np.linalg.norm(r) - d) <= 1e-10 * d:
                continue
            ok = False
            r0 = mimg(ref[i] - ref[j], h)
            g = (d * d - r @ r) / (2 * (IM[i] + IM[j]) * (r @ r0))
            di, dj = g * IM[i] * r0, -g * IM[j] * r0
            x[i] += di
            x[j] += dj
            v[i] += di / dt
            v[j] += dj / dt
        if ok:
            return
    raise RuntimeError("shake")


def rattle(x, v, h, cons):
    for _ in range(1000):
        ok = True
        for i, j, d in cons:
            r = mimg(x[i] - x[j], h)
            rv = r @ (v[i] - v[j])
            if abs(rv) <= 1e-10 * d:
                continue
            ok = False
            k = rv / ((IM[i] + IM[j]) * (r @ r))
            v[i] -= k * IM[i] * r
            v[j] += k * IM[j] * r
        if ok:
            return
    raise RuntimeError("rattle")


def constraint_virial(x, v, F, h, cons):
    if not cons:
        return np.zeros((3, 3))
    r = [mimg(x[i] - x[j], h) for i, j, _ in cons]
    A = np.zeros((len(cons), len(cons)))
    b = np.zeros(len(cons))
    for c, (i, j, _) in enumerate(cons):
        vij = v[i] - v[j]
        b[c] = -(vij @ vij + r[c] @ (F[i] * IM[i] - F[j] * IM[j]))
        for e, (k, k2, _) in enumerate(cons):
            coef = (
                (IM[i] if i == k else 0)
                - (IM[i] if i == k2 else 0)
                - (IM[j] if j == k else 0)
                + (IM[j] if j == k2 else 0)
            )
            A[c, e] = coef * (r[c] @ r[e])
    lam = np.linalg.solve(A, b)
    return sum(lam[c] * np.outer(r[c], r[c]) for c in range(len(cons)))


def kin(v):
    return 0.5 * (MASS[:, None] * v * v).sum()


class NHC:
    def __init__(self, T, tau, M, dof):
        self.kt, self.dof = KB * T, dof
        self.Q = [dof * self.kt * tau**2] + [self.kt * tau**2] * (M - 1)
        self.xi, self.nu, self.M = [0.0] * M, [0.0] * M, M

    def apply(self, v, delta):
        M, nu, Qm = self.M, self.nu, self.Q
        K = kin(v)
        K0 = K
        lam = 1.0
        w = 1 / (4 - 4 ** (1 / 3))

        def G(j):
            return (
                (2 * K - self.dof * self.kt) / Qm[0]
                if j == 0
                else (Qm[j - 1] * nu[j - 1] ** 2 - self.kt) / Qm[j]
            )

        for ws in [w, w, 1 - 4 * w, w, w]:
            t = ws * delta

            def triple(j, t):
                nu[j] *= math.exp(-t * nu[j + 1] / 4)
                nu[j] += t / 2 * G(j)
                nu[j] *= math.exp(-t * nu[j + 1] / 4)

            nu[M - 1] += t / 2 * G(M - 1)
            for j in range(M - 2, -1, -1):
                triple(j, t)
            lam *= math.exp(-t * nu[0])
            K *= math.exp(-2 * t * nu[0])
            for j in range(M):
                self.xi[j] += t * nu[j]
            for j in range(M - 1):
                triple(j, t)
            nu[M - 1] += t / 2 * G(M - 1)
        v *= lam
        return K - K0

    def bath(self):
        return (
            sum(0.5 * q * n * n for q, n in zip(self.Q, self.nu, strict=True))
            + self.dof * self.kt * self.xi[0]
            + self.kt * sum(self.xi[1:])
        )


def com_remove(v):
    v -= (MASS[:, None] * v).sum(0) / MASS.sum()


def run_md(steps, dt, h, method, cons, thermo=None, baro=None):
    """thermo: None | ('nhc', T, tau) | ('csvr0', tau) | ('baoab0', gamma). Returns rows
    (U, K, conserved, V) per step. The *0 variants are the T -> 0 limits (no noise)."""
    x, v = X0.copy(), V0.copy()
    h = None if h is None else h.copy()
    com_remove(v)
    dof = 3 * N - len(cons) - 3
    if cons:
        shake(x, v.copy(), x.copy(), h, 1.0, cons)
        rattle(x, v, h, cons)
    nhc = NHC(thermo[1], thermo[2], 3, dof) if thermo and thermo[0] == "nhc" else None
    kind = thermo[0] if thermo else None
    E, F, W = potential(x, h, method)
    Wc = constraint_virial(x, v, F, h, cons)
    W = W + Wc
    work = wbaro = 0.0

    def mol_w(x, F, W, Wc):
        Wm = W - Wc
        for g in GROUPS:
            R = MASS[g] @ x[g] / MASS[g].sum()
            for i in g:
                Wm = Wm - np.outer(x[i] - R, F[i])
        return Wm

    def mol_p(v, Wm, V):
        K2 = (MASS[:, None, None] * v[:, :, None] * v[:, None, :]).sum(0)
        for g in GROUPS:
            Vc = MASS[g] @ v[g] / MASS[g].sum()
            K2 = (
                K2
                - sum(MASS[i] * np.outer(v[i], v[i]) for i in g)
                + MASS[g].sum() * np.outer(Vc, Vc)
            )
        return np.trace(K2 + Wm) / (3 * V)

    def row():
        K, U = kin(v), sum(E.values())
        H = K + U + (nhc.bath() if nhc else -work)
        V = np.linalg.det(h) if h is not None else float("nan")
        if baro:
            H += baro["P0"] / BAR * V - wbaro
        return (U, K, H, V)

    def thermostat(delta):
        nonlocal work
        if nhc:
            work += nhc.apply(v, delta)
        elif kind == "csvr0":
            K = kin(v)
            v[:] *= math.sqrt(math.exp(-delta / thermo[1]))
            work += kin(v) - K

    out = [row()]
    for n in range(steps):
        xs, vs = x.copy(), v.copy()  # state at the start of the step
        if kind == "baoab0":
            v += 0.5 * dt * F * IM[:, None]
            ref = x.copy()
            x = x + 0.5 * dt * v
            shake(x, v, ref, h, 0.5 * dt, cons)
            along = v.copy()
            rattle(x, along, h, cons)  # the part of v along the constraint surface
            v *= math.exp(-thermo[1] * dt)
            rattle(x, v, h, cons)
            work += kin(v) - kin(along)
            ref = x.copy()
            x = x + 0.5 * dt * v
            shake(x, v, ref, h, 0.5 * dt, cons)
        else:
            thermostat(0.5 * dt)
            v += 0.5 * dt * F * IM[:, None]
            ref = x.copy()
            x = x + dt * v
            shake(x, v, ref, h, dt, cons)
        moved = False
        if baro and n % baro["every"] == 0:
            V = np.linalg.det(h)
            Wm0 = mol_w(xs, F, W, Wc)
            p = mol_p(vs, Wm0, V)
            dl = -(baro["beta"] / baro["tau"]) * (baro["P0"] - p * BAR) * baro["every"] * dt
            mu = math.exp(dl / 3)
            K = kin(v)
            done = set()
            for g in GROUPS:
                R = MASS[g] @ x[g] / MASS[g].sum()
                Vc = MASS[g] @ v[g] / MASS[g].sum()
                for i in g:
                    x[i] += (mu - 1) * R
                    v[i] += (1 / mu - 1) * Vc
                    done.add(i)
            for i in range(N):
                if i not in done:
                    x[i] *= mu
                    v[i] /= mu
            h = mu * h
            wbaro += kin(v) - K + baro["P0"] / BAR * (np.linalg.det(h) - V)
            moved = True
        E, F, W = potential(x, h, method)
        v += 0.5 * dt * F * IM[:, None]
        if kind != "baoab0":
            thermostat(0.5 * dt)
        rattle(x, v, h, cons)
        Wc = constraint_virial(x, v, F, h, cons)
        W = W + Wc
        if moved:
            Wm1 = mol_w(x, F, W, Wc)
            wbaro += -0.5 * (np.trace(Wm0) + np.trace(Wm1)) * dl / 3
        out.append(row())
    return np.array(out)


# ------------------------------------------------------------------ driving ucmd
def provider(method, tail=False):
    if method == "direct":
        return '[[providers]]\nkind = "force-field"\n'
    s = (
        f'[[providers]]\nkind = "force-field"\ncutoff_nm = {RC}\n'
        f'coulomb = "{method}"\newald_alpha_per_nm = {ALPHA}\n'
    )
    if method == "ewald":
        s += f"ewald_kmax = [{KMAX}, {KMAX}, {KMAX}]\n"
    else:
        s += f"pme_grid = {list(GRID)}\npme_order = {ORDER}\n"
    if tail:
        s += "dispersion_correction = true\n"
    return s


def toml(name, pkg, method, steps=0, extra="", integrator="velocity-verlet", dt_fs=0.5, tail=False):
    d = WORK / f"run_{name}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.toml").write_text(
        f'spec_version = "0.1.0"\nsystem = "../{pkg.name}"\n[run]\nintegrator = "{integrator}"\n'
        f"timestep_fs = {dt_fs}\nsteps = {steps}\nseed = 3\n{extra}\n{provider(method, tail)}\n"
        '[output]\ndirectory = "out"\n[output.thermo]\nfile = "thermo.tsv"\nevery = 1\n'
    )
    return d / "run.toml"


def ucmd(*args):
    p = subprocess.run([UCMD, *map(str, args)], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-2000:])
    return p


def thermo_of(run):
    lines = (run.parent / "out" / "thermo.tsv").read_text().splitlines()
    cols = lines[0].lstrip("# ").split("\t")
    data = np.array([[float(v) for v in ln.split("\t")] for ln in lines[1:]])
    return {c: data[:, k] for k, c in enumerate(cols)}


def main():
    open_pkg = write_package("open", False)
    per_pkg = write_package("per", True)
    open_c = write_package("open_c", False, True)
    per_c = write_package("per_c", True, True)

    print("== single points: |dU| per term max (kJ/mol), max |dF|, max |dW|, scale max|F|")
    for label, pkg, method, tail in [
        ("direct", open_pkg, "direct", False),
        ("ewald", per_pkg, "ewald", False),
        ("pme", per_pkg, "pme", False),
        ("pme+tail", per_pkg, "pme", True),
    ]:
        run = toml(f"sp_{label}", pkg, method, tail=tail)
        f_path = run.parent / "f.npy"
        rep = json.loads(ucmd("singlepoint", run, "--forces", f_path).stdout)
        E, F, W = potential(X0, None if method == "direct" else CELL, method, tail)
        terms = rep.get("energy_terms_kjmol") or rep.get("energy_terms")
        terms = dict(terms) if not isinstance(terms, dict) else terms
        de = max(abs(terms[k] - E[k]) for k in E)
        Wk = next(v for k, v in rep.items() if k.startswith("virial") and isinstance(v, list))
        print(
            f"  {label:9s} dU {de:.2e}  dF {np.abs(np.load(f_path) - F).max():.2e}"
            f"  dW {np.abs(np.array(Wk) - W).max():.2e}"
            f"  |F|max {np.abs(F).max():.0f}  U {sum(E.values()):.3f}"
        )

    print("== trajectories: max |difference| of U, K, conserved (kJ/mol)")
    dt, steps = 0.0005, 40
    nhc = '[thermostat]\nkind = "nose-hoover-chain"\ntemperature_K = 300.0\ntau_ps = 0.05\n'
    csvr0 = '[thermostat]\nkind = "csvr"\ntemperature_K = 1e-20\ntau_ps = 0.05\n'
    lang0 = '[thermostat]\nkind = "langevin"\ntemperature_K = 1e-20\nfriction_per_ps = 20.0\n'
    cases = [
        ("nve", open_pkg, "direct", [], None, "", "velocity-verlet"),
        ("nhc", open_pkg, "direct", [], ("nhc", 300.0, 0.05), nhc, "velocity-verlet"),
        ("nhc_pme", per_pkg, "pme", [], ("nhc", 300.0, 0.05), nhc, "velocity-verlet"),
        ("nhc_cons", open_c, "direct", CONS, ("nhc", 300.0, 0.05), nhc, "velocity-verlet"),
        ("csvr0", open_pkg, "direct", [], ("csvr0", 0.05), csvr0, "velocity-verlet"),
        ("baoab0", open_pkg, "direct", [], ("baoab0", 20.0), lang0, "langevin-baoab"),
        ("baoab0_cons", open_c, "direct", CONS, ("baoab0", 20.0), lang0, "langevin-baoab"),
    ]
    for name, pkg, method, cons, th, extra, integ in cases:
        run = toml(name, pkg, method, steps, extra, integ)
        ucmd("run", run)
        t = thermo_of(run)
        h = None if method == "direct" else CELL
        mine = run_md(steps, dt, h, method, cons, th)
        d = [
            np.abs(t[c] - mine[:, k]).max()
            for k, c in enumerate(["potential_kjmol", "kinetic_kjmol", "conserved_energy_kjmol"])
        ]
        print(
            f"  {name:12s} dU {d[0]:.2e} dK {d[1]:.2e} dH {d[2]:.2e}"
            f"   (K range {np.ptp(mine[:, 1]):.1f})"
        )

    for name, pkg, cons in [("npt", per_pkg, []), ("npt_cons", per_c, CONS)]:
        extra = (
            csvr0
            + '[barostat]\nkind = "c-rescale"\npressure_bar = 1000.0\ntau_ps = 0.1\n'
            + "compressibility_per_bar = 1e-4\nevery = 2\n"
        )
        run = toml(name, pkg, "pme", 20, extra)
        ucmd("run", run)
        t = thermo_of(run)
        mine = run_md(
            20,
            dt,
            CELL.copy(),
            "pme",
            cons,
            ("csvr0", 0.05),
            dict(P0=1000.0, tau=0.1, beta=1e-4, every=2),
        )
        d = [
            np.abs(t[c] - mine[:, k]).max()
            for k, c in enumerate(
                ["potential_kjmol", "kinetic_kjmol", "conserved_energy_kjmol", "volume_nm3"]
            )
        ]
        print(
            f"  {name:12s} dU {d[0]:.2e} dK {d[1]:.2e} dH {d[2]:.2e} dV {d[3]:.2e}"
            f"   (V change {np.ptp(mine[:, 3]):.3e})"
        )

    print("== start temperature, degrees of freedom and Langevin bookkeeping")
    langevin = (
        '[velocities]\ngenerate = "maxwell-boltzmann"\ntemperature_K = 300.0\n'
        '[thermostat]\nkind = "langevin"\ntemperature_K = 300.0\nfriction_per_ps = 5.0\n'
    )
    for name, pkg in [("lang_flex", open_pkg), ("lang_cons", open_c)]:
        run = toml(name, pkg, "direct", 20000, langevin, "langevin-baoab")
        ucmd("run", run)
        t = thermo_of(run)
        c = t["conserved_energy_kjmol"]
        slope = np.polyfit(t["time_ps"], c, 1)[0]
        # Langevin keeps the centre of mass: N_f counts 3 more than the start velocities have
        n_c = len(CONS) if name == "lang_cons" else 0
        expected = 300 * (3 * N - 3 - n_c) / (3 * N - n_c)
        print(
            f"  {name}: conserved slope {slope:+.3f} kJ/mol/ps over {t['time_ps'][-1]:.0f} ps; "
            f"step-0 T {t['temperature_K'][0]:.2f} K (documented {expected:.2f})"
        )
    velocities = '[velocities]\ngenerate = "maxwell-boltzmann"\ntemperature_K = 300.0\n'
    angular = "[momentum]\nremove_angular = true\n"
    for name, pkg, extra, nf_expected in [
        ("nve_cons", open_c, velocities, 3 * N - len(CONS) - 3),
        ("angular", open_pkg, velocities + angular, 3 * N - 6),
        ("angular_cons", open_c, velocities + angular, 3 * N - len(CONS) - 6),
    ]:
        run = toml(name, pkg, "direct", 1, extra)
        ucmd("run", run)
        t = thermo_of(run)
        nf = 2 * t["kinetic_kjmol"][0] / (KB * t["temperature_K"][0])
        print(
            f"  {name}: N_f {nf:.2f} (expected {nf_expected}); "
            f"step-0 T {t['temperature_K'][0]:.4f} K (asked 300)"
        )


def check_fire():
    print("== minimizer (theory.md section 13)")
    pkg = write_package("fire", False)
    run = toml("fire", pkg, "direct")
    out = WORK / "fire_min.ucsys"

    shutil.rmtree(out, ignore_errors=True)
    p = ucmd("minimize", run, "--out", out, "--max-force", "5")
    print(p.stderr.strip().splitlines()[-2])

    x = X0.copy()
    v = np.zeros_like(x)

    def ev(x):
        E, F, _ = potential(x, None, "direct")
        return sum(E.values()), F

    U, F = ev(x)
    dt0 = 0.001
    dt = dt0
    al = 0.25
    down = up = 0

    def fmax(F):
        return np.linalg.norm(F, axis=1).max()

    for it in range(1, 10001):
        if (F * v).sum() > 0:
            down += 1
            up = 0
            if down > 20:
                dt = min(dt * 1.1, 10 * dt0)
                al *= 0.99
        else:
            down = 0
            up += 1
            if it >= 20:
                if dt * 0.5 >= 0.02 * dt0:
                    dt *= 0.5
                al = 0.25
            x = x - 0.5 * dt * v
            v = np.zeros_like(x)
        v = v + dt * F / MASS[:, None]
        v = (1 - al) * v + al * np.linalg.norm(v) * F / np.linalg.norm(F)
        s = min(1.0, 0.01 / (dt * np.linalg.norm(v, axis=1).max()))
        x = x + s * dt * v
        U, F = ev(x)
        if fmax(F) <= 5:
            break
    xe = np.load(out / "positions.npy")
    print(
        f"document: {it} steps, E {U:.4f}, max |F| {fmax(F):.2f}; "
        f"max |position difference| {np.abs(xe - x).max():.2e} nm"
    )


main()
check_fire()
