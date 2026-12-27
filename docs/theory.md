# The UnitcellMD engine: mechanics and algebraic description

This document states, in equations, what `ucmd` computes: the model, the forces, the equations
of motion, their discretization, and the quantities it reports.

- **Describes:** ucmd-engine branch `theory-and-fixes` (2026-11-29, from `main` at `dea7ebd`),
  spec 0.1.3.
- **Basis:** the source code. Where a design note or paper says something else, this document
  follows the code and says so.
- **Normative:** conventions shared with other components are fixed by the
  [spec](https://github.com/mines-of-morja/UnitcellMD/tree/main/spec), not by this document.
- **Citations:** the method references in §16 are those named in the source and design notes.

## Contents

1. [Overview](#1-overview)
2. [Notation and units](#2-notation-and-units)
3. [System, state and periodic cell](#3-system-state-and-periodic-cell)
4. [The force-provider abstraction](#4-the-force-provider-abstraction)
5. [Bonded interactions](#5-bonded-interactions)
6. [Nonbonded interactions](#6-nonbonded-interactions)
7. [Mechanical and thermodynamic observables](#7-mechanical-and-thermodynamic-observables)
8. [Time integration](#8-time-integration)
9. [Thermostats](#9-thermostats)
10. [Barostat](#10-barostat)
11. [Holonomic constraints](#11-holonomic-constraints)
12. [The conserved quantity](#12-the-conserved-quantity)
13. [Energy minimization](#13-energy-minimization)
14. [Random numbers, reproducibility, restart](#14-random-numbers-reproducibility-restart)
15. [The OpenMM backend, limitations and verification](#15-the-openmm-backend-limitations-and-verification)
16. [References and source map](#16-references-and-source-map)

## 1. Overview

The engine propagates $N$ classical point particles. It solves Newton's equations on a
potential-energy surface $U(\mathbf r_1,\dots,\mathbf r_N;\mathbf h)$, optionally coupled to a
heat bath (NVT) and a pressure bath (NPT):

$$
m_i\ddot{\mathbf r}_i=\mathbf F_i + \text{(bath terms)} + \text{(constraint forces)},
\qquad
\mathbf F_i=-\frac{\partial U}{\partial\mathbf r_i}.
$$

The integrator does not know where $U$ and $\mathbf F_i$ come from. A *force provider* supplies
them: the built-in classical force field (§5, §6) or another source (§4).

One time step is a composition of independent operators:

| Symbol | Operator | Section |
|---|---|---|
| B | kick: velocities change by the forces | §8 |
| A | drift: positions change by the velocities | §8 |
| F | force evaluation | §4–§6 |
| O | thermostat: velocities exchange energy with a bath | §9 |
| P | barostat: cell, positions and velocities are rescaled | §10 |
| S, R | constraint projections of positions (S) and velocities (R) | §11 |

## 2. Notation and units

### 2.1 Symbols

| Symbol | Meaning |
|---|---|
| $N$ | number of atoms |
| $\mathbf r_i, \mathbf v_i, \mathbf F_i$ | position, velocity, force of atom $i$ |
| $m_i, q_i$ | mass and charge of atom $i$ |
| $M=\sum_i m_i$ | total mass |
| $\mathbf r_{ij}=\mathbf r_i-\mathbf r_j$ | separation, with $r_{ij}=\lvert\mathbf r_{ij}\rvert$ |
| $\mathbf h$ | $3\times3$ cell matrix, lattice vectors $\mathbf a,\mathbf b,\mathbf c$ as columns |
| $V$ | cell volume |
| $U$ | potential energy |
| $K$ | kinetic energy |
| $\mathsf W$ | virial tensor |
| $\Delta t$ | time step |
| $T, P_0$ | target temperature and pressure |
| $k_B$ | Boltzmann constant, per mole |
| $N_f$ | number of kinetic degrees of freedom |
| $\mathsf 1$ | $3\times 3$ identity |
| $\mathbf a\otimes\mathbf b$ | outer product, $(\mathbf a\otimes\mathbf b)_{ab}=a_a b_b$ |

### 2.2 Units

Internally and in all files: length nm, time ps, mass amu (= g/mol), energy kJ/mol, charge $e$,
temperature K. Because the mass unit is g/mol,

$$
1\ \mathrm{amu\,nm^2\,ps^{-2}}=1\ \mathrm{kJ\,mol^{-1}},
$$

so $\mathbf F=m\mathbf a$ needs no conversion factor. Pressure is $\mathrm{kJ\,mol^{-1}\,nm^{-3}}$
internally and bar in files.

Constants are derived from CODATA 2018 in one module
([units.rs](../crates/ucmd-core/src/units.rs)):

| Constant | Definition | Value |
|---|---|---|
| $k_B$ | $k_{B,\mathrm{SI}}N_A$ | 0.00831446261815324 kJ mol⁻¹ K⁻¹ |
| Coulomb constant $k_e$ | $e^2N_A/(4\pi\varepsilon_0)$ | 138.93545764438196 kJ mol⁻¹ nm $e^{-2}$ |
| pressure factor | 1 kJ mol⁻¹ nm⁻³ | 16.605390671738466 bar |

## 3. System, state and periodic cell

### 3.1 Immutable system and mutable state

The **system** is fixed for the whole run: molecule types and their instances, $m_i$, $q_i$,
atom types, bonded topology, force-field parameters and constraints. Atoms are ordered by
component, then molecule instance, then template atom.

The **state** is $(\lbrace\mathbf r_i\rbrace, \lbrace\mathbf v_i\rbrace, \mathbf h, n, t)$ with
step number $n$ and time $t$. Positions are **unwrapped**: molecules stay whole and atoms may
lie outside the primary cell.

### 3.2 Cell

The cell is in reduced lower-triangular form,

$$
\mathbf a=(a_x,0,0),\quad \mathbf b=(b_x,b_y,0),\quad \mathbf c=(c_x,c_y,c_z),
$$

with $a_x,b_y,c_z>0$, $\lvert b_x\rvert\le a_x/2$, $\lvert c_x\rvert\le a_x/2$,
$\lvert c_y\rvert\le b_y/2$. Then

$$
V=a_xb_yc_z,\qquad \mathbf r=\mathbf h\,\mathbf s,\qquad \mathbf s=\mathbf h^{-1}\mathbf r,
$$

where $\mathbf s$ are fractional coordinates. The perpendicular heights are
$H_a=V/\lvert\mathbf b\times\mathbf c\rvert$ and cyclically.

### 3.3 Minimum image

A separation $\mathbf d$ is reduced sequentially along $\mathbf c$, then $\mathbf b$, then
$\mathbf a$ (only in periodic directions):

$$
\mathbf d\leftarrow\mathbf d-\mathbf c\,\mathrm{round}(d_z/c_z),\quad
\mathbf d\leftarrow\mathbf d-\mathbf b\,\mathrm{round}(d_y/b_y),\quad
\mathbf d\leftarrow\mathbf d-\mathbf a\,\mathrm{round}(d_x/a_x).
$$

This yields the true minimum image whenever that image is shorter than $\tfrac12\min_k H_k$.
Neighbour-based providers therefore require $r_c+r_\mathrm{skin}\le\tfrac12\min_k H_k$ and
refuse the run otherwise.

## 4. The force-provider abstraction

### 4.1 Contract

A provider is a map

$$
(\lbrace\mathbf r_i\rbrace,\ \mathbf h)\ \longmapsto\ (U,\ \lbrace\mathbf F_i\rbrace,\ \mathsf W).
$$

The **virial** is minus the strain derivative of the energy. Under the homogeneous deformation
$\mathbf r^\top\to\mathbf r^\top(\mathsf 1+\boldsymbol\eta)$, applied to positions and lattice
vectors alike,

$$
W_{ab}=-\left.\frac{\partial U}{\partial\eta_{ab}}\right\rvert_{\boldsymbol\eta=0}.
$$

For an isolated system $\mathsf W=\sum_i\mathbf r_i\otimes\mathbf F_i$. With periodic
boundaries and pair forces the translation-invariant form is used,

$$
\mathsf W=\sum_{i<j}\mathbf r_{ij}\otimes\mathbf F_{ij},
$$

where $\mathbf F_{ij}$ is the force on $i$ due to $j$ and $\mathbf r_{ij}$ the image that
interacts.

Every result is checked before use: $N$ forces, all values finite, requested quantities
present, and energy terms summing to $U$ within $10^{-10}$ relative. A violation is an error;
nothing is replaced by zero or by an old value.

### 4.2 Composition

Several providers $k$ in one run add:
$U=\sum_kU_k$, $\mathbf F_i=\sum_k\mathbf F_i^{(k)}$, $\mathsf W=\sum_k\mathsf W^{(k)}$.
The virial is available only if every provider returns one.

### 4.3 Available providers

| `kind` | Content | Notes |
|---|---|---|
| `force-field` | §5 + §6 | production CPU path |
| `bonded`, `nonbonded` | §5 or §6 alone | for combining sources |
| `lennard-jones` | LJ only | refuses systems with bonds |
| `harmonic-tether` | $U=\tfrac12k\sum_i\lvert\mathbf r_i-\mathbf r_i^0\rvert^2$ | non-periodic; tests |
| `ucmd-ff` | independent implementation of the same terms | all pairs, or minimum image with classic Ewald; no PME, no tail correction, no pair overrides; $O(N^2)$ |
| `i-pi` | external program over a socket | §4.4; no energy terms; not bitwise reproducible |

### 4.4 External providers over the i-PI socket

The engine is the i-PI server. For every evaluation it sends the cell and the positions and
receives $U$, $\lbrace\mathbf F_i\rbrace$ and $\mathsf W$ in atomic units:

$$
\mathbf r\,[a_0]=\mathbf r\,[\mathrm{nm}]/a_0,\qquad
U=U[E_h]\,E_hN_A,\qquad
\mathbf F=\mathbf F[E_h/a_0]\,\frac{E_hN_A}{a_0},
$$

with $a_0$ in nm and $E_hN_A$ in kJ/mol. The cell goes out as $\mathbf h$ (lattice vectors as
columns), row by row; the virial arrives as $\mathsf W^\top$, row by row. An isolated system
sends zero matrices and gets no virial. A client without stress is declared with
`virial = false`; an all-zero virial from a periodic client is otherwise refused. A closed
connection, an unexpected answer or a timeout is an error and ends the run with an emergency
checkpoint.

## 5. Bonded interactions

$$
U_\mathrm{bonded}=U_\mathrm{bond}+U_\mathrm{angle}+U_\mathrm{dihedral}+U_\mathrm{improper}.
$$

Bonded terms use the unwrapped positions directly; no minimum image is applied.

### 5.1 Bonds

For a bond $(i,j)$ with $\mathbf d=\mathbf r_j-\mathbf r_i$ and $r=\lvert\mathbf d\rvert$:

$$
U=\tfrac12k_b(r-r_0)^2,\qquad
\mathbf F_i=k_b(r-r_0)\,\frac{\mathbf d}{r},\qquad \mathbf F_j=-\mathbf F_i,
$$

$$
\mathsf W=(\mathbf r_i-\mathbf r_j)\otimes\mathbf F_i .
$$

### 5.2 Angles

For an angle $i$–$j$–$k$ with vertex $j$, let $\mathbf u=\mathbf r_i-\mathbf r_j$,
$\mathbf v=\mathbf r_k-\mathbf r_j$, $\mathbf w=\mathbf u\times\mathbf v$:

$$
\theta=\mathrm{atan2}(\lvert\mathbf w\rvert,\ \mathbf u\cdot\mathbf v),\qquad
U=\tfrac12k_\theta(\theta-\theta_0)^2,
$$

$$
\mathbf F_i=\frac{U'(\theta)}{\lvert\mathbf w\rvert\,u^2}\,\mathbf w\times\mathbf u,\qquad
\mathbf F_k=-\frac{U'(\theta)}{\lvert\mathbf w\rvert\,v^2}\,\mathbf w\times\mathbf v,\qquad
\mathbf F_j=-\mathbf F_i-\mathbf F_k,
$$

$$
\mathsf W=\mathbf u\otimes\mathbf F_i+\mathbf v\otimes\mathbf F_k .
$$

For a linear arrangement the force direction is undefined. If $U'(\theta)$ vanishes there, the
energy is counted and no force or virial is added; otherwise it is an error.

### 5.3 Torsion angle

For four atoms $i,j,k,l$ define

$$
\mathbf r_{ij}=\mathbf r_i-\mathbf r_j,\quad
\mathbf r_{kj}=\mathbf r_k-\mathbf r_j,\quad
\mathbf r_{kl}=\mathbf r_k-\mathbf r_l,\quad
\mathbf m=\mathbf r_{ij}\times\mathbf r_{kj},\quad
\mathbf n=\mathbf r_{kj}\times\mathbf r_{kl}.
$$

$$
\varphi=\mathrm{atan2}\big(\lvert\mathbf r_{kj}\rvert\,\mathbf r_{ij}\cdot\mathbf n,\ \ \mathbf m\cdot\mathbf n\big)\in(-\pi,\pi],
$$

with the IUPAC sign convention (trans $=\pi$).

### 5.4 Torsion energy forms

| Form | $U(\varphi)$ | Use |
|---|---|---|
| periodic | $k\,[1+\cos(n\varphi-\varphi_0)]$ | proper, improper |
| OPLS Fourier | $\tfrac12[V_1(1+\cos\varphi)+V_2(1-\cos2\varphi)+V_3(1+\cos3\varphi)+V_4(1-\cos4\varphi)]$ | proper |
| Ryckaert–Bellemans | $\sum_{n=0}^{5}C_n\cos^n\psi$, with $\psi=\varphi-\pi$ | proper |
| harmonic | $\tfrac12k\,\Delta^2$, with $\Delta=\varphi-\xi_0$ wrapped into $[-\pi,\pi)$ | improper |

### 5.5 Torsion forces

With $U'=\mathrm dU/\mathrm d\varphi$:

$$
\mathbf F_i=-U'\,\frac{\lvert\mathbf r_{kj}\rvert}{m^2}\,\mathbf m,\qquad
\mathbf F_l=+U'\,\frac{\lvert\mathbf r_{kj}\rvert}{n^2}\,\mathbf n,
$$

$$
\mathbf s=\frac{\mathbf r_{ij}\cdot\mathbf r_{kj}}{r_{kj}^2}\,\mathbf F_i
-\frac{\mathbf r_{kl}\cdot\mathbf r_{kj}}{r_{kj}^2}\,\mathbf F_l,\qquad
\mathbf F_j=\mathbf s-\mathbf F_i,\qquad
\mathbf F_k=-\mathbf s-\mathbf F_l .
$$

The virial is taken relative to atom $j$, which avoids cancellation between large unwrapped
coordinates:

$$
\mathsf W=\sum_{a\in\lbrace i,k,l\rbrace}(\mathbf r_a-\mathbf r_j)\otimes\mathbf F_a .
$$

Collinear triples ($m^2$, $n^2$ or $r_{kj}^2\le10^{-24}$ in nm units) are an error.

## 6. Nonbonded interactions

$$
U_\mathrm{nb}=U_\mathrm{LJ}+U_\mathrm{LJ,14}+U_\mathrm{Coul}.
$$

### 6.1 Pair classes

Let $d_{ij}$ be the shortest path length between $i$ and $j$ in the bond graph of one molecule.

| $d_{ij}$ | Class | Treatment |
|---|---|---|
| 1 or 2 | excluded ($\mathcal E$) | no direct interaction |
| 3 | 1-4 pair ($\mathcal Q$) | scaled by $f_\mathrm{LJ}$, $f_\mathrm C$; no cutoff, no shift |
| ≥ 4, or different molecules | normal ($\mathcal N$) | full interaction |

### 6.2 Combination rules

$$
\epsilon_{ij}=\sqrt{\epsilon_i\epsilon_j},\qquad
\sigma_{ij}=\begin{cases}\sqrt{\sigma_i\sigma_j}&\text{geometric (OPLS)}\\
\tfrac12(\sigma_i+\sigma_j)&\text{Lorentz–Berthelot}\end{cases}
$$

A package may override $(\sigma_{ij},\epsilon_{ij})$ for single type pairs. An override applies
to every pair of those types, 1-4 pairs included.

### 6.3 Lennard-Jones

$$
u_{ij}(r)=4\epsilon_{ij}\left[\left(\frac{\sigma_{ij}}{r}\right)^{12}-\left(\frac{\sigma_{ij}}{r}\right)^{6}\right],
$$

$$
U_\mathrm{LJ}=\sum_{(i,j)\in\mathcal N,\ r_{ij}<r_c}\big[u_{ij}(r_{ij})-s_{ij}\big],\qquad
s_{ij}=\begin{cases}0&\text{truncate}\\u_{ij}(r_c)&\text{potential shift}\end{cases}
$$

With $x=(\sigma_{ij}/r_{ij})^6$, the force and virial of a pair are

$$
\mathbf F_i=\frac{24\epsilon_{ij}\,(2x^2-x)}{r_{ij}^2}\,\mathbf r_{ij},\qquad
\mathbf F_j=-\mathbf F_i,\qquad \mathsf W_{ij}=\mathbf r_{ij}\otimes\mathbf F_i .
$$

The 1-4 term is

$$
U_\mathrm{LJ,14}=f_\mathrm{LJ}\sum_{(i,j)\in\mathcal Q}u_{ij}(r_{ij}).
$$

### 6.4 Long-range (tail) correction

Optional. It assumes a homogeneous fluid, $g(r)=1$, beyond $r_c$. With $N_\alpha$ the number of
atoms of type $\alpha$ and $x_{\alpha\beta}=\sigma_{\alpha\beta}/r_c$, summing over all ordered
type pairs:

$$
U_\mathrm{tail}=\frac{8\pi}{3V}\sum_{\alpha,\beta}N_\alpha N_\beta\,\epsilon_{\alpha\beta}\sigma_{\alpha\beta}^3
\left(\frac{x_{\alpha\beta}^9}{3}-x_{\alpha\beta}^3\right),
$$

$$
\mathsf W_\mathrm{tail}=\mathsf 1\,\frac{16\pi}{3V}\sum_{\alpha,\beta}N_\alpha N_\beta\,\epsilon_{\alpha\beta}\sigma_{\alpha\beta}^3
\left(\frac{2x_{\alpha\beta}^9}{3}-x_{\alpha\beta}^3\right).
$$

$U_\mathrm{tail}$ is part of the `lj` energy term. The correction does not add back the shift
$s_{ij}$ of a potential-shifted cutoff.

### 6.5 Coulomb: non-periodic systems

All pairs, no cutoff:

$$
U_\mathrm{Coul}=k_e\sum_{(i,j)\in\mathcal N}\frac{q_iq_j}{r_{ij}}
+f_\mathrm C\,k_e\sum_{(i,j)\in\mathcal Q}\frac{q_iq_j}{r_{ij}},\qquad
\mathbf F_i=\sum_j k_e\,\frac{q_iq_j}{r_{ij}^3}\,\mathbf r_{ij}
$$

(with the factor $f_\mathrm C$ for 1-4 partners).

### 6.6 Coulomb: Ewald splitting

Periodic systems must be neutral, $\lvert\sum_iq_i\rvert\le10^{-6}e$; no background charge is
added. The $\mathbf k=0$ term is omitted (conducting boundary conditions). The energy splits
into five parts,

$$
U_\mathrm{Coul}=U_\mathrm{real}+U_\mathrm{rec}+U_\mathrm{self}+U_\mathrm{excl}+U_{14}.
$$

**Real space** (normal pairs within $r_c$, minimum image):

$$
U_\mathrm{real}=k_e\sum_{(i,j)\in\mathcal N,\ r_{ij}<r_c}q_iq_j\,\frac{\mathrm{erfc}(\alpha r_{ij})}{r_{ij}},
$$

$$
\mathbf F_i=k_eq_iq_j\left[\frac{\mathrm{erfc}(\alpha r_{ij})}{r_{ij}}
+\frac{2\alpha}{\sqrt\pi}e^{-\alpha^2r_{ij}^2}\right]\frac{\mathbf r_{ij}}{r_{ij}^2}.
$$

**Self energy:**

$$
U_\mathrm{self}=-\frac{k_e\,\alpha}{\sqrt\pi}\sum_iq_i^2 .
$$

**Excluded pairs.** The reciprocal sum contains every pair, so excluded pairs are subtracted
again:

$$
U_\mathrm{excl}=-k_e\sum_{(i,j)\in\mathcal E}q_iq_j\,\frac{\mathrm{erf}(\alpha r_{ij})}{r_{ij}} .
$$

**1-4 pairs** get the same subtraction with the unscaled charges, plus the scaled bare
interaction:

$$
U_{14}=k_e\sum_{(i,j)\in\mathcal Q}q_iq_j\left[\frac{f_\mathrm C}{r_{ij}}-\frac{\mathrm{erf}(\alpha r_{ij})}{r_{ij}}\right].
$$

The splitting parameter is $\alpha=\sqrt{-\ln(2\delta)}/r_c$ for the tolerance $\delta$
(default $10^{-5}$), unless given explicitly. The self energy and the subtraction terms belong
to the `coulomb` energy term, as does the 1-4 Coulomb part.

### 6.7 Reciprocal space: classic Ewald

With the structure factor $S(\mathbf k)=\sum_jq_je^{\mathrm i\mathbf k\cdot\mathbf r_j}$ and
$\mathbf k=2\pi\,\mathbf h^{-\top}\mathbf n$, $\mathbf n\in\mathbb Z^3$:

$$
U_\mathrm{rec}=\frac{2\pi k_e}{V}\sum_{\mathbf k\ne0}\frac{e^{-k^2/4\alpha^2}}{k^2}\,\lvert S(\mathbf k)\rvert^2,
$$

$$
\mathbf F_j=\frac{4\pi k_e}{V}\,q_j\sum_{\mathbf k\ne0}\frac{e^{-k^2/4\alpha^2}}{k^2}\,\mathbf k\;
\mathrm{Im}\big[e^{\mathrm i\mathbf k\cdot\mathbf r_j}S^*(\mathbf k)\big],
$$

$$
\mathsf W=\sum_{\mathbf k\ne0}U_{\mathbf k}\left[\mathsf 1-2\left(\frac1{k^2}+\frac1{4\alpha^2}\right)\mathbf k\otimes\mathbf k\right],
$$

where $U_{\mathbf k}$ is the summand of $U_\mathrm{rec}$ including its prefactor. The default
range per direction is $\lvert n_d\rvert\le\lceil2\alpha\sqrt{-\ln\delta}\,H_d/2\pi\rceil$.

### 6.8 Reciprocal space: smooth particle-mesh Ewald (default)

PME (Essmann et al. 1995) interpolates the charges onto a grid of $K_1\times K_2\times K_3$
points with cardinal B-splines $M_p$ of order $p$ (default 5, allowed 4–6):

$$
M_2(u)=1-\lvert u-1\rvert\ \ (0\le u\le2),\qquad
M_n(u)=\frac{u\,M_{n-1}(u)+(n-u)\,M_{n-1}(u-1)}{n-1}.
$$

With reciprocal vectors $\mathbf a_d^*$ (rows of $\mathbf h^{-1}$) and
$u_{id}=K_d\,\mathrm{frac}(\mathbf a_d^*\cdot\mathbf r_i)$, the charge grid at node $\mathbf g$
is (periodically wrapped)

$$
Q(\mathbf g)=\sum_iq_i\prod_{d=1}^3M_p(u_{id}-g_d),\qquad
\hat Q(\mathbf n)=\sum_{\mathbf g}Q(\mathbf g)\,e^{-2\pi\mathrm i\sum_dn_dg_d/K_d}.
$$

With $\mathbf m=\sum_d\tilde n_d\mathbf a_d^*$, where $\tilde n_d$ is the signed frequency
($n_d$ if $n_d\le K_d/2$, else $n_d-K_d$):

$$
U_\mathrm{rec}=\frac{k_e}{2\pi V}\sum_{\mathbf m\ne0}\frac{e^{-\pi^2m^2/\alpha^2}}{m^2}\,B(\mathbf n)\,\lvert\hat Q(\mathbf n)\rvert^2,
$$

$$
B(\mathbf n)=\prod_{d=1}^3\left\lvert\sum_{k=0}^{p-2}M_p(k+1)\,e^{2\pi\mathrm in_dk/K_d}\right\rvert^{-2}.
$$

Where a modulus vanishes (below $10^{-7}$), the mean of its two neighbours is used, as OpenMM
does.

Forces are the exact gradient of this discrete energy. With the grid potential

$$
\phi(\mathbf g)=\mathrm{Re}\sum_{\mathbf m\ne0}\frac{k_e}{\pi V}\,\frac{e^{-\pi^2m^2/\alpha^2}}{m^2}\,B(\mathbf n)\,\hat Q(\mathbf n)\,e^{+2\pi\mathrm i\sum_dn_dg_d/K_d},
$$

$$
\mathbf F_i=-q_i\sum_{\mathbf g}\phi(\mathbf g)\,\nabla_{\mathbf r_i}\prod_dM_p(u_{id}-g_d),\qquad
\nabla u_{id}=K_d\,\mathbf a_d^*,
$$

using $M_p'(u)=M_{p-1}(u)-M_{p-1}(u-1)$. The virial is

$$
\mathsf W=\sum_{\mathbf m\ne0}U_{\mathbf m}\left[\mathsf 1-2\left(\frac1{m^2}+\frac{\pi^2}{\alpha^2}\right)\mathbf m\otimes\mathbf m\right].
$$

The default grid is the smallest number with prime factors 2, 3, 5, 7 that is at least
$\lceil2\alpha h_d/(3\delta^{1/5})\rceil$, with $h_d$ the diagonal elements of $\mathbf h$ of
the package's cell. It is chosen once and kept when a barostat changes the cell. A restart
starts from the same package, so it continues on the same grid even where its own start cell
would give another one; otherwise the restart would leave the continuous trajectory (invariant
8). The OpenMM bridge takes its grid from the package's cell as well. Where there is no package,
as when the provider is used as a library, the cell of the first evaluation is used instead.

As with any smooth PME, $\sum_i\mathbf F_i$ is small but not exactly zero. Total momentum is
therefore not strictly conserved.

### 6.9 Neighbour list

A half Verlet list ($i<j$) holds all pairs within $r_c+r_\mathrm{skin}$ (default skin 0.2 nm
for `nonbonded`/`force-field`, 0.1 nm for `lennard-jones`). It is rebuilt when any atom has
moved more than $r_\mathrm{skin}/2$ since the last build, or when the cell changes. A cell grid
over fractional coordinates is used if every direction fits at least three grid cells;
otherwise all pairs are tested. The list affects cost only: interactions are cut at $r_c$.

## 7. Mechanical and thermodynamic observables

### 7.1 Kinetic energy and temperature

$$
K=\sum_i\tfrac12m_i\lvert\mathbf v_i\rvert^2,\qquad
\mathsf K=\sum_i\tfrac12m_i\,\mathbf v_i\otimes\mathbf v_i,\qquad
T_\mathrm{kin}=\frac{2K}{N_fk_B},
$$

$$
N_f=3N-N_\mathrm{constraints}-N_\mathrm{removed}.
$$

$N_\mathrm{removed}=3$ when the centre-of-mass momentum is held at zero. This is the case except
for Langevin dynamics without periodic centre-of-mass removal, where the noise thermalizes the
centre of mass. With `remove_angular` (non-periodic, not Langevin) 3 more are removed.

All velocities are **on-step** velocities, $\mathbf v(t_n)$, at the same time as the positions.

### 7.2 Atomic pressure

$$
\mathsf P=\frac{2\mathsf K+\mathsf W}{V},\qquad p=\tfrac13\mathrm{tr}\,\mathsf P .
$$

$\mathsf W$ contains the provider virial and the constraint virial (§11.4). This is the
`pressure_bar` column. The optional tensor columns hold $\tfrac12(\mathsf P+\mathsf P^\top)$.

### 7.3 Molecular pressure

Let $G$ be a set of atoms connected by bonds or constraints, with mass $M_G$, centre of mass
$\mathbf R_G$ and centre-of-mass velocity $\mathbf V_G$. An unconnected atom counts as its own
group. Let $\mathsf W_c$ be the constraint virial and $\mathbf F_i$ the provider forces. Then

$$
\mathsf W_\mathrm{mol}=\mathsf W-\mathsf W_c-\sum_G\sum_{i\in G}(\mathbf r_i-\mathbf R_G)\otimes\mathbf F_i,
$$

$$
\mathsf K_\mathrm{mol}=\sum_G\tfrac12M_G\,\mathbf V_G\otimes\mathbf V_G,\qquad
p_\mathrm{mol}=\frac{\mathrm{tr}(2\mathsf K_\mathrm{mol}+\mathsf W_\mathrm{mol})}{3V}.
$$

$p_\mathrm{mol}$ is conjugate to a scaling of the group centres. It drives the barostat. In
equilibrium and as $\Delta t\to0$ it has the same average as $p$. At finite $\Delta t$ the
average of $p$ from velocity-Verlet on-step velocities is lower: for harmonic internal motion by
$\big\langle\sum_i\Delta t^2\lvert\mathbf F_i\rvert^2/4m_i\big\rangle/3V$, less the part that
belongs to the group centres.

## 8. Time integration

### 8.1 Operator splitting

For Hamiltonian dynamics the Liouville operator separates into
$\mathrm iL=\mathrm iL_A+\mathrm iL_B$ with $\mathrm iL_A=\sum_i\mathbf v_i\cdot\partial_{\mathbf r_i}$
and $\mathrm iL_B=\sum_i(\mathbf F_i/m_i)\cdot\partial_{\mathbf v_i}$. The symmetric Trotter
factorization

$$
e^{\mathrm iL\Delta t}=e^{\mathrm iL_B\Delta t/2}\,e^{\mathrm iL_A\Delta t}\,e^{\mathrm iL_B\Delta t/2}+\mathcal O(\Delta t^3)
$$

is velocity Verlet (Swope et al. 1982; Tuckerman et al. 1992):

$$
\begin{aligned}
\text{B:}\quad&\mathbf v_i^{n+1/2}=\mathbf v_i^n+\frac{\Delta t}{2m_i}\mathbf F_i^n\\
\text{A:}\quad&\mathbf r_i^{n+1}=\mathbf r_i^n+\Delta t\,\mathbf v_i^{n+1/2}\\
\text{F:}\quad&\mathbf F_i^{n+1}=\mathbf F_i(\mathbf r^{n+1})\\
\text{B:}\quad&\mathbf v_i^{n+1}=\mathbf v_i^{n+1/2}+\frac{\Delta t}{2m_i}\mathbf F_i^{n+1}
\end{aligned}
$$

It is time-reversible, symplectic and second-order accurate. It conserves a nearby "shadow"
energy, so the error of $K+U$ stays bounded instead of accumulating.

### 8.2 The complete step

Square brackets mark operators that act only if configured. $\mathrm O(\tfrac12)$ is the
thermostat applied for $\Delta t/2$.

**Velocity Verlet** (NVE, CSVR or Nosé–Hoover chain):

```
[O(½)]  B(½)  A(1)  [S]  [P]  F  B(½)  [R]  [O(½)]  [COM]  [R]
```

The first R acts only with both constraints and a thermostat. The half kick leaves velocities along
the constraints; without that R the thermostat would count their kinetic energy $K_c$, which the last
R then removes, and hold the molecules at about $\langle K\rangle=\tfrac12N_fk_BT-\tfrac12\langle K_c\rangle$.

**Langevin BAOAB** (Leimkuhler & Matthews 2013, 2016):

```
B(½)  A(½)  [S]  O(1)  [R]  A(½)  [S]  [P]  F  B(½)  [COM]  [R]
```

- P (barostat) acts every $n_P$ steps, between the last drift and the force evaluation, so that
  forces always belong to the scaled configuration (§10).
- COM removes the centre-of-mass velocity every `remove_com_every` steps:
  $\mathbf v_i\leftarrow\mathbf v_i-\sum_jm_j\mathbf v_j/M$. The kinetic energy removed is not
  booked in the conserved quantity.
- The step is **atomic**: new positions, velocities, forces and cell are built in spare buffers
  and committed only after the whole step succeeded. On a provider error the last completed
  state is written to an emergency checkpoint and the run stops.

### 8.3 Initial conditions

With `[velocities]`, each component is drawn from the Maxwell–Boltzmann distribution,

$$
v_{ia}\sim\mathcal N\big(0,\ k_BT/m_i\big).
$$

The start velocities are then prepared in this order:

1. the centre-of-mass velocity is removed;
2. with `[velocities]`, they are scaled by $\sqrt{T/T_\mathrm{kin}}$;
3. with `remove_angular`, rigid rotation is removed;
4. with constraints, the velocity along every constraint is removed (§11.2);
5. with `[velocities]` and step 3 or 4, they are scaled again.

$T_\mathrm{kin}$ is computed with $N_f=3N-N_\mathrm{constraints}-3$, minus 3 more with
`remove_angular`. Without `[velocities]`, the package velocities (or zero) are used and not
scaled.

Rotation removal (non-periodic systems only): with $\mathbf d_i=\mathbf r_i-\mathbf R$,

$$
\mathbf L=\sum_im_i\,\mathbf d_i\times\mathbf v_i,\quad
\mathsf I=\sum_im_i\big(d_i^2\,\mathsf 1-\mathbf d_i\otimes\mathbf d_i\big),\quad
\boldsymbol\omega=\mathsf I^{-1}\mathbf L,\quad
\mathbf v_i\leftarrow\mathbf v_i-\boldsymbol\omega\times\mathbf d_i .
$$

Rigid rotation lies along the constraint surface and constraint impulses carry no momentum, so
steps 1, 3 and 4 do not undo each other. Atoms all on one line have only two rotational degrees
of freedom; `remove_angular` is refused for them.

The run counts $N_\mathrm{removed}=3$ more with `remove_angular`, except for Langevin dynamics,
whose noise brings the rotation back.

The temperature reported at step 0 equals the requested $T$ except for Langevin dynamics, where
the run's $N_f$ is larger than that of the start: without periodic centre-of-mass removal it
counts the centre of mass (3 more), and with `remove_angular` the rotation (3 more).

## 9. Thermostats

### 9.1 CSVR: canonical sampling through velocity rescaling

Bussi, Donadio, Parrinello (2007). The kinetic energy follows

$$
\mathrm dK=(\bar K-K)\frac{\mathrm dt}{\tau}+2\sqrt{\frac{K\bar K}{N_f\,\tau}}\,\mathrm dW_t,
\qquad\bar K=\tfrac12N_fk_BT .
$$

Over an interval $\delta$ ($\delta=\Delta t/2$ in the step above) it is resampled exactly. With
$c=e^{-\delta/\tau}$, $R_1\sim\mathcal N(0,1)$ and $S\sim\chi^2(N_f-1)$:

$$
K'=K+(1-c)\left[\frac{\bar K\,(R_1^2+S)}{N_f}-K\right]+2R_1\sqrt{\frac{c\,(1-c)\,K\bar K}{N_f}},
$$

$$
\mathbf v_i\leftarrow\sqrt{K'/K}\;\mathbf v_i .
$$

The scale factor is taken positive (as in GROMACS). Nothing happens if $K=0$.

### 9.2 Nosé–Hoover chains

Martyna, Tuckerman, Tobias, Klein (1996). A chain of $M$ thermostat variables with positions
$\xi_j$ and velocities $\nu_j$ (default $M=3$, allowed 1–10):

$$
\begin{aligned}
\dot{\mathbf v}_i&=\mathbf F_i/m_i-\nu_1\mathbf v_i,\\
\dot\nu_j&=G_j-\nu_j\nu_{j+1}\quad(j<M),\qquad\dot\nu_M=G_M,\\
\dot\xi_j&=\nu_j,
\end{aligned}
$$

$$
G_1=\frac{2K-N_fk_BT}{Q_1},\qquad
G_j=\frac{Q_{j-1}\nu_{j-1}^2-k_BT}{Q_j}\quad(j\ge2),
$$

with thermostat masses $Q_1=N_fk_BT\tau^2$ and $Q_{j\ge2}=k_BT\tau^2$.

The chain is propagated over $\delta=\Delta t/2$ with the five-stage, fourth-order
Suzuki–Yoshida composition,

$$
w_1=w_2=w_4=w_5=\frac1{4-4^{1/3}},\qquad w_3=1-4w_1 .
$$

For each stage $s=1,\dots,5$, with $t=w_s\delta$:

1. $\nu_M\leftarrow\nu_M+\tfrac t2G_M$
2. for $j=M-1$ down to $1$:
   $\nu_j\leftarrow\nu_je^{-t\nu_{j+1}/4}$, then $\nu_j\leftarrow\nu_j+\tfrac t2G_j$, then
   $\nu_j\leftarrow\nu_je^{-t\nu_{j+1}/4}$
3. $\lambda\leftarrow\lambda\,e^{-t\nu_1}$ and $K\leftarrow K\,e^{-2t\nu_1}$
4. $\xi_j\leftarrow\xi_j+t\,\nu_j$ for all $j$
5. for $j=1$ up to $M-1$: the same three operations as in 2
6. $\nu_M\leftarrow\nu_M+\tfrac t2G_M$

Each $G_j$ is evaluated with the current values. After the five stages the particle velocities
are multiplied by the accumulated factor $\lambda$ (initially 1).

The extended-system energy is

$$
U_\mathrm{bath}=\sum_{j=1}^M\tfrac12Q_j\nu_j^2+N_fk_BT\,\xi_1+k_BT\sum_{j=2}^M\xi_j .
$$

### 9.3 Langevin dynamics (BAOAB)

$$
\mathrm d\mathbf v_i=\frac{\mathbf F_i}{m_i}\mathrm dt-\gamma\,\mathbf v_i\,\mathrm dt
+\sqrt{\frac{2\gamma k_BT}{m_i}}\,\mathrm d\mathbf W_i .
$$

The O operator is the exact Ornstein–Uhlenbeck solution over a full step, with
$c=e^{-\gamma\Delta t}$ and $\mathbf R_i$ three independent standard normal numbers:

$$
\mathbf v_i\leftarrow c\,\mathbf v_i+\sqrt{(1-c^2)\frac{k_BT}{m_i}}\;\mathbf R_i .
$$

With constraints, R follows O. The heat taken up in O is then the change of the kinetic energy
**along the constraint surface**,

$$
\Delta K_\mathrm O=K\big(\mathcal R\,\mathbf v_\mathrm{after\ O}\big)-K\big(\mathcal R\,\mathbf v_\mathrm{before\ O}\big),
$$

where $\mathcal R$ is the velocity projection of §11.2. The noise along the constraints is
removed again and is not heat. Without constraints $\mathcal R$ is the identity.

`langevin` requires the integrator `langevin-baoab` and vice versa.

## 10. Barostat

Isotropic stochastic cell rescaling, C-rescale (Bernetti & Bussi 2020). With $\ell=\ln V$
(the paper's $\varepsilon$), isothermal compressibility $\beta_T$ and coupling time $\tau_P$:

$$
\mathrm d\ell=-\frac{\beta_T}{\tau_P}\left(P_0-p_\mathrm{int}-\frac{k_BT}{V}\right)\mathrm dt
+\sqrt{\frac{2k_BT\,\beta_T}{V\,\tau_P}}\,\mathrm dW_t .
$$

Every $n_P$ steps (default 10) one Euler–Maruyama step over $\delta=n_P\Delta t$ is made:

$$
\Delta\ell=-\frac{\beta_T}{\tau_P}\left(P_0-p_\mathrm{int}-\frac{k_BT}{V}\right)\delta
+\sqrt{\frac{2k_BT\,\beta_T\,\delta}{V\,\tau_P}}\;R,\qquad R\sim\mathcal N(0,1).
$$

Here $p_\mathrm{int}$ is the **molecular** pressure (§7.3) of the state at the start of the
step, and $T$ is the thermostat's temperature (a barostat without thermostat is refused).

With $\mu=e^{\Delta\ell/3}$ the cell, the drifted positions and the half-kicked velocities are
rescaled:

$$
\mathbf h\leftarrow\mu\,\mathbf h,
$$

$$
\begin{aligned}
\text{atom in a group }G:\quad&\mathbf r_i\leftarrow\mathbf r_i+(\mu-1)\mathbf R_G,&
\mathbf v_i\leftarrow\mathbf v_i+(\mu^{-1}-1)\mathbf V_G,\\
\text{unconnected atom}:\quad&\mathbf r_i\leftarrow\mu\,\mathbf r_i,&
\mathbf v_i\leftarrow\mathbf v_i/\mu .
\end{aligned}
$$

Molecular geometry, and therefore every constraint, is unchanged by the move.

The sampled ensemble does not depend on $\beta_T$ and $\tau_P$; their ratio sets only how fast
the volume relaxes. The $k_BT/V$ term assumes that the centre-of-mass momentum is removed. If
it is kept, the mean volume of an ideal gas is too large by $(N+2)/(N+1)$.

Only isotropic coupling is implemented.

## 11. Holonomic constraints

Each constraint $c$ fixes a distance, $\sigma_c=\lvert\mathbf r_{ij}\rvert^2-d_c^2=0$
(minimum image). The algorithm is RATTLE (Andersen 1983), solved iteratively (Gauss–Seidel,
package order), with $w_i=1/m_i$ and relative tolerance $10^{-10}$. A constraint that does not
converge within 1000 iterations is an error. A state that already satisfies the constraints is
left bit for bit unchanged.

### 11.1 Positions (S)

After a drift of duration $\delta$ ($\Delta t$, or $\Delta t/2$ in BAOAB), with
$\mathbf r^0_{ij}$ the bond vector at the start of that drift, iterate over all constraints
with $\big\lvert\,\lvert\mathbf r_{ij}\rvert-d_c\big\rvert>10^{-10}d_c$:

$$
g=\frac{d_c^2-r_{ij}^2}{2\,(w_i+w_j)\,\mathbf r_{ij}\cdot\mathbf r_{ij}^0},\qquad
\Delta\mathbf r_i=+g\,w_i\,\mathbf r_{ij}^0,\qquad\Delta\mathbf r_j=-g\,w_j\,\mathbf r_{ij}^0,
$$

$$
\mathbf r\leftarrow\mathbf r+\Delta\mathbf r,\qquad\mathbf v\leftarrow\mathbf v+\Delta\mathbf r/\delta .
$$

### 11.2 Velocities (R)

The constraint requires $\mathbf r_{ij}\cdot\mathbf v_{ij}=0$. Iterate with

$$
\kappa=\frac{\mathbf r_{ij}\cdot\mathbf v_{ij}}{(w_i+w_j)\,r_{ij}^2},\qquad
\mathbf v_i\leftarrow\mathbf v_i-\kappa\,w_i\,\mathbf r_{ij},\qquad
\mathbf v_j\leftarrow\mathbf v_j+\kappa\,w_j\,\mathbf r_{ij},
$$

until $\lvert\mathbf r_{ij}\cdot\mathbf v_{ij}\rvert\le10^{-10}\,d_c\cdot(1\ \mathrm{nm/ps})$.

### 11.3 Instantaneous constraint forces

Differentiating the constraint twice gives, with $\mathbf a_i=(\mathbf F_i+\mathbf g_i)/m_i$ and
$\mathbf g_i$ the total constraint force on $i$,

$$
\lvert\mathbf v_{ij}\rvert^2+\mathbf r_{ij}\cdot(\mathbf a_i-\mathbf a_j)=0 .
$$

Each constraint exerts $+\lambda_c\mathbf r_{ij}$ on $i$ and $-\lambda_c\mathbf r_{ij}$ on $j$;
the multipliers $\lambda_c$ are solved from this linear system.

### 11.4 Constraint virial

$$
\mathsf W_c=\sum_c\mathbf r_{ij}\otimes\lambda_c\mathbf r_{ij}.
$$

It is computed from the instantaneous forces of the state, independently of the integrator, and
added to the provider virial.

## 12. The conserved quantity

The column `conserved_energy_kjmol` monitors the accuracy of the integration:

$$
H=K+U+\begin{cases}0&\text{NVE}\\
U_\mathrm{bath}&\text{Nosé–Hoover chain}\\
-\sum\Delta K_\mathrm{O}&\text{CSVR, Langevin}\end{cases}
\ \ +\ \ \Big[P_0V-W_\mathrm{baro}\Big]_\text{NPT}
$$

- $\Delta K_\mathrm O$ is the change of kinetic energy made by one application of the
  thermostat (for constrained Langevin dynamics, §9.3).
- $W_\mathrm{baro}$ accumulates, for every barostat move,
  $\Delta K+P_0\,\Delta V+\Delta U$.
- $\Delta U$ of the move is estimated by the trapezoid rule from the virial conjugate to the
  molecular scaling, before and after:

$$
\Delta U\approx-\tfrac12\big(\mathrm{tr}\,\mathsf W_\mathrm{mol}^\mathrm{before}
+\mathrm{tr}\,\mathsf W_\mathrm{mol}^\mathrm{after}\big)\,\frac{\Delta\ell}3 .
$$

A one-sided estimate drifts strongly for molecules with stiff bonds. With the LJ tail correction
$H$ cannot be exactly conserved at changing volume, because
$\mathrm{tr}\,\mathsf W_\mathrm{tail}/3V$ is not $-\mathrm dU_\mathrm{tail}/\mathrm dV$ for a
truncated potential.

## 13. Energy minimization

`ucmd minimize` uses FIRE 2.0 (Guénolé et al. 2020) with a semi-implicit Euler integrator at
fixed cell. $\mathbf v$, $\mathbf F$ below are $3N$-component vectors. Convergence:
$\max_i\lvert\mathbf F_i\rvert\le F_\mathrm{tol}$ (default 100 kJ mol⁻¹ nm⁻¹).

At every iteration, with the power $\mathcal P=\mathbf F\cdot\mathbf v$:

1. **If $\mathcal P>0$:** count a downhill step. After more than $N_\mathrm{delay}$ consecutive
   ones,
   $\Delta t\leftarrow\min(\Delta t f_\mathrm{inc},\Delta t_\mathrm{max})$ and
   $\alpha\leftarrow\alpha f_\alpha$.
2. **Else:** count an uphill step. From iteration $N_\mathrm{delay}$ on, set
   $\alpha=\alpha_0$, and $\Delta t\leftarrow\Delta tf_\mathrm{dec}$ unless this falls below
   $\Delta t_\mathrm{min}$. Move back half a step,
   $\mathbf r\leftarrow\mathbf r-\tfrac12\Delta t\,\mathbf v$, and set $\mathbf v=0$. The forces
   are not re-evaluated at this point.
3. Kick: $\mathbf v_i\leftarrow\mathbf v_i+\Delta t\,\mathbf F_i/m_i$.
4. Mix: $\mathbf v\leftarrow(1-\alpha)\,\mathbf v+\alpha\,\lvert\mathbf v\rvert\,\hat{\mathbf F}$.
5. Move: $\mathbf r\leftarrow\mathbf r+s\,\Delta t\,\mathbf v$, with
   $s=\min\big(1,\ d_\mathrm{max}/(\Delta t\max_i\lvert\mathbf v_i\rvert)\big)$.
6. Evaluate $U$ and $\mathbf F$.

| $\Delta t_0$ | $\Delta t_\mathrm{max}$ | $\Delta t_\mathrm{min}$ | $N_\mathrm{delay}$ | $f_\mathrm{inc}$ | $f_\mathrm{dec}$ | $\alpha_0$ | $f_\alpha$ | $d_\mathrm{max}$ |
|---|---|---|---|---|---|---|---|---|
| 0.001 ps | $10\,\Delta t_0$ | $0.02\,\Delta t_0$ | 20 | 1.1 | 0.5 | 0.25 | 0.99 | 0.01 nm |

It stops without converging after 10 000 iterations (default) or more than 2000 consecutive
uphill steps; nothing is then written. With constraints the forces are projected onto the
constraint manifold (§11.3 with $\mathbf v=0$), S follows every move, and R acts on the FIRE
velocity.

## 14. Random numbers, reproducibility, restart

- **Generator:** ChaCha8, one independent stream per purpose (initial velocities, thermostat,
  barostat, backend check), all derived from the run's `seed`.
- **Samplers:** uniform deviates with 53 bits; normal deviates by Marsaglia's polar method;
  gamma deviates by Marsaglia–Tsang, with $\chi^2(k)=2\,\Gamma(k/2)$.
- **Bitwise reproducibility (CPU):** transcendental functions come from the pure-Rust `libm`;
  parallel sums use fixed chunk boundaries and a fixed reduction order; the FFT is scalar. The
  same version gives the same trajectory on any machine and for any thread count.
- **Checkpoint:** positions, velocities, cell, step, time, random-generator states, chain
  variables $(\xi_j,\nu_j)$ and the accumulated thermostat and barostat work. A restarted run is
  bitwise identical to an uninterrupted one.

## 15. The OpenMM backend, limitations and verification

### 15.1 The OpenMM (GPU) backend

A machine profile can hand a run to OpenMM
([bridge](../bridge/src/ucmd_bridge/openmm_backend.py)). The run starts only if a single point
agrees with the CPU reference: energy within $10^{-6}$ relative, forces within $10^{-5}$
(double precision) or $2\times10^{-4}$ (mixed). The potential of §5–§6 is the same. The
velocity Verlet, Nosé–Hoover and BAOAB splittings are the engine's own, written as OpenMM
`CustomIntegrator`s with on-step velocities. The following differ:

| Aspect | CPU reference | OpenMM backend |
|---|---|---|
| CSVR thermostat | yes | refused |
| Barostat | C-rescale (§10) | `MonteCarloBarostat` |
| Virial, pressure tensor | yes | no virial; with `[output.thermo] pressure_tensor`, the atomic tensor on every thermo row, from central differences of the energy under six affine strains ([ADR 0022](https://github.com/mines-of-morja/UnitcellMD/blob/main/docs/decisions/0022-gpu-pressure-tensor.md)); refused with constraints |
| Pressure column | atomic, every output | molecular, numerical volume derivative, every `--pressure-every` steps; `nan` otherwise. With the tensor: its trace / 3 on every thermo row, the molecular value only in `pressure_molecular_bar` |
| Coulomb | direct, Ewald, PME order 4–6 | direct, PME order 5 |
| `remove_angular` | yes | refused |
| COM removal | end of step | start of step (`CMMotionRemover`) |
| Initial velocities | §8.3, engine's generator, exact $T_\mathrm{kin}$ | OpenMM's generator, no rescaling |
| `conserved_energy` | §12 | $K+U$, plus $U_\mathrm{bath}$ (chain) and $P_0V$ (NPT). **No heat term for Langevin and no barostat work**, so it is not conserved there |
| Precision | double | double; mixed or single only with a thermostat |
| Package velocities (no `[velocities]`) | centre-of-mass velocity removed | used unchanged |
| Tail correction with potential shift | accepted | refused |
| Trajectory | bitwise reproducible | statistically equivalent only |

`MonteCarloBarostat`, as OpenMM documents it, proposes a volume change $V\to V'$ that scales
molecule centres and accepts it with probability $\min(1,e^{-\Delta\mathcal W/k_BT})$, where
$\Delta\mathcal W=\Delta U+P_0\,\Delta V-N_\mathrm{mol}k_BT\ln(V'/V)$.

### 15.2 Limitations and known discrepancies

**Numerical, inherent to the method**

- Finite time step. For the flexible electrolyte models at 1 fs against 0.5 fs, densities read
  0.2–0.3 % low and diffusion coefficients 5–10 % high
  ([ADR 0017](https://github.com/mines-of-morja/UnitcellMD/blob/main/docs/decisions/0017-timestep-1fs.md)).
- On-step atomic pressure of flexible molecules is biased low (§7.3).
- A truncated LJ potential is discontinuous at $r_c$.

**Open points in the code**

- The engine does not call a provider's `finalize()` at the end of a run, although the spec
  says so. The i-PI provider sends `EXIT` when it is dropped.
- The i-PI provider was tested with ASE only.

**Corrected on 2026-11-29** (present in `main` at `dea7ebd`; they affect results made with that
version)

| Was | Effect |
|---|---|
| constrained Langevin booked noise that R removes as heat | `conserved_energy` drifted by $-N_\mathrm{constraints}\,k_BT(1-c^2)/2$ per step; trajectories were correct |
| velocities were scaled before the constraint projection | constrained runs started at $T(3N-3-N_\mathrm{constraints})/(3N-3)$ on average |
| `remove_angular` was not counted during the run | temperature and thermostat target used 3 degrees of freedom too many |
| the i-PI provider did not speak the protocol | no real client could connect |

**Not implemented**

Anisotropic pressure coupling, multiple time stepping, QM/MM, dynamics of polarizable models
(their energies and forces are: [drude.md](drude.md)).

### 15.3 Verification evidence

| What | Result | Report |
|---|---|---|
| Single points of the 7036-atom electrolyte against OpenMM | energy relative error ≤ 1.6·10⁻¹³ | [m2a](../validation/m2a/REPORT.md) |
| Liquid argon NVE against OpenMM and Rahman 1964 | all criteria pass | [argon](../validation/argon/REPORT.md) |
| Argon density under C-rescale against Monte Carlo barostat | −0.15 % (1.0 combined standard errors) | [npt-argon](../validation/npt-argon/REPORT.md) |
| GPU against CPU, single point and NVE | pass in double precision | [e37-openmm](../validation/e37-openmm/REPORT.md) |
| ASE Lennard-Jones over i-PI against the engine's | forces to 4·10⁻¹³; trajectories agree | [ipi](../validation/ipi/REPORT.md) |

Every provider also passes finite-difference tests of forces and strain virial
([testkit.rs](../crates/ucmd-force/src/testkit.rs)).

**The equations of this document** were implemented independently and compared with the binary
([report](../validation/theory/REPORT.md)). They reproduce its single points to round-off, and
its short trajectories and minimization to the printed precision.

## 16. References and source map

### 16.1 Method references

1. W. C. Swope, H. C. Andersen, P. H. Berens, K. R. Wilson, J. Chem. Phys. 76, 637 (1982).
2. M. Tuckerman, B. J. Berne, G. J. Martyna, J. Chem. Phys. 97, 1990 (1992).
3. G. Bussi, D. Donadio, M. Parrinello, J. Chem. Phys. 126, 014101 (2007).
4. G. J. Martyna, M. E. Tuckerman, D. J. Tobias, M. L. Klein, Mol. Phys. 87, 1117 (1996).
5. B. Leimkuhler, C. Matthews, Appl. Math. Res. Express 2013, 34.
6. B. Leimkuhler, C. Matthews, Proc. R. Soc. A 472, 20160138 (2016).
7. M. Bernetti, G. Bussi, J. Chem. Phys. 153, 114107 (2020).
8. H. C. Andersen, J. Comput. Phys. 52, 24 (1983).
9. U. Essmann et al., J. Chem. Phys. 103, 8577 (1995).
10. J. Guénolé et al., Comput. Mater. Sci. 175, 109584 (2020).
11. G. Marsaglia, W. W. Tsang, ACM Trans. Math. Softw. 26, 363 (2000).

### 16.2 Where each part lives

| Section | Source |
|---|---|
| §2 | [units.rs](../crates/ucmd-core/src/units.rs) |
| §3 | [cell.rs](../crates/ucmd-core/src/cell.rs), [state.rs](../crates/ucmd-core/src/state.rs), [system.rs](../crates/ucmd-core/src/system.rs) |
| §4 | [provider.rs](../crates/ucmd-force/src/provider.rs), [guarded.rs](../crates/ucmd-force/src/guarded.rs), [registry.rs](../crates/ucmd-cli/src/registry.rs) |
| §5 | [bonded.rs](../crates/ucmd-providers-classical/src/bonded.rs) |
| §6 | [nonbonded.rs](../crates/ucmd-providers-classical/src/nonbonded.rs), [pme.rs](../crates/ucmd-providers-classical/src/pme.rs), [topology.rs](../crates/ucmd-providers-classical/src/topology.rs), [neighbor.rs](../crates/ucmd-providers-classical/src/neighbor.rs) |
| §7 | [kinetics.rs](../crates/ucmd-md/src/kinetics.rs), [dynamics.rs](../crates/ucmd-md/src/dynamics.rs) |
| §8, §12 | [dynamics.rs](../crates/ucmd-md/src/dynamics.rs), [velocities.rs](../crates/ucmd-md/src/velocities.rs), [main.rs](../crates/ucmd-cli/src/main.rs) |
| §9 | [thermostat.rs](../crates/ucmd-md/src/thermostat.rs) |
| §10 | [barostat.rs](../crates/ucmd-md/src/barostat.rs), [dynamics.rs](../crates/ucmd-md/src/dynamics.rs) |
| §11 | [constraints.rs](../crates/ucmd-md/src/constraints.rs) |
| §4.4 | [ucmd-providers-ipi](../crates/ucmd-providers-ipi/src/lib.rs) |
| §13 | [minimize.rs](../crates/ucmd-md/src/minimize.rs) |
| §14 | [random.rs](../crates/ucmd-md/src/random.rs), [runner.rs](../crates/ucmd-cli/src/runner.rs) |
| §15.1 | [bridge](../bridge/src/ucmd_bridge/) |
