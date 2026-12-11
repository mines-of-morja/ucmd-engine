"""Physical constants of the bridge (spec/units.md §2), derived from CODATA 2018.

The only place in the bridge where physical constants are written down (CLAUDE.md invariant 3).
Units: nm, ps, amu, kJ/mol, e, K.
"""

from __future__ import annotations

import math

ELEMENTARY_CHARGE_C = 1.602176634e-19  # exact (SI 2019)
AVOGADRO_PER_MOL = 6.02214076e23  # exact
BOLTZMANN_J_PER_K = 1.380649e-23  # exact
VACUUM_PERMITTIVITY_F_PER_M = 8.8541878128e-12  # CODATA 2018

BOLTZMANN_KJMOL_K = BOLTZMANN_J_PER_K * AVOGADRO_PER_MOL / 1000.0
"""k_B·N_A in kJ mol⁻¹ K⁻¹."""
COULOMB_KJMOL_NM_E2 = (
    ELEMENTARY_CHARGE_C**2 * AVOGADRO_PER_MOL / (4.0 * math.pi * VACUUM_PERMITTIVITY_F_PER_M) * 1e6
)
"""e²N_A/(4πε₀) in kJ mol⁻¹ nm e⁻² (138.935457644…, the value of OpenMM's ONE_4PI_EPS0)."""
BAR_PER_KJMOL_NM3 = 1e25 / AVOGADRO_PER_MOL
"""1 kJ mol⁻¹ nm⁻³ in bar."""
