"""Explain t=0 discrepancy; evaluates the literal VVODD field shift read-only.

This diagnostic is not used by the solver or dataset generator.
"""
from pathlib import Path
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from chemar_dataset.legacy import read_species

species = read_species(Path(__file__).parent / "original/bufermm.h2")["species"]
x = np.array([.6667, 0, 0, .3333, 0, 0, 0, 0])
masses = np.array([s["molar_mass_kg_mol"] for s in species])
h, entropy = [], []
for entry in species:
    p = entry["thermo"][-1]
    b = p["coefficients"]
    # Literal READ consumes 7 coefficients then calls the eighth value Tmin,
    # the intended Tmin Tmax, and discards the intended Tmax. SJHALL/SJSALL
    # extrapolate from the shifted upper bound, using the upper polynomial.
    t_boundary = p["T_min"]
    y = t_boundary / 10000
    h_boundary = b[2] - b[3] - 10000*b[7] + 10000*(b[5]*y - 2*b[6]/y + b[8]*y**2 + 2*b[9]*y**3 + 3*b[10]*y**4)
    cp = b[5] + 2*b[6]/y**2 + 2*b[8]*y + 6*b[9]*y**2 + 12*b[10]*y**3
    s_boundary = b[4] + b[5] + b[5]*math.log(y) - b[6]/y**2 + 2*b[8]*y + 3*b[9]*y**2 + 4*b[10]*y**3
    h.append(h_boundary + cp * (1100 - t_boundary))
    entropy.append(s_boundary + cp * math.log(1100/t_boundary))
mean_mass = x @ masses
enthalpy = x @ h / mean_mass
print(f"Literal shifted-boundary H(1100)={enthalpy:.12g} J/kg")
print(f"Literal shifted-boundary E(1100)={enthalpy - 8.3144 * 1100/mean_mass:.12g} J/kg")
print("r1: H=2017390 J/kg; E=1255810 J/kg (six significant digits)")
