"""Validate the distributed-heat-release combustor against paper Fig. 3 (Burr & Paulson):
sea-level Isp of CH4/O2 vs equivalence ratio, T2.0 = 300 K, q1/q = 0, 0.05, 0.10.
Approximate peak values read off the paper's plots are printed for comparison."""
import numpy as np
from rdre_core import ReactingMixture

ATM = 101325.0
PAPER_PEAK = {5: 288, 10: 308, 20: 325, 50: 345}      # q1/q = 0, read from Fig. 3(a)-(d)
for p_atm in (5, 10, 20, 50):
    best = 0
    for q1 in (0.0, 0.05, 0.10):
        row = []
        for phi in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            m = ReactingMixture("gri30_highT.yaml", "CH4", "O2", phi)
            c = m.run_combustor(300.0, p_atm * ATM, q1, 0.0)
            isp = m.nozzle(c["p0"], c["h0"])["Isp"]
            row.append(isp)
        print(f"{p_atm:3d} atm  q1/q={q1:4.2f}  Isp(phi=0.5..3.0) = " + " ".join(f"{v:6.1f}" for v in row))
        if q1 == 0:
            best = max(row)
    print(f"        paper peak (q1=0) ~{PAPER_PEAK[p_atm]} s ; model coarse-grid peak {best:.1f} s")
