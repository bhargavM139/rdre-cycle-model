"""Validate rdre_wall.py against the measurements in Lv et al. (2023), Tables 1-3.

Like the authors: calibrate the Bartz correction factor X on Test 1, then check Tests 2 and 3.
Unknowns not given in the extracted paper text are assumptions (printed below): red-copper
properties, slab thickness 19 mm (82 mm bore / 120 mm outer diameter; 40 mm assumed at the throat),
throat curvature radius.
"""
import numpy as np
from scipy.optimize import brentq
from rdre_wall import MATERIALS, bartz_hg, solve_hot_wall, infer_gas_temperature, campo, slab_coefficients

MAT = MATERIALS["copper"]
DELTA = 0.019                      # (120 - 82)/2 mm, cylindrical/convergent sections
DELTA_G = 0.040                    # ASSUMPTION: thicker wall around the throat (not given in the paper)
R_THROAT = 0.01374                 # throat radius [m]
DT = 2 * R_THROAT
R_CURV_OVER_RT = 1.0               # ASSUMPTION: throat radius of curvature = throat radius
T_END = 4.0                        # hot-run time at which the wall data were taken [s]

# Table 3 (test 2 gas properties, used for all tests): section -> (gamma, Ma, mu[Pa s], cp, Pr, r[m])
SECTIONS = {
    "B": (1.1256, 0.0, 1.1501e-4, 2279.5, 0.5618, 0.041023),
    "D": (1.1256, 0.0, 1.1501e-4, 2279.5, 0.5618, 0.041023),
    "E": (1.1256, 0.0, 1.1501e-4, 2279.5, 0.5618, 0.041023),
    "F": (1.1255, 0.086, 1.1498e-4, 2279.5, 0.5618, 0.035750),
    "G": (1.1215, 1.029, 1.1097e-4, 2268.6, 0.5686, 0.013740),
}
# Table 1 / 2: test -> (T0, mdot [kg/s], pc [Pa], gas T by section, wall T at 3 mm, wall T at 5 mm)
TESTS = {
    1: (344.0, 0.605 + 0.208, 2.21e6, dict(B=564, D=683, E=1063, F=1182),
        dict(B=374, D=406, E=460, F=484, G=958), dict(B=375, D=408, E=459, F=479, G=945)),
    2: (315.0, 0.701 + 0.202, 2.50e6, dict(B=630, D=785, E=1158, F=1177),
        dict(B=353, D=386, E=441, F=464, G=957), dict(B=352, D=388, E=443, F=458, G=940)),
    3: (301.0, 0.726 + 0.198, 2.52e6, dict(B=572, D=706, E=1039, F=1145),
        dict(B=339, D=376, E=433, F=446, G=948), dict(B=338, D=377, E=431, F=450, G=919)),
}
G_GAS_THROAT = {1: None, 2: 1770.0, 3: 1750.0}      # paper Sec. 4.2 inverse estimates (K)


def film_for(section, test, X):
    gam, Ma, mu, cp, Pr, r = SECTIONS[section]
    T0, mdot, pc, *_ = TESTS[test]
    At = np.pi * R_THROAT ** 2
    cstar = pc * At / mdot
    return lambda Twg, Tst: bartz_hg(mu, cp, Pr, DT, pc, cstar, R_CURV_OVER_RT * R_THROAT,
                                     At / (np.pi * r ** 2), Tst, Twg, gam, Ma, X)


def predict(test, X, depth):
    T0, mdot, pc, gas, w3, w5 = TESTS[test]
    out = {}
    for s in "BDEFG":
        Tst = gas.get(s, G_GAS_THROAT[test])
        if Tst is None:
            continue
        f = film_for(s, test, X)
        d = DELTA_G if s == "G" else DELTA
        out[s] = solve_hot_wall(lambda Tw: f(Tw, Tst), T0, Tst, T_END, d, MAT, depth)["T_depth"]
    return out


def mean_err(test, X, depth, measured):
    pred = predict(test, X, depth)
    errs = [abs(pred[s] - measured[s]) / measured[s] * 100 for s in pred if s in measured]
    return float(np.mean(errs)), pred


def main():
    print("Assumptions: copper k=%.0f W/mK rho=%.0f cp=%.0f; slab %.0f mm (%.0f mm at throat); R_curv = %.1f r_t; t = %.0f s"
          % (MAT.k, MAT.rho, MAT.cp, DELTA * 1e3, DELTA_G * 1e3, R_CURV_OVER_RT, T_END))
    print("\n-- Campo one-term correlations (paper Eq. 22) vs exact eigenvalue solution --")
    print("   Bi     mu1(exact) mu1(Eq22c)   A1(exact) A1(Eq22a)   B1 exact sin(mu)/mu  B1 (Eq22b)")
    for Bi in (0.1, 0.5, 1.0, 3.0, 10.0):
        mu, Cn = slab_coefficients(Bi, 3)
        A1c, B1c, mu1c = campo(Bi)
        print(f"  {Bi:5.1f}   {mu[0]:9.4f}  {mu1c:9.4f}   {Cn[0]:9.4f}  {A1c:9.4f}   {np.sin(mu[0])/mu[0]:9.4f}  {B1c:12.4f}")

    # calibrate X on test 1 (average error over 3 mm and 5 mm sensors)
    def obj(X):
        e3, _ = mean_err(1, X, 0.003, TESTS[1][4]); e5, _ = mean_err(1, X, 0.005, TESTS[1][5])
        return (e3 + e5) / 2 - 0.0
    Xs = np.linspace(0.6, 3.0, 49)
    X_fit = Xs[int(np.argmin([obj(x) for x in Xs]))]
    print(f"\nX calibrated on Test 1 (grid min of mean |error|): {X_fit:.2f}   (paper: 1.5)")

    for X, label in ((1.0, "uncorrected Bartz, X = 1"), (1.5, "paper's X = 1.5"), (X_fit, f"this fit, X = {X_fit:.2f}")):
        print(f"\n== {label} ==")
        for test in (2, 3):
            e3, p3 = mean_err(test, X, 0.003, TESTS[test][4])
            e5, p5 = mean_err(test, X, 0.005, TESTS[test][5])
            print(f" test {test}: mean error 3 mm {e3:5.2f}%   5 mm {e5:5.2f}%")
            print("    section  meas3  calc3  meas5  calc5")
            for s in p3:
                print(f"       {s}     {TESTS[test][4][s]:5.0f}  {p3[s]:5.0f}  {TESTS[test][5][s]:5.0f}  {p5[s]:5.0f}")

    print("\n== inverse: gas temperature from wall data at the throat (paper: 1750 K test 3, 1770 K test 2) ==")
    for test in (2, 3):
        f = film_for("G", test, 1.5)
        T0 = TESTS[test][0]
        # film depends on the unknown Tst through sigma, so close the loop inside the root find
        def g(Tst, f=f, test=test, T0=T0):
            return solve_hot_wall(lambda Tw: f(Tw, Tst), T0, Tst, T_END, DELTA_G, MAT, 0.003)["T_depth"] - TESTS[test][4]["G"]
        Tg = brentq(g, 600.0, 4500.0)
        print(f" test {test}: inferred near-wall gas stagnation temperature at the throat = {Tg:.0f} K")


if __name__ == "__main__":
    main()
