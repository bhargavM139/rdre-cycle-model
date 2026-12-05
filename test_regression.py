"""Regression tests for the RDRE dual expander model.
Run:  python test_regression.py        (or: python -m pytest test_regression.py)
Reference values come from the paper (Fig. 3 peaks, Table 3, closure limits) and from the
validated state of this code; tolerances are deliberately loose enough to survive solver
tweaks but tight enough to catch a real physics/units regression.
"""
import math
import numpy as np
from rdre_core import ReactingMixture
from rdre_cycle import DualExpanderRDRE, Design, H2_O2, CH4_O2

ATM = 101325.0
VAC = dict(p_exit=50.0, p_amb=50.0)


def test_fig3_ch4_10atm_peak_isp():
    m = ReactingMixture("gri30_highT.yaml", "CH4", "O2", 1.5)
    c = m.run_combustor(300.0, 10 * ATM, 0.0, 0.0)
    assert abs(m.nozzle(c["p0"], c["h0"])["Isp"] - 308.0) < 3.0          # paper ~308 s


def test_fig3_pre_detonation_deflagration_costs_isp():
    m = ReactingMixture("gri30_highT.yaml", "CH4", "O2", 1.5)
    isp = [m.nozzle(*[m.run_combustor(300.0, 10 * ATM, q1, 0.0)[k] for k in ("p0", "h0")])["Isp"]
           for q1 in (0.0, 0.05, 0.10)]
    assert isp[0] > isp[1] > isp[2]
    assert abs(isp[1] - 288.0) < 4.0 and abs(isp[2] - 278.0) < 4.0       # paper readings


def test_cj_point_is_sonic():
    m = ReactingMixture("gri30_highT.yaml", "H2", "O2", 1.35)
    c = m.run_combustor(500.0, 15e5, 0.0, 0.0)
    assert abs(c["cj_sonic_residual"]) < 1e-3                            # u2 == a2
    assert 3000 < c["D_CJ"] < 3500                                       # H2/O2 CJ speed, m/s


def test_heat_release_split_and_pressure_gain():
    m = ReactingMixture("gri30_highT.yaml", "CH4", "O2", 1.35)
    det = m.run_combustor(400.0, 10e5, 0.0, 0.0)
    cpc = m.run_combustor(400.0, 10e5, 0.0, 1.0)                         # q2 = 0: constant-pressure
    assert math.isclose(cpc["p0"], 10e5, rel_tol=1e-9)
    assert det["p0"] > 1.5 * cpc["p0"]                                   # detonation pressure gain


def test_table3_h2_1000lbf():
    e = DualExpanderRDRE(H2_O2, Design(d_o=0.055, mdot_flux=1845.0, **VAC))
    r = e.solve()
    assert r["closed"] and r["converged"]
    assert abs(r["P_pump_fuel_MW"] / 0.06635 - 1) < 0.03
    assert abs(r["P_pump_ox_MW"] / 0.02680 - 1) < 0.03
    assert abs(r["Q_fuel_MW"] / 0.8845 - 1) < 0.03
    assert abs(r["Q_ox_MW"] / 1.018 - 1) < 0.03
    assert abs(r["T20"] - 585.4) < 20.0


def test_closure_limits_h2():
    e = DualExpanderRDRE(H2_O2, Design(d_o=0.055, mdot_flux=1845.0, **VAC))
    assert e.solve(q1=0.09)["closed"]
    assert not e.solve(q1=0.18)["closed"]                                # paper: fails ~10%
    assert e.solve(q3=0.6)["closed"]
    assert not e.solve(q3=0.85)["closed"]                                # paper: fails ~75%


def test_inputs_are_validated():
    e = DualExpanderRDRE(H2_O2, Design())
    for bad in (dict(q1=0.7, q3=0.5), dict(q1=-0.1), dict(q3=float("nan"))):
        try:
            e.solve(**bad)
        except ValueError:
            continue
        raise AssertionError(f"no ValueError for {bad}")
    for kw in (dict(hub_to_tip=1.2), dict(phi=-1.0), dict(fuel_wall="middle")):
        try:
            Design(**kw)
        except ValueError:
            continue
        raise AssertionError(f"no ValueError for {kw}")


def test_solve_safe_does_not_raise():
    e = DualExpanderRDRE(H2_O2, Design())
    r = e.solve_safe(q1=2.0)
    assert r["converged"] is False and "ValueError" in r["error"]


def test_cj_warm_start_matches_cold():
    m = ReactingMixture("gri30_highT.yaml", "H2", "O2", 1.35)
    warm = [m.run_combustor(500.0, p, 0.0, 0.0)["D_CJ"] for p in (12e5, 13e5, 14e5)]   # reuses hint
    for p, dw in zip((12e5, 13e5, 14e5), warm):
        cold = ReactingMixture("gri30_highT.yaml", "H2", "O2", 1.35)
        assert abs(cold.run_combustor(500.0, p, 0.0, 0.0)["D_CJ"] / dw - 1) < 1e-4


def test_config_loader(tmp_path=None):
    import json, os, tempfile
    from rdre_config import load_config
    prop, design = load_config(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rdre_config.json"))
    assert prop.name == "H2/O2" and design.phi == 1.35 and design.mdot_flux == 1845.0
    d = tempfile.mkdtemp()
    for body in ({"design": {"phi_typo": 1.0}}, {"propellant": "N2H4/O2"}, {"bogus": 1}):
        path = os.path.join(d, "bad.json")
        json.dump(body, open(path, "w"))
        try:
            load_config(path)
        except ValueError:
            continue
        raise AssertionError(f"config {body} should be rejected")


def test_offnominal_reproduces_design_and_fails_at_high_deflagration():
    e = DualExpanderRDRE(H2_O2, Design(d_o=0.055, mdot_flux=1845.0, **VAC))
    nominal = e.solve()
    e.calibrate_offnominal()
    r0 = e.solve_offnominal(0.0, 0.0)
    assert abs(r0["T20"] - nominal["T20"]) < 0.1 and abs(r0["B_fuel"] - nominal["B_fuel"]) < 1e-3
    assert abs(r0["S_inj_fuel"] - 3.0) < 1e-3
    r1 = e.solve_offnominal(0.10, 0.0)
    assert r1["closed"] and 1.0 < r1["S_inj_fuel"] < 3.0                 # stiffness falls, still > 1
    assert not e.solve_offnominal(0.30, 0.0)["closed"]                   # paper: fails ~20%


def test_electric_pump_power_savings():
    from rdre_electric import ElectricPumpRDRE, electric_metrics, fractional_changes
    e = ElectricPumpRDRE(H2_O2, Design(d_o=0.055, mdot_flux=1845.0, **VAC))
    ref = electric_metrics(e.solve(q1=0.0, q3=1.0))                      # constant-pressure combustor
    det = electric_metrics(e.solve(q1=0.0, q3=0.0))                      # ideal detonation
    fc = fractional_changes(det, ref)
    assert -0.8 < fc["pump_power"] < -0.4                                # paper: up to ~60% reduction
    assert fc["service_life"] > 0.6 and fc["feed_pressure"] < -0.4


def test_slab_limits_and_semi_infinite_solution():
    from scipy.special import erfc
    from rdre_wall import MATERIALS, slab_temperature
    cu = MATERIALS["copper"]
    eta = np.linspace(0, 1, 5)
    early = slab_temperature(eta, 1e-3, 300.0, 3000.0, 5e3, 0.02, cu)        # diffusion has not reached the back face
    assert abs(early[0] - 300.0) < 1e-6 and early[-1] > 300.0 and np.all(np.diff(early) >= -1e-9)
    assert np.allclose(slab_temperature(eta, 1e5, 300.0, 3000.0, 5e3, 0.02, cu), 3000.0, atol=1e-3)   # t -> inf
    # short time: surface temperature of a semi-infinite solid with convection
    h, t, k, a = 3e4, 0.02, cu.k, cu.alpha
    beta = h * np.sqrt(a * t) / k
    exact = 3000.0 + (300.0 - 3000.0) * np.exp(beta ** 2) * erfc(beta)
    assert abs(slab_temperature(1.0, t, 300.0, 3000.0, h, 0.05, cu)[0] - exact) < 2.0


def test_slab_energy_balance():
    from rdre_wall import MATERIALS, slab_temperature, slab_mean_heat_flux
    cu, hg, delta, T0, Tg, t_end = MATERIALS["copper"], 2e4, 0.019, 300.0, 3000.0, 3.0
    ts = np.linspace(1e-6, t_end, 4000)
    q = np.array([hg * (Tg - slab_temperature(1.0, t, T0, Tg, hg, delta, cu)[0]) for t in ts])
    integral = np.trapezoid(q, ts) + q[0] * ts[0]
    assert abs(integral / (slab_mean_heat_flux(t_end, T0, Tg, hg, delta, cu) * t_end) - 1) < 5e-3


def test_campo_correlations_vs_exact():
    from rdre_wall import campo, slab_coefficients
    for Bi in (0.1, 0.5, 1.0, 3.0, 10.0):
        mu, Cn = slab_coefficients(Bi, 3)
        A1, _, mu1 = campo(Bi)
        assert abs(mu1 / mu[0] - 1) < 0.04 and abs(A1 / Cn[0] - 1) < 0.03
    # the paper's printed B1 correlation (Eq. 22b) does NOT match its own definition sin(mu1)/mu1
    mu, _ = slab_coefficients(1.0, 1)
    assert abs(campo(1.0)[1] - np.sin(mu[0]) / mu[0]) > 0.2


def test_lv_paper_data_calibration_and_accuracy():
    import validate_heat_transfer as v
    X = np.linspace(0.6, 3.0, 25)
    obj = lambda x: (v.mean_err(1, x, 0.003, v.TESTS[1][4])[0] + v.mean_err(1, x, 0.005, v.TESTS[1][5])[0]) / 2
    assert abs(X[int(np.argmin([obj(x) for x in X]))] - 1.5) < 0.2          # paper: X = 1.5
    for test in (2, 3):
        for depth, meas in ((0.003, v.TESTS[test][4]), (0.005, v.TESTS[test][5])):
            assert v.mean_err(test, 1.5, depth, meas)[0] < 8.0              # paper: 1.76% (not reproduced exactly)


def test_inverse_gas_temperature_roundtrip():
    from rdre_wall import MATERIALS, solve_hot_wall, infer_gas_temperature
    cu = MATERIALS["copper"]
    film = lambda Tw: 2.5e4 * (1.0 - 1e-5 * (Tw - 300.0))
    T_true = 2200.0
    T3 = solve_hot_wall(film, 300.0, T_true, 3.0, 0.019, cu, 0.003)["T_depth"]
    assert abs(infer_gas_temperature(T3, 0.003, film, 300.0, 3.0, 0.019, cu) - T_true) < 0.1


def test_conduction_wall_mode_and_diagnostics():
    base = dict(d_o=0.055, mdot_flux=1845.0, **VAC)
    fixed = DualExpanderRDRE(H2_O2, Design(**base)).solve()
    assert fixed["T_wg_fuel"] == 800.0 and fixed["T_wg_check_fuel"] > 800.0       # 800 K assumption flagged
    assert fixed["hc_required_fuel"] > 1e5
    cond = DualExpanderRDRE(H2_O2, Design(wall_model="conduction", **base)).solve()
    assert cond["converged"] and cond["T_wg_fuel"] > 800.0
    assert cond["q_wall_fuel_MWm2"] < fixed["q_wall_fuel_MWm2"]                    # hotter wall -> less flux
    assert abs(cond["T_wg_fuel"] - cond["T_wg_check_fuel"]) < 30.0                 # self-consistent


def test_heat_sink_run():
    e = DualExpanderRDRE(H2_O2, Design(d_o=0.055, mdot_flux=1845.0, **VAC))
    h = e.heat_sink_run(times=(0.1, 0.5, 2.0))
    T = [r["Twg"] for r in h["rows"]]
    q = [r["q_inst"] for r in h["rows"]]
    assert T[0] < T[1] < T[2] and q[0] > q[1] > q[2]                               # heats up, flux decays
    assert 0.0 < h["t_to_limit"] < 0.5                                             # copper exceeds 1000 K fast
    try:
        Design(wall_model="bogus")
    except ValueError:
        pass
    else:
        raise AssertionError("bad wall_model accepted")


if __name__ == "__main__":
    import time
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            t = time.time()
            try:
                fn(); print(f"PASS {name}  ({time.time()-t:.1f}s)")
            except Exception as exc:                                     # noqa: BLE001
                fails += 1; print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    raise SystemExit(1 if fails else 0)
