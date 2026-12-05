"""
rdre_electric.py - Electric pump cycle (paper Fig. 1 / Fig. 16) with the same RDRE combustor.

A battery-driven motor runs the pumps, so there are no turbines: the pump discharge pressure
is whatever is needed for the regen-exit stagnation pressure to equal the plenum pressure,
    p0,1.2 = p1.5 = (1 + injector stiffness) * p2.0.
Pumping power is the quantity that matters: with a fixed battery energy density,
    battery mass (fixed service life)  ~ pumping power
    service life (fixed battery mass)  ~ 1 / pumping power.
Results are reported as fractional changes against the constant-pressure combustor (q2 = 0,
all heat release as deflagration), as in the paper's Figs. 17-18.
"""
import numpy as np
from rdre_cycle import DualExpanderRDRE

LBF = 4.4482216152605      # N per lbf


class ElectricPumpRDRE(DualExpanderRDRE):
    def stream(self, kind, Q_wall, p20):
        d = self.d
        p15 = (1 + d.inj_stiffness) * p20
        p11 = p15                                  # first guess: no regen pressure drop
        for _ in range(80):
            rg = self._pump_regen(kind, Q_wall, p11)
            err = rg["p012"] - p15
            if abs(err) < 1e-7 * p15:
                break
            p11 -= 0.8 * err
        else:
            raise RuntimeError("electric pump discharge pressure did not converge")
        out = self._finish(kind, rg, Q_wall, p20, B=0.0, w_t=0.0, p014=p15, p15=p15)
        out.update(B=np.nan, closes=True, pump_PR=p11 / d.p_tank)
        return out


def electric_metrics(r):
    """Absolute metrics for one solved point."""
    return dict(P_pump_W=(r["P_pump_fuel_MW"] + r["P_pump_ox_MW"]) * 1e6,
                feed_p_fuel=r["feed_p_fuel"], feed_p_ox=r["feed_p_ox"], p20=r["p20"],
                T20=r["T20"], thrust_kN=r["thrust_kN"], LD_min=r["LD_min"])


def fractional_changes(m, ref):
    """Fractional change of a point against the constant-pressure-combustor reference."""
    return dict(feed_pressure=m["feed_p_fuel"] / ref["feed_p_fuel"] - 1.0,
                pump_power=m["P_pump_W"] / ref["P_pump_W"] - 1.0,
                battery_mass=m["P_pump_W"] / ref["P_pump_W"] - 1.0,     # fixed service life
                service_life=ref["P_pump_W"] / m["P_pump_W"] - 1.0,     # fixed battery mass (strict 1/P)
                # the paper's Figs. 17-18 plot service life as the mirror image of the power curve
                service_life_paper=1.0 - m["P_pump_W"] / ref["P_pump_W"])
