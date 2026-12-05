"""
rdre_cycle.py - Dual expander cycle around the RDRE combustor in rdre_core.py.

Cold side (tank -> pump -> regen -> turbine/bypass -> plenum -> injector) uses CoolProp;
the hot side uses Cantera (rdre_core).  Station numbering follows the paper:
    1.0 tank   1.1 pump exit   1.2 regen exit   1.3 turbine inlet
    1.4 turbine exit (choked)  1.5 injector plenum   2.0 chamber injection plane
Solver (paper Fig. 19): guess T2.0 -> find p2.0 that gives the target throat mass flux
-> Bartz heat flux -> regen heat addition -> pump/turbine/bypass -> plenum mixing and
isenthalpic injection -> new T2.0, repeat.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from CoolProp.CoolProp import PropsSI
import cantera as ct

from rdre_core import ReactingMixture, bartz_heat_flux, recovery_temperature, G0
import rdre_wall


@dataclass
class Propellants:
    name: str
    mech: str
    fuel: str            # Cantera species
    oxidizer: str
    fuel_cp: str         # CoolProp fluid
    ox_cp: str
    T_tank_f: float
    T_tank_o: float


H2_O2 = Propellants("H2/O2", "gri30_highT.yaml", "H2", "O2", "Hydrogen", "Oxygen", 20.0, 90.0)
CH4_O2 = Propellants("CH4/O2", "gri30_highT.yaml", "CH4", "O2", "Methane", "Oxygen", 111.0, 90.0)


@dataclass
class Design:
    d_o: float = 0.055            # outer chamber diameter [m]
    hub_to_tip: float = 0.8684    # d_i/d_o
    L_over_d: float = 1.0
    phi: float = 1.35
    mdot_flux: float = 1845.0     # throat (= chamber) mass flux [kg/m^2 s]
    inj_stiffness: float = 3.0    # p1.5/p2.0 - 1
    turb_stiffness: float = 1.5   # p0,1.4/p1.5 - 1
    pump_PR: float = 170.0        # p1.1/p1.0
    p_tank: float = 2.0e5         # [Pa] both tanks
    eta_pump: float = 1.0
    eta_turb: float = 1.0
    T_wall: float = 800.0
    regen_flux_f: float = 2000.0  # coolant mass flux in regen channels [kg/m^2 s]
    regen_flux_o: float = 4000.0
    fuel_wall: str = "inner"      # fuel cools inner wall, oxidizer cools outer wall
    p_exit: float = 101325.0      # nozzle exit pressure (perfect expansion to this)
    p_amb: float = 101325.0
    # Multiplier on the Bartz heat flux.  1.27 reproduces the paper's Table 3 wall heat
    # loads (the paper does not give its exact property/reference-state choices).
    heat_flux_scale: float = 1.27
    # Off-nominal (fixed hardware) injector model: "fixed_plenum" holds p1.5 at its design
    # value so injector stiffness falls as p2.0 rises (reproduces paper Figs. 23-25);
    # "orifice" lets p1.5 follow a fixed injector orifice (dp = K mdot^2 / rho).
    offnominal_injector: str = "fixed_plenum"
    # Hot-wall temperature model.  "fixed": T_wall (800 K, paper).  "conduction": solve the hot-wall
    # temperature from gas film + wall conduction + coolant film (idea of Lv et al. 2023, Fig. 2).
    # The wall/channel values below are placeholders, not from either paper.
    wall_model: str = "fixed"
    wall_thickness: float = 1.5e-3   # [m]
    wall_k: float = 320.0            # [W/m K], CuCrZr-like
    cool_dh: float = 2.0e-3          # coolant channel hydraulic diameter [m]

    def __post_init__(self):
        if not (0.0 < self.hub_to_tip < 1.0):
            raise ValueError("hub_to_tip must be in (0, 1)")
        for name in ("d_o", "phi", "mdot_flux", "pump_PR", "p_tank", "L_over_d", "T_wall"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        if self.wall_model not in ("fixed", "conduction"):
            raise ValueError("wall_model must be 'fixed' or 'conduction'")
        for name in ("wall_thickness", "wall_k", "cool_dh"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        if self.offnominal_injector not in ("fixed_plenum", "orifice"):
            raise ValueError("offnominal_injector must be 'fixed_plenum' or 'orifice'")
        if self.fuel_wall not in ("inner", "outer"):
            raise ValueError("fuel_wall must be 'inner' or 'outer'")
        if not (0 < self.eta_pump <= 1 and 0 < self.eta_turb <= 1):
            raise ValueError("efficiencies must be in (0, 1]")


class DualExpanderRDRE:
    def __init__(self, prop: Propellants, design: Design):
        self.prop, self.d = prop, design
        self.mix = ReactingMixture(prop.mech, prop.fuel, prop.oxidizer, design.phi)
        self.f = self.mix.fuel_mass_fraction
        d = design
        self.A_c = np.pi / 4 * d.d_o ** 2 * (1 - d.hub_to_tip ** 2)
        self.mdot = d.mdot_flux * self.A_c
        L = d.L_over_d * d.d_o
        A_outer, A_inner = np.pi * d.d_o * L, np.pi * d.hub_to_tip * d.d_o * L
        self.A_wall_f = A_inner if d.fuel_wall == "inner" else A_outer
        self.A_wall_o = A_outer if d.fuel_wall == "inner" else A_inner
        self.d_hyd = d.d_o * (1 - d.hub_to_tip)          # annulus hydraulic diameter
        # CoolProp <-> Cantera enthalpy bridge (same reference: 298.15 K, 1 bar, pure species)
        self._href = {}
        for key, cp_f, sp in (("f", prop.fuel_cp, prop.fuel), ("o", prop.ox_cp, prop.oxidizer)):
            g = ct.Solution(prop.mech)
            g.TPX = 298.15, 1e5, {sp: 1.0}
            self._href[key] = (PropsSI("H", "T", 298.15, "P", 1e5, cp_f), g.enthalpy_mass)
        self._cache = {}
        self._cool = {"f": dict(T_b=300.0, hc=2.0e4), "o": dict(T_b=300.0, hc=2.0e4)}

    # ------------------------------------------------------------ hot side
    def _combust(self, T20, p20, q1, q3):
        key = (round(T20, 6), round(p20, 3), q1, q3)
        if key not in self._cache:
            if len(self._cache) > 200:
                self._cache.clear()
            self._cache[key] = self.mix.run_combustor(T20, p20, q1, q3)
        return self._cache[key]

    def hot_side(self, T20, p20, q1, q3, q_loss_J_per_kg=0.0):
        c = self._combust(T20, p20, q1, q3)
        noz = self.mix.nozzle(c["p0"], c["h0"] - q_loss_J_per_kg, self.d.p_exit, self.d.p_amb)
        return c, noz

    def _wall_fluxes(self, n_ad):
        """Hot-gas heat flux into the fuel-cooled and oxidizer-cooled walls [W/m^2] (Bartz at the
        throat state, times heat_flux_scale).  'fixed': one flux at T_wall.  'conduction': each
        wall's hot-side temperature follows from film + wall + coolant resistances."""
        d, thr, T0, G = self.d, n_ad["throat"], n_ad["T0"], n_ad["mdot_flux"]
        if d.wall_model == "fixed":
            q, hg = bartz_heat_flux(thr, T0, self.d_hyd, G, d.T_wall)
            q, hg = q * d.heat_flux_scale, hg * d.heat_flux_scale
            return dict(q_f=q, q_o=q, hg=hg, T_wg_f=d.T_wall, T_wg_o=d.T_wall)
        T_aw = recovery_temperature(thr, T0)
        film = lambda Tw: bartz_heat_flux(thr, T0, self.d_hyd, G, Tw)[1] * d.heat_flux_scale
        out = {}
        for k in ("f", "o"):
            cl = self._cool[k]
            w = rdre_wall.steady_wall(film, T_aw, cl["T_b"], cl["hc"], d.wall_thickness, d.wall_k)
            out["q_" + k], out["T_wg_" + k], out["hg_" + k] = w["q"], w["Twg"], w["hg"]
        out["hg"] = 0.5 * (out["hg_f"] + out["hg_o"])
        return out

    def solve_p20(self, T20, q1, q3, p_guess=1.0e6, tol=1e-6, adiabatic=False):
        """Find p2.0 for the target throat mass flux, with wall heat loss removed from the
        nozzle stagnation enthalpy (paper Sec. III.A)."""
        target = self.d.mdot_flux

        def flux_and_loss(p):
            c, n_ad = self.hot_side(T20, p, q1, q3)
            w = self._wall_fluxes(n_ad)
            Q = 0.0 if adiabatic else w["q_f"] * self.A_wall_f + w["q_o"] * self.A_wall_o   # W
            q_loss = Q / self.mdot                                      # J/kg of total flow
            n = self.mix.nozzle(c["p0"], c["h0"] - q_loss, self.d.p_exit, self.d.p_amb)
            return n["mdot_flux"], dict(c=c, noz=n, qpp=(w["q_f"] * self.A_wall_f + w["q_o"] * self.A_wall_o) / (self.A_wall_f + self.A_wall_o), hg=w["hg"],
                                        q_f=w["q_f"], q_o=w["q_o"], T_wg_f=w["T_wg_f"], T_wg_o=w["T_wg_o"],
                                        q_loss=q_loss)
        p, hist = p_guess, []
        for _ in range(30):
            flux, info = flux_and_loss(p)
            hist.append((p, flux))
            err = flux / target - 1.0
            if abs(err) < tol:
                return p, info
            if len(hist) >= 2 and hist[-1][0] != hist[-2][0]:
                (p0_, f0_), (p1_, f1_) = hist[-2], hist[-1]
                slope = (f1_ - f0_) / (p1_ - p0_)
                p = p1_ + (target - f1_) / slope if slope > 0 else p * target / flux
            else:
                p = p * target / flux
        raise RuntimeError("p2.0 iteration did not converge")

    # ----------------------------------------------------------- cold side
    def _h_ct(self, key, h_cp):
        """Convert a CoolProp enthalpy to the Cantera (formation-inclusive) basis."""
        h_cp_ref, h_ct_ref = self._href[key]
        return h_ct_ref + h_cp - h_cp_ref

    def _fluid(self, kind):
        d, pr = self.d, self.prop
        if kind == "f":
            return pr.fuel_cp, pr.T_tank_f, d.regen_flux_f, self.mdot * self.f
        return pr.ox_cp, pr.T_tank_o, d.regen_flux_o, self.mdot * (1 - self.f)

    def _pump_regen(self, kind, Q_wall, p11):
        """Tank -> pump (to p11) -> regen.  Returns the regen-exit stagnation state."""
        d = self.d
        fluid, Tt, G, mdot_s = self._fluid(kind)
        h10 = PropsSI("H", "T", Tt, "P", d.p_tank, fluid)
        s10 = PropsSI("S", "T", Tt, "P", d.p_tank, fluid)
        h11s = PropsSI("H", "P", p11, "S", s10, fluid)
        w_p = (h11s - h10) / d.eta_pump
        h11 = h10 + w_p
        u11 = G / PropsSI("D", "P", p11, "H", h11, fluid)
        # 1.1 -> 1.2 regen: mass/momentum/energy for a constant-area heated channel
        q_spec = Q_wall / mdot_s
        p12, u12 = p11, u11
        for _ in range(300):                                   # damped fixed point
            h_static = h11 + 0.5 * u11 ** 2 + q_spec - 0.5 * u12 ** 2
            rho12 = PropsSI("D", "P", p12, "H", h_static, fluid)
            u12_new = G / rho12
            p12_new = max(p11 + G * (u11 - u12_new), 0.2 * p11)
            if abs(p12_new - p12) < 1e-3 and abs(u12_new - u12) < 1e-9:
                break
            p12, u12 = 0.5 * p12 + 0.5 * p12_new, 0.5 * u12 + 0.5 * u12_new
        else:
            raise RuntimeError(f"{kind} regen channel solution did not converge "
                               f"(thermally choked? lower regen_flux or raise feed pressure)")
        return dict(fluid=fluid, mdot_s=mdot_s, w_p=w_p, p11=p11, p12=p12, h11=h11, h12=h_static, G=G,
                    h012=h_static + 0.5 * u12 ** 2, p012=p12 + 0.5 * rho12 * u12 ** 2,
                    T12=PropsSI("T", "P", p12, "H", h_static, fluid))

    def _hc_required(self, q, T_b):
        """Coolant film coefficient needed for the hot wall to sit at T_wall at flux q
        (inf if the wall conduction drop alone already exceeds T_wall - T_bulk)."""
        r = (self.d.T_wall - T_b) / q - self.d.wall_thickness / self.d.wall_k
        return 1.0 / r if r > 0 else float("inf")

    def _coolant_side(self, rg):
        """Bulk coolant temperature and Dittus-Boelter film coefficient in the regen channel
        (properties at the mean of the channel inlet/outlet states)."""
        fl, d = rg["fluid"], self.d
        p, h = 0.5 * (rg["p11"] + rg["p12"]), 0.5 * (rg["h11"] + rg["h12"])
        mu, k, cp = (PropsSI(x, "P", p, "H", h, fl) for x in ("V", "L", "C"))
        Re, Pr = rg["G"] * d.cool_dh / mu, mu * cp / k
        return dict(T_b=PropsSI("T", "P", p, "H", h, fl), hc=0.023 * Re ** 0.8 * Pr ** 0.4 * k / d.cool_dh)

    def _finish(self, kind, rg, Q_wall, p20, B, w_t, p014, p15, T014=np.nan, floating=False):
        """Plenum mixing + isenthalpic injection; assemble the stream result."""
        fluid, mdot_s = rg["fluid"], rg["mdot_s"]
        h012 = rg["h012"]
        Bc = min(max(B, 0.0), 1.0)
        h014 = h012 - w_t
        h15 = (1 - Bc) * h014 + Bc * h012                       # mass-weighted plenum enthalpy
        S_inj, S_turb = p15 / p20 - 1.0, p014 / p15 - 1.0
        closes = bool(B >= 0 and (S_inj >= 1.0 and S_turb > 0.0 if floating else True))
        return dict(B=B, w_p=rg["w_p"], w_t=w_t, P_pump=mdot_s * rg["w_p"], Q=Q_wall, T12=rg["T12"],
                    T15=PropsSI("T", "P", p15, "H", h15, fluid),
                    T20=PropsSI("T", "P", p20, "H", h15, fluid),      # isenthalpic injection
                    p11=rg["p11"], p12=rg["p12"], p012=rg["p012"], p014=p014, p15=p15,
                    rho15=PropsSI("D", "P", p15, "H", h15, fluid), T014=T014,
                    S_inj=S_inj, S_turb=S_turb, closes=closes, cool=self._coolant_side(rg),
                    h_inj_ct=self._h_ct(kind, h15), mdot=mdot_s)

    def stream(self, kind, Q_wall, p20):
        """One propellant stream: pump, regen, turbine + bypass, plenum, injection.
        Nominal mode: stiffnesses are fixed inputs.  Floating mode (self._float set by
        solve_offnominal): injector and turbine geometry are fixed, stiffnesses float."""
        d = self.d
        rg = self._pump_regen(kind, Q_wall, d.pump_PR * d.p_tank)
        fluid, mdot_s, p012, h012, w_p = rg["fluid"], rg["mdot_s"], rg["p012"], rg["h012"], rg["w_p"]
        s13 = PropsSI("S", "P", p012, "H", h012, fluid)

        def turbine(p014):
            if p014 >= p012:
                return 0.0
            return (h012 - PropsSI("H", "P", p014, "S", s13, fluid)) * d.eta_turb

        if getattr(self, "_float", None) is None:
            p15 = (1 + d.inj_stiffness) * p20
            p014 = (1 + d.turb_stiffness) * p15
            w_t = turbine(p014)
            B = 1.0 - w_p / w_t if w_t > 0 else -np.inf       # paper Eq. 14
            T014 = PropsSI("T", "P", p014, "H", h012 - w_t, fluid) if w_t > 0 else np.nan
            return self._finish(kind, rg, Q_wall, p20, B, w_t, p014, p15, T014)

        K, Ct = self._float[kind]["K"], self._float[kind]["Ct"]

        def turb(B):                                           # choked turbine orifice
            p014 = 0.5 * p012
            for _ in range(80):
                w_t = turbine(p014)
                T014 = PropsSI("T", "P", p014, "H", h012 - w_t, fluid)
                p_new = np.clip((1 - B) * mdot_s * np.sqrt(T014) / Ct, 1.0e5, 0.999 * p012)
                if abs(p_new - p014) < 1e-7 * p014:
                    return p_new, turbine(p_new), T014
                p014 = 0.5 * p014 + 0.5 * p_new
            return p014, w_t, T014

        # Power balance B = 1 - w_p/w_t(B) can have several roots (a choked turbine passes
        # less flow as B rises, so w_t grows with B).  Scan, then take the root nearest the
        # calibrated design bypass ratio (continuation of the operating branch).
        B0 = self._float[kind]["B0"]
        grid = np.linspace(0.0, 0.995, 40)
        pts = [turb(b) for b in grid]
        g = np.array([b - (1.0 - w_p / pt[1]) if pt[1] > 0 else np.inf for b, pt in zip(grid, pts)])
        gfun = lambda b: b - (1.0 - w_p / turb(b)[1])
        roots = [(grid[i], grid[i + 1]) for i in range(len(grid) - 1) if g[i] * g[i + 1] < 0]
        # near-tangent root pairs fit between grid points: refine around each local minimum of g
        for i in range(1, len(grid) - 1):
            if np.isfinite(g[i - 1:i + 2]).all() and g[i] <= g[i - 1] and g[i] <= g[i + 1] and g[i] > 0:
                m = minimize_scalar(gfun, bounds=(grid[i - 1], grid[i + 1]), method="bounded",
                                    options={"xatol": 1e-7})
                if m.fun < 0:
                    roots += [(grid[i - 1], m.x), (m.x, grid[i + 1])]
        if roots:
            lo, hi = min(roots, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - B0))
            B = brentq(gfun, lo, hi, xtol=1e-9)
            p014, w_t, T014 = turb(B)
        else:                                                   # cannot close: report the shortfall
            i = int(np.argmin(np.where(np.isfinite(g), g, np.inf)))
            B = min(-g[i], -1e-9) if np.isfinite(g[i]) else -1.0
            p014, w_t, T014 = pts[i]
        Bc = max(B, 0.0)
        h15 = (1 - Bc) * (h012 - w_t) + Bc * h012
        if d.offnominal_injector == "fixed_plenum":
            p15 = self._float[kind]["p15_0"]                   # plenum pressure is hardware-set
        else:
            p15 = (1 + d.inj_stiffness) * p20
            for _ in range(80):                                # fixed injector orifice
                p_new = p20 + K * mdot_s ** 2 / PropsSI("D", "P", p15, "H", h15, fluid)
                if abs(p_new - p15) < 1e-7 * p15:
                    p15 = p_new
                    break
                p15 = 0.5 * p15 + 0.5 * p_new
        return self._finish(kind, rg, Q_wall, p20, B, w_t, p014, p15, T014, floating=True)

    # --------------------------------------------------------- heat-sink (transient) wall
    def heat_sink_run(self, T20=300.0, q1=0.0, q3=0.0, material="copper", delta=0.019,
                      T_init=300.0, times=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0), depth=0.003, drive="aw",
                      T_limit=1000.0):
        """Uncooled (heat-sink) chamber wall, as in short-duration RDRE tests: hot-wall temperature
        and heat flux versus time (and the time to reach T_limit) from the slab conduction model of Lv et al. (2023).  The chamber
        pressure is set by the target throat mass flux with an adiabatic nozzle (the wall mass is
        the heat sink).  drive = 'aw' (adiabatic-wall temperature) or 'st' (stagnation, as in the paper)."""
        mat = rdre_wall.MATERIALS[material] if isinstance(material, str) else material
        p20, info = self.solve_p20(T20, q1, q3, adiabatic=True)
        thr, T0, G = info["noz"]["throat"], info["noz"]["T0"], info["noz"]["mdot_flux"]
        T_gas = recovery_temperature(thr, T0) if drive == "aw" else T0
        film = lambda Tw: bartz_heat_flux(thr, T0, self.d_hyd, G, Tw)[1] * self.d.heat_flux_scale
        rows = rdre_wall.history(film, T_init, T_gas, times, delta, mat, depth)
        t_lim = rdre_wall.time_to_temperature(film, T_init, T_gas, T_limit, delta, mat)
        return dict(p20=p20, T_gas=T_gas, T0=T0, material=mat.name, delta=delta, rows=rows,
                    T_limit=T_limit, t_to_limit=t_lim)

    # ------------------------------------------------------ off-nominal operation
    def calibrate_offnominal(self, **kw):
        """Fix injector and turbine-orifice geometry at the nominal (stiffness-specified)
        design point (default q1 = q3 = 0):
            K_inj = (p1.5 - p2.0) * rho1.5 / mdot^2        (injector: dp = K mdot^2 / rho)
            C_t   = (1 - B) mdot sqrt(T0,1.4) / p0,1.4     (choked turbine orifice)"""
        self._float = None
        r = self.solve(**kw)
        consts = {}
        for key, s in (("f", r["fuel"]), ("o", r["ox"])):
            consts[key] = dict(B0=s["B"], p15_0=s["p15"], K=(s["p15"] - r["p20"]) * s["rho15"] / s["mdot"] ** 2,
                               Ct=(1 - s["B"]) * s["mdot"] * np.sqrt(s["T014"]) / s["p014"])
        self._consts, self._design_start = consts, (r["T20"], r["p20"])
        return consts

    def solve_offnominal(self, q1=0.0, q3=0.0, **kw):
        """Operate the calibrated hardware at deflagration fractions (q1, q3).  The cycle is
        considered closed while B >= 0 and the injector stiffness stays >= 1 (paper Sec. IV.C)."""
        if getattr(self, "_consts", None) is None:
            self.calibrate_offnominal()
        self._float = self._consts
        kw.setdefault("T20_guess", self._design_start[0])      # start on the design branch
        kw.setdefault("p_guess", self._design_start[1])
        try:
            return self.solve(q1=q1, q3=q3, **kw)
        finally:
            self._float = None

    def mix_T20(self, sf, so, p20):
        h_mix = self.f * sf["h_inj_ct"] + (1 - self.f) * so["h_inj_ct"]
        g = self.mix.fr
        res = lambda T: (g.__setattr__("TPY", (T, p20, self.mix.Y0)) or g.enthalpy_mass) - h_mix
        return brentq(res, 60.0, 2500.0, xtol=1e-6)

    # --------------------------------------------------------------- solver
    @staticmethod
    def _validate(q1, q3):
        if not (np.isfinite(q1) and np.isfinite(q3)):
            raise ValueError("q1 and q3 must be finite numbers")
        if q1 < 0 or q3 < 0 or q1 + q3 > 1.0:
            raise ValueError(f"need q1 >= 0, q3 >= 0, q1 + q3 <= 1 (got q1={q1}, q3={q3})")

    def _evaluate(self, T20, q1, q3, p_guess, tol_p):
        """One pass of the Fig. 19 loop: T2.0 in -> (p2.0, hot/cold results, T2.0 out)."""
        p20, info = self.solve_p20(T20, q1, q3, p_guess=p_guess, tol=tol_p)
        sf = self.stream("f", info["q_f"] * self.A_wall_f, p20)
        so = self.stream("o", info["q_o"] * self.A_wall_o, p20)
        self._cool = {"f": sf["cool"], "o": so["cool"]}       # used by the 'conduction' wall model
        return p20, info, sf, so, self.mix_T20(sf, so, p20)

    def solve(self, q1=0.0, q3=0.0, T20_guess=450.0, tol=0.05, max_iter=30,
              p_guess=1.0e6, tol_p=2e-5, verbose=False):
        """Solve for T2.0 with a secant iteration on g(T) = T_out(T) - T (first step is a
        plain fixed-point step).  Typically 3-4 passes instead of ~8 for relaxed fixed point."""
        self._validate(q1, q3)
        T, T_prev, f_prev, p20 = T20_guess, None, None, p_guess
        for it in range(max_iter):
            p20, info, sf, so, T_new = self._evaluate(T, q1, q3, p20, tol_p)
            f = T_new - T
            if verbose:
                print(f"  it{it:2d}  T2.0={T:8.2f} -> {T_new:8.2f}  p2.0={p20/1e5:7.3f} bar  "
                      f"B_f={sf['B']:.3f}  B_o={so['B']:.3f}")
            if abs(f) < tol:
                break
            if f_prev is None or f == f_prev:
                T_next = T_new
            else:
                T_next = T - f * (T - T_prev) / (f - f_prev)
            T_prev, f_prev, T = T, f, float(np.clip(T_next, 80.0, 2000.0))
        else:
            raise RuntimeError(f"T2.0 iteration did not converge (last residual {f:.3g} K)")
        T20 = T
        c, noz = info["c"], info["noz"]
        thrust = noz["Isp"] * G0 * self.mdot
        out = dict(
            q1=q1, q3=q3, T20=T20, p20=p20, p15=(1 + self.d.inj_stiffness) * p20,
            thrust_kN=thrust / 1e3, Isp=noz["Isp"], mdot=self.mdot,
            heat_flux_MWm2=info["qpp"] / 1e6, hg=info["hg"],
            q_wall_fuel_MWm2=info["q_f"] / 1e6, q_wall_ox_MWm2=info["q_o"] / 1e6,
            T_wg_fuel=info["T_wg_f"], T_wg_ox=info["T_wg_o"],
            # hot-wall temperature implied by the final heat flux (series resistance): checks the fixed-T_wall assumption
            T_wg_check_fuel=sf["cool"]["T_b"] + info["q_f"] * (1 / sf["cool"]["hc"] + self.d.wall_thickness / self.d.wall_k),
            hc_required_fuel=self._hc_required(info["q_f"], sf["cool"]["T_b"]),
            hc_required_ox=self._hc_required(info["q_o"], so["cool"]["T_b"]),
            T_wg_check_ox=so["cool"]["T_b"] + info["q_o"] * (1 / so["cool"]["hc"] + self.d.wall_thickness / self.d.wall_k),
            Q_fuel_MW=sf["Q"] / 1e6, Q_ox_MW=so["Q"] / 1e6,
            P_pump_fuel_MW=sf["P_pump"] / 1e6, P_pump_ox_MW=so["P_pump"] / 1e6,
            B_fuel=sf["B"], B_ox=so["B"],
            closed=bool(sf["closes"] and so["closes"]),
            S_inj_fuel=sf["S_inj"], S_inj_ox=so["S_inj"],
            S_turb_fuel=sf["S_turb"], S_turb_ox=so["S_turb"],
            feed_p_fuel=sf["p11"], feed_p_ox=so["p11"],
            p0=c["p0"], T0=c["T0"], D_CJ=c.get("D_CJ", np.nan),
            LD_min=(ReactingMixture.min_LD(self.d.mdot_flux, c["rho21"], c["D_CJ"])
                    if np.isfinite(c.get("D_CJ", np.nan)) else np.nan),
            fuel=sf, ox=so, iterations=it + 1, converged=True,
        )
        return out

    def solve_safe(self, **kw):
        """Like solve() but never raises: failures return {'converged': False, 'error': ...}
        so that sweeps keep going."""
        try:
            return self.solve(**kw)
        except Exception as exc:                      # noqa: BLE001 - report, don't crash a sweep
            return dict(q1=kw.get("q1", 0.0), q3=kw.get("q3", 0.0), converged=False, closed=False,
                        error=f"{type(exc).__name__}: {exc}")

