"""
rdre_core.py - Hot-side (Cantera) model of a rotating detonation rocket engine
with distributed heat release, after Cobb et al., AIAA 2025-2315 (which builds on
Burr & Paulson, AIAA 2021-3682).

Heat release is split into three stages (fractions of total heat release q):
    q1  pre-detonation deflagration  (isobaric, zero velocity, at injection pressure)
    q2  detonation                   (1-D CJ detonation via Rankine-Hugoniot jump)
    q3  post-rarefaction deflagration(isobaric, zero velocity, at rarefaction-end pressure)
with q1 + q2 + q3 = q.  q1 = q3 = 0 is an ideal detonation; q2 = 0 is a constant-
pressure combustor.

Reaction progress variable psi (0..1) blends frozen reactants and equilibrium
products (paper Eqs. 1-2):
    Y   = psi*Y_eq + (1-psi)*Y_0
    h   = psi*h(T, psi*rho, Y_eq) + (1-psi)*h(T, (1-psi)*rho, Y_0)
Both parts share T and the volume; pressure is the sum of the partial pressures.
Cumulative psi after each stage is taken equal to the cumulative heat-release
fraction:  psi_1 = q1/q,  psi_2 = (q1+q2)/q = 1 - q3/q,  psi_3 = 1.
"""
import numpy as np
import cantera as ct
from scipy.optimize import brentq, minimize_scalar

G0 = 9.80665


class ReactingMixture:
    """Premixed fuel/oxidizer reactants plus partial-equilibrium state functions."""

    def __init__(self, mech="h2o2.yaml", fuel="H2", oxidizer="O2", phi=1.35):
        self.mech, self.fuel, self.oxidizer, self.phi = mech, fuel, oxidizer, phi
        self.eq = ct.Solution(mech)   # equilibrium portion
        self.fr = ct.Solution(mech)   # frozen portion
        self.nz = ct.Solution(mech)   # nozzle / transport scratch gas
        self.eq.set_equivalence_ratio(phi, fuel, oxidizer, basis="mass")
        self.Y0 = self.eq.Y.copy()
        self.fuel_mass_fraction = float(self.Y0[self.eq.species_index(fuel)])
        self.eq.Y = self.Y0

    # ------------------------------------------------------------------ states
    def equilibrium_HP(self, g, h, p):
        """Set g to the full-equilibrium state at (h, p) for the reactant elements.
        Seeds from a hot equilibrium so the Newton solves stay in range."""
        try:
            g.HPY = h, p, self.Y0
            g.equilibrate("HP")
        except ct.CanteraError:
            g.TPY = 3000.0, p, self.Y0
            g.equilibrate("TP")
            g.HP = h, p
            g.equilibrate("HP")

    def _equilibrate_TV(self, g):
        try:
            g.equilibrate("TV")
        except ct.CanteraError:
            g.Y = self.Y0
            g.equilibrate("TV", solver="vcs")

    def state(self, psi, T, rho):
        """(p, h, s) per kg of total mixture for partial equilibrium state."""
        p = h = s = 0.0
        if psi > 0.0:
            g = self.eq                      # warm start from previous composition
            g.TD = T, psi * rho
            self._equilibrate_TV(g)
            p += g.P
            h += psi * g.enthalpy_mass
            s += psi * g.entropy_mass
        if psi < 1.0:
            f = self.fr
            f.TDY = T, (1.0 - psi) * rho, self.Y0
            p += f.P
            h += (1.0 - psi) * f.enthalpy_mass
            s += (1.0 - psi) * f.entropy_mass
        return p, h, s

    def sound_speed(self, psi, T, rho, d=5e-4):
        """a^2 = (dp/drho)_s,psi via a thermodynamic identity evaluated by central
        differences at fixed psi (equilibrium shifts included).  Equivalent to the
        paper's Eq. 7 formulation in (T, p) variables."""
        def pe(T_, r_):
            p, h, _ = self.state(psi, T_, r_)
            return p, h - p / r_
        pr_p, _ = pe(T, rho * (1 + d)); pr_m, _ = pe(T, rho * (1 - d))
        pt_p, e_p = pe(T * (1 + d), rho); pt_m, e_m = pe(T * (1 - d), rho)
        dp_drho = (pr_p - pr_m) / (2 * d * rho)
        dp_dT = (pt_p - pt_m) / (2 * d * T)
        cv = (e_p - e_m) / (2 * d * T)
        return np.sqrt(dp_drho + T * dp_dT ** 2 / (rho ** 2 * cv))

    def rho_at(self, psi, T, p):
        self.fr.TPY = T, p, self.Y0
        r0 = self.fr.density
        f = lambda lr: self.state(psi, T, np.exp(lr))[0] - p
        lo, hi = np.log(r0 / 5), np.log(r0 * 5)
        return float(np.exp(brentq(f, lo, hi, xtol=1e-10, rtol=1e-10)))

    def hp_state(self, psi, h_target, p, Tlo=250.0, Thi=6500.0):
        """Isobaric, zero-velocity state of given psi and total enthalpy."""
        if psi >= 1 - 1e-12:
            g = self.eq
            self.equilibrium_HP(g, h_target, p)
            return g.T, g.density
        if psi <= 1e-12:
            f = self.fr
            f.HPY = h_target, p, self.Y0
            return f.T, f.density
        res = lambda T: self.state(psi, T, self.rho_at(psi, T, p))[1] - h_target
        T = brentq(res, Tlo, Thi, xtol=1e-4, rtol=1e-10)
        return T, self.rho_at(psi, T, p)

    # ------------------------------------------------------------ detonation
    def _hugoniot(self, st1, psi2, r):
        psi1, T1, rho1, p1, h1 = st1
        rho2 = r * rho1

        def res(T):
            p2, h2, _ = self.state(psi2, T, rho2)
            return h2 - h1 - 0.5 * (p2 - p1) * (1 / rho1 + 1 / rho2)
        lo, hi = 1000.0, 6500.0
        if res(lo) * res(hi) > 0:
            return None
        T2 = brentq(res, lo, hi, xtol=1e-4, rtol=1e-10)
        p2 = self.state(psi2, T2, rho2)[0]
        if p2 <= p1:
            return None
        return T2, p2

    def chapman_jouguet(self, psi1, T1, rho1, psi2):
        """CJ detonation from state 1 (psi1) to state 2 (psi2): minimum-speed point of
        the Hugoniot, i.e. downstream flow sonic in the wave frame (u2 = a2)."""
        p1, h1, _ = self.state(psi1, T1, rho1)
        st1 = (psi1, T1, rho1, p1, h1)

        def D2(r):
            out = self._hugoniot(st1, psi2, r)
            if out is None:
                return 1e12
            return (out[1] - p1) / (rho1 * (1 - 1 / r))
        lo = hi = None
        hint = getattr(self, "_r_hint", None)
        if hint is not None:
            # warm start: reuse the previous CJ density ratio if it still brackets a minimum
            a, b, c = hint * 0.94, hint, hint * 1.06
            da, db, dc = D2(a), D2(b), D2(c)
            if db < da and db < dc:
                lo, hi = a, c
        if lo is None:
            grid = np.linspace(1.15, 2.6, 15)
            vals = np.array([D2(r) for r in grid])
            i = int(np.argmin(vals))
            lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        r = minimize_scalar(D2, bounds=(lo, hi), method="bounded",
                            options={"xatol": 2e-6}).x
        self._r_hint = r
        T2, p2 = self._hugoniot(st1, psi2, r)
        rho2 = r * rho1
        D = np.sqrt((p2 - p1) / (rho1 * (1 - 1 / r)))
        _, h2, s2 = self.state(psi2, T2, rho2)
        u2 = D / r
        a2 = self.sound_speed(psi2, T2, rho2)
        return dict(D=D, r=r, T=T2, rho=rho2, p=p2, h=h2, s=s2, u=u2, a=a2,
                    sonic_residual=u2 / a2 - 1.0)

    def rarefaction_to_rest(self, cj, psi2):
        """Isentropic expansion from the CJ state to the state at which the products are at
        rest in the lab frame.  In the wave frame that is velocity D, so
        h_end + D^2/2 = h_CJ + u_CJ^2/2 (paper Eq. 5) along the CJ isentrope."""
        h_t = cj["h"] + 0.5 * cj["u"] ** 2 - 0.5 * cj["D"] ** 2
        s_t = cj["s"]

        def T_on_isentrope(rho):
            f = lambda T: self.state(psi2, T, rho)[2] - s_t
            if f(250.0) > 0:       # density so low the isentrope would need T < 250 K
                return None
            return brentq(f, 250.0, cj["T"] * 1.05, xtol=1e-4, rtol=1e-10)

        def res(lr):
            rho = np.exp(lr)
            T = T_on_isentrope(rho)
            if T is None:          # expanded past the target enthalpy drop
                return -1e12
            return self.state(psi2, T, rho)[1] - h_t
        lr = brentq(res, np.log(cj["rho"] * 0.02), np.log(cj["rho"]), xtol=1e-9, rtol=1e-10)
        rho = float(np.exp(lr))
        T = T_on_isentrope(rho)
        p, h, s = self.state(psi2, T, rho)
        return dict(T=T, rho=rho, p=p, h=h, s=s)

    # -------------------------------------------------------------- combustor
    def run_combustor(self, T20, p20, q1_frac=0.0, q3_frac=0.0):
        """Adiabatic distributed-heat-release combustor.  Returns the nozzle-reservoir
        (final stagnation) state and diagnostics."""
        q2_frac = 1.0 - q1_frac - q3_frac
        if q2_frac < -1e-12 or q1_frac < 0 or q3_frac < 0:
            raise ValueError("need q1,q3 >= 0 and q1+q3 <= 1")
        psi1, psi2 = q1_frac, 1.0 - q3_frac
        self.fr.TPY = T20, p20, self.Y0
        h20, rho20 = self.fr.enthalpy_mass, self.fr.density
        out = dict(T20=T20, p20=p20, q1=q1_frac, q2=q2_frac, q3=q3_frac)

        # stage 1: pre-detonation deflagration (isobaric, at rest)
        if psi1 > 1e-9:
            T21, rho21 = self.hp_state(psi1, h20, p20, Tlo=0.9 * T20)
        else:
            T21, rho21 = T20, rho20
        out.update(T21=T21, rho21=rho21)

        # stage 2: detonation + rarefaction
        if q2_frac > 1e-9:
            cj = self.chapman_jouguet(psi1, T21, rho21, psi2)
            raref = self.rarefaction_to_rest(cj, psi2)
            p_s, h_s = raref["p"], raref["h"]
            out.update(D_CJ=cj["D"], p_CJ=cj["p"], T_CJ=cj["T"], rho_CJ=cj["rho"],
                       cj_sonic_residual=cj["sonic_residual"], p_raref_end=p_s,
                       T_raref_end=raref["T"])
        else:
            p_s, h_s = p20, h20
            out.update(D_CJ=np.nan)

        # stage 3: post-rarefaction deflagration to full equilibrium (isobaric, at rest)
        T0, rho0 = self.hp_state(1.0, h_s, p_s)
        out.update(p0=p_s, h0=h_s, T0=T0, rho0=rho0)
        return out

    @staticmethod
    def min_LD(mdot_flux_chamber, rho21, D_CJ):
        """Paper Eq. 15: (L/d_o)_min = pi * mdot''_c / (rho_2.1 * D_CJ)."""
        return np.pi * mdot_flux_chamber / (rho21 * D_CJ)

    # ----------------------------------------------------------------- nozzle
    def nozzle(self, p0, h0, p_exit=101325.0, p_amb=101325.0):
        """Equilibrium isentropic expansion to a sonic throat, then frozen (throat
        composition) expansion to p_exit.  Per unit throat area."""
        g = self.nz
        self.equilibrium_HP(g, h0, p0)
        s0, T0 = g.entropy_mass, g.T

        def f(pt):
            g.SP = s0, pt
            g.equilibrate("SP")
            a = self.sound_speed(1.0, g.T, g.density)
            return 2 * (h0 - g.enthalpy_mass) - a ** 2
        pt = brentq(f, 0.30 * p0, 0.85 * p0, xtol=1e-3, rtol=1e-10)
        g.SP = s0, pt
        g.equilibrate("SP")
        Tt, rhot, ut = g.T, g.density, np.sqrt(2 * (h0 - g.enthalpy_mass))
        thr = dict(p=pt, T=Tt, rho=rhot, u=ut, mu=g.viscosity, k=g.thermal_conductivity,
                   cp=g.cp_mass, cv=g.cv_mass)
        flux = rhot * ut
        # frozen expansion in the diverging section
        g.SP = s0, p_exit
        ue, rhoe = np.sqrt(2 * (h0 - g.enthalpy_mass)), g.density
        eps = flux / (rhoe * ue)                       # exit-to-throat area ratio
        F_per_At = flux * ue + (p_exit - p_amb) * eps
        return dict(throat=thr, mdot_flux=flux, u_exit=ue, area_ratio=eps,
                    Isp=F_per_At / (flux * G0), T0=T0, s0=s0)


def recovery_temperature(thr, T0):
    """Adiabatic-wall temperature  T_aw = T + Pr^(1/3) (T0 - T)  at the throat state."""
    Pr = thr["mu"] * thr["cp"] / thr["k"]
    return thr["T"] + Pr ** (1 / 3) * (T0 - thr["T"])


def bartz_heat_flux(thr, T0, d_hyd, G, T_wall=800.0):
    """Bartz correlation at the throat state (A_t/A = 1, curvature term dropped),
    q'' = h_g (T_aw - T_w).  Returns (q'' [W/m^2], h_g [W/m^2K]).  The film coefficient
    follows Nu = C Re^0.8 Pr^0.4 with C = 0.026 (see rdre_wall.bartz_hg for the paper's
    correction-factor form)."""
    Pr = thr["mu"] * thr["cp"] / thr["k"]
    gam = thr["cp"] / thr["cv"]
    sigma = (0.5 * (T_wall / T0) * (1 + 0.5 * (gam - 1)) + 0.5) ** -0.68 \
        * (1 + 0.5 * (gam - 1)) ** -0.12
    hg = 0.026 / d_hyd ** 0.2 * thr["mu"] ** 0.2 * thr["cp"] / Pr ** 0.6 * G ** 0.8 * sigma
    return hg * (recovery_temperature(thr, T0) - T_wall), hg
