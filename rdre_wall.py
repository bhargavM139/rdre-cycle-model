"""
rdre_wall.py - Wall heat conduction models after Lv et al., "A simplified one-dimensional
transient heat transfer model for rocket thrust chamber", Applied Thermal Engineering 218
(2023) 119379.

* Bartz film coefficient in the paper's form  Nu = C' Re^0.8 Pr^0.4,  C' = 0.026 X  (Eqs. 2-5),
  with the experimental correction factor X (paper: X = 1.5 for a LOX/CH4 heat-sink chamber).
* Transient 1-D slab conduction (Eqs. 6-22): hot gas suddenly exposed to a slab that is adiabatic
  on its outer face.  Exact eigenfunction series, plus the Campo one-term correlations the paper
  quotes (Eq. 22) for comparison.
* The paper's Fig. 2 iteration: hot-wall temperature <-> film coefficient (sigma depends on T_wg).
* Inverse use: near-wall gas temperature from a measured wall temperature.
* Steady wall resistance (gas film + wall + coolant film) for regeneratively cooled walls.

Slab coordinates: eta = x/delta with eta = 0 the adiabatic outer face and eta = 1 the hot-gas face.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class Material:
    name: str
    k: float          # thermal conductivity [W/m K]
    rho: float        # density [kg/m^3]
    cp: float         # specific heat [J/kg K]

    @property
    def alpha(self):
        return self.k / (self.rho * self.cp)


# Room-temperature handbook values (temperature dependence ignored, as in the paper).
MATERIALS = {
    "copper": Material("copper", 390.0, 8940.0, 385.0),
    "cucrzr": Material("CuCrZr", 320.0, 8900.0, 390.0),
    "inconel718": Material("Inconel 718", 11.4, 8190.0, 435.0),
    "steel316": Material("stainless 316", 16.3, 8000.0, 500.0),
}


# --------------------------------------------------------------------- film coefficient
def bartz_hg(mu, cp, Pr, Dt, pc, cstar, R_curv, A_ratio_t_over_A, Tst, Twg, gamma, Ma, X=1.0):
    """Paper Eqs. 3-5.  mu [Pa s], cp [J/kg K], Dt throat diameter [m], pc [Pa], cstar [m/s],
    R_curv throat radius of curvature [m], Tst gas stagnation temperature [K]."""
    C = 0.026 * X
    t = 1.0 + 0.5 * (gamma - 1.0) * Ma ** 2
    sigma = (0.5 * Twg / Tst * t + 0.5) ** -0.68 * t ** -0.12
    return (C / Dt ** 0.2 * (mu ** 0.2 * cp / Pr ** 0.6) * (pc / cstar) ** 0.8
            * (Dt / R_curv) ** 0.1 * A_ratio_t_over_A ** 0.9 * sigma)


# ---------------------------------------------------------------------------- slab model
def n_terms(Fo, n_min=60, n_max=3000):
    """Series terms needed so exp(-mu_n^2 Fo) < ~1e-12 (mu_n ~ n pi)."""
    return int(min(n_max, max(n_min, np.sqrt(28.0 / max(Fo, 1e-30)) / np.pi + 5)))


def slab_eigenvalues(Bi, n=60):
    """First n positive roots of mu tan(mu) = Bi (paper Eq. 17)."""
    mu = np.empty(n)
    for i in range(n):
        lo, hi = i * np.pi + 1e-12, i * np.pi + np.pi / 2 - 1e-12
        mu[i] = brentq(lambda m: m * np.tan(m) - Bi, lo, hi, xtol=1e-14)
    return mu


def slab_coefficients(Bi, n=60):
    mu = slab_eigenvalues(Bi, n)
    Cn = 2.0 * np.sin(mu) / (mu + np.sin(mu) * np.cos(mu))            # Eq. 16
    return mu, Cn


def campo(Bi):
    """One-term correlations quoted in the paper (Eq. 22a-c): A1, B1, mu1."""
    A1 = 1.0101 + 0.2575 * (1.0 - np.exp(-0.4271 * Bi))
    B1 = 1.0063 + 0.3483 * Bi / (1.0 + 0.5475 * Bi)
    mu1 = (0.4022 + 0.9188 / Bi) ** -0.5
    return A1, B1, mu1


def slab_temperature(eta, t, T0, T_gas, hg, delta, material, n=None):
    """T(eta, t) for a slab initially at T0, suddenly exposed to gas at T_gas with coefficient hg."""
    Bi = hg * delta / material.k
    Fo = material.alpha * t / delta ** 2
    mu, Cn = slab_coefficients(Bi, n or n_terms(Fo))
    eta = np.atleast_1d(np.asarray(eta, float))
    series = (Cn[:, None] * np.exp(-mu[:, None] ** 2 * Fo) * np.cos(mu[:, None] * eta[None, :])).sum(0)
    return T_gas + (T0 - T_gas) * series


def slab_mean_heat_flux(t, T0, T_gas, hg, delta, material, n=None):
    """Time-averaged wall heat flux over [0, t] [W/m^2] from Q(t)/t: paper Eq. 20 with the
    exact series:  Q/Q0 = 1 - sum_n 2 Bi^2 / (mu^2 (mu^2 + Bi^2 + Bi)) exp(-mu^2 Fo)."""
    Bi = hg * delta / material.k
    Fo = material.alpha * t / delta ** 2
    mu, _ = slab_coefficients(Bi, n or n_terms(Fo))
    frac = 1.0 - (2 * Bi ** 2 / (mu ** 2 * (mu ** 2 + Bi ** 2 + Bi)) * np.exp(-mu ** 2 * Fo)).sum()
    Q0 = material.rho * material.cp * delta * (T_gas - T0)
    return frac * Q0 / t


# ------------------------------------------------------------ Fig. 2 iteration (transient)
def solve_hot_wall(film, T0, T_gas, t, delta, material, depth=0.0, Twg0=None, tol=1e-6, max_iter=100):
    """Iterate the film coefficient (which depends on T_wg through sigma) against the slab
    solution until T_wg converges.  `film(Twg) -> hg`.  Returns hot-wall and at-depth temperatures.
    """
    Twg = T0 if Twg0 is None else Twg0
    for _ in range(max_iter):
        hg = film(Twg)
        Twg_new = float(slab_temperature(1.0, t, T0, T_gas, hg, delta, material)[0])
        if abs(Twg_new - Twg) < tol:
            Twg = Twg_new
            break
        Twg = 0.5 * Twg + 0.5 * Twg_new
    hg = film(Twg)
    out = dict(Twg=Twg, hg=hg, Bi=hg * delta / material.k, Fo=material.alpha * t / delta ** 2,
               q_mean=slab_mean_heat_flux(t, T0, T_gas, hg, delta, material),
               q_inst=hg * (T_gas - Twg))
    if depth is not None:
        out["T_depth"] = float(slab_temperature(1.0 - depth / delta, t, T0, T_gas, hg, delta, material)[0])
    return out


def infer_gas_temperature(T_measured, depth, film, T0, t, delta, material, bounds=(400.0, 4500.0)):
    """Inverse problem: gas (stagnation) temperature that reproduces a measured wall temperature at
    `depth` metres below the hot face after time t (paper Sec. 4.2)."""
    def f(Tg):
        return solve_hot_wall(film, T0, Tg, t, delta, material, depth)["T_depth"] - T_measured
    return brentq(f, *bounds, xtol=1e-6)


def time_to_temperature(film, T0, T_gas, T_limit, delta, material, t_max=120.0):
    """Run time at which the hot-wall temperature of a heat-sink wall reaches T_limit
    (None if it does not within t_max)."""
    f = lambda t: solve_hot_wall(film, T0, T_gas, t, delta, material, None)["Twg"] - T_limit
    if f(1e-4) > 0:
        return 0.0
    if f(t_max) < 0:
        return None
    return brentq(f, 1e-4, t_max, xtol=1e-6)


def history(film, T0, T_gas, times, delta, material, depth=0.0):
    """Hot-wall temperature, at-depth temperature and flux versus time for a heat-sink wall."""
    rows = []
    for t in times:
        r = solve_hot_wall(film, T0, T_gas, t, delta, material, depth)
        rows.append(dict(t=float(t), **r))
    return rows


# ---------------------------------------------------------------- steady regen wall
def steady_wall(film, T_aw, T_coolant, hc, wall_thickness, wall_k, tol=1e-6, max_iter=100):
    """Steady 1-D wall: q = (T_aw - T_c) / (1/hg + t_w/k_w + 1/hc), with hg = film(T_wg).
    Returns q [W/m^2], hot-wall T_wg and coolant-side wall T_wc."""
    Twg = T_coolant + 0.5 * (T_aw - T_coolant)
    for _ in range(max_iter):
        hg = film(Twg)
        q = (T_aw - T_coolant) / (1.0 / hg + wall_thickness / wall_k + 1.0 / hc)
        Twg_new = T_aw - q / hg
        if abs(Twg_new - Twg) < tol:
            Twg = Twg_new
            break
        Twg = 0.5 * Twg + 0.5 * Twg_new
    hg = film(Twg)
    q = (T_aw - T_coolant) / (1.0 / hg + wall_thickness / wall_k + 1.0 / hc)
    return dict(q=q, Twg=T_aw - q / hg, Twc=T_coolant + q / hc, hg=hg)
