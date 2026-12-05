"""
rdre_config.py - load propellant + design inputs from a JSON file instead of editing code.

Example (rdre_config.json):
{
  "propellant": "H2/O2",                 # preset name ("H2/O2", "CH4/O2") ...
  "design": {"d_o": 0.055, "phi": 1.35, "mdot_flux": 1845.0, "p_tank": 2.0e5}
}
"propellant" may instead be a full block:
  {"name": "...", "mech": "gri30_highT.yaml", "fuel": "H2", "oxidizer": "O2",
   "fuel_cp": "Hydrogen", "ox_cp": "Oxygen", "T_tank_f": 20.0, "T_tank_o": 90.0}
Unknown keys raise an error (typos are not silently ignored).  Any key omitted keeps the
default from rdre_cycle.Design / the preset.
"""
import json
from dataclasses import fields
from rdre_cycle import Design, Propellants, H2_O2, CH4_O2

PRESETS = {"H2/O2": H2_O2, "CH4/O2": CH4_O2}
DEFAULT_FLUX = {"H2/O2": 1845.0, "CH4/O2": 2305.0}      # paper Table 2 throat mass flux


def _strict(cls, d, what):
    allowed = {f.name for f in fields(cls)}
    bad = sorted(set(d) - allowed)
    if bad:
        raise ValueError(f"unknown {what} key(s) {bad}; allowed: {sorted(allowed)}")
    return cls(**d)


def load_config(path):
    """Return (Propellants, Design) from a JSON file."""
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    extra = sorted(set(cfg) - {"propellant", "design"})
    if extra:
        raise ValueError(f"unknown top-level key(s) {extra}; allowed: ['propellant', 'design']")
    p = cfg.get("propellant", "H2/O2")
    if isinstance(p, str):
        if p not in PRESETS:
            raise ValueError(f"unknown propellant preset {p!r}; presets: {sorted(PRESETS)}")
        prop, name = PRESETS[p], p
    else:
        prop, name = _strict(Propellants, p, "propellant"), p.get("name", "custom")
    dd = dict(cfg.get("design", {}))
    dd.setdefault("mdot_flux", DEFAULT_FLUX.get(name, Design().mdot_flux))
    return prop, _strict(Design, dd, "design")
