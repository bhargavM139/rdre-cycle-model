# RDRE dual expander + electric pump cycle model (Cantera + CoolProp)

Re-implementation of the thermodynamic model in Cobb, Durkee, Burr & Bennewitz,
*Thermodynamic Power Cycle Analysis in Actively Cooled Rotating Detonation Rocket Engines*,
AIAA 2025-2315 (combustor after Burr & Paulson, AIAA 2021-3682). Built from the paper's
equations; it is **not** the authors' code.

## Files
| file | what |
|---|---|
| `rdre_core.py` | Cantera hot side: partial-equilibrium (psi) state, q1 / CJ detonation / rarefaction / q3 combustor, equilibrium-throat + frozen nozzle, Bartz heat flux |
| `rdre_cycle.py` | CoolProp cold side + dual expander solver; nominal mode and fixed-hardware (floating stiffness) mode |
| `rdre_electric.py` | Electric pump cycle (battery-driven pumps, no turbines) |
| `rdre_config.py`, `rdre_config.json` | Load propellant + design inputs from a JSON file |
| `run_dual_expander.py` | Command-line driver; sweeps run in parallel |
| `rdre_wall.py` | Wall conduction after Lv et al. (2023): Bartz with correction factor X, transient slab (exact series + Campo correlations), Fig. 2 hot-wall iteration, inverse gas-temperature estimate, steady wall resistance |
| `validate_heat_transfer.py` | Checks `rdre_wall.py` against the measured data in Lv et al. Tables 1-3 |
| `validate_fig3.py` | Combustor check vs. paper Fig. 3 (CH4/O2 Isp) |
| `test_regression.py` | 19 regression tests, `python test_regression.py` (~3 min) |

## Commands
```
python run_dual_expander.py one H2 0.05 0.0            # single dual-expander point: propellant q1 q3
python run_dual_expander.py config rdre_config.json 0.05 0.0   # same, inputs from a JSON file
python run_dual_expander.py table3                     # compare with paper Table 3
python run_dual_expander.py sweep [H2|CH4]             # design sensitivity: closure vs q1, q3  -> sweep_closure.png/.csv
python run_dual_expander.py offnominal [H2|CH4]        # fixed hardware, floating stiffness     -> offnominal_stiffness.png/.csv
python run_dual_expander.py electric [H2|CH4]          # electric pump study, 100/1000/10000 lbf -> electric_<prop>.png, electric_results.csv
python run_dual_expander.py heatsink [H2|CH4] [material] [delta_mm]   # uncooled wall: T_hotwall(t), q(t), time to 1000 K
python validate_fig3.py
python validate_heat_transfer.py
   --workers N   (any command) number of parallel processes; default = CPU cores (max 8)
```
Python:
```python
from rdre_cycle import *
eng = DualExpanderRDRE(H2_O2, Design(d_o=0.055, mdot_flux=1845, phi=1.35))
r = eng.solve(q1=0.05, q3=0.0)            # q1/q, q3/q;  q2/q = 1 - q1 - q3
eng.calibrate_offnominal()                # freeze injector/turbine hardware at the q=0 design
r2 = eng.solve_offnominal(q1=0.15)        # same hardware at 15% pre-detonation deflagration
```
`solve_safe()` / failed sweep points return `{'converged': False, 'error': ...}` instead of raising.

### Config file
`rdre_config.json` has `"propellant"` (preset `"H2/O2"` / `"CH4/O2"`, or a full block with
`mech, fuel, oxidizer, fuel_cp, ox_cp, T_tank_f, T_tank_o`) and `"design"` (any `Design` field).
Unknown keys are rejected so typos are not silently ignored.

## Model summary
1. **Combustor** (per unit area, 1-D). psi_1 = q1/q, psi_2 = 1 - q3/q, psi_3 = 1.
   q1 isobaric deflagration at rest -> CJ detonation (Hugoniot minimum-speed point, downstream sonic) ->
   isentropic rarefaction to the state at rest in the lab frame (wave-frame energy, paper Eq. 5) ->
   q3 isobaric deflagration to full equilibrium.
2. **Nozzle**: equilibrium isentrope to a sonic throat, frozen expansion to `p_exit`; wall heat loss
   per kg is removed from the stagnation enthalpy first.
3. **Heat transfer**: Bartz at the throat, T_wall = 800 K, hydraulic diameter d_o(1 - d_i/d_o).
   Table 3 heat loads imply **fuel cools the inner wall, oxidizer the outer wall**.
4. **Dual expander cold side**: isentropic pumps (PR 170), regen as a constant-area heated channel,
   choked turbine, bypass ratio B = 1 - w_pump/w_turbine (Eq. 14), plenum mixing, isenthalpic injection.
   Nominal mode fixes injector stiffness p1.5/p2.0 - 1 = 3 and turbine stiffness 1.5.
5. **Off-nominal mode** (paper Figs. 23-25): hardware calibrated at the q = 0 design. Turbine is a
   choked orifice (`(1-B) mdot sqrt(T01.4) / p01.4` held constant); the plenum pressure is held at its
   design value (`Design.offnominal_injector = "fixed_plenum"`), so injector stiffness falls as p2.0
   rises. The cycle is closed while a power-balance root exists (B >= 0) and stiffness >= 1.
   `"orifice"` instead lets p1.5 follow a fixed injector orifice law (this fails far later than the paper).
6. **Electric pump cycle**: no turbines; pump discharge pressure is whatever makes the regen-exit
   stagnation pressure equal p1.5 = (1 + 3) p2.0. Results are fractional changes vs. the
   constant-pressure combustor (q2 = 0). Battery mass (fixed life) ~ power; service life
   (fixed battery) ~ 1/power. Engines are sized to 100 / 1000 / 10000 lbf thrust by scaling d_o.
7. **Solver**: T2.0 by secant iteration with an inner solve of p2.0 for the target throat mass flux.

## Wall heat transfer (from Lv et al., Applied Thermal Engineering 218 (2023) 119379)
That paper (LOX/CH4 heat-sink chamber) adds three things that are now in the model:

1. **Heat-sink / transient wall** (`DualExpanderRDRE.heat_sink_run`, `run_dual_expander.py heatsink`): hot-wall
   and at-depth temperature and heat flux versus time for an uncooled wall, using the paper's 1-D slab
   conduction solution. Short-duration lab RDRE tests are heat-sink, so this gives the time a given wall
   survives. Example (H2/O2 at the Table 2 mass flux, 19 mm copper): the hot wall passes 1000 K after ~0.05 s.
2. **Wall-temperature check** (every `solve()`): `T_wg_check_*` is the hot-wall temperature implied by the final
   heat flux through a wall and coolant film (`hc_required_*` is the coolant film coefficient the paper's fixed
   T_wall = 800 K would need). With the placeholder 1.5 mm CuCrZr wall the wall conduction drop alone is ~500 K,
   so **800 K is not self-consistent at ~100 MW/m2 unless the wall is much thinner or hc is >~1e6 W/m2K**.
   `Design(wall_model="conduction")` solves the hot-wall temperature per wall (fuel / oxidizer) from film +
   wall + coolant resistance instead (the idea of the paper's Fig. 2 iteration). Default stays `"fixed"` so the
   validated results are unchanged. Wall thickness / conductivity / channel size / coolant-film correlation
   (Dittus-Boelter) are placeholders (`wall_thickness`, `wall_k`, `cool_dh`), not from either paper.
3. **Inverse use** (`rdre_wall.infer_gas_temperature`): near-wall gas temperature from a measured wall temperature.

Validation against the paper's measurements (`validate_heat_transfer.py`, copper, 19 mm wall, 40 mm assumed at
the throat): calibrating the Bartz factor on Test 1 gives **X = 1.5, as in the paper**. On Tests 2-3 the mean
wall-temperature error is 3.6-5.3% (X = 1.5) vs 3.7-6.6% (X = 1), not the paper's 1.76%; the throat is the
least certain (unknown wall thickness and curvature radius), and the inferred throat gas temperature is
~1580 K vs the paper's 1750-1770 K. Their conclusion that Bartz needs a correction factor is consistent with
our `heat_flux_scale = 1.27` (an analogous empirical factor, fitted to Table 3 of the AIAA paper).

Notes on the paper: its Campo one-term B1 correlation (Eq. 22b) does not match its own definition
B1 = sin(mu1)/mu1 (Eq. 21b) - the code uses the exact eigenvalue series instead (A1 and mu1 correlations
agree to ~2-4%). Eq. 20c is the time-averaged flux Q(t)/t, not the instantaneous flux; both are returned
(`q_mean`, `q_inst`).

## Validation
| check | result |
|---|---|
| Fig. 3 CH4/O2 sea-level Isp, 5-50 atm | peaks within ~1 s of the paper |
| Table 3 (1000 lbf H2 and CH4) | pump powers within ~3%, regen heat within ~1%, T2.0 within ~10 K (after heat-flux calibration) |
| Figs. 20-22 closure vs deflagration (design sensitivity) | H2 fails at q1/q ~13%, CH4 ~27% (paper ~10%, ~25%); q3/q ~77% (paper 75-80%) |
| Figs. 23-25 injector stiffness (off-nominal) | H2 fails at q1 ~0.26, q3 ~0.88; CH4 at q1 ~0.22, q3 ~0.70 (paper: ~0.2 / 0.87 and ~0.2 / 0.68) |
| Fig. 17 electric pump, H2 | ideal-detonation pump power -52% / -60% / -67% for 100 / 1000 / 10000 lbf (paper: up to 60%) |

## Performance
Single dual-expander solve with q1 > 0: ~60 s -> ~17 s (secant T2.0 iteration). CJ search reuses the
previous density ratio. Sweeps run on all cores (the closure sweep dropped from ~10 min to ~75 s on 8 cores).

## Assumptions and differences from the paper (read before trusting absolute numbers)
* **`heat_flux_scale = 1.27`**: uncalibrated Bartz gives ~21% less wall heat than Table 3; the paper
  does not state its property reference state, so the factor is empirical (same for both propellants
  and walls). Set 1.0 for the raw correlation.
* **Isp / thrust**: Table 3 Isp implies a near-vacuum, very high area-ratio nozzle, which the paper
  does not state. The driver uses `p_exit = 50 Pa`; the `Design` default is sea-level perfect expansion.
* psi is taken equal to the cumulative heat-release fraction (the paper describes it only qualitatively).
* Paper Eq. 11 appears to omit a factor of 4 in the wall-area / flow-area ratio; the geometric form is used.
* Sound speed uses the equivalent (rho, T) form of Eq. 7 with central differences.
* Tank pressure (2 bar), tank temperatures, regen channel mass fluxes and mechanism are not given in the
  paper. 2 bar reproduces the paper's pump powers. `gri30_highT.yaml` is used because equilibrium needs
  only species thermo (FFCMy-12 / Mevel2017 do not ship with Cantera).
* Electric cycle uses lower regen channel mass fluxes than the dual expander (H2: 500 / 2000, CH4: 150 /
  300 kg/m2 s fuel / oxidizer) because its feed pressure is far lower and the coolant would otherwise
  thermally choke; these are my choices. **Known gap:** 9 of 51 CH4 electric points (the lowest-pressure,
  near-ideal-detonation ones at 100 and 10000 lbf) still fail with "regen channel solution did not converge";
  they are absent from `electric_results.csv` and the CH4 plot. Lower `regen_flux_*` further to fill them in.
* Off-nominal mode: near the design point the methane power-balance equation has a nearly tangent
  root pair, so the oxidizer bypass ratio can land on the neighbouring root (e.g. 0.825 vs 0.836);
  fixed-plenum pressure and the choked-orifice turbine are my reading of the paper's description.
* The paper plots service life as the mirror of the power curve (+0.6 for -0.6 power). Strictly, life
  ~ 1/power, giving +150% for -60%. Plots use the paper's convention; the CSV has both
  (`service_life_paper`, `service_life`).
* Chamber mass flux is taken equal to throat mass flux.
