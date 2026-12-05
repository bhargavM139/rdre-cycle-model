"""
Driver for the RDRE cycle models.  Sweeps run in parallel (one process per CPU core).

    python run_dual_expander.py table3                    # compare with paper Table 3
    python run_dual_expander.py one H2 0.05 0.0           # single dual-expander point: propellant q1 q3
    python run_dual_expander.py config rdre_config.json 0.05 0.0   # same, inputs from a JSON file
    python run_dual_expander.py sweep [H2|CH4]            # design sensitivity: closure vs q1, q3 (Figs 20-22)
    python run_dual_expander.py offnominal [H2|CH4]       # fixed hardware, floating stiffness (Figs 23-25)
    python run_dual_expander.py electric [H2|CH4]         # electric pump cycle study (Figs 17-18)
    python run_dual_expander.py heatsink [H2|CH4] [material] [delta_mm]   # uncooled wall temperature vs time
  options:  --workers N   (default: number of CPU cores, max 8)
"""
import os
import sys
import csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

from rdre_cycle import DualExpanderRDRE, Design, H2_O2, CH4_O2
from rdre_electric import ElectricPumpRDRE, electric_metrics, fractional_changes, LBF

PROPS = {"H2": (H2_O2, 1845.0), "CH4": (CH4_O2, 2305.0)}
# Table 3 reference values (paper): outer diameter [mm] -> propellant -> metrics
TABLE3 = {
    55:  {"H2": dict(T20=585.4, Isp=480.7, Pf=0.06635, Po=0.02680, Qf=0.8845, Qo=1.018, thrust=5.082),
          "CH4": dict(T20=687.3, Isp=386.5, Pf=0.02744, Po=0.02927, Qf=0.6813, Qo=0.7845, thrust=5.104)},
    165: {"H2": dict(T20=459.3, Isp=477.4, Pf=0.5971, Po=0.2412, Qf=6.268, Qo=7.218, thrust=45.42),
          "CH4": dict(T20=544.0, Isp=384.0, Pf=0.2469, Po=0.2635, Qf=4.831, Qo=5.563, thrust=45.64)},
    515: {"H2": dict(T20=357.5, Isp=474.7, Pf=5.817, Po=2.350, Qf=47.86, Qo=55.11, thrust=439.9),
          "CH4": dict(T20=416.7, Isp=381.9, Pf=2.405, Po=2.567, Qf=36.91, Qo=42.50, thrust=442.3)},
}
# Electric pump cycle runs at far lower feed pressures than the 340 bar expander pumps, so
# the regen channel mass fluxes are lowered to avoid thermal choking of the coolant channel.
ELEC = {"H2": dict(regen_flux_f=500.0, regen_flux_o=2000.0),
        "CH4": dict(regen_flux_f=150.0, regen_flux_o=300.0)}
# Table 3 Isp implies a near-vacuum, high-area-ratio nozzle (not stated in the paper).
VAC = dict(p_exit=50.0, p_amb=50.0)
Q1S = [0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.22, 0.26]
Q3S = [0.0, 0.15, 0.3, 0.45, 0.6, 0.7, 0.8, 0.88]
ELEC_Q1S = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0]
ELEC_Q3S = [0.0, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0]


def engine(prop_key, d_o_mm=55, cls=DualExpanderRDRE, **kw):
    prop, flux = PROPS[prop_key]
    return cls(prop, Design(d_o=d_o_mm / 1000.0, mdot_flux=flux, **VAC, **kw))


def fmt(r):
    return (f"T2.0={r['T20']:.1f} K  p2.0={r['p20']/1e5:.2f} bar  Isp={r['Isp']:.1f} s  "
            f"F={r['thrust_kN']:.3f} kN  q''={r['heat_flux_MWm2']:.1f} MW/m2  "
            f"Qf={r['Q_fuel_MW']:.4f} Qo={r['Q_ox_MW']:.4f} MW  "
            f"Pf={r['P_pump_fuel_MW']:.5f} Po={r['P_pump_ox_MW']:.5f} MW  "
            f"B_f={r['B_fuel']:.3f} B_o={r['B_ox']:.3f}  closed={r['closed']}")


# ------------------------------------------------------------------ parallel plumbing
_CACHE = {}


def _cached(key, build):
    if key not in _CACHE:
        _CACHE[key] = build()
    return _CACHE[key]


def _task_dual(a):
    k, kind, x = a
    q1, q3 = (x, 0.0) if kind == "q1" else (0.0, x)
    r = _cached(("dual", k), lambda: engine(k)).solve_safe(q1=q1, q3=q3)
    return dict(task=("sweep", k, kind, x), r=r)


def _task_offnominal(a):
    k, kind, x = a
    q1, q3 = (x, 0.0) if kind == "q1" else (0.0, x)

    def build():
        e = engine(k)
        e.calibrate_offnominal()
        return e
    e = _cached(("off", k), build)
    try:
        r = e.solve_offnominal(q1=q1, q3=q3)
    except Exception as exc:                                    # noqa: BLE001
        r = dict(converged=False, closed=False, error=f"{type(exc).__name__}: {exc}")
    return dict(task=("offnominal", k, kind, x), r=r)


def _task_electric(a):
    k, lbf, d_o_mm, kind, x = a
    q1, q3 = (x, 0.0) if kind == "q1" else (0.0, x)
    if kind == "ref":
        q1, q3 = 0.0, 1.0                                       # constant-pressure combustor
    e = _cached(("elec", k, d_o_mm), lambda: engine(k, d_o_mm, cls=ElectricPumpRDRE, **ELEC[k]))
    r = e.solve_safe(q1=q1, q3=q3)
    return dict(task=("electric", k, lbf, kind, x), r=r)


def pool_map(fn, tasks, workers):
    out = [None] * len(tasks)
    if workers <= 1:
        for i, t in enumerate(tasks):
            out[i] = fn(t); _progress(out[i])
        return out
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, t): i for i, t in enumerate(tasks)}
        for f in as_completed(futs):
            out[futs[f]] = f.result(); _progress(out[futs[f]])
    return out


def _progress(res):
    r = res["r"]
    label = " ".join(str(v) for v in res["task"])
    if not r.get("converged", True):
        print(f"{label}: FAILED - {r.get('error')}", flush=True)
    else:
        print(f"{label}: T2.0={r['T20']:.1f} p2.0={r['p20']/1e5:.2f} bar closed={r['closed']}", flush=True)


def _write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval=""); w.writeheader(); w.writerows(rows)
    print("wrote", path)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ------------------------------------------------------------------------- commands
def cmd_table3(workers):
    jobs = [(d, k) for d in TABLE3 for k in ("H2", "CH4")]
    res = pool_map(_task_table3, jobs, workers)
    for (d_mm, k), x in zip(jobs, res):
        r, ref = x["r"], TABLE3[d_mm][k]
        print(f"\n{k}/O2, d_o = {d_mm} mm")
        print(f"  model: T2.0 {r['T20']:.1f}  Isp {r['Isp']:.1f}  Pf {r['P_pump_fuel_MW']:.5f}  "
              f"Po {r['P_pump_ox_MW']:.5f}  Qf {r['Q_fuel_MW']:.4f}  Qo {r['Q_ox_MW']:.4f}  "
              f"thrust {r['thrust_kN']:.3f}")
        print(f"  paper: T2.0 {ref['T20']}  Isp {ref['Isp']}  Pf {ref['Pf']}  Po {ref['Po']}  "
              f"Qf {ref['Qf']}  Qo {ref['Qo']}  thrust {ref['thrust']}")


def _task_table3(job):
    d_mm, k = job
    return dict(task=("table3", d_mm, k), r=engine(k, d_mm).solve_safe())


def cmd_sweep(which, workers):
    plt = _plt()
    tasks = [(k, kind, x) for k in which for kind, grid in (("q1", Q1S), ("q3", Q3S)) for x in grid]
    res = pool_map(_task_dual, tasks, workers)
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for k in which:
        for col, kind in enumerate(("q1", "q3")):
            pts = [(t[2], x["r"]) for t, x in zip(tasks, res) if t[0] == k and t[1] == kind and x["r"]["converged"]]
            pts.sort(key=lambda p: p[0])
            for key, style, lab in (("B_fuel", "o-", "fuel turbine"), ("B_ox", "s--", "oxidizer turbine")):
                ax[col].plot([p[0] for p in pts], np.clip([p[1][key] for p in pts], -0.3, 1), style, label=f"{k} {lab}")
    for t, x in zip(tasks, res):
        r = x["r"]
        rows.append(dict(propellant=t[0], kind=t[1], frac=t[2], converged=r["converged"], closed=r["closed"],
                         **{a: r[a] for a in ("T20", "p20", "Isp", "thrust_kN", "B_fuel", "B_ox", "LD_min",
                                              "heat_flux_MWm2", "P_pump_fuel_MW", "P_pump_ox_MW") if a in r},
                         **({"error": r["error"]} if "error" in r else {})))
    for a, t in zip(ax, ("pre-detonation deflagration  q1/q", "post-rarefaction deflagration  q3/q")):
        a.axhline(0, color="k", lw=0.8); a.set_xlabel(t); a.grid(alpha=0.3)
    ax[0].set_ylabel("turbine bypass ratio B  (B<0: cycle cannot close)")
    ax[1].legend(fontsize=8)
    fig.suptitle("Dual expander RDRE (d_o = 55 mm): design sensitivity")
    fig.tight_layout(); fig.savefig("sweep_closure.png", dpi=150)
    _write_csv("sweep_results.csv", rows)


def cmd_offnominal(which, workers):
    plt = _plt()
    tasks = [(k, kind, x) for k in which for kind, grid in (("q1", Q1S), ("q3", Q3S)) for x in grid]
    res = pool_map(_task_offnominal, tasks, workers)
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for k in which:
        for col, kind in enumerate(("q1", "q3")):
            pts = sorted(((t[2], x["r"]) for t, x in zip(tasks, res)
                          if t[0] == k and t[1] == kind and x["r"].get("converged", True) and "S_inj_fuel" in x["r"]),
                         key=lambda p: p[0])
            ax[col].plot([p[0] for p in pts], [p[1]["S_inj_fuel"] for p in pts], "o-", label=f"{k} fuel injector")
            ax[col].plot([p[0] for p in pts], [p[1]["S_inj_ox"] for p in pts], "s--", label=f"{k} oxidizer injector")
    for t, x in zip(tasks, res):
        r = x["r"]
        rows.append(dict(propellant=t[0], kind=t[1], frac=t[2], closed=r.get("closed"),
                         **{a: r[a] for a in ("T20", "p20", "B_fuel", "B_ox", "S_inj_fuel", "S_inj_ox",
                                              "S_turb_fuel", "S_turb_ox") if a in r},
                         **({"error": r["error"]} if "error" in r else {})))
    for a, t in zip(ax, ("pre-detonation deflagration  q1/q", "post-rarefaction deflagration  q3/q")):
        a.axhline(1.0, color="k", ls="--", lw=0.8); a.set_xlabel(t); a.grid(alpha=0.3)
    ax[0].set_ylabel("injector stiffness  p1.5/p2.0 - 1   (cycle fails below 1)")
    ax[1].legend(fontsize=8)
    fig.suptitle("Dual expander RDRE, fixed hardware designed at q1 = q3 = 0 (d_o = 55 mm)")
    fig.tight_layout(); fig.savefig("offnominal_stiffness.png", dpi=150)
    _write_csv("offnominal_results.csv", rows)


def cmd_electric(which, workers):
    plt = _plt()
    classes = (100, 1000, 10000)                                   # lbf
    rows = []
    for k in which:
        base = engine(k, 55, cls=ElectricPumpRDRE, **ELEC[k]).solve()          # thrust of the 55 mm reference engine
        d_mm = {f: 55.0 * np.sqrt(f * LBF / 1e3 / base["thrust_kN"]) for f in classes}
        print(f"{k}: sizing d_o [mm] by thrust class:", {f: round(v, 1) for f, v in d_mm.items()})
        tasks = []
        for f in classes:
            tasks.append((k, f, d_mm[f], "ref", 0.0))
            tasks += [(k, f, d_mm[f], "q1", x) for x in ELEC_Q1S] + [(k, f, d_mm[f], "q3", x) for x in ELEC_Q3S]
        res = pool_map(_task_electric, tasks, workers)
        refs = {t[1]: electric_metrics(x["r"]) for t, x in zip(tasks, res) if t[3] == "ref"}
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
        colors = {100: "tab:green", 1000: "tab:orange", 10000: "tab:blue"}
        for t, x in zip(tasks, res):
            if t[3] == "ref" or not x["r"]["converged"]:
                continue
            m = electric_metrics(x["r"]); fc = fractional_changes(m, refs[t[1]])
            rows.append(dict(propellant=k, thrust_lbf=t[1], d_o_mm=t[2], kind=t[3], frac=t[4], **m, **fc))
        for col, kind in enumerate(("q1", "q3")):
            for f in classes:
                pts = sorted((r for r in rows if r["propellant"] == k and r["thrust_lbf"] == f and r["kind"] == kind),
                             key=lambda r: r["frac"])
                xs = [p["frac"] for p in pts]
                ax[col].plot(xs, [p["feed_pressure"] for p in pts], "-", color=colors[f])
                ax[col].plot(xs, [p["pump_power"] for p in pts], "-.", color=colors[f])
                ax[col].plot(xs, [p["service_life_paper"] for p in pts], "--", color=colors[f])
        for a, t in zip(ax, ("pre-detonation deflagration  q1/q", "post-rarefaction deflagration  q3/q")):
            a.set_xlabel(t); a.grid(alpha=0.3)
        ax[0].set_ylabel("fractional change vs. constant-pressure combustor")
        from matplotlib.lines import Line2D
        ax[1].legend(handles=[Line2D([], [], color="k", ls=s, label=l) for s, l in
                              (("-", "feed pressure"), ("-.", "pump power / battery mass"), ("--", "service life (paper convention)"))] +
                             [Line2D([], [], color=colors[f], label=f"{f} lbf") for f in classes], fontsize=8)
        fig.suptitle(f"Electric pump cycle, {k}/O2")
        fig.tight_layout(); fig.savefig(f"electric_{k}.png", dpi=150)
    _write_csv("electric_results.csv", rows)


if __name__ == "__main__":
    argv = sys.argv[1:] or ["table3"]
    workers = min(8, os.cpu_count() or 1)
    if "--workers" in argv:
        i = argv.index("--workers"); workers = int(argv[i + 1]); del argv[i:i + 2]
    cmd, rest = argv[0], argv[1:]
    which = [rest[0]] if rest else ["H2", "CH4"]
    if cmd == "table3":
        cmd_table3(workers)
    elif cmd == "sweep":
        cmd_sweep(which, workers)
    elif cmd == "offnominal":
        cmd_offnominal(which, workers)
    elif cmd == "electric":
        cmd_electric(which, workers)
    elif cmd == "heatsink":
        mat = rest[1] if len(rest) > 1 else "copper"
        delta = float(rest[2]) / 1000.0 if len(rest) > 2 else 0.019
        for k in which:
            h = engine(k).heat_sink_run(T20=300.0, material=mat, delta=delta, times=(0.1, 0.25, 0.5, 1, 2, 4, 8))
            print(f"\n{k}/O2 heat sink, {h['material']} wall {delta*1e3:.0f} mm, p2.0={h['p20']/1e5:.1f} bar, "
                  f"drive T_aw={h['T_gas']:.0f} K, initial 300 K")
            print("   t[s]  T_hotwall[K]  T_3mm[K]  q_inst[MW/m2]  q_mean[MW/m2]")
            for x in h["rows"]:
                print(f"  {x['t']:5.2f}  {x['Twg']:10.0f}  {x['T_depth']:8.0f}  {x['q_inst']/1e6:12.1f}  {x['q_mean']/1e6:12.1f}")
            tl = h["t_to_limit"]
            print(f"  hot wall reaches {h['T_limit']:.0f} K after " + (f"{tl:.3f} s" if tl is not None else "> 120 s"))
    elif cmd == "one":
        print(fmt(engine(rest[0]).solve(q1=float(rest[1]), q3=float(rest[2]), verbose=True)))
    elif cmd == "config":
        from rdre_config import load_config
        prop, design = load_config(rest[0])
        q1, q3 = (float(rest[1]), float(rest[2])) if len(rest) >= 3 else (0.0, 0.0)
        print(fmt(DualExpanderRDRE(prop, design).solve(q1=q1, q3=q3, verbose=True)))
    else:
        print(__doc__)
