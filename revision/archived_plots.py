"""Draw article Figures 1 and 3 from the frozen archive without altering its replay."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from archive_sensitivity import ROOT, HORIZONS, archived, save_figure
from make_tables import ORDER, PRETTY

BLUE, RED, GREEN = "#145983", "#b73332", "#007968"


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#ced8de", linewidth=.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#607985")
    ax.tick_params(length=3, color="#607985")
    ax.set_yscale("log")


def horizon(out):
    rows = archived(ROOT / "results.json", "results.json")["instances"]
    colors = [BLUE, "#dd772e", "#c84c12", "#753c81", GREEN, "#798100",
              RED, "#b65080", "#3b7171", "#50499a", "#674333"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), sharey=True)
    lines = {}
    for ax, form, heading in zip(axes, ("sparse", "condensed"),
                                 ("Sparse OCP form", "Condensed dense form")):
        style(ax)
        keys = sorted((k for k in rows if form in k), key=lambda k: int(k.split("N")[-1]))
        assert tuple(int(k.split("N")[-1]) for k in keys) == HORIZONS
        for i, solver in enumerate(ORDER):
            rr = [rows[k]["rows"].get(solver, {}) for k in keys]
            y = [r["median_ms"] if r.get("status") == "ok" else np.nan for r in rr]
            if np.isnan(y).all():
                continue
            lines[solver], = ax.plot(HORIZONS, y, marker="o^vsDXP<>*h"[i],
                                     ms=5, color=colors[i], lw=1.55,
                                     markerfacecolor="white" if i % 2 else colors[i],
                                     markeredgewidth=1.1, label=PRETTY[solver])
        ax.axhline(1, ls="--", lw=1.0, c="#455761", zorder=1)
        ax.set_xticks(HORIZONS)
        ax.set_xlabel("Prediction horizon, $N$", labelpad=2)
        ax.set_title(heading, fontsize=15, weight="bold")
    axes[0].set_ylabel("Median solve time (ms)")
    assert set(lines) == set(ORDER)
    fig.legend(handles=[lines[s] for s in ORDER], ncol=6, fontsize=14,
               frameon=False, loc="lower center", columnspacing=.9,
               handlelength=1.45, handletextpad=.36, borderpad=.05, labelspacing=.33)
    fig.subplots_adjust(bottom=.413, top=.89, left=.105, right=.99, wspace=.07)
    save_figure(fig, out, "bench_horizon", "pdf")
    plt.close(fig)


def configurations(out):
    cpp = archived(ROOT / "cpp_results.json", "cpp_results.json")
    warm = archived(ROOT / "warmstart_controlled.json", "warmstart_controlled.json")
    rep = min(warm["sweep"], key=lambda e: abs(e["perturbation"]["median_rel_step"] - .004))
    assert round(rep["perturbation"]["median_rel_step"] * 100, 3) == .597
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.8, 4.0))
    for ax in (a, b):
        style(ax)
    idx = {(r["solver"], r["instance"]): r["median_ms"] for r in cpp}
    series = {}
    for suffix, label, color, marker in [("", "Default", RED, "o"),
                                        ("_mpc", "MPC preset", "#bc6100", "s"),
                                        ("_mpc_hotstart", "MPC + hot", BLUE, "^")]:
        vals = [idx["qpOASES" + suffix, f"srbd_mpc_condensed_N{n}"] for n in HORIZONS]
        series[suffix] = vals
        a.plot(HORIZONS, vals, c=color, label=label, marker=marker, ms=6, lw=2)
    a.set_ylabel("Median solve time (ms)")
    a.set_xlabel("Prediction horizon, $N$")
    a.set_xticks(HORIZONS)
    a.set_title("(a)   qpOASES configurations", fontsize=15, weight="bold")
    a.set_ylim(.02, 1.2e4)
    a.axhline(30, c="#5c6d75", ls="--", lw=1.25)
    a.text(11.2, 40, "30 ms", color="#415661", fontsize=13.5)
    hi, lo = series[""][-1], series["_mpc"][-1]
    a.annotate("", (40, lo), (40, hi), arrowprops=dict(arrowstyle="<->", color="#425059"))
    a.text(38.9, np.sqrt(hi*lo), f"{hi/lo:.0f}×", ha="right", weight="bold")
    a.legend(loc="lower right", fontsize=13.5, frameon=False, handlelength=1.3)
    names = ["DAQP", "ProxQP", "OSQP", "PIQP"]
    x = np.arange(len(names))
    b.set_title("(b)   Reuse and warm starting", fontsize=15, weight="bold")
    b.set_ylabel("Time ratio")
    b.set_ylim(.73, 125)
    b.set_xlim(-.58, 3.51)
    b.set_xticks(x, names, fontsize=13.5)
    b.axhline(1, c="#455761", lw=.8)
    drift = warm["drift_floor"]
    b.axhspan(1/drift, drift, color="#d1d8da", zorder=1)
    for key, shift, label, color, hatch in [
            ("setup_reuse", -.19, "Cold/reset", BLUE, None),
            ("warm_start", .19, "Reset/warm", GREEN, "////")]:
        y = [rep["results"][name][key] or np.nan for name in names]
        b.bar(x+shift, np.array(y)-1, .36, bottom=1, color=color, edgecolor="white",
              linewidth=.3, hatch=hatch, label=label)
        for xi, val in zip(x+shift, y):
            if np.isfinite(val):
                b.text(xi + np.sign(shift)*.036, val*1.13, f"{val:.1f}" if val>10 else f"{val:.2f}",
                       fontsize=12.5, ha="center")
            else:
                b.text(xi, 1.13, "–", ha="center")
    value = rep["osqp_check_termination"]["1"]["warm_start"]
    b.plot([2, 2.38], [value, value], color=RED, ls="--", lw=2)
    b.annotate(f"Check interval 1\n{value:.1f}×", (2.19, value), (2.12, 11),
               color=RED, fontsize=13.5, ha="center",
               arrowprops=dict(arrowstyle="->", color=RED))
    b.legend(loc="upper right", frameon=False, fontsize=13.5, handlelength=1.3)
    fig.subplots_adjust(bottom=.2, top=.90, left=.107, right=.996, wspace=.31)
    save_figure(fig, out, "fig_defaults", "pdf")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True, help="new directory")
    target = cli.parse_args().out
    target.mkdir()
    plt.rcParams.update({"font.size": 14, "pdf.fonttype": 42, "text.color": "#122e41"})
    horizon(target)
    configurations(target)
