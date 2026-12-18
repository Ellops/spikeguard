"""Draw the sensor-fault scenario from bench.py as the README chart.

    python bench/plot_fault.py        # writes docs/fault-detection.png

Needs matplotlib and pandas: pip install "spikeguard[bench]".
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

import spikeguard as sg  # noqa: E402
from bench import FAULT_AT, THRESHOLD, fault_scenario, pd, pd_expanding_z  # noqa: E402

SURFACE, INK, INK_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SIGNAL, TRACE = "#9c9c9c", "#257de0"
CAUGHT, MISSED = "#0aac23", "#dc3c3d"
OUT = Path(__file__).resolve().parent.parent / "docs" / "fault-detection.png"


def style(ax, ylim, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, length=0)


def z_panel(ax, z, flags, real, title):
    caught = real[flags[real]]
    missed = real[~flags[real]]
    false_alarms = np.setdiff1d(np.flatnonzero(flags), np.append(real, FAULT_AT)).size
    ax.plot(z, color=TRACE, linewidth=0.5)
    for level in (THRESHOLD, -THRESHOLD):
        ax.axhline(level, color=INK_2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.plot(caught, z[caught], "o", ms=4.5, color=CAUGHT, mec=SURFACE, mew=0.8)
    ax.plot(missed, np.nan_to_num(z[missed]), "o", ms=4.5, mfc=SURFACE, mec=MISSED, mew=1.2)
    style(ax, (-6, 10), "z-score")
    alarms = f"{false_alarms} false alarms" if false_alarms else "no false alarms"
    ax.set_title(f"{title}: {len(caught)} of {len(real)} spikes caught, {alarms}",
                 loc="left", color=INK, fontsize=10.5, pad=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if pd is None:
        raise SystemExit("pandas is needed for the comparison: pip install pandas")

    x, real = fault_scenario()
    z_pd = pd_expanding_z(x)
    flags_pd = np.abs(np.nan_to_num(z_pd)) > THRESHOLD
    z_sg, flags_sg = sg.zscore(x, threshold=THRESHOLD)

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9})
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.2), dpi=160, sharex=True,
                             facecolor=SURFACE, gridspec_kw={"hspace": 0.45})

    ax = axes[0]
    ax.plot(x, color=SIGNAL, linewidth=0.5)
    ax.plot(real, x[real], "o", ms=3, color=INK, mec=SURFACE, mew=0.6)
    style(ax, (-5, 10), "value")
    ax.set_title("Sensor signal: unit noise, a fault at sample 2,000, then 50 spikes of +6σ",
                 loc="left", color=INK, fontsize=10.5, pad=4)
    ax.annotate("fault: 100,000\n(off scale)", xy=(FAULT_AT, 9.6), xytext=(FAULT_AT - 250, 6.8),
                color=INK_2, fontsize=8.5, ha="right", va="center",
                arrowprops={"arrowstyle": "-|>", "color": INK_2, "linewidth": 0.8})

    z_panel(axes[1], z_pd, flags_pd, real, "Usual expanding z-score (pandas)")
    z_panel(axes[2], z_sg, flags_sg, real, "spikeguard.zscore")
    axes[2].set_xlabel("sample", color=INK_2)
    axes[2].set_xlim(0, len(x))
    axes[2].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))

    fig.suptitle("One bad reading blinds a learning baseline. spikeguard keeps it out.",
                 x=0.07, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", ms=5, color=CAUGHT, label="spike caught"),
            Line2D([], [], marker="o", ls="", ms=5, mfc=SURFACE, mec=MISSED, mew=1.2,
                   label="spike missed"),
            Line2D([], [], color=INK_2, lw=0.8, ls=(0, (4, 3)), label=f"threshold ±{THRESHOLD}σ"),
        ],
        loc="upper right", bbox_to_anchor=(0.97, 0.955), ncol=3, frameon=False,
        fontsize=8.5, labelcolor=INK_2, handletextpad=0.3, columnspacing=1.4,
    )
    fig.subplots_adjust(left=0.07, right=0.97, top=0.86, bottom=0.08)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor=SURFACE)
    print(f"wrote {args.out} ({len(real[flags_sg[real]])}/{len(real)} caught by spikeguard, "
          f"{len(real[flags_pd[real]])}/{len(real)} by the expanding z-score)")


if __name__ == "__main__":
    main()
