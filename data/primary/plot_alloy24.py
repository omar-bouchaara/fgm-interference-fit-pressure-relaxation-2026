'''Plot the additional 24-hour Alloy 617 pressure reduction across four matched fits.

Run with the project's pinned NumPy, Matplotlib and Pillow versions:
    python -B plot_alloy24.py Alloy617-24h.csv alloy617-range.png
'''
import argparse
import csv
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
from PIL import Image


def read_histories(path):
    '''Return elapsed seconds and reductions calculated from paired pressures.'''
    cases = ("nominal", "2_6h_plateau", "anchor_zero", "anchor_0.2h")
    histories = {name: [] for name in cases}
    with path.open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            name = row["protocol"]
            if name not in histories:
                raise ValueError(f"Unexpected protocol {name}")
            t, sec, both, saved = (float(row[k]) for k in
                ("time_h", "secondary_MPa", "combined_MPa", "difference_pct"))
            if not np.isfinite([t, sec, both, saved]).all() or sec <= 0 or both <= 0:
                raise ValueError(f"Invalid pair for {name} at {t} h")
            reduction = 100 * (sec - both) / sec
            if not np.isclose(reduction, saved, rtol=1e-10, atol=1e-11):
                raise ValueError(f"Inconsistent paired reduction for {name} at {t} h")
            histories[name].append((t * 3600, reduction))

    curves = []
    for name in cases:
        if not histories[name]:
            raise ValueError(f"Missing protocol {name}")
        seconds, values = np.asarray(sorted(histories[name])).T
        if curves:
            np.testing.assert_array_equal(seconds, common_time)
        else:
            common_time = seconds
            if (len(seconds) < 3 or not np.all(np.diff(seconds) > 0)
                    or seconds[0] != 0 or seconds[1] != 1 or seconds[-1] != 86400):
                raise ValueError("Expected assembly and a common grid from 1 s to 24 h")
        if abs(values[0]) > 1e-10:
            raise ValueError(f"Expected equal assembly pressures for {name}")
        curves.append(values[1:])  # A logarithmic axis excludes assembly at time zero.
    return common_time[1:], np.asarray(curves)


def draw(source, destination):
    seconds, curves = read_histories(source)
    low, high = np.min(curves, axis=0), np.max(curves, axis=0)
    if low.min() < 0 or high.max() >= 3.2:
        raise ValueError("Review y limits before plotting these data")
    # Match the grayscale conventions in src/section5_export.py.
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
        "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "black",
        "axes.linewidth": .4, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": ".85", "grid.linewidth": .25, "grid.linestyle": "-",
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.width": .4, "ytick.major.width": .4,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.labelsize": 9,
        "lines.linewidth": .85, "legend.frameon": False, "legend.fontsize": 8,
        "legend.handlelength": 2.5,
    })
    fig, ax = plt.subplots(figsize=(4.2, 2.7), layout="constrained")
    ax.set(xscale="log", xlim=(1, 86400), ylim=(0, 3.2),
           xlabel="Elapsed time", ylabel="Pressure reduction (%)")
    ax.set_xticks([1, 10, 60, 900, 3600, 86400],
                  ["1 s", "10 s", "1 min", "15 min", "1 h", "24 h"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(np.arange(0, 3.1, .5))
    band = ax.fill_between(seconds, low, high, color=".72", linewidth=0,
                           label="Range of four fits")
    nominal, = ax.plot(seconds, curves[0], color="black", label="Nominal fit")
    ax.legend(handles=[nominal, band], loc="upper left")
    with BytesIO() as raw:
        fig.savefig(raw, format="png", dpi=600, bbox_inches="tight", facecolor="white")
        raw.seek(0)
        with Image.open(raw) as image:
            image.convert("L").save(destination, format="PNG", dpi=(600, 600))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("png_file", type=Path)
    args = parser.parse_args()
    if args.csv_file.resolve() == args.png_file.resolve():
        parser.error("Choose distinct input and output files")
    draw(args.csv_file, args.png_file)
