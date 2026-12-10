#!/usr/bin/env python3
"""
plot_spectrogram.py  (run from scripts/aquire_data)

Acceleration components vs time, and a sliding-window Lomb-Scargle spectrogram,
for ONE unprocessed trial (one angle of one run), using the gap-aware time base
from utils/run_loader.load_accel_csv (-> utils/accel_timing.gap_aware_times).

    python plot_spectrogram.py Data/Production_10-8-26/DTU10MW_704psi_800fs
    python plot_spectrogram.py <run_dir> --angle 170 --sensor s4
    python plot_spectrogram.py <run_dir> --win 0.25 --overlap 0.9 --fmax 400

Outputs (default Production_summaries/figures), named <run>_<angle file>_<sensor>:
    <run>_angle_+120.00deg_all_acceleration.png
    <run>_angle_+120.00deg_all_spectrogram.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.signal import lombscargle

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pandas as pd

from utils.run_loader import load_accel_csv, _discover_angle_files
from utils import accel_timing as at

AXES = "xyz"
COLORS = {"x": "C0", "y": "C1", "z": "C2"}


def pick_file(run_dir, angle):
    pairs = _discover_angle_files(run_dir)
    if not pairs:
        raise SystemExit(f"No angle_*deg.csv files in {run_dir}")
    j = int(np.argmin([abs(a - angle) for a, _, _ in pairs]))
    return pairs[j][0], pairs[j][1]


def lomb_spectrogram(t, x, fs_nom, freqs, win_s, overlap, min_cov=0.5):
    """Sliding-window Lomb-Scargle on unevenly spaced samples.
    x: (N, C) mean-removed per window. Returns centres (nt,), PSD (C, nf, nt) in g^2/Hz (approx.)."""
    w = 2 * np.pi * freqs
    step = win_s * (1 - overlap)
    centres, out = [], []
    a = t[0]
    while a + win_s <= t[-1]:
        i0, i1 = np.searchsorted(t, [a, a + win_s])
        n = i1 - i0
        if n >= min_cov * fs_nom * win_s:
            tt = t[i0:i1] - t[i0]
            P = np.empty((x.shape[1], freqs.size))
            for c in range(x.shape[1]):
                y = x[i0:i1, c]
                y = y - y.mean()
                p = lombscargle(tt, y, w, normalize=False)   # ~ (N/4) A^2 for a sinusoid
                P[c] = 2 * p / n * win_s                     # variance per bin (2P/N) / (1/T): g^2/Hz, approx.
            out.append(P)
            centres.append(t[i0] + win_s / 2)
        a += step
    if not out:
        raise SystemExit("No windows with enough samples; try a longer --win")
    return np.array(centres), np.stack(out, axis=-1)          # (C, nf, nt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--angle", type=float, default=120.0, help="motor angle (deg); nearest measured file is used")
    ap.add_argument("--sensor", default="all", choices=["all", "s1", "s2", "s3", "s4"])
    ap.add_argument("--win", type=float, default=0.5, help="spectrogram window length (s)")
    ap.add_argument("--overlap", type=float, default=0.75, help="window overlap fraction (0-<1)")
    ap.add_argument("--fmin", type=float, default=5.0)
    ap.add_argument("--fmax", type=float, default=500.0)
    ap.add_argument("--include-pre-overflow", action="store_true",
                    help="also use the first seconds (before the ring buffer overflowed), where the gap model does not hold")
    ap.add_argument("--out", default="Production_summaries/figures")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--no-csv", action="store_true", help="do not write the CSV tables")
    args = ap.parse_args()
    if not 0 <= args.overlap < 1:
        raise SystemExit("--overlap must be in [0, 1)")

    run_dir = Path(args.run_dir)
    angle, path = pick_file(run_dir, args.angle)
    print(f"Using {path.name} (requested {args.angle:g} deg, nearest measured {angle:+.2f} deg)")

    df, _ = load_accel_csv(path)                         # gap-aware time, slot, post_overflow
    info = df.attrs["timing"]
    mg = df.attrs.get("mg_per_lsb", 0.061)
    fs = info["fs_hz"]
    print(f"Gap-aware timing: fs={fs:.1f} Hz, lag={info['lag']}, overlaps={info['overlaps']}, "
          f"overflow onset={info['overflow_onset_s']:.2f} s")

    sensors = [1, 2, 3, 4] if args.sensor == "all" else [int(args.sensor[1])]
    t_all = df["time"].to_numpy(float)
    X = {s: df[[f"s{s}_{a}" for a in AXES]].to_numpy(float) * mg / 1000.0 for s in sensors}   # g

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = f"{run_dir.name}_{path.stem}_{'all' if len(sensors) > 1 else args.sensor}"
    title = f"{run_dir.name}  ·  {path.stem}"
    ns = len(sensors)

    # ---------- acceleration vs time (full capture) ----------

    fig, axs = plt.subplots(3, ns, figsize=(4.2 * ns + 1.5, 7.5), sharex=True, sharey=True,
                            squeeze=False, constrained_layout=True)
    ts_table = pd.DataFrame({"time_s": t_all, "batch_time_s": df["batch_time"].to_numpy(float),
                             "slot": df["slot"].to_numpy(), "post_overflow": df["post_overflow"].to_numpy(bool)})
    for j, s in enumerate(sensors):
        xc = X[s] - X[s].mean(axis=0)
        for i, a in enumerate(AXES):
            ts_table[f"s{s}_{a}_g"] = xc[:, i]          # exactly what is plotted: mean removed, in g
            ax = axs[i, j]
            ax.plot(t_all, xc[:, i], lw=0.4, color=COLORS[a])
            ax.axhline(0, color="k", lw=0.5, alpha=0.4)
            if np.isfinite(info["overflow_onset_s"]):
                ax.axvline(info["overflow_onset_s"], color="k", lw=0.8, ls="--", alpha=0.5)
            if j == 0:
                ax.set_ylabel(f"a_{a} (g)")
            if i == 0:
                ax.set_title(f"S{s}", loc="left", fontsize=10)
            if i == 2:
                ax.set_xlabel("Time (s)")
    fig.suptitle(title + "   (dashed: ring buffer overflowed, gap-aware timing valid after)", x=0.01, ha="left", fontsize=10)
    p1 = out / f"{base}_acceleration.png"
    fig.savefig(p1, dpi=args.dpi)
    if not args.no_csv:
        ts_table.to_csv(p1.with_suffix(".csv"), index=False, float_format="%.6g")
    plt.close(fig)

    # ---------- Lomb-Scargle spectrogram ----------
  # ---------- Lomb-Scargle spectrogram ----------
    m = df["post_overflow"].to_numpy(bool) if not args.include_pre_overflow else np.ones(len(df), bool)
    if m.sum() < 100:
        raise SystemExit("Too few post-overflow samples; use --include-pre-overflow")
    t = t_all[m]
    freqs = np.arange(args.fmin, args.fmax, 0.5 / args.win)          # 2x oversampled vs 1/win resolution
    spec = {}
    for s in sensors:
        tc, P = lomb_spectrogram(t, X[s][m], fs, freqs, args.win, args.overlap)
        spec[s] = P                                                  # (3 axes, nf, nt)

    # ---- CSV of exactly the PSD values that are drawn (wide: one row per frequency) ----
    p2_csv = out / f"{base}_spectrogram.csv"
    if not args.no_csv:
        cols = {"freq_hz": freqs}
        for s in sensors:
            for i, a in enumerate(AXES):
                for k, tk in enumerate(tc):
                    cols[f"s{s}_{a}@{tk:.3f}s"] = spec[s][i][:, k]
        pd.DataFrame(cols).to_csv(p2_csv, index=False, float_format="%.4g")

    allP = np.concatenate([P.ravel() for P in spec.values()])
    allP = allP[allP > 0]
    norm = LogNorm(np.percentile(allP, 1), np.percentile(allP, 99.9))   # one colour scale for everything

    fig, axs = plt.subplots(3, ns, figsize=(4.2 * ns + 2.2, 8), sharex=True, sharey=True,
                            squeeze=False, constrained_layout=True)
    for j, s in enumerate(sensors):
        for i, a in enumerate(AXES):
            ax = axs[i, j]
            pm = ax.pcolormesh(tc, freqs, spec[s][i], shading="nearest", cmap="turbo", norm=norm, rasterized=True)
            if j == 0:
                ax.set_ylabel(f"{a} axis\nFrequency (Hz)")
            if i == 0:
                ax.set_title(f"S{s}", loc="left", fontsize=10)
            if i == 2:
                ax.set_xlabel("Time (s)")
    fig.colorbar(pm, ax=axs, label=r"Lomb-Scargle PSD (g$^2$/Hz, approx.)", pad=0.01)
    fig.suptitle(title + f"   ·   window {args.win:g} s, overlap {args.overlap:g}", x=0.01, ha="left", fontsize=10)
    p2 = out / f"{base}_spectrogram.png"
    fig.savefig(p2, dpi=args.dpi)
    plt.close(fig)
    print(f"Wrote {p1}\n      {p2}" + ("" if args.no_csv else "\n      + matching .csv tables"))


if __name__ == "__main__":
    main()