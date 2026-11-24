#!/usr/bin/env python3
"""
plot_inflow_map.py

Normalized acceleration variance in the blade's inflow frame: angle of attack against inclination angle,
each measured motor angle one point, coloured by Var/a_c^2 for one accelerometer. Built from
master_angles.csv (written by extract_run_summary.py) like plot_angle_sweep.py; no raw data is read.
Replaces the accel_map plot of plot_variance_compare.py / postprocessing_pipeline.py, which read the raw
run folders and coloured by un-normalized g^2.

  1. One dataset
         python plot_inflow_map.py Production_summaries/master_angles.csv --run 704/800 --sensor S3

  2. Several datasets, one panel each, all on one shared colour scale (default for several runs)
         python plot_inflow_map.py Production_summaries/master_angles.csv --run 385/800 385/800/2 385/800/3 --sensor S3

  3. Several datasets overlaid on one axis, one marker shape per dataset (the old accel_map look)
         python plot_inflow_map.py Production_summaries/master_angles.csv --run 385/800 385/800/2 --sensor S3 \
             --layout overlay --labels Test1 Test2
     All production runs share one geometry, so a given motor angle lands on the SAME point for every run
     and the run drawn last hides the others there. Use the panels layout to compare magnitudes.

  4. One axis of the acceleration instead of the magnitude
         python plot_inflow_map.py Production_summaries/master_angles.csv --run 704/800 --sensor S4 --component z

  --run all makes one figure per run (in <out>/inflow_maps/); --run all --together puts every run on one
  figure (panels, ordered by Re). --run takes the same keys as plot_angle_sweep.py: full folder name,
  PSI/FAN[/VERSION] (385/700 is the unversioned run, 385/700/2 is _v2), a unique substring, or "all".

Flow angles
    By default the inclination and angle of attack are RECOMPUTED from each point's measured motor angle with
    the current utils/coordinate_transforms.compute_frame_angles (fixed 20 Nov 2026; checks in reports/angle_check/ on the imlu/angle_check branch).
    The inclination_deg / aoa_deg columns stored in master_angles.csv were computed when the summaries were
    extracted; summaries extracted before the fix have flipped inclinations and AoA shifted by 78 deg.
    Sweep and mounting angle come from each run's <summaries>/<run>/run_info.json, else --sweep/--mounting,
    else the production geometry (sweep -30, mounting 84.105) with a note. --angles stored uses the table's
    columns instead.

Options
    --sensor S3 [S1 ...]   accelerometer(s); one figure per sensor (default S4)
    --component {mag,x,y,z}   mag (default) = Var(|a|)/a_c^2; x/y/z = that SENSOR axis (needs
                           extract_run_summary.py 1.1+ per-axis columns)
    --layout {panels,overlay}   several runs: one panel each (default) or one axis
    --labels A B ...       names for the runs, in --run order (default: short names such as 385/800 v2)
    --cscale {log,linear}  colour scale (default log, so the quiet floor and the peaks both show)
    --vmin, --vmax         fix the colour range (default: min/max over everything plotted)
    --cmap NAME            matplotlib colormap (default viridis)
    --angles {recompute,stored}, --sweep DEG, --mounting DEG   see Flow angles
    --no-path              do not draw the full-sweep path of the rig as a thin line under the points
    --no-title             drop the title line
    --transparent/--no-transparent, --box/--no-box, --fontsize N, --grid/--no-grid, --latex   as plot_angle_sweep.py
    --out DIR, --dpi N

Encoding
    colour = normalized variance (one scale shared by all panels/runs, so colours compare directly)
    ring around a point = that sensor had >=1% of samples at full scale there (clipped, variance is a lower bound)
    overlay: marker shape = dataset

Outputs (in --out, default <master_angles folder>/figures): a PNG and a CSV with the plotted numbers.

Requires: numpy pandas matplotlib
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.colors import LogNorm, Normalize                 # noqa: E402
from matplotlib.lines import Line2D                              # noqa: E402
from matplotlib.ticker import MultipleLocator                    # noqa: E402

import plot_angle_sweep as pas                                   # noqa: E402  (style + run selection)
from plot_angle_sweep import (INK, MUTED, SURFACE, NS, AXES, axis_cols, clip_matrix, conditions_line,  # noqa: E402
                              parse_sensors, resolve, short_name, slug, fs)
txt = getattr(pas, "txt", lambda s: s)   # LaTeX-safe text helper, if this plot_angle_sweep.py has one
from utils import coordinate_transforms as ct                    # noqa: E402

PRODUCTION_SWEEP_DEG = -30.0
PRODUCTION_MOUNTING_DEG = 84.105
RUN_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
PATH_STEP_DEG = 0.5


# --------------------------------------------------
# Flow angles
# --------------------------------------------------

def frame_angles(motor, sweep, mounting):
    """(inclination, AoA) in deg, both wrapped to [-180, 180)."""
    fr = [ct.compute_frame_angles(float(m), sweep, mounting) for m in motor]
    return (np.array([f["inclination_angle_deg_shifted"] for f in fr]),
            np.array([f["angle_of_attack_deg_shifted"] for f in fr]))


def run_geometry(run, summaries_dir, args):
    """(sweep, mounting, source) for one run: CLI, then run_info.json, then the production geometry."""
    sw, mt, src = args.sweep, args.mounting, "command line"
    info_path = summaries_dir / run / "run_info.json"
    if (sw is None or mt is None) and info_path.exists():
        info = json.loads(info_path.read_text())
        sw = sw if sw is not None else info.get("sweep_angle_deg")
        mt = mt if mt is not None else info.get("mounting_angle_deg")
        src = "run_info.json"
    if sw is None or mt is None or not (math.isfinite(sw) and math.isfinite(mt)):
        print(f"NOTE: {short_name(run)}: no sweep/mounting angle recorded; using the production geometry "
              f"(sweep {PRODUCTION_SWEEP_DEG:g}, mounting {PRODUCTION_MOUNTING_DEG:g})")
        sw = PRODUCTION_SWEEP_DEG if sw is None else sw
        mt = PRODUCTION_MOUNTING_DEG if mt is None else mt
        src = "production default"
    return float(sw), float(mt), src


def prepare(g, sensor, component, geom, angles):
    g = g.sort_values("motor_angle_deg")
    th = g["motor_angle_deg"].to_numpy(float)
    if angles == "stored":
        if not {"inclination_deg", "aoa_deg"} <= set(g.columns):
            raise SystemExit("--angles stored: master_angles.csv has no inclination_deg / aoa_deg columns")
        incl, aoa = g["inclination_deg"].to_numpy(float), g["aoa_deg"].to_numpy(float)
    else:
        incl, aoa = frame_angles(th, geom[0], geom[1])
    return dict(th=th, incl=incl, aoa=aoa,
                v=g[axis_cols(component)[sensor - 1]].to_numpy(float),
                clip=clip_matrix(g, component if component in AXES else None)[:, sensor - 1])


# --------------------------------------------------
# Drawing
# --------------------------------------------------

def colour_norm(datasets, args):
    vals = np.concatenate([d["v"][np.isfinite(d["v"])] for d in datasets])
    if args.cscale == "log":
        vals = vals[vals > 0]
    if not len(vals):
        raise SystemExit("nothing to plot: no finite (and, for --cscale log, positive) variances")
    lo = args.vmin if args.vmin is not None else float(vals.min())
    hi = args.vmax if args.vmax is not None else float(vals.max())
    if hi <= lo:
        hi = lo * 1.01 if lo > 0 else lo + 1e-12
    return LogNorm(lo, hi) if args.cscale == "log" else Normalize(lo, hi)


def draw_path(ax, geom):
    m = np.arange(-180.0, 180.0 + PATH_STEP_DEG, PATH_STEP_DEG)
    x, y = frame_angles(m, *geom)
    br = np.flatnonzero((np.abs(np.diff(y)) > 180) | (np.abs(np.diff(x)) > 180)) + 1
    for seg in np.split(np.arange(len(x)), br):
        ax.plot(x[seg], y[seg], color=MUTED, lw=0.9, alpha=0.6, zorder=1)


def draw_points(ax, d, norm, cmap, marker="o", ms=46):
    ok = np.isfinite(d["v"]) & np.isfinite(d["incl"]) & np.isfinite(d["aoa"])
    if isinstance(norm, LogNorm):
        ok &= d["v"] > 0
    o = np.argsort(d["v"][ok])                          # loudest on top
    sc = ax.scatter(d["incl"][ok][o], d["aoa"][ok][o], c=d["v"][ok][o], cmap=cmap, norm=norm, marker=marker,
                    s=ms * pas.FONT_SCALE ** 2, edgecolors=INK, linewidths=0.4, zorder=3)
    c = ok & d["clip"]
    if c.any():
        ax.scatter(d["incl"][c], d["aoa"][c], s=ms * 3.2 * pas.FONT_SCALE ** 2, facecolors="none",
                   edgecolors=INK, linewidths=1.1, zorder=4)
    return sc


def set_axes(ax, xlim):
    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(-190, 190)
    ax.yaxis.set_major_locator(MultipleLocator(45))
    ax.xaxis.set_major_locator(MultipleLocator(15 if xlim <= 60 else 30))
    pas.style_axes(ax)


def x_limit(datasets, geoms, show_path):
    xs = [np.abs(d["incl"][np.isfinite(d["incl"])]) for d in datasets]
    if show_path:
        xs += [np.abs(frame_angles(np.arange(-180, 181, 2.0), *g)[0]) for g in geoms]
    m = max((float(x.max()) for x in xs if len(x)), default=40.0)
    return max(45.0, math.ceil((m + 5) / 15) * 15)


def cbar_label(component, sensor):
    var = rf"\mathrm{{Var}}(a_{component})" if component in AXES else r"\mathrm{Var}(|a|)"
    return rf"S{sensor} normalized variance   ${var}/a_c^2$"


def figure(runs, labels, data, geoms, infos, sensor, args, out_png):
    n = len(runs)
    panels = n > 1 and args.layout == "panels"
    norm = colour_norm([data[r] for r in runs], args)
    cmap = plt.get_cmap(args.cmap)
    xlim = x_limit([data[r] for r in runs], [geoms[r] for r in runs], not args.no_path)
    any_clip = any(data[r]["clip"].any() for r in runs)

    if panels:
        ncol = min(n, 4)
        nrow = math.ceil(n / ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol + 1.2, 3.9 * nrow + 0.6), sharex=True, sharey=True,
                                 squeeze=False, facecolor=SURFACE, constrained_layout=True)
        sc = None
        for k, ax in enumerate(axes.flat):
            if k >= n:
                ax.set_visible(False)
                continue
            r = runs[k]
            if not args.no_path:
                draw_path(ax, geoms[r])
            sc = draw_points(ax, data[r], norm, cmap)
            set_axes(ax, xlim)
            ax.set_title(txt(labels[k]), loc="left", fontsize=fs(10), color=INK)
        for ax in axes[-1, :]:
            ax.set_xlabel("Inclination angle (deg)", color=INK)
        for ax in axes[:, 0]:
            ax.set_ylabel("Angle of attack (deg)", color=INK)
        cb = fig.colorbar(sc, ax=axes, shrink=0.9 if nrow > 1 else 1.0, pad=0.02)
        if any_clip:
            fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, mfc="none", mec=INK, mew=1.1,
                                       label="clipped (lower bound)")],
                       loc="outside lower right", frameon=False, fontsize=fs(8.5))
        if not args.no_title:
            fig.suptitle(txt(f"Accelerometer S{sensor}" + (f"   ·   {args.component} axis"
                                                            if args.component in AXES else "")),
                         x=0.01, ha="left", fontsize=fs(11), color=INK)
    else:
        fig, ax = plt.subplots(figsize=(7.6, 6.2), facecolor=SURFACE, constrained_layout=True)
        drawn_paths = []
        for k, r in enumerate(runs):
            if not args.no_path and geoms[r] not in drawn_paths:
                draw_path(ax, geoms[r])
                drawn_paths.append(geoms[r])
            sc = draw_points(ax, data[r], norm, cmap, marker=RUN_MARKERS[k % len(RUN_MARKERS)])
        set_axes(ax, xlim)
        ax.set_xlabel("Inclination angle (deg)", color=INK)
        ax.set_ylabel("Angle of attack (deg)", color=INK)
        cb = fig.colorbar(sc, ax=ax, pad=0.02)
        handles = []
        if n > 1:
            handles = [Line2D([], [], marker=RUN_MARKERS[k % len(RUN_MARKERS)], ls="", ms=7, mfc="lightgrey",
                              mec=INK, mew=0.6, label=txt(labels[k])) for k in range(n)]
        if any_clip:
            handles.append(Line2D([], [], marker="o", ls="", ms=9, mfc="none", mec=INK, mew=1.1,
                                  label="clipped (lower bound)"))
        if handles:
            ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=min(len(handles), 5),
                      frameon=False, fontsize=fs(8.5), borderaxespad=0)
        if not args.no_title:
            title = (conditions_line(runs[0], infos.get(runs[0])) if n == 1
                     else f"Accelerometer S{sensor}")
            if n == 1:
                title = f"S{sensor}   ·   " + title
            if args.component in AXES:
                title += f"   ·   {args.component} axis"
            fig.suptitle(txt(title), x=0.01, ha="left", fontsize=fs(10.5 if n == 1 else 11), color=INK)
    cb.set_label(cbar_label(args.component, sensor), color=INK)
    cb.ax.tick_params(colors=INK)
    cb.outline.set_edgecolor(INK if pas.BOX else MUTED)
    pas.save(fig, out_png, args.dpi)

    rows = []
    for k, r in enumerate(runs):
        d = data[r]
        rows.append(pd.DataFrame(dict(run_name=r, label=labels[k], motor_angle_deg=d["th"],
                                      inclination_deg=d["incl"], aoa_deg=d["aoa"],
                                      sweep_angle_deg=geoms[r][0], mounting_angle_deg=geoms[r][1],
                                      sensor=f"S{sensor}", component=args.component,
                                      nvar=d["v"], clipped=d["clip"])))
    pd.concat(rows, ignore_index=True).round(6).to_csv(out_png.with_suffix(".csv"), index=False)
    print(f"Wrote {out_png}  (+ .csv table)")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("master_angles", help="path to master_angles.csv")
    ap.add_argument("--run", nargs="+", required=True, help="one or more runs (see above), or all")
    ap.add_argument("--sensor", nargs="+", default=["S4"], help="accelerometer(s), e.g. S3 (default S4)")
    ap.add_argument("--component", choices=["mag", "x", "y", "z"], default="mag")
    ap.add_argument("--layout", choices=["panels", "overlay"], default="panels",
                    help="several runs: one panel each (default) or overlaid on one axis")
    ap.add_argument("--together", action="store_true", help="with --run all: every run on one figure")
    ap.add_argument("--labels", nargs="+", help="names for the runs, in --run order")
    ap.add_argument("--cscale", choices=["log", "linear"], default="log")
    ap.add_argument("--vmin", type=float)
    ap.add_argument("--vmax", type=float)
    ap.add_argument("--cmap", default="viridis")
    ap.add_argument("--angles", choices=["recompute", "stored"], default="recompute",
                    help="recompute flow angles with the current transform (default) or use the table's columns")
    ap.add_argument("--sweep", type=float, help="sweep angle (deg) for every run (default: run_info.json)")
    ap.add_argument("--mounting", type=float, help="mounting angle (deg) for every run (default: run_info.json)")
    ap.add_argument("--no-path", action="store_true", help="do not draw the rig's full-sweep path")
    ap.add_argument("--no-title", action="store_true")
    pas.add_style_args(ap)
    ap.add_argument("--runs", help="master_runs.csv (default: next to master_angles.csv)")
    ap.add_argument("--out", help="output folder (default: <master_angles folder>/figures)")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    pas.apply_style(args)
    src = Path(args.master_angles)
    df = pd.read_csv(src)
    need = {"run_name", "motor_angle_deg"} | set(axis_cols(args.component))
    if not need <= set(df.columns):
        miss = sorted(need - set(df.columns))
        hint = ("\nPer-axis variance is written by extract_run_summary.py version 1.1+: rerun it."
                if args.component != "mag" else "")
        raise SystemExit(f"{src} is missing columns: {miss}{hint}")
    runs_path = Path(args.runs) if args.runs else src.parent / "master_runs.csv"
    runs_df = pd.read_csv(runs_path).set_index("run_name") if runs_path.exists() else None

    sensors = parse_sensors(args.sensor)
    targets, batch = resolve(sorted(df["run_name"].unique()), args.run)
    if args.labels and len(args.labels) != len(targets):
        raise SystemExit(f"--labels: got {len(args.labels)} names for {len(targets)} runs "
                         f"({', '.join(short_name(r) for r in targets)})")
    labels = dict(zip(targets, args.labels)) if args.labels else {r: short_name(r) for r in targets}
    infos = {r: runs_df.loc[r].to_dict() for r in targets if runs_df is not None and r in runs_df.index}
    geoms = {}
    for r in targets:
        sw, mt, how = run_geometry(r, src.parent, args)
        geoms[r] = (sw, mt)
        if args.angles == "recompute":
            print(f"  {short_name(r)}: sweep {sw:g}, mounting {mt:g}  ({how})")
    out = Path(args.out) if args.out else src.parent / "figures"
    ctag = f"_{args.component}" if args.component != "mag" else ""

    single_figs = (batch and not args.together) or len(targets) == 1
    if not single_figs and all(r in infos and np.isfinite(infos[r].get("reynolds_number", np.nan))
                               for r in targets) and not args.labels:
        targets = sorted(targets, key=lambda r: infos[r]["reynolds_number"])

    for s in sensors:
        data = {r: prepare(df[df["run_name"] == r], s, args.component, geoms[r], args.angles) for r in targets}
        if single_figs:
            folder = out / "inflow_maps" if batch else out
            for r in targets:
                figure([r], [labels[r]], data, geoms, infos, s, args, folder / f"inflow_map_{r}_S{s}{ctag}.png")
        else:
            who = (f"all_{len(targets)}runs" if (batch or len(targets) > 6)
                   else "_".join(slug(r) for r in targets))
            lay = "_overlay" if args.layout == "overlay" else ""
            figure(targets, [labels[r] for r in targets], data, geoms, infos, s, args,
                   out / f"inflow_map_compare_{who}_S{s}{ctag}{lay}.png")


if __name__ == "__main__":
    main()
