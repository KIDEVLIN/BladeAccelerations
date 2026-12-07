#!/usr/bin/env python3
"""
plot_design_space.py

Goal 1: experimental design space. One point per dataset on a Reynolds number vs average
edgewise Cauchy number plot, colored by a vibration metric.

Inputs (written by the earlier pipeline stages, no raw data is read):
    master_runs.csv      from extract_run_summary.py
    master_angles.csv    from extract_run_summary.py (only needed for --sensor)
    master_metrics.csv   from angle_metrics.py (needed for the excess, width and weighted-p90 options;
                         with --sensor S4 it is master_metrics_S4.csv from angle_metrics.py --sensor S4)

Usage (from scripts/aquire_data):
    python plot_design_space.py Production_summaries/master_runs.csv
    python plot_design_space.py Production_summaries/master_runs.csv --panels p90
    python plot_design_space.py Production_summaries/master_runs.csv --panels p90 --p90 weighted
    python plot_design_space.py Production_summaries/master_runs.csv --panels excess
    python plot_design_space.py Production_summaries/master_runs.csv --panels p90,excess,width --no-labels
    python plot_design_space.py Production_summaries/master_runs.csv --sensor S4              # S4 only
    python plot_design_space.py Production_summaries/master_runs.csv --sensor S4 --panels p90,excess
    python plot_design_space.py Production_summaries/master_runs.csv --sensor S4 --flag 170        # one peak region
    python plot_design_space.py Production_summaries/master_runs.csv --sensor S4 --flag all        # one panel per region
    python plot_design_space.py Production_summaries/master_runs.csv --sensor S4 --flag any --envelope   # one panel + envelopes
    python plot_design_space.py Production_summaries/master_runs.csv --flag any 170 210 --envelope full resin

Options
    --panels LIST       comma-separated metrics, one panel each (default max,p90; "both" = max,p90)
                          max     maximum normalized variance over sensors and angles
                          p90     90th percentile over angles (see --p90)
                          excess  angle-averaged excess variance over the run's quiet baseline,
                                  averaged over the full 360 deg (exact for full sweeps, a lower
                                  bound for partial ones): the recommended cross-run metric
                          width   vibrating width in degrees, i.e. angle range where the variance
                                  exceeds k x baseline (k is set in angle_metrics.py)
    --flag REGION [...] plot the peak flag of one or more regions INSTEAD of the metric panels (no colorbar):
                        one panel per region, each point is True (peak: the largest variance in that
                        angle window is >= k x baseline) or False (measured, no peak). REGION is a name
                        or centre angle from angle_metrics.py (r170 or 170), or "all". Needs
                        master_metrics.csv (master_metrics_S4.csv with --sensor S4) from angle_metrics.py,
                        which sets the windows, the baseline and k.
                        "--flag any" draws ONE panel instead: colored if any region peaks, grey if every
                        region was measured with no peak, hollow dashed if some region was not measured and
                        none of the measured ones peaks. "--flag any 170 210" combines only those regions.
    --envelope [NAME ...]
                        shade operating envelopes on any figure: full-scale parked turbine and the tunnel with
                        each blade material. Ranges live in envelopes.csv next to this script (one row per
                        region; add rows to try materials). No names = every row with show = 1; the axes
                        widen to fit every region.
                        The measured points ALWAYS use the envelope file's definitions (the row with points = 1:
                        c and EI at 75% span, blade length L), with or without --envelope, so the values and the
                        axis labels never change between the two. Only if envelopes.csv is missing are the Re and
                        Ca_e stored in master_runs.csv plotted (average chord, span b, B_e), with a warning.
    --envelope-file PATH  another envelope csv (default envelopes.csv next to this script)
                        Optional csv column "group" (tunnel or full) sorts the legend into sections; without it
                        the group comes from the label ("Tunnel ..." / "Full-scale ...").
    --colors {auto,csv} envelope colours: auto (default) = a fixed palette per group (cool colours for tunnel
                        rows, gold/green for full scale) handed out in csv row order, plus a dash pattern per
                        row, so a row keeps its colour whatever else is plotted; csv = the color column
    --title / --no-title  show or hide the panel titles (default: shown)
    --legend / --no-legend  show or hide the legend (default: shown)
    --axes-size W H     size of each plot box in inches (default 5.5 5.0). The box keeps exactly this size
                        whether or not the legend, title or colorbar is drawn: they are placed outside it and
                        the PNG is cropped to fit, so only the canvas around the box changes.
    --xlim MIN MAX      Re axis range, e.g. --xlim 1e4 1e7 (default: fit the points and envelopes)
    --ylim MIN MAX      Ca_e axis range, e.g. --ylim 1e-2 1e3 (log axes, so both values must be > 0)
    --black-points      one panel showing only WHERE runs were taken: every run is a black point, with no
                        vibration flag or metric colouring and no colorbar (overrides --flag / --panels; works
                        with --envelope, --circles, --no-legend, ...). Output: design_space_points[...].png
    --marker-size AREA  marker area in points^2 (default 150; area, so 75 = half the area, ~0.7x the width)
    --outline / --no-outline  white ring and thin dark outer ring around each marker (default), or plain
                        filled markers (the light grey "no peak" points are then fainter on the background)
    --circles           draw every run as a circle, even runs with a clipped angle (no square marker)
    --p90 {count,weighted}
                        count (default): plain percentile, every measured angle counts equally
                        weighted: each angle counts by the span of motor angle it represents
                        (taken from master_metrics.csv)
    --cbar {log,linear} colorbar scale for the variance-type metrics (default log; linear starts
                        at 0). The width panel is always linear.
    --separate-cbars    give max and p90 their own colorbars instead of one shared colorbar
    --full-only         plot only runs with a full sweep (coverage of at least 95% of 360 deg);
                        partial sweeps are left out of the figure and the table
    --sensor S1..S4     use one accelerometer instead of the worst of the four. The maximum and the
                        90th percentile (count) are recomputed from that sensor's per-angle values in
                        master_angles.csv, and the clipped (square) marker means THAT sensor clipped.
                        The weighted 90th percentile, excess and width panels need
                        master_metrics_S4.csv: run  angle_metrics.py master_angles.csv --sensor S4  first.
    --angles PATH       master_angles.csv (default: next to master_runs.csv)
    --metrics PATH      master_metrics.csv (default: next to master_runs.csv; master_metrics_S4.csv with --sensor S4)
    --labels / --no-labels   show the dataset names (e.g. 390/300); default: hidden
    --transparent / --no-transparent   PNG background: off-white (default, --no-transparent) or transparent.
                           The text and lines are dark, so a transparent PNG belongs on a light slide background
    --box / --no-box       frame all four sides of the plot (default: box)
    --fontsize N           base font size in points (default 10). Axis labels and ticks use it; titles, legends and
                           annotations scale in proportion, so 14 makes everything 1.4x larger
    --out DIR, --dpi N

Outputs (in --out, default <master_runs folder>/figures):
    design_space[_<panels>][_weighted][_S4][_fullonly][_linear].png
    design_space_table[_S4].csv    the numbers behind the plot

Encoding
    color  = the metric of each panel
    flag panels (--flag): filled orange = peak in that region, light grey = no peak, hollow dashed =
             region not measured (partial sweep), so neither True nor False
    shape  = square if at least one angle of that run had accelerometer clipping (the metric is
             then a LOWER BOUND), circle otherwise
    dashed ring (excess and width panels) = partial sweep, the metric is a LOWER BOUND
    repeats (same pressure/fan setting, v1, v2, ...) share one label

Requires: numpy pandas matplotlib
"""

import argparse
import sys
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.colors import LogNorm, Normalize                 # noqa: E402
from matplotlib.lines import Line2D                              # noqa: E402
from matplotlib.patches import Patch                             # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_angle_sweep import add_style_args, apply_style, frame, fs   # noqa: E402

INK = "#1a1a19"
MUTED = "#6b6b66"
SURFACE = "#fcfcfb"
GRID = "#e4e3df"
CMAP = plt.get_cmap("turbo")      # identical to MATLAB's turbo

VAR_LABEL = r"Normalized acceleration variance   $\mathrm{Var}(|a|)/a_c^2$"
METRICS = {
    "max": dict(col="nvar_max", kind="var", title="Maximum over angles", cbar=VAR_LABEL),
    "p90": dict(col="nvar_p90", kind="var", title="90th percentile over angles", cbar=VAR_LABEL),
    "excess": dict(col="excess_mean_full", kind="excess", title="Angle-averaged excess variance",
                   cbar="Excess normalized variance over baseline,\naveraged over 360°"),
    "width": dict(col="vibrating_width_deg", kind="width", title="Vibrating width",
                  cbar="Angle range with variance above threshold (deg)"),
}

NEEDED = ["run_name", "nominal_psi", "fan_setting", "version", "reynolds_number",
          "cauchy_edgewise", "nvar_max", "nvar_p90", "n_accel_clipped"]
FLAG_TRUE, FLAG_FALSE = "#d55e00", "#dcdbd6"     # peak (vermillion) vs no peak (light grey)
REGION_COL = re.compile(r"^(flag|max|angle|ratio)_(r-?\d+)$")
FROM_METRICS = ["excess_mean_full", "vibrating_width_deg", "nvar_p90_weighted", "full_sweep",
                "baseline", "baseline_reliable", "threshold"]

# --------------------------------------------------
# Operating envelopes (--envelope) are read from envelopes.csv (next to this script, or --envelope-file).
#   Re = rho U c / mu,   Ca_e = rho U^2 L^4 / (EI)      (c and EI at 75% span, L = blade length)
# One row per region. Columns:
#   name, label, color      short name for --envelope, legend text, matplotlib color
#   show                    1 = drawn by a bare --envelope, 0 = only when named
#   points                  1 on exactly one row: the measured points are recomputed with its c, L, EI
#   rho_min/max, U_min/max, mu_min/max, EI_min/max   ranges (equal min and max = a fixed value)
#   L, c                    blade length and 75%-span chord (m)
# The shaded region is the exact image of the rho x U x mu x EI box: on log-log axes it is the convex
# hull of the box corners (a line when only one quantity varies).
# --------------------------------------------------
ENVELOPE_FILE = Path(__file__).resolve().parent / "envelopes.csv"
# Optional csv column "group": tunnel or full (inferred from a label starting "Tunnel" / "Full-scale" if absent).
# Legend order, headings and (with --colors auto, the default) one colour family per group:
#   colours are taken from the group's fixed palette in csv row order: the 1st tunnel row is always the
#   1st tunnel colour, the 2nd the 2nd, ... (cycling if there are more rows than colours). A row keeps its
#   colour whichever other rows are shown; the legend also follows csv order.
# Within a group the outlines also cycle through dash patterns (EDGE_STYLES), again in csv order.
GROUPS = {"tunnel": dict(title="Wind tunnel (model blade)",
                         palette=["#17becf", "#1f78b4", "#7b4fbf", "#08306b", "#c994c7", "#4292c6"]),
          "full": dict(title="Full scale, parked",
                       palette=["#bfa600", "#7a9a01", "#1b9e77", "#00443a", "#66c2a4", "#8c6d1f"]),
          "other": dict(title="Other", palette=["#7f7f7f", "#252525", "#bdbdbd"])}
EDGE_STYLES = ["-", "--", "-.", ":", (0, (5, 1.5, 1, 1.5, 1, 1.5))]
CLIP_MARKER = "s"       # marker of runs with a clipped angle; --circles makes it "o"
SHOW_TITLE = True       # --no-title hides the panel titles
MARKER_SIZE = 150.0     # --marker-size: scatter marker area in points^2
OUTLINE = True          # --no-outline: plain filled markers, no white ring and dark outer ring
XLIM = YLIM = None      # --xlim / --ylim (MIN MAX) override the automatic axis ranges
# Re / Ca_e definitions used for the points and the axis labels. "env" (whenever the envelope file can be read):
# the points=1 row's c, L and EI, the same as the shaded envelopes, with or without --envelope.
# "extract": the values in master_runs.csv (only if the envelope file is missing).
DEFS = "env"
AXIS_LABELS = {"env": (r"$Re=\rho U c_{75}/\mu$", r"$Ca_e=\rho U^2 L^4/(EI)_{75}$"),
               "extract": (r"$Re=\rho U \bar{c}/\mu$", r"$Ca_e=\rho U^2 b^4/B_e$")}
ENVELOPES = {}          # filled by load_envelopes()
POINT_ENVELOPE = None   # name of the row with points = 1
# Chord that extract_run_summary.py used for reynolds_number (its DEFAULTS chord_avg_m). Viscosity is not
# stored in master_runs.csv, so Re is rescaled: Re_new = Re_old * c / EXTRACT_CHORD_M.
EXTRACT_CHORD_M = 0.0138


# --------------------------------------------------
# Data
# --------------------------------------------------

def load(path):
    df = pd.read_csv(path)
    missing = [c for c in NEEDED if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} is missing columns: {missing}")
    df = df.dropna(subset=["reynolds_number", "cauchy_edgewise", "nvar_max"]).copy()
    df["clipped"] = df["n_accel_clipped"].fillna(0) > 0
    # one label per test condition (pressure/fan setting); repeats are listed together
    df["cond"] = df["nominal_psi"].astype(int).astype(str) + "/" + \
        df["fan_setting"].astype(int).astype(str)
    return df


def sensor_id(text):
    m = re.fullmatch(r"[sS]?([1-4])", str(text).strip())
    if not m:
        raise SystemExit(f"--sensor {text!r}: use S1 to S4")
    return int(m[1])


def apply_sensor(df, angles_path, sid):
    """Replace the all-sensor maximum / 90th percentile / clip count with those of one accelerometer."""
    a = pd.read_csv(angles_path)
    col = f"nvar_s{sid}"
    if not {"run_name", "motor_angle_deg", col} <= set(a.columns):
        raise SystemExit(f"{angles_path} needs run_name, motor_angle_deg and {col}")
    rows = []
    for run, g in a.dropna(subset=["motor_angle_deg", col]).groupby("run_name"):
        v = g[col].to_numpy(float)
        comp = g["accel_clip_components"] if "accel_clip_components" in g.columns else []
        rows.append(dict(
            run_name=run, nvar_max=float(v.max()),
            nvar_max_angle_deg=float(g["motor_angle_deg"].to_numpy(float)[int(np.argmax(v))]),
            nvar_p90=float(np.quantile(v, 0.9)),
            n_accel_clipped=int(sum(sid in {int(x) for x in re.findall(r"s(\d)_", c)}
                                    for c in comp if isinstance(c, str)))))
    s = pd.DataFrame(rows)
    df = df.drop(columns=[c for c in ("nvar_max", "nvar_max_angle_deg", "nvar_p90", "n_accel_clipped",
                                      "nvar_max_unclipped") if c in df.columns]).merge(s, on="run_name", how="left")
    df = df.dropna(subset=["nvar_max"]).copy()
    df["clipped"] = df["n_accel_clipped"].fillna(0) > 0
    return df


def merge_metrics(df, path):
    m = pd.read_csv(path)
    keep = ["run_name"] + [c for c in FROM_METRICS if c in m.columns]
    keep += [c for c in m.columns if REGION_COL.match(c) or c in ("regions", "n_peak_regions")]
    return df.merge(m[keep], on="run_name", how="left")


def as_flag(series):
    """True / False / <NA> (region not measured) from the csv column, whatever dtype it was read as."""
    return series.map({True: True, False: False, "True": True, "False": False}).astype("boolean")


def region_names(df):
    return [c[len("flag_"):] for c in df.columns if c.startswith("flag_") and REGION_COL.match(c)]


def pick_regions(df, wanted, mpath):
    have = region_names(df)
    if not have:
        raise SystemExit(f"{mpath} has no flag_<region> columns; rerun angle_metrics.py (region flags version)")
    if [w.lower() for w in wanted] == ["all"]:
        return have
    out = []
    for w in wanted:
        name = w if w.startswith("r") else f"r{w}"
        if name not in have:
            raise SystemExit(f"region {w!r}: no such region; {mpath} has {have}")
        out.append(name)
    return out


def region_window(df, name):
    """(lo, hi) of a region from the 'regions' column written by angle_metrics.py, or None."""
    if "regions" not in df.columns:
        return None
    for txt in df["regions"].dropna().unique():
        for part in str(txt).split(";"):
            if part.startswith(name + "="):
                lo, hi = part.split("=")[1].split(":")
                return float(lo), float(hi)
    return None


def any_flag(df, regions):
    """True if any region is True; False if every region was measured and is False; <NA> otherwise."""
    f = pd.concat([df[f"flag_{r}"] for r in regions], axis=1)
    out = pd.Series(pd.NA, index=df.index, dtype="boolean")
    out[f.eq(False).all(axis=1)] = False
    out[f.eq(True).any(axis=1)] = True
    return out


def load_envelopes(path):
    """Fill ENVELOPES / POINT_ENVELOPE from the csv; returns the names with show = 1."""
    global POINT_ENVELOPE
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"envelope file {path} not found (pass --envelope-file)")
    t = pd.read_csv(path, skipinitialspace=True).dropna(how="all")
    need = ["name", "label", "color", "rho_min", "rho_max", "U_min", "U_max", "mu_min", "mu_max",
            "EI_min", "EI_max", "L", "c"]
    miss = [c for c in need if c not in t.columns]
    if miss:
        raise SystemExit(f"{path} is missing columns: {miss}")
    ENVELOPES.clear()
    shown, point_rows = [], []
    for _, r in t.iterrows():
        name = str(r["name"]).strip()
        try:
            g = str(r["group"]).strip().lower() if "group" in t.columns and pd.notna(r["group"]) else ""
            lab = str(r["label"])
            if g not in GROUPS:
                g = ("full" if re.match(r"(?i)full[- ]?scale", lab) else
                     "tunnel" if re.match(r"(?i)tunnel", lab) else "other")
            e = dict(label=lab, group=g, color=str(r["color"]).strip(), color_csv=str(r["color"]).strip(),
                     L=float(r["L"]), c=float(r["c"]),
                     **{q: (float(r[f"{q}_min"]), float(r[f"{q}_max"])) for q in ("rho", "U", "mu", "EI")})
        except ValueError as err:
            raise SystemExit(f"{path}, row {name!r}: {err}")
        vals = [e["L"], e["c"], *e["rho"], *e["U"], *e["mu"], *e["EI"]]
        if not all(np.isfinite(v) and v > 0 for v in vals):
            raise SystemExit(f"{path}, row {name!r}: every number must be positive")
        ENVELOPES[name] = e
        if int(r.get("show", 1) if pd.notna(r.get("show", 1)) else 1):
            shown.append(name)
        if pd.notna(r.get("points", 0)) and int(r.get("points", 0)):
            point_rows.append(name)
    if len(point_rows) != 1:
        raise SystemExit(f"{path}: set points = 1 on exactly one row (the tested blade); got {point_rows or 'none'}")
    POINT_ENVELOPE = point_rows[0]
    return shown


def rescale_points(df, key):
    """Recompute Re and Ca_e of the measured points with an envelope's c, L and EI."""
    e = ENVELOPES[key]
    ei = float(np.sqrt(e["EI"][0] * e["EI"][1]))
    df["reynolds_number"] = df["reynolds_number"] * e["c"] / EXTRACT_CHORD_M
    df["cauchy_edgewise"] = df["density_kg_m3"] * df["velocity_m_s"] ** 2 * e["L"] ** 4 / ei
    print(f"Points recomputed with the '{key}' definitions (c = {e['c']:g} m, L = {e['L']:g} m, "
          f"EI = {ei:g} N m^2; Re rescaled from the extracted chord {EXTRACT_CHORD_M:g} m)")
    return df


def envelope_logpoints(e):
    """(log Re, log Ca) of every corner of the rho x U x mu x EI box."""
    pts = []
    for rho in e["rho"]:
        for U in e["U"]:
            for mu in e["mu"]:
                for EI in e["EI"]:
                    pts.append((np.log10(rho * U * e["c"] / mu), np.log10(rho * U ** 2 * e["L"] ** 4 / EI)))
    return np.unique(np.round(np.array(pts), 12), axis=0)


def hull(p):
    """Convex hull (monotone chain), counter-clockwise."""
    p = sorted(map(tuple, p))
    if len(p) < 3:
        return np.array(p)

    def half(pts):
        h = []
        for q in pts:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (q[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(q)
        return h
    lo, up = half(p), half(p[::-1])
    return np.array(lo[:-1] + up[:-1])


def draw_envelopes(ax, keys):
    for k in keys:
        e = ENVELOPES[k]
        h = hull(envelope_logpoints(e))
        area = 0.0 if len(h) < 3 else 0.5 * abs(np.dot(h[:, 0], np.roll(h[:, 1], 1))
                                                 - np.dot(h[:, 1], np.roll(h[:, 0], 1)))
        if area < 1e-6:                            # only one quantity varies: the region is a line
            pts = envelope_logpoints(e)
            d = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
            i, j = np.unravel_index(np.argmax(d), d.shape)
            seg = 10 ** pts[[i, j]]
            ax.plot(seg[:, 0], seg[:, 1], color=e["color"], lw=9, alpha=0.35, solid_capstyle="round", zorder=1)
            ax.plot(seg[:, 0], seg[:, 1], color=e["color"], lw=1.6, ls=e.get("ls", "-"), zorder=1)
        else:
            xy = 10 ** h
            ax.fill(xy[:, 0], xy[:, 1], facecolor=e["color"], alpha=0.22, edgecolor="none", zorder=1)
            ax.fill(xy[:, 0], xy[:, 1], facecolor="none", edgecolor=e["color"], lw=1.6, ls=e.get("ls", "-"),
                    zorder=1)


def group_order(keys):
    """Envelope names grouped (tunnel, full, other), in csv row order within each group."""
    out = [(g, [k for k in ENVELOPES if k in keys and ENVELOPES[k]["group"] == g]) for g in GROUPS]
    return [(g, ks) for g, ks in out if ks]


def assign_colors(mode):
    """--colors auto: the group's palette by csv row position within the group (all rows of the file, shown
    or not, so a row's colour never depends on which others are plotted); csv: the file's colors."""
    for g, ks in group_order(list(ENVELOPES)):
        pal = GROUPS[g]["palette"]
        for i, k in enumerate(ks):
            ENVELOPES[k]["color"] = pal[i % len(pal)] if mode == "auto" else ENVELOPES[k]["color_csv"]
            ENVELOPES[k]["ls"] = EDGE_STYLES[i % len(EDGE_STYLES)]


def short_label(e):
    """Drop the group word from the label, since the legend heading already says it."""
    lab = e["label"]
    if e["group"] == "tunnel":
        lab = re.sub(r"(?i)^tunnel[,:]?\s*", "", lab)
    elif e["group"] == "full":
        lab = re.sub(r"(?i),?\s*parked\s*$", "", re.sub(r"(?i)^full[- ]?scale[,:]?\s*", "", lab))
    return lab[:1].upper() + lab[1:] if lab else e["label"]


def heading(text):
    return Line2D([], [], ls="", marker="", label=text)


def legend_with_groups(ax, point_handles, keys, **kw):
    """Legend in sections: measured runs, then each envelope group under a bold heading."""
    handles, heads = [heading("Measured runs")] + list(point_handles), ["Measured runs"]
    for g, ks in group_order(keys):
        handles += [heading(" "), heading(GROUPS[g]["title"])]
        heads.append(GROUPS[g]["title"])
        handles += [Patch(facecolor=matplotlib.colors.to_rgba(ENVELOPES[k]["color"], 0.3),
                          edgecolor=ENVELOPES[k]["color"], linewidth=1.6, linestyle=ENVELOPES[k].get("ls", "-"),
                          label=short_label(ENVELOPES[k])) for k in ks]
    if not keys:
        handles, heads = list(point_handles), []
    leg = ax.legend(handles=handles, **kw)
    for txt in leg.get_texts():
        if txt.get_text() in heads:
            txt.set_fontweight("bold")
    return leg


def condition_labels(df):
    out = []
    for cond, g in df.groupby("cond", sort=False):
        vers = sorted(g["version"].astype(int))
        if len(vers) == 1:
            tag = ""
        elif vers == list(range(vers[0], vers[-1] + 1)):
            tag = f" (v{vers[0]}–v{vers[-1]})"
        else:
            tag = " (v" + ",v".join(map(str, vers)) + ")"
        out.append((np.exp(np.log(g["reynolds_number"]).mean()),
                    np.exp(np.log(g["cauchy_edgewise"]).mean()), cond + tag))
    return out


# --------------------------------------------------
# Drawing
# --------------------------------------------------

def dot(ax, d, marker, z, **kw):
    """One set of run markers: filled, plus (unless --no-outline) a white ring and a thin dark outer ring
    that keep pale colours visible. kw is facecolor=... or c=..., cmap=..., norm=..."""
    x, y = d["reynolds_number"], d["cauchy_edgewise"]
    if OUTLINE:
        ax.scatter(x, y, marker=marker, s=MARKER_SIZE, edgecolor=SURFACE, linewidth=1.6, zorder=z, **kw)
        ax.scatter(x, y, facecolor="none", marker=marker, s=MARKER_SIZE * 1.37, edgecolor=INK, linewidth=0.7,
                   zorder=2)
    else:
        ax.scatter(x, y, marker=marker, s=MARKER_SIZE, edgecolor="none", linewidth=0, zorder=z, **kw)


def legend_ms():
    """Legend marker size (points) matching MARKER_SIZE (area, points^2); 9 at the default 150."""
    return 9.0 * np.sqrt(MARKER_SIZE / 150.0)


def draw_plain(ax, df, size=150):
    """--black-points: every run as a plain black marker, no vibration information."""
    for clipped, marker in ((False, "o"), (True, CLIP_MARKER)):
        d = df[df["clipped"] == clipped]
        if len(d):
            dot(ax, d, marker, 4, facecolor=INK)


def draw_flags(ax, df, col, size=150):
    """Categorical markers: peak (orange), no peak (grey), region not measured (hollow, dashed)."""
    if col == "flag_tested":
        draw_plain(ax, df, size)
        return
    f = df[col]
    for clipped, marker in ((False, "o"), (True, CLIP_MARKER)):
        sel = (df["clipped"] == clipped).to_numpy()
        for mask, fc in ((f.eq(False), FLAG_FALSE), (f.eq(True), FLAG_TRUE)):      # peak drawn on top
            d = df[sel & mask.fillna(False).to_numpy(bool)]
            if len(d):
                dot(ax, d, marker, 3 if fc == FLAG_FALSE else 4, facecolor=fc)
        d = df[sel & f.isna().to_numpy(bool)]
        if len(d):
            ax.scatter(d["reynolds_number"], d["cauchy_edgewise"], facecolor="none", marker=marker, s=MARKER_SIZE * 1.2,
                       edgecolor=MUTED, linewidth=1.2, linestyle=(0, (2.5, 2)), zorder=3)


def draw(ax, df, metric, title, norm, labels=True, ylabel=True, partial_ring=False, flag=False,
         envelopes=()):
    if envelopes:
        draw_envelopes(ax, envelopes)
    if flag:
        draw_flags(ax, df, metric)
    for clipped, marker, size in (() if flag else ((False, "o", 150), (True, CLIP_MARKER, 150))):
        d = df[(df["clipped"] == clipped)].dropna(subset=[metric])
        if len(d):
            dot(ax, d, marker, 3, c=d[metric], cmap=CMAP, norm=norm)
    if partial_ring and "full_sweep" in df.columns:
        d = df[df["full_sweep"] == False].dropna(subset=[metric])          # noqa: E712
        if len(d):
            ax.scatter(d["reynolds_number"], d["cauchy_edgewise"], facecolor="none", marker="o",
                       s=MARKER_SIZE * 2.8, edgecolor=MUTED, linewidth=1.0, linestyle=(0, (2.5, 2)), zorder=2)
    ax._label_specs = condition_labels(df) if labels else []
    ax._points = df[["reynolds_number", "cauchy_edgewise"]].to_numpy()
    ax.set_xscale("log")
    ax.set_yscale("log")
    if envelopes:
        lp = np.vstack([np.log10(ax._points)] + [envelope_logpoints(ENVELOPES[k]) for k in envelopes])
        ax.set_xlim(10 ** lp[:, 0].min() / 1.6, 10 ** lp[:, 0].max() * 1.9)
        ax.set_ylim(10 ** lp[:, 1].min() / 1.8, 10 ** lp[:, 1].max() * 2.5)
    else:
        ax.set_xlim(df["reynolds_number"].min() / 1.25, df["reynolds_number"].max() * 1.9)
        ax.set_ylim(df["cauchy_edgewise"].min() / 1.5, df["cauchy_edgewise"].max() * 1.7)
    xl, yl = AXIS_LABELS[DEFS]
    ax.set_xlabel(xl, color=INK)
    if ylabel:
        ax.set_ylabel(yl, color=INK)
    if XLIM:
        ax.set_xlim(*XLIM)
    lo, hi = ax.get_xlim()
    if hi / lo < 100:                           # under two decades: label 1-2-(3-)5 steps, not just decades
        steps = (1, 2, 3, 5) if hi / lo < 10 else (1, 2, 5)
        ticks = [m * 10 ** e for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
                 for m in steps if lo <= m * 10 ** e <= hi]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:,.0f}" for t in ticks])
    if YLIM:
        ax.set_ylim(*YLIM)
    ax.minorticks_off()
    ax.tick_params(labelleft=True)
    if SHOW_TITLE:
        ax.set_title(title, loc="left", fontsize=fs(11), color=INK)
    ax.set_facecolor(SURFACE)
    ax.grid(True, which="major", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    frame(ax)
    ax.tick_params(colors=MUTED, which="both")


CANDIDATES = [(10, 6, "left", "bottom"), (10, -6, "left", "top"), (-10, 6, "right", "bottom"),
              (-10, -6, "right", "top"), (0, 14, "center", "bottom"), (0, -14, "center", "top"),
              (22, 0, "left", "center"), (-22, 0, "right", "center"),
              (20, 16, "left", "bottom"), (-20, 16, "right", "bottom"),
              (20, -16, "left", "top"), (-20, -16, "right", "top")]


def place_labels(fig, ax):
    """Put each label at the first candidate offset that hits no other label or marker."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pts = ax.transData.transform(ax._points)
    axbox = ax.get_window_extent(renderer)
    placed = []

    def hits(bb):
        if any(bb.expanded(1.05, 1.2).overlaps(o) for o in placed):
            return True
        for px, py in pts:                       # keep clear of every marker (~12 px radius)
            dx = max(bb.x0 - px, 0, px - bb.x1)
            dy = max(bb.y0 - py, 0, py - bb.y1)
            if dx * dx + dy * dy < 13 ** 2:
                return True
        return not (axbox.x0 <= bb.x0 and bb.x1 <= axbox.x1 and axbox.y0 <= bb.y0 and bb.y1 <= axbox.y1)

    for x, y, text in ax._label_specs:
        best = None
        for dx, dy, ha, va in CANDIDATES:
            t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha,
                            va=va, fontsize=fs(8), color=INK, zorder=4)
            bb = t.get_window_extent(renderer)
            if not hits(bb):
                best = bb
                break
            t.remove()
        if best is None:                          # nothing free: fall back to the first candidate
            dx, dy, ha, va = CANDIDATES[0]
            t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha,
                            va=va, fontsize=fs(8), color=INK, zorder=4)
            best = t.get_window_extent(renderer)
        placed.append(best)


def fixed_axes(n, args, cbar_after=()):
    """Figure whose plot boxes are exactly --axes-size inches, whatever else is drawn.

    Panels sit side by side; a colorbar follows panel i if i is in cbar_after. Titles, legends and
    labels go outside the boxes and the PNG is saved with bbox_inches="tight", so the canvas grows
    to fit them but the plot area never changes. Returns (fig, axes, {i: colorbar_axes}, legend_anchor)
    where legend_anchor is the figure-fraction point just right of everything, at the top of the boxes."""
    W, H = args.axes_size
    sc = fs(1.0)
    left, bottom, top = 1.0 * sc, 0.8 * sc, 0.9 * sc
    gap, cb_pad, cb_w, cb_lab = 0.85 * sc, 0.15, 0.2, 1.75 * sc
    xs, cxs, x = [], {}, left
    for i in range(n):
        xs.append(x)
        x += W
        if i in cbar_after:
            cxs[i] = x + cb_pad
            x += cb_pad + cb_w + cb_lab
        elif i < n - 1:
            x += gap
    fig_w, fig_h = x + 0.2, bottom + H + top
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=SURFACE)
    axes = []
    for x0 in xs:
        axes.append(fig.add_axes([x0 / fig_w, bottom / fig_h, W / fig_w, H / fig_h],
                                 sharex=axes[0] if axes else None, sharey=axes[0] if axes else None))
    caxes = {i: fig.add_axes([cx / fig_w, (bottom + 0.075 * H) / fig_h, cb_w / fig_w, 0.85 * H / fig_h])
             for i, cx in cxs.items()}
    anchor = ((x + 0.15) / fig_w, (bottom + H) / fig_h)
    return fig, axes, caxes, anchor


def save_fixed(fig, png, args):
    fig.savefig(png, dpi=args.dpi, facecolor="none" if args.transparent else SURFACE, transparent=args.transparent,
                bbox_inches="tight", pad_inches=0.12)


def flag_figure(df, regions, sid, args, out, combined=(), envelopes=()):
    """One design-space panel per region, points colored by that region's peak flag (no colorbar).
    regions == ["any"] with combined = the source regions draws one panel of the any-region flag."""
    n = len(regions)
    fig, axes, _, anchor = fixed_axes(n, args)
    for i, (ax, r) in enumerate(zip(axes, regions)):
        if r == "tested":
            draw(ax, df, "flag_tested", "Tested conditions" + f"\n{len(df)} runs", None,
                 labels=(not args.no_labels and i == 0), ylabel=(i == 0), flag=True, envelopes=envelopes)
            continue
        f = df[f"flag_{r}"]
        nt, nf, nu = int(f.eq(True).sum()), int(f.eq(False).sum()), int(f.isna().sum())
        if r == "any":
            wins = [region_window(df, c) for c in combined]
            head = "Peak in any region (" + ", ".join(
                f"{w[0]:g}–{w[1]:g}°" if w else c for w, c in zip(wins, combined)) + " motor angle)"
            unmeasured = "not all regions measured, none flagged"
        else:
            w = region_window(df, r)
            head = f"Peak in {w[0]:g}–{w[1]:g}° motor angle" if w else f"Peak region {r}"
            unmeasured = "not measured"
        title = head + (f" (S{sid})" if sid else "") \
            + f"\n{nt} of {nt + nf} measured runs flagged" + (f", {nu} {unmeasured}" if nu else "")
        draw(ax, df, f"flag_{r}", title, None, labels=(not args.no_labels and i == 0), ylabel=(i == 0), flag=True,
             envelopes=envelopes)
    if regions == ["tested"]:
        handles = [Line2D([], [], marker="o", ls="", ms=legend_ms(), mfc=INK, mec=INK if OUTLINE else "none", mew=0.7, label="tested condition")]
    else:
        handles = [
            Line2D([], [], marker="o", ls="", ms=legend_ms(), mfc=FLAG_TRUE, mec=INK if OUTLINE else "none", mew=0.7,
                   label="peak in at least one region" if combined else "peak"),
            Line2D([], [], marker="o", ls="", ms=legend_ms(), mfc=FLAG_FALSE, mec=INK if OUTLINE else "none", mew=0.7,
                   label="no peak in any region" if combined else "no peak"),
        ]
    if regions != ["tested"] and any(df[f"flag_{r}"].isna().any() for r in regions):
        handles.append(Line2D([], [], marker="o", ls="", ms=legend_ms(), mfc="none", mec=MUTED, mew=1.2,
                              label="region(s) not measured, no peak in the rest" if combined
                              else "region not measured"))
    if df["clipped"].any() and CLIP_MARKER != "o":
        handles.append(Line2D([], [], marker="s", ls="", ms=legend_ms(), mfc="#bdbdb8", mec=INK if OUTLINE else "none", mew=0.7,
                              label=f"square: ≥1 angle with {'S%d ' % sid if sid else ''}clipped (variance is a lower bound)"))
    leg_kw = dict(frameon=False, fontsize=fs(8.5), labelcolor=INK)
    if not args.legend:
        pass
    elif envelopes:
        legend_with_groups(axes[-1], handles, envelopes, loc="upper left", bbox_to_anchor=anchor,
                           bbox_transform=fig.transFigure, borderaxespad=0.0, **leg_kw)
    else:
        axes[0].legend(handles=handles, loc="upper left", **leg_kw)
    if not args.no_labels:
        place_labels(fig, axes[0])
    name = ("design_space_points" if regions == ["tested"] else "design_space_flag_" + "_".join(regions)) + \
        (f"_S{sid}" if sid else "") + \
        ("_fullonly" if args.full_only else "") + ("_env" if envelopes else "")
    png = out / f"{name}.png"
    save_fixed(fig, png, args)
    plt.close(fig)
    if regions == ["tested"]:
        print(f"Wrote {png}")
        return

    src = list(combined) or regions
    cols = ["run_name", "reynolds_number", "cauchy_edgewise"] + (["flag_any"] if combined else []) + \
        [f"{kind}_{r}" for r in src for kind in ("flag", "ratio", "max", "angle")] + \
        ["n_peak_regions", "baseline", "full_sweep", "n_accel_clipped"]
    table = df.sort_values(["reynolds_number", "cauchy_edgewise"])[[c for c in cols if c in df.columns]]
    tpath = out / ("design_space_flag_table" + ("_any" if combined else "") + (f"_S{sid}" if sid else "")
                   + ("_env" if envelopes else "") + ".csv")
    table.to_csv(tpath, index=False)
    show = ["run_name"] + (["flag_any"] if combined else []) + [f"flag_{r}" for r in src] + \
        [f"ratio_{r}" for r in src]
    print(table[[c for c in show if c in table.columns]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"\nWrote {png}\n      {tpath}")


def make_norm(values, kind, scale):
    v = pd.concat(values).dropna()
    if kind == "width" or scale == "linear":
        return Normalize(vmin=0.0, vmax=float(v.max()))
    return LogNorm(vmin=float(v[v > 0].min()), vmax=float(v.max()))


# --------------------------------------------------
# CLI
# --------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("master_runs", help="path to master_runs.csv")
    ap.add_argument("--sensor", help="plot one accelerometer (S1..S4) instead of the worst of the four")
    ap.add_argument("--angles", help="path to master_angles.csv (default: next to master_runs.csv)")
    ap.add_argument("--metrics", help="path to master_metrics.csv (default: next to master_runs.csv)")
    ap.add_argument("--out", help="output folder (default: <master_runs folder>/figures)")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--panels", default="max,p90",
                    help="comma-separated: max, p90, excess, width (default max,p90)")
    ap.add_argument("--flag", nargs="+", metavar="REGION",
                    help="plot the peak flag of these regions (e.g. 170 or r170; 'all') instead of the metric "
                         "panels; 'any' = one panel, colored if any region (all, or the ones listed after it) peaks")
    ap.add_argument("--envelope", nargs="*", metavar="NAME",
                    help="shade operating envelopes from the envelope file; no names = every row with show = 1")
    ap.add_argument("--colors", choices=["auto", "csv"], default="auto",
                    help="envelope colours: auto = blue family for tunnel rows, green for full scale (default); "
                         "csv = the color column of the envelope file")
    ap.add_argument("--xlim", nargs=2, type=float, metavar=("MIN", "MAX"),
                    help="Reynolds-number axis range, e.g. --xlim 1e4 1e7 (default: automatic)")
    ap.add_argument("--ylim", nargs=2, type=float, metavar=("MIN", "MAX"),
                    help="Cauchy-number axis range, e.g. --ylim 1e-2 1e3 (default: automatic)")
    ap.add_argument("--axes-size", nargs=2, type=float, default=[5.5, 5.0], metavar=("W", "H"),
                    help="size of each plot box in inches (default 5.5 5.0); fixed whatever legend, "
                         "title or colorbar is drawn, so figures stay comparable")
    ap.add_argument("--legend", action=argparse.BooleanOptionalAction, default=True,
                    help="draw the legend (default) or --no-legend")
    ap.add_argument("--title", action=argparse.BooleanOptionalAction, default=True,
                    help="panel titles (default on); --no-title hides them")
    ap.add_argument("--black-points", action="store_true",
                    help="one panel with every run as a plain black point (no vibration colouring, no colorbar); "
                         "overrides --flag and --panels")
    ap.add_argument("--marker-size", type=float, default=150.0, metavar="AREA",
                    help="marker area in points^2 (default 150; e.g. 60 for smaller points)")
    ap.add_argument("--outline", action=argparse.BooleanOptionalAction, default=True,
                    help="white ring + dark outer ring around each marker (default); --no-outline = plain filled")
    ap.add_argument("--circles", action="store_true",
                    help="draw every run as a circle (no square marker for runs with a clipped angle)")
    ap.add_argument("--envelope-file", default=str(ENVELOPE_FILE),
                    help="csv of envelopes (default: envelopes.csv next to this script)")
    ap.add_argument("--p90", choices=["count", "weighted"], default="count")
    ap.add_argument("--cbar", choices=["log", "linear"], default="log")
    ap.add_argument("--separate-cbars", action="store_true")
    ap.add_argument("--full-only", action="store_true", help="plot only full-sweep runs")
    ap.add_argument("--labels", action=argparse.BooleanOptionalAction, default=False,
                    help="show dataset names (e.g. 390/300); default off")
    add_style_args(ap)
    ap.set_defaults(transparent=False)          # this script: opaque background unless --transparent
    args = ap.parse_args()
    args.no_labels = not args.labels
    global CLIP_MARKER, SHOW_TITLE, MARKER_SIZE, OUTLINE
    SHOW_TITLE = args.title
    if args.marker_size <= 0:
        raise SystemExit("--marker-size must be > 0")
    MARKER_SIZE, OUTLINE = args.marker_size, args.outline
    global XLIM, YLIM
    for name, lim in (("--xlim", args.xlim), ("--ylim", args.ylim)):
        if lim and not (0 < lim[0] < lim[1]):
            raise SystemExit(f"{name} needs 0 < MIN < MAX on the log axis, got {lim[0]:g} {lim[1]:g}")
    XLIM, YLIM = args.xlim, args.ylim
    if args.circles:
        CLIP_MARKER = "o"
    apply_style(args)

    panels = ["max", "p90"] if args.panels == "both" else [p.strip() for p in args.panels.split(",") if p.strip()]
    bad = [p for p in panels if p not in METRICS]
    if args.flag:
        panels, bad = [], []
    if bad or (not panels and not args.flag):
        raise SystemExit(f"--panels must be a comma-separated list of {list(METRICS)}; got {args.panels!r}")

    src = Path(args.master_runs)
    out = Path(args.out) if args.out else src.parent / "figures"
    out.mkdir(parents=True, exist_ok=True)
    df = load(src)

    sid = sensor_id(args.sensor) if args.sensor and args.sensor.lower() != "all" else None
    if sid:
        apath = Path(args.angles) if args.angles else src.parent / "master_angles.csv"
        if not apath.exists():
            raise SystemExit(f"--sensor needs {apath} (or pass --angles)")
        df = apply_sensor(df, apath, sid)

    # metrics that depend on the chosen sensor (weighted p90, excess, width) vs the sweep coverage only
    needs_sensor_metrics = (args.p90 == "weighted" and "p90" in panels
                            or any(p in ("excess", "width") for p in panels) or bool(args.flag))
    needs_metrics = needs_sensor_metrics or args.full_only
    mname = f"master_metrics_S{sid}.csv" if sid else "master_metrics.csv"
    mpath = Path(args.metrics) if args.metrics else src.parent / mname
    if needs_metrics:
        if not mpath.exists() and sid and args.full_only and not needs_sensor_metrics \
                and (src.parent / "master_metrics.csv").exists():
            mpath = src.parent / "master_metrics.csv"      # coverage does not depend on the sensor
        if not mpath.exists():
            hint = f"python angle_metrics.py {src.parent / 'master_angles.csv'}" + (f" --sensor S{sid}" if sid else "")
            raise SystemExit(f"{mpath} not found; run:  {hint}  (or pass --metrics)")
        df = merge_metrics(df, mpath)

    # The points always use the envelope file's definitions (points=1 row), so the axis labels and the
    # values are the same with and without --envelope.
    global DEFS
    envelopes = []
    have_rho_u = {"density_kg_m3", "velocity_m_s"} <= set(df.columns)
    if Path(args.envelope_file).exists() and have_rho_u:
        shown = load_envelopes(args.envelope_file)
        assign_colors(args.colors)
        df = rescale_points(df, POINT_ENVELOPE)
        DEFS = "env"
    else:
        if args.envelope is not None:
            raise SystemExit(f"--envelope needs {args.envelope_file} and density_kg_m3, velocity_m_s in {src}")
        print(f"WARNING: {'no ' + args.envelope_file if have_rho_u else 'no density/velocity in ' + str(src)}; "
              "plotting the Re and Ca_e stored in master_runs.csv (average chord, span b, B_e)")
        DEFS = "extract"
    if args.envelope is not None:
        envelopes = list(args.envelope) or shown
        bad_env = [e for e in envelopes if e not in ENVELOPES]
        if bad_env:
            raise SystemExit(f"--envelope {bad_env}: not in {args.envelope_file} {list(ENVELOPES)}")

    regions, combined = [], []
    if args.flag:
        want = list(args.flag)
        is_any = want[0].lower() == "any"
        regions = pick_regions(df, want[1:] or ["all"], mpath) if is_any else pick_regions(df, want, mpath)
        for r in regions:
            df[f"flag_{r}"] = as_flag(df[f"flag_{r}"])
        if is_any:
            combined, regions = regions, ["any"]
            df["flag_any"] = any_flag(df, combined)

    if args.full_only:
        keep = df["full_sweep"] == True                                              # noqa: E712
        dropped = df.loc[~keep, "run_name"].tolist()
        df = df[keep].copy()
        print(f"--full-only: plotting {len(df)} runs; left out {len(dropped)} partial or unmatched: "
              + (", ".join(dropped) if dropped else "none"))
        if df.empty:
            raise SystemExit("no full-sweep runs to plot")

    df["nvar_p90_count"] = df["nvar_p90"]
    titles = {p: METRICS[p]["title"] + (f" (S{sid})" if sid else "") for p in panels}
    if args.p90 == "weighted" and "p90" in panels:
        if "nvar_p90_weighted" not in df.columns:
            raise SystemExit(f"{mpath} has no nvar_p90_weighted column")
        df["nvar_p90"] = df["nvar_p90_weighted"]
        titles["p90"] = titles["p90"].replace(" (S", " (weighted by angular span, S", 1) if sid \
            else titles["p90"] + " (weighted by angular span)"
    if (any(p in ("excess", "width") for p in panels) or regions) and "baseline_reliable" in df.columns:
        unrel = df.loc[df["baseline_reliable"] == False, "run_name"].tolist()        # noqa: E712
        if unrel:
            print("WARNING: these runs have an unreliable own-median baseline (partial sweep); "
                  "excess/width/flags are not trustworthy until you pass --baseline-file to angle_metrics.py:\n  "
                  + "\n  ".join(unrel))
    if "width" in panels and {"threshold", "baseline"} <= set(df.columns):
        k = (df["threshold"] / df["baseline"]).median()
        titles["width"] = f"Vibrating width (variance > {k:g} × baseline)" + (f" (S{sid})" if sid else "")

    if args.black_points:
        flag_figure(df, ["tested"], sid, args, out, envelopes=envelopes)
        return
    if regions:
        flag_figure(df, regions, sid, args, out, combined=combined, envelopes=envelopes)
        return

    # panels of the same kind (max/p90) share one norm and colorbar unless --separate-cbars
    groups = {}
    for p in panels:
        key = p if (args.separate_cbars or METRICS[p]["kind"] != "var") else "var"
        groups.setdefault(key, []).append(p)
    norms = {key: make_norm([df[METRICS[p]["col"]] for p in ps], METRICS[ps[0]]["kind"], args.cbar)
             for key, ps in groups.items()}
    norm_of = {p: norms[key] for key, ps in groups.items() for p in ps}

    n = len(panels)
    last_of = {key: max(panels.index(p) for p in ps) for key, ps in groups.items()}
    fig, axes, caxes, anchor = fixed_axes(n, args, cbar_after=set(last_of.values()))
    for i, (ax, p) in enumerate(zip(axes, panels)):
        draw(ax, df, METRICS[p]["col"], titles[p], norm_of[p], labels=(not args.no_labels and i == 0),
             ylabel=(i == 0), partial_ring=METRICS[p]["kind"] in ("excess", "width"), envelopes=envelopes)

    for key, ps in groups.items():
        sm = plt.cm.ScalarMappable(norm=norms[key], cmap=CMAP)
        cb = fig.colorbar(sm, cax=caxes[last_of[key]])
        cb.set_label(METRICS[ps[0]]["cbar"], color=INK)
        cb.outline.set_edgecolor(MUTED)
        cb.ax.tick_params(colors=MUTED, which="both")

    handles = [
        Line2D([], [], marker="o", ls="", ms=legend_ms(), mfc="#bdbdb8", mec=INK if OUTLINE else "none", mew=0.7, label="no clipped angles"),
        Line2D([], [], marker="s", ls="", ms=legend_ms(), mfc="#bdbdb8", mec=INK if OUTLINE else "none", mew=0.7,
               label=(f"≥1 angle with S{sid} clipped" if sid else "≥1 clipped angle") + " (value is a lower bound)"),
    ] if CLIP_MARKER != "o" else []
    if any(METRICS[p]["kind"] in ("excess", "width") for p in panels) and "full_sweep" in df.columns \
            and (df["full_sweep"] == False).any():                                   # noqa: E712
        handles.append(Line2D([], [], marker="o", ls="", ms=legend_ms() * 1.2, mfc="none", mec=MUTED, mew=1.0,
                              label="partial sweep (value is a lower bound)"))
    if args.legend and envelopes:
        legend_with_groups(axes[0], handles, envelopes, loc="upper left", bbox_to_anchor=anchor,
                           bbox_transform=fig.transFigure, borderaxespad=0.0, frameon=False,
                           fontsize=fs(8.5), labelcolor=INK)
    elif args.legend and handles:
        legend_with_groups(axes[0], handles, envelopes, loc="upper left", frameon=False,
                           fontsize=fs(8.5), labelcolor=INK)

    if not args.no_labels:
        place_labels(fig, axes[0])

    name = "design_space"
    if panels != ["max", "p90"]:
        name += "_" + "_".join(panels)
    if args.p90 == "weighted" and "p90" in panels:
        name += "_weighted"
    if sid:
        name += f"_S{sid}"
    if args.full_only:
        name += "_fullonly"
    if args.cbar == "linear":
        name += "_linear"
    if envelopes:
        name += "_env"
    png = out / f"{name}.png"
    save_fixed(fig, png, args)
    plt.close(fig)

    cols = ["run_name", "reynolds_number", "cauchy_edgewise", "nvar_max", "nvar_max_angle_deg",
            "nvar_p90", "nvar_p90_count", "excess_mean_full", "vibrating_width_deg", "full_sweep",
            "nvar_max_unclipped", "n_accel_clipped", "accel_fs"]
    cols = [c for c in cols if c in df.columns]
    table = df.sort_values("nvar_max", ascending=False)[cols]
    tpath = out / (f"design_space_table_S{sid}.csv" if sid else "design_space_table.csv")
    table.to_csv(tpath, index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"\nWrote {png}\n      {tpath}")


if __name__ == "__main__":
    main()