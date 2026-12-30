#!/usr/bin/env python3
# /// script
# dependencies = ["numpy", "matplotlib"]
# ///
"""Analyze one complete noise_transfer.py sweep from a free-running ptp4l log.

Usage: uv run analyze_noise_transfer.py [--details] ~/Downloads/freerun.log

The fixed-delay estimate assumes a stable physical link. It replaces each
logged delay with the mean after startup. The original CSV columns retain
the logged-offset results. Times are relative to the first offset except
timestamp_s; phase is relative to each settled window's start.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from noise_transfer import TONES


OFFSET = re.compile(r"\[(\d+\.\d+)\]:?\s+.*?\bmaster offset\s+([+-]?\d+)\b")
DELAY = re.compile(r"\bpath delay\s+([+-]?\d+)\b")
RECOVERY_S = 50
INPUT_PP_NS = 200
PHASE_BINS = 72  # 5 degrees per bin

# Table VI.4: N accounts for DUT noise and measurement uncertainty. Add N
# to each clean maximum p-p output; subtract it from each defined minimum.
# 10 ns is a Calnex example, not a universal allowance.
NOISE_ALLOWANCE_NS = 10
MAX_PP = np.array([205] * 5 + [130, 80, 40, 25, 20])


def vi4_limits(hz):
    lower = np.where(hz < 0.05, 140 - NOISE_ALLOWANCE_NS, np.nan)
    upper = MAX_PP + NOISE_ALLOWANCE_NS
    return (lower, upper, 20 * np.log10(lower / INPUT_PP_NS),
            20 * np.log10(upper / INPUT_PP_NS))


def within_vi4(pp, lower, upper):
    return np.isfinite(pp) & (pp <= upper) & (np.isnan(lower) | (pp >= lower))


def read_offsets(path):
    samples = []
    with path.open() as log:
        for number, line in enumerate(log, 1):
            offset = OFFSET.search(line)
            if not offset:
                continue
            delay = DELAY.search(line, offset.end())
            if not delay:
                raise ValueError(f"Missing path delay on line {number}")
            samples.append((*offset.groups(), delay[1]))
    if len(samples) < 4:
        raise ValueError("Expected a ptp4l log with individual master offsets")
    times, offsets, delays = np.asarray(samples, dtype=float).T
    if np.any(np.diff(times) < 0):
        raise ValueError("Use a chronological log from one receiver and boot")
    return times, offsets, delays


def fixed_offsets(offsets, delays):
    # Before the first delay exchange ptp4l reports zero placeholders.
    valid = np.flatnonzero(delays)
    if not valid.size:
        raise ValueError("No path delay measurements found")
    first = valid[0]
    reference = delays[first:].mean()
    # Undo ptp4l's varying delay subtraction, then apply one common delay.
    fixed = offsets + delays - reference
    fixed[:first] = np.nan
    return fixed, reference


def basis(t, hz):
    phase = 2 * np.pi * hz * t
    return np.column_stack((np.ones_like(t), np.sin(phase), np.cos(phase)))


def fit(t, y, hz):
    return solve(basis(t, hz), y, hz)


def solve(design, y, hz):
    # Fit DC jointly with both quadratures: windows contain partial cycles.
    coeff, error, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != 3 or not error.size:
        raise ValueError(f"Insufficient samples to fit {hz} Hz")
    return coeff, error[0]


def find_onset(t, y):
    """Align the sweep to the log, first by second, then by sample."""
    edges = np.cumsum([0] + [RECOVERY_S + seconds for _, seconds in TONES])
    slack = t[-1] + np.median(np.diff(t)) - edges[-1]
    if slack < 0:
        raise ValueError(f"Need all {edges[-1]} s of the active sweep")

    def loss(start):
        # Include transitions for alignment only. Fit quiet tails as constants.
        cuts = np.searchsorted(t, start + edges)
        tails = (y[:cuts[0]], y[cuts[-1]:])
        error = sum(len(v) * np.var(v) for v in tails if len(v))
        for (hz, _), left, right in zip(TONES, cuts, cuts[1:]):
            error += fit(t[left:right], y[left:right], hz)[1]
        return error

    second = min(range(int(slack) + 1), key=loss)
    candidates = t[(abs(t - second) <= 1) & (t <= slack)]
    return min(candidates, key=loss, default=second)


def analyze(t, y, onset):
    trace = np.full_like(t, np.nan)
    frequency = np.zeros_like(t)
    rows = []
    for hz, seconds in TONES:
        start = onset + RECOVERY_S
        end = start + seconds
        frequency[(t >= onset) & (t < end)] = hz
        window = (t >= start) & (t < end)
        x, offsets = t[window] - start, y[window]
        if len(x) <= 2 * hz * seconds:
            raise ValueError(f"Sampling rate too low for {hz} Hz")
        if not np.isfinite(offsets).all():
            raise ValueError(f"Missing delay measurements at {hz} Hz")
        # Check the schedule against the data without fitting to a noise peak.
        fits = {f: fit(x, offsets, f) for f, _ in TONES}
        best = min(fits, key=lambda f: fits[f][1])
        if best != hz:
            print(f"At +{start:.3f} s, strongest tone is {best} Hz; "
                  f"check the expected {hz} Hz window", file=sys.stderr)
        coeff, error = fits[hz]
        trace[window] = basis(x, hz) @ coeff
        pp = 2 * np.hypot(coeff[1], coeff[2])
        gain = 20 * np.log10(pp / INPUT_PP_NS) if pp else -np.inf
        rows.append((hz, start, end, len(x), np.ptp(offsets), pp, gain,
                     -gain, np.sqrt(error / len(x)), best, *coeff))
        onset = end
    return np.array(rows), frequency, trace


def phase_averages(t, logged, fixed, rows):
    """Fold settled samples by timestamp, allowing for noninteger periods."""
    points, amplitudes = [], []
    for row in rows:
        hz, start, end = row[:3]
        window = (t >= start) & (t < end)
        x = t[window] - start
        phase = (x * hz) % 1
        data = np.column_stack((basis(x, hz), phase * 360,
                                logged[window], fixed[window]))
        sums = np.zeros((PHASE_BINS, data.shape[1]))
        np.add.at(sums, (phase * PHASE_BINS).astype(int), data)
        sums = sums[sums[:, 0] > 0]
        counts = sums[:, 0]  # The DC column sums to the sample count.
        means = sums / counts[:, None]
        design = means[:, :3]
        degrees, original, corrected = means[:, 3:].T

        # Use the mean basis, not bin centers, and weight by sample count.
        w = np.sqrt(counts)
        coeff, _ = solve(design * w[:, None], corrected * w, hz)
        amplitudes.append(2 * np.hypot(coeff[1], coeff[2]))
        points.append(np.column_stack((np.full(len(counts), hz), degrees,
                                       counts, original, corrected,
                                       design @ row[-3:])))
    return np.vstack(points), np.array(amplitudes)


INK = "#162e47"
BLUE = "#006e90"
AMBER = "#c14c13"
GRID = "#dce4eb"
BAND = "#d3e8ee"


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=9, length=0, pad=6)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def gain_mask(ax, hz, lower, upper, bottom):
    """Draw a stepped guide between the Table VI.4 test frequencies."""
    edges = np.r_[hz[0], np.sqrt(hz[:-1] * hz[1:]), hz[-1]]
    bounded = np.isfinite(lower)
    count = np.count_nonzero(bounded)
    edges[count] = 0.05
    ax.stairs(upper, edges, baseline=np.where(bounded, lower, bottom),
              fill=True, color=BAND)
    ax.stairs(upper, edges, baseline=None, color=INK)
    ax.stairs(lower[:count], edges[:count + 1], baseline=None, color=INK)


def draw_table(ax, headers, cells, colors):
    ax.axis("off")
    table = ax.table(cellText=cells, colLabels=headers, cellLoc="center",
                     bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (r, c), cell in table.get_celld().items():
        cell.set_linewidth(0)
        cell.set_facecolor(INK if not r else "#eef4f7" if r % 2 else "white")
        text = cell.get_text()
        text.set_color(INK if r else "white")
        if not r or c in colors:
            text.set_weight("bold")
        if r and c in colors:
            text.set_color(colors[c][r - 1])


def response_plot(name, rows, reference):
    fig = Figure(figsize=(14, 9))
    fig.suptitle(f"Fixed-delay PTP noise transfer   /   {name}", x=0.06,
                 ha="left", fontsize=20, weight="bold", color=INK)
    fig.text(0.06, 0.92, "ITU-T G.8273.2   /   Classes A–C"
             f"     •     {INPUT_PP_NS} ns peak-to-peak input"
             f"     •     Mean path delay: {reference:.3f} ns",
             color=INK)
    grid = fig.add_gridspec(2, 2, left=0.06, right=0.97, top=0.84, bottom=0.11,
                            wspace=0.15, hspace=0.30, height_ratios=[1, 1.15])
    hz, _, _, count, raw, pp, gain, attenuation, rms, *_ = rows.T
    bounded = hz < 0.05
    lower, upper, lower_gain, upper_gain = vi4_limits(hz)
    shade = np.where(within_vi4(pp, lower, upper), BLUE, AMBER)
    colors = {
        3: shade,
        5: shade,
    }
    amp_ax, gain_ax = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    for ax, title in [(amp_ax, "Output amplitude (ns p-p)   /   Table VI.4"),
                      (gain_ax, "Transfer gain (dB)   /   Table VI.4")]:
        style(ax)
        ax.set_title(title, loc="left", color=INK, weight="bold", pad=12)
        ax.set_xscale("log")
        ticks = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2]
        ax.set_xticks(ticks, [str(f) for f in ticks])
        ax.minorticks_off()
        ax.set_xlim(0.003, 2.6)
        ax.set_xlabel("Input frequency (Hz)", color=INK, labelpad=8)
    amp_ax.vlines(hz, np.where(bounded, lower, 0), upper, color=BAND, lw=15)
    amp_ax.plot(hz, upper, "_", ms=15, color=INK)
    amp_ax.plot(hz[bounded], lower[bounded], "_", ms=15, color=INK)
    amp_ax.scatter(hz, pp, s=74, c=colors[3], edgecolor="white", zorder=3)
    amp_ax.set_ylim(bottom=0)
    floor = min(-30, np.min(gain[np.isfinite(gain)], initial=0) - 2)
    gain_mask(gain_ax, hz, lower_gain, upper_gain, floor)
    gain_ax.scatter(hz, gain, s=74, c=colors[5], edgecolor="white", zorder=3)
    gain_ax.set_ylim(bottom=floor)

    headers = ["Tone (Hz)", "Samples", "Data p-p (ns)", "Fit p-p (ns)",
               "Allowed p-p", "Gain (dB)", "Allowed gain", "Atten. (dB)",
               "RMS (ns)"]
    cells = []
    for i, f in enumerate(hz):
        pp_range = (f"{lower[i]:g}–" if bounded[i] else "≤ ") + f"{upper[i]:g}"
        db_range = (f"{lower_gain[i]:+.2f} to " if bounded[i] else "≤ ")
        db_range += f"{upper_gain[i]:+.2f}"
        cells.append([str(f), f"{count[i]:,.0f}", f"{raw[i]:.0f}",
                      f"{pp[i]:.2f}", pp_range, f"{gain[i]:+.3f}", db_range,
                      f"{attenuation[i]:+.3f}", f"{rms[i]:.2f}"])
    draw_table(fig.add_subplot(grid[1, :]), headers, cells, colors)
    fig.text(0.06, 0.045, "Orange: outside the limits at the test frequencies."
             " Gain limits are calculated from the peak-to-peak limits."
             " Attenuation = −gain. RMS = fit residual.",
             fontsize=10, color=INK)
    return fig


def time_plot(name, t, logged, fixed, rows, details=False):
    fig = Figure(figsize=(14, 9))
    fig.suptitle(f"Receiver offsets   /   {name}", x=0.06, ha="left",
                 fontsize=20, weight="bold", color=INK)
    fig.text(0.06, 0.92, f"{len(t):,} samples"
             f"   •   {(len(t)-1)/t[-1]:.3f} samples/s"
             f"   •   Estimated tone onset: +{rows[0, 1]-RECOVERY_S:.2f} s"
             f"   •   Shaded: {RECOVERY_S} s recovery before each fit",
             color=INK)
    grid = fig.add_gridspec(3 if details else 1, 5, left=0.07, right=0.97,
                            top=0.86, bottom=0.07, wspace=0.35, hspace=0.66,
                            height_ratios=[1.8, 1, 1] if details else [1])
    ax = fig.add_subplot(grid[0, :])
    style(ax)
    ax.plot(t / 60, logged, ".", ms=1.5, color=BLUE, rasterized=True)
    ax.set(xlim=(0, t[-1] / 60), xlabel="Minutes from first offset",
           ylabel="Logged master offset (ns)")
    for i, row in enumerate(rows):
        hz, start, end = row[:3]
        ax.axvspan((start - RECOVERY_S) / 60, start / 60, color=GRID)
        ax.text((start + end) / 120, 1.03, str(i + 1),
                transform=ax.get_xaxis_transform(), ha="center", color=INK)
        if not details:
            continue
        sub = fig.add_subplot(grid[1 + i // 5, i % 5])
        style(sub)
        view = (t >= start) & (t < start + 2 / hz)
        x = t[view] - start
        sub.plot(x, fixed[view], ".", ms=3, color=BLUE, alpha=0.65,
                 rasterized=True)
        curve = np.linspace(0, 2 / hz, 300)
        sub.plot(curve, basis(curve, hz) @ row[-3:], color=AMBER, lw=1.6)
        sub.set_title(f"{i + 1}   /   {hz:g} Hz", color=INK, fontsize=10,
                      loc="left", weight="bold")
        if i % 5 == 0:
            sub.set_ylabel("Offset (ns)")
    if details:
        fig.text(0.07, 0.52, "First two cycles   /   Seconds after recovery"
                 "     •     Blue: fixed-delay samples"
                 "     •     Orange: full-window fit", color=INK)
    return fig


def phase_plot(name, t, fixed, rows, logged_rows, points, phase_pp, delay_pp):
    fig = Figure(figsize=(14, 9))
    fig.suptitle(f"Phase averaging   /   {name}", x=0.06, ha="left",
                 fontsize=20, weight="bold", color=INK)
    fig.text(0.06, 0.92, "Phase from the start of each settled window"
             "     •     Gray: fixed-delay samples"
             f"     •     Blue: {360 / PHASE_BINS:g}° means"
             "     •     Orange: full-window fit", color=INK)
    grid = fig.add_gridspec(3, 5, left=0.06, right=0.97, top=0.86, bottom=0.08,
                            wspace=0.36, hspace=0.45, height_ratios=[1, 1, 2])
    headers = ["Tone (Hz)", "Delay p-p", "Logged DC", "Fixed DC", "Logged p-p",
               "Fixed p-p", "Binned p-p", "Δ (ps)", "Logged gain", "Fixed gain"]
    cells = []
    curve = np.linspace(0, 1, 300)
    for i, (row, original) in enumerate(zip(rows, logged_rows)):
        hz, start, end = row[:3]
        sel = (t >= start) & (t < end)
        phase = ((t[sel] - start) * hz) % 1
        means = points[points[:, 0] == hz]
        ax = fig.add_subplot(grid[i // 5, i % 5])
        style(ax)
        ax.plot(phase * 360, fixed[sel], ".", color="#93a4b5", ms=1.5,
                alpha=0.35, rasterized=True)
        ax.plot(curve * 360, basis(curve, 1) @ row[-3:], color=AMBER, lw=1.5)
        ax.plot(means[:, 1], means[:, 4], ".", ms=4, color=BLUE)
        ax.set_xticks([0, 90, 180, 270, 360],
                      ["0°", "90°", "180°", "270°", "360°"])
        ax.set_title(f"{i + 1}   /   {hz:g} Hz", color=INK, fontsize=10,
                     loc="left", weight="bold")
        if i % 5 == 0:
            ax.set_ylabel("Offset (ns)")
        delta_ps = 1000 * (phase_pp[i] - row[5])
        cells.append([str(hz), f"{delay_pp[i]:.3f}", f"{original[10]:+.3f}",
                      f"{row[10]:+.3f}", f"{original[5]:.3f}", f"{row[5]:.3f}",
                      f"{phase_pp[i]:.3f}", f"{delta_ps:+.2f}",
                      f"{original[6]:+.3f}", f"{row[6]:+.3f}"])
    draw_table(fig.add_subplot(grid[2, :]), headers, cells,
               {5: [BLUE] * len(rows), 6: [BLUE] * len(rows)})
    fig.text(0.06, 0.033, "DC and fitted p-p in ns."
             "   Delay p-p: path-delay tone."
             "   Δ: binned minus full fixed-delay fit.   Gain in dB.",
             color=INK)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--details", action="store_true",
                        help="include per-tone plots and phase-averaging page")
    args = parser.parse_args()
    path = args.log.expanduser()
    out = path.with_name(path.stem + "_analysis")
    try:
        times, y, delays = read_offsets(path)
        t = times - times[0]
        onset = find_onset(t, y)
        fixed, reference = fixed_offsets(y, delays)
        logged_rows, frequency, trace = analyze(t, y, onset)
        rows, _, fixed_trace = analyze(t, fixed, onset)
        points, phase_pp = phase_averages(t, y, fixed, rows)
        # Subtract the sine and cosine coefficients before taking magnitude.
        delay_coeff = rows[:, -2:] - logged_rows[:, -2:]
        delay_pp = 2 * np.linalg.norm(delay_coeff, axis=1)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    out.mkdir(exist_ok=True)
    samples = np.column_stack((times, t, y, frequency, trace, delays, fixed,
                               fixed_trace))
    np.savetxt(out / "offsets.csv", samples, delimiter=",", comments="",
               fmt=["%.3f", "%.3f", "%d", "%.8f", "%.6f", "%d", "%.6f", "%.6f"],
               header="timestamp_s,elapsed_s,master_offset_ns,tone_hz,fit_ns,"
                      "path_delay_ns,fixed_offset_ns,fixed_fit_ns")
    summary = np.column_stack((logged_rows, np.full(len(rows), reference),
                               delay_pp, rows[:, 4:9], rows[:, -3:], phase_pp))
    lower, upper, lower_gain, upper_gain = vi4_limits(rows[:, 0])
    summary = np.column_stack((summary, lower, upper, lower_gain, upper_gain,
                               within_vi4(rows[:, 5], lower, upper)))
    np.savetxt(out / "transfer.csv", summary, delimiter=",", comments="",
               fmt=["%.8f", "%.3f", "%.3f", "%d", "%d"] +
                   ["%.8f"] * (summary.shape[1] - 6) + ["%d"],
               header="tone_hz,start_s,end_s,samples,raw_pp_ns,fit_pp_ns,"
                      "gain_db,attenuation_db,residual_rms_ns,best_match_hz,"
                      "dc_ns,sin_ns,cos_ns,fixed_delay_ns,delay_fit_pp_ns,"
                      "fixed_raw_pp_ns,fixed_fit_pp_ns,fixed_gain_db,"
                      "fixed_attenuation_db,fixed_residual_rms_ns,fixed_dc_ns,"
                      "fixed_sin_ns,fixed_cos_ns,phase_fit_pp_ns,"
                      "allowed_min_pp_ns,allowed_max_pp_ns,"
                      "allowed_min_gain_db,allowed_max_gain_db,within_vi4")
    np.savetxt(out / "phase.csv", points, delimiter=",", comments="",
               fmt=["%.8f", "%.6f", "%d", "%.6f", "%.6f", "%.6f"],
               header="tone_hz,phase_deg,samples,mean_logged_ns,mean_fixed_ns,"
                      "mean_fixed_fit_ns")
    with PdfPages(out / "report.pdf") as pdf:
        pages = [
            ("transfer", response_plot(path.name, rows, reference)),
            ("offsets", time_plot(path.name, t, y, fixed, rows, args.details)),
        ]
        if args.details:
            pages.append(("phase", phase_plot(path.name, t, fixed, rows,
                                              logged_rows, points, phase_pp,
                                              delay_pp)))
        for name, page in pages:
            page.savefig(out / f"{name}.png", dpi=150)
            pdf.savefig(page, dpi=150)
    print(f"{len(t)} offsets; estimated first tone at +{onset:.3f} s")
    print(f"Fixed path delay: {reference:.3f} ns")
    max_delta = max(abs(phase_pp - rows[:, 5]))
    print(f"Max phase-averaging difference: {max_delta:.5f} ns p-p")
    print(f"Results: {out}")
    if not args.details and (out / "phase.png").exists():
        print(f"Note: {out / 'phase.png'} was not updated; use --details.",
              file=sys.stderr)


if __name__ == "__main__":
    main()
