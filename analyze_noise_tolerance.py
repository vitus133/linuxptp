#!/usr/bin/env python3
# /// script
# dependencies = ["numpy", "matplotlib"]
# ///
"""Report output time error and clock class during a noise tolerance sweep.

The first tone's UTC start and the class log's UTC offset are required.
Without --monitor-onset the receiver's monotonic clock is aligned by fitting
the recorded output to the tone schedule; this alignment is only an estimate.
"""

import argparse
import csv
import datetime as dt
import re
import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MultipleLocator

from analyze_noise_transfer import (
    BLUE, GRID, INK, draw_table, fit, fixed_offsets, read_offsets, style,
)
from noise_tolerance import STEPS


EDGES = np.cumsum([0] + [duration for _, _, duration in STEPS])
TOTAL = int(EDGES[-1])
CLASS_LINE = re.compile(r"(\d\d:\d\d:\d\d(?:\.\d+)?)\s+(\d+)\s*")


def utc_start(value):
    try:
        stamp = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        if stamp.utcoffset() is None:
            raise ValueError
        return stamp.astimezone(dt.timezone.utc)
    except ValueError:
        raise argparse.ArgumentTypeError("use an ISO timestamp with UTC offset")


def utc_offset(value):
    try:
        return dt.datetime.strptime(value, "%z").utcoffset()
    except ValueError:
        raise argparse.ArgumentTypeError("use an offset such as -05:00 or Z")


def read_classes(path, start, offset):
    records = []
    day = start.date()
    previous = None
    with path.open() as log:
        for number, line in enumerate(log, 1):
            if not line.strip():
                continue
            match = CLASS_LINE.fullmatch(line.strip())
            if not match:
                raise ValueError(f"Invalid class record on line {number}")
            clock = dt.time.fromisoformat(match[1])
            clock_class = int(match[2])
            if clock_class > 255:
                raise ValueError(f"Invalid clock class on line {number}")
            if previous is None:
                candidates = [day + dt.timedelta(days=n) for n in (-1, 0, 1)]
                day = min(candidates, key=lambda d: abs(
                    (dt.datetime.combine(d, clock, dt.timezone(offset)) -
                     start).total_seconds()))
            elif clock < previous:
                before = dt.datetime.combine(day, previous)
                after = dt.datetime.combine(day, clock)
                if (before - after).total_seconds() < 12 * 3600:
                    raise ValueError(
                        f"Class timestamps move backwards on line {number}")
                day += dt.timedelta(days=1)
            stamp = dt.datetime.combine(day, clock, dt.timezone(offset))
            records.append(((stamp - start).total_seconds(), clock_class))
            previous = clock
    if len(records) < 2:
        raise ValueError("Need at least two clock class records")
    times, values = np.asarray(records).T
    if not np.any((times >= 0) & (times < TOTAL)):
        raise ValueError(
            "No class announcements during the sweep; check UTC offset")
    return times, values.astype(int)


def find_monitor_onset(times, offsets):
    """Fit the known schedule, allowing an independent phase per tone."""
    t = times - times[0]
    slack = t[-1] + np.median(np.diff(t)) - TOTAL
    if slack < 0:
        raise ValueError("Receiver log does not cover the full tolerance sweep")

    def loss(start):
        cuts = np.searchsorted(t, start + EDGES)
        tails = offsets[:cuts[0]], offsets[cuts[-1]:]
        error = sum(len(v) * np.var(v) for v in tails if len(v))
        for (hz, _, _), lo, hi in zip(STEPS, cuts, cuts[1:]):
            error += fit(t[lo:hi] - start, offsets[lo:hi], hz)[1]
        return error

    second = min(range(int(slack) + 1), key=loss)
    candidates = t[(abs(t - second) <= 1) & (t <= slack)]
    onset = min(candidates, key=loss, default=second)
    cuts = np.searchsorted(t, onset + EDGES)
    constant_error = sum(
        len(v) * np.var(v)
        for lo, hi in zip(cuts, cuts[1:])
        if len(v := offsets[lo:hi])
    )
    if not constant_error or loss(onset) >= constant_error / 2:
        raise ValueError(
            "Cannot infer monitor alignment; provide --monitor-onset")
    return times[0] + onset


def nominal_input(t):
    """Illustrative correction waveform; actual packet phase is not logged."""
    waveform = np.zeros_like(t, dtype=float)
    phase = 0.0
    for (hz, peak, duration), left, right in zip(STEPS, EDGES, EDGES[1:]):
        window = (t >= left) & (t < right)
        angle = phase + 2 * np.pi * hz * (t[window] - left)
        waveform[window] = peak * np.sin(angle)
        phase = (phase + 2 * np.pi * hz * duration) % (2 * np.pi)
    return waveform


def class_summary(times, values):
    active = (times >= 0) & (times < TOTAL)
    t, c = times[active], values[active]
    gaps = np.diff(np.r_[0, t, TOTAL])
    changes = np.flatnonzero(values[1:] != values[:-1]) + 1
    changes = changes[(times[changes] >= 0) & (times[changes] < TOTAL)]
    return t, c, gaps.max(), changes


def step_rows(t, logged, fixed, class_t, classes, start):
    rows = []
    for index, ((hz, peak, duration), left, right) in enumerate(
            zip(STEPS, EDGES, EDGES[1:]), 1):
        samples = (t >= left) & (t < right) & np.isfinite(fixed)
        announcements = (class_t >= left) & (class_t < right)
        offsets = fixed[samples]
        vals = np.unique(classes[announcements])
        rows.append((
            index, start + dt.timedelta(seconds=int(left)), hz, peak, duration,
            int(samples.sum()),
            np.ptp(logged[samples]) if len(offsets) else np.nan,
            offsets.min() if len(offsets) else np.nan,
            offsets.max() if len(offsets) else np.nan,
            int(announcements.sum()), ",".join(map(str, vals)) or "none",
        ))
    return rows


def timeline(name, start, t, logged, fixed, class_t, classes, reference,
             monitor_onset, estimated, class_zone):
    fig = Figure(figsize=(14, 9))
    fig.suptitle(f"PTP noise tolerance   /   {name}", x=0.06, ha="left",
                 fontsize=20, weight="bold", color=INK)
    fig.text(0.06, 0.92, f"{start:%d %b %Y}   •   Regular PTP stimulus"
             f"   •   {TOTAL:,} s   •   Mean path delay: {reference:.3f} ns",
             color=INK)
    grid = fig.add_gridspec(3, 1, left=0.07, right=0.97, top=0.85, bottom=0.17,
                            hspace=0.42, height_ratios=[1.2, 1.2, 0.8])
    ax_input, ax_offset, ax_class = [fig.add_subplot(grid[i]) for i in range(3)]
    xmin = min(t[0], class_t[0], -120)
    xmax = max(t[-1], class_t[-1], TOTAL)
    for ax in (ax_input, ax_offset, ax_class):
        style(ax)
        ax.set_xlim(xmin, xmax)
        for edge in EDGES:
            ax.axvline(edge, color=GRID, lw=0.8)
        ax.xaxis.set_major_locator(MultipleLocator(1200))
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda x, pos: (start + dt.timedelta(seconds=x)).strftime("%H:%M")))
    input_t = np.arange(-120, TOTAL + 1 / 16, 1 / 16)
    ax_input.plot(input_t, nominal_input(input_t), color=BLUE, lw=0.6,
                  rasterized=True)
    ax_input.set_title("Nominal Sync correction (ns)  /  illustrative phase",
                       loc="left", weight="bold", color=INK, pad=12)
    ax_input.set_ylabel("Input (ns)")
    for index, (left, right) in enumerate(zip(EDGES, EDGES[1:]), 1):
        ax_input.text((left + right) / 2, 0.98, str(index), va="top",
                      transform=ax_input.get_xaxis_transform(), ha="center",
                      color=INK, fontsize=9, weight="bold",
                      bbox={"facecolor": "white", "edgecolor": "none",
                            "alpha": 0.7, "pad": 1})

    # ptp4l logs receiver minus T-BC, the opposite of the DUT output here.
    ax_offset.plot(t, -logged, ".", ms=0.7, color="#9daebc", alpha=0.5,
                   rasterized=True, label="Logged (inverted)")
    ax_offset.plot(t, -fixed, ".", ms=0.7, color=BLUE, alpha=0.65,
                   rasterized=True, label="Fixed delay (inverted)")
    ax_offset.set_title("Measured output  /  T-BC relative to receiver",
                        loc="left", weight="bold", color=INK)
    ax_offset.set_ylabel("Offset (ns)")
    ax_offset.legend(loc="upper right", frameon=False, markerscale=5)

    ax_class.plot(class_t, classes, ".", ms=1, color=BLUE, rasterized=True)
    unique = np.unique(classes)
    if len(unique) <= 8:
        ax_class.set_yticks(unique)
    ax_class.set_ylim(unique.min() - 1, unique.max() + 1)
    ax_class.set_title("Grandmaster clock class in received Announce messages",
                       loc="left",
                       weight="bold", color=INK)
    ax_class.set_ylabel("GM class")
    ax_class.set_xlabel("UTC   /   first tone at " + start.strftime("%H:%M:%S"))

    method = "estimated from tone changes" if estimated else "supplied by user"
    fig.text(0.06, 0.035, f"Receiver onset {monitor_onset:.3f} monotonic s"
             f" ({method}); alignment may differ due to DUT response."
             f" Class capture: {class_zone}."
             "\nInput waveform is modeled, not a packet capture."
             " GM class is not necessarily the T-BC's local clock class.",
             fontsize=9, color=INK)
    return fig


def summary_plot(name, start, rows, classes, max_gap, changes, covered):
    fig = Figure(figsize=(14, 9))
    fig.suptitle(f"Tolerance steps   /   {name}", x=0.06, ha="left",
                 fontsize=20, weight="bold", color=INK)
    observed = ", ".join(map(str, np.unique(classes)))
    fig.text(0.06, 0.92, f"First tone: {start:%Y-%m-%d %H:%M:%S UTC}"
             f"   •   {len(classes):,} announcements"
             f"   •   Observed GM class: {observed}"
             f"   •   Largest gap: {max_gap:.3f} s"
             f"   •   {'Full' if covered else 'Partial'} time span", color=INK)
    ax = fig.add_axes([0.06, 0.14, 0.91, 0.70])
    headers = ["Step", "Start (UTC)", "Hz", "Input ±ns", "Seconds", "Samples",
               "Logged p-p", "Output min", "Output max", "Announce", "GM class"]
    cells = []
    for row in rows:
        index, stamp, hz, peak, duration, n, raw_pp, low, high, count, cls = row
        cells.append([str(index), stamp.strftime("%H:%M:%S"), f"{hz:g}",
                      str(peak), str(duration), f"{n:,}", f"{raw_pp:.0f}",
                      f"{-high:.1f}", f"{-low:.1f}", f"{count:,}", cls])
    draw_table(ax, headers, cells, {})
    fig.text(0.06, 0.07, "Output min/max: fixed delay, T-BC relative to"
             " receiver (ns). Input is nominal; no output limit is specified."
             f" GM class changes: {len(changes)}."
             "\nThe Announce GM class is not necessarily the T-BC's own class."
             " Alarms, reference changes and holdover were not captured.",
             fontsize=9, color=INK)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("offset_log", type=Path, help="free-running ptp4l log")
    parser.add_argument("class_log", type=Path,
                        help="tcpdump time and GM class")
    parser.add_argument("--start", type=utc_start, required=True,
                        help="UTC timestamp of Tolerance 01 (ISO 8601)")
    parser.add_argument("--class-utc-offset", type=utc_offset, required=True,
                        help="class log offset, e.g. --class-utc-offset=-05:00")
    parser.add_argument("--monitor-onset", type=float,
                        help="known ptp4l monotonic timestamp at first tone")
    args = parser.parse_args()
    path = args.offset_log.expanduser()
    out = path.with_name(path.stem + "_tolerance_analysis")
    try:
        times, logged, delay = read_offsets(path)
        class_t, classes = read_classes(args.class_log.expanduser(), args.start,
                                        args.class_utc_offset)
        onset = (find_monitor_onset(times, logged) if args.monitor_onset is None
                 else args.monitor_onset)
        if (not np.isfinite(onset) or onset < times[0] or
                onset + TOTAL > times[-1] + 0.1):
            raise ValueError("Monitor log does not cover the full active sweep")
        t = times - onset
        fixed, reference = fixed_offsets(logged, delay)
        ct, cc, max_gap, changes = class_summary(class_t, classes)
        covered = class_t[0] <= 0 and class_t[-1] >= TOTAL
        rows = step_rows(t, logged, fixed, class_t, classes, args.start)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    out.mkdir(exist_ok=True)
    utc_epoch = args.start.timestamp() + t
    data = np.column_stack((times, t, utc_epoch, logged, delay, fixed,
                            nominal_input(t)))
    np.savetxt(
        out / "offsets.csv", data, delimiter=",", comments="",
        fmt=["%.3f", "%.3f", "%.3f", "%d", "%d", "%.6f", "%.6f"],
        header="monotonic_s,seconds_from_first_tone,estimated_utc_epoch_s,"
               "master_offset_ns,path_delay_ns,fixed_offset_ns,"
               "nominal_input_ns")
    class_data = np.column_stack((class_t, args.start.timestamp() + class_t,
                                  classes))
    np.savetxt(out / "clock_class.csv", class_data, delimiter=",", comments="",
               fmt=["%.6f", "%.6f", "%d"],
               header="seconds_from_first_tone,utc_epoch_s,gm_clock_class")
    with (out / "steps.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "start_utc", "frequency_hz", "input_peak_ns",
                         "duration_s", "offset_samples", "logged_pp_ns",
                         "fixed_min_ns", "fixed_max_ns", "announcements",
                         "gm_clock_classes"))
        writer.writerows(rows)
    with PdfPages(out / "report.pdf") as pdf:
        pages = [
            ("timeline", timeline(path.name, args.start, t, logged, fixed,
                                  class_t, classes, reference, onset,
                                  args.monitor_onset is None,
                                  dt.timezone(args.class_utc_offset))),
            ("steps", summary_plot(path.name, args.start, rows, cc, max_gap,
                                   changes, covered)),
        ]
        for name, page in pages:
            page.savefig(out / f"{name}.png", dpi=150)
            pdf.savefig(page, dpi=150)
    method = "estimated" if args.monitor_onset is None else "supplied"
    print(f"{len(times):,} offsets; {method} monitor onset {onset:.3f} s")
    print(f"{len(cc):,} active announcements; GM classes "
          f"{np.unique(cc).tolist()}; largest gap {max_gap:.3f} s; "
          f"changes {len(changes)}")
    if not covered or max_gap > max(1, 2.5 * np.median(np.diff(class_t))):
        print("Warning: class capture is incomplete or has gaps",
              file=sys.stderr)
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
