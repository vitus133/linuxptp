#!/usr/bin/env python3
"""Run a G.8273.2 PTP noise transfer sweep on a local G.8275.1 server."""

import signal
import subprocess
import sys
import time
from pathlib import Path


PMC = [Path(__file__).resolve().with_name("pmc"), "-u", "-b", "0", "-f", "/etc/grandmaster/ptp4l.0.config", "-d", "24"]

# ITU-T G.8273.2 Table VI.4 tones (Hz), Calnex CX5008 Table 1 durations (s).
TONES = (
    (0.00390625, 800),
    (0.0078125, 800),
    (0.015625, 400),
    (0.03125, 250),
    (0.0615625, 250),
    (0.123125, 250),
    (0.24625, 250),
    (0.4925, 250),
    (0.985, 250),
    (1.985, 250),
)


def set_tone(hz, peak_ns=100):
    mode = int(hz != 0)
    if not mode:
        peak_ns = 0
    command = (f"SET NOISE_GEN_NP mode {mode} amplitude_ns {peak_ns} "
               f"frequency_hz {hz}")
    reply = subprocess.check_output([*PMC, command], text=True, timeout=5)

    # pmc can exit successfully without receiving a management response.
    expected = (f"RESPONSE MANAGEMENT NOISE_GEN_NP mode {mode} "
                f"({'SINE' if mode else 'OFF'}) amplitude_ns {peak_ns:.3f} "
                f"frequency_hz {hz:.8f}")
    if expected not in " ".join(reply.split()):
        sys.exit(f"ptp4l did not confirm {command}:\n{reply.strip()}")


def log(message):
    print(time.strftime("%FT%TZ", time.gmtime()), message, flush=True)


def transfer(hold):
    for hz, duration in TONES:
        set_tone(hz)
        hold(50, f"{hz} Hz, 100 ns peak: recovery")
        hold(duration, f"{hz} Hz: measure")


def sweep(stimulus=transfer):
    deadline = time.monotonic()

    def hold(seconds, label):
        nonlocal deadline
        log(f"{label} ({seconds} s)")
        # Keep pmc's response timeout from accumulating across the sweep.
        deadline += seconds
        time.sleep(max(0, deadline - time.monotonic()))

    set_tone(0)
    hold(120, "Injection off: initial lock")
    try:
        stimulus(hold)
    finally:
        set_tone(0)
        log("Injection off")


def stop(signum, frame):
    sys.exit(128 + signum)


def run(stimulus, description):
    if len(sys.argv) != 1:
        sys.exit(f"Usage: {sys.argv[0]}\n{description}")
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        sweep(stimulus)
    except (OSError, subprocess.SubprocessError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    run(transfer, __doc__)
