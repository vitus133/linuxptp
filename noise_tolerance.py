#!/usr/bin/env python3
"""Run a stepped PTP noise tolerance test using G.8271.1 regular limits."""

from noise_transfer import run, set_tone


# Hz, peak ns, seconds. Whole cycles put amplitude changes at nominal zeroes.
# The upper tones leave room for 0.1 Hz filter transients between steps.
STEPS = (
    (0.0015, 284, 2000),
    (0.002,  256, 1000),
    (0.004,  198, 1000),
    (0.008,  168, 1000),
    (0.016,  154,  500),
    (0.032,  151,  500),
    (0.050,  157,  500),
    (0.070,  165,  500),
    (0.122,  110,  500),
    (0.246,   90,  500),
    (0.492,   88,  500),
    (0.984,   90,  500),
    (1.984,   93,  500),
    (3.984,   95,  500),
)


def tolerance(hold):
    for step, (hz, peak_ns, duration) in enumerate(STEPS, 1):
        set_tone(hz, peak_ns)
        hold(duration, f"Tolerance {step:02d}/{len(STEPS)}: {hz} Hz, "
                       f"{peak_ns} ns peak ({2 * peak_ns} ns p-p)")


if __name__ == "__main__":
    run(tolerance, __doc__)
