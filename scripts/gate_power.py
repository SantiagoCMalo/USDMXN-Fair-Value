"""How often the gate tests detect a true relationship in the first half.

Uses simulated data only.
"""

from usdmxn.stats_tests import detection_rates

WEEKS, RUNS = 597, 400


if __name__ == "__main__":
    for speed in (0.0, -0.031, -0.04, -0.056, -0.10):
        eg, trace = detection_rates(speed, WEEKS, RUNS)
        print(f"gamma {speed:+.3f}: Engle-Granger {eg:.0%}, Johansen {trace:.0%}")
