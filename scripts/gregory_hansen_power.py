"""Critical value and power of the Gregory-Hansen test, on simulated data only.

Run before the test itself, so that its rule and its limits are known first.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from usdmxn.stats_tests import simulate_gregory_hansen

WEEKS, MAX_LAGS, TRIM = 597, 12, 0.15
NULL_RUNS, POWER_RUNS = 2000, 400


def main() -> None:
    """Print critical values, then detection rates by speed."""
    with ProcessPoolExecutor() as pool:

        def run(gamma: float, seeds: range, with_break: bool = True) -> np.ndarray:
            one = partial(
                simulate_gregory_hansen, gamma, WEEKS, MAX_LAGS, TRIM, with_break
            )
            return np.array(list(pool.map(one, seeds, chunksize=10)))

        critical = np.inf
        for with_break in (False, True):
            null = run(0.0, range(NULL_RUNS), with_break)
            values = np.quantile(null, [0.01, 0.05, 0.1]).round(2)
            print(f"No link, break={with_break}: critical values 1/5/10% {values}")
            print(f"  false alarms at the published -6.41: {(null < -6.41).mean():.1%}")
            critical = min(critical, values[1])
        for gamma in (-0.031, -0.056, -0.10, -0.15, -0.20):
            found = (run(gamma, range(10_000, 10_000 + POWER_RUNS)) < critical).mean()
            print(f"gamma {gamma:+.3f}: detected in {found:.0%}")


if __name__ == "__main__":
    main()
