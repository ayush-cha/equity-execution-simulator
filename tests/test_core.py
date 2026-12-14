from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pandas as pd
from execution_sim.core import Assumptions, load_sessions, simulate, volume_profile


def day(date, volume=100):
    t = pd.date_range(f"{date} 09:30", periods=390, freq="min", tz="America/New_York")
    return pd.DataFrame({"date": [t[0].date()] * 390, "minute": np.arange(390),
                         "open": [100.0] * 390, "close": [100.0] * 390,
                         "volume": [volume] * 390})


class SimulatorTests(unittest.TestCase):
    def setUp(self):
        self.day = day("2026-03-24")
        self.profile = volume_profile([day("2026-03-23")])

    def test_flat_prices_without_costs(self):
        assumptions = Assumptions(0, 0)
        for method in ("TWAP", "VWAP", "POV"):
            r = simulate(self.day, method, 1000, .10, self.profile, assumptions)
            self.assertAlmostEqual(r["implementation_shortfall_bps"], 0)
            self.assertAlmostEqual(r["vwap_slippage_bps"], 0)
            self.assertAlmostEqual(r["completion_rate"], 1)

    def test_cap_and_unfilled_order(self):
        r = simulate(self.day, "TWAP", 10000, .05, self.profile)
        self.assertLessEqual(r["filled_shares"], 390 * 100 * .05 + 1e-6)
        self.assertGreater(r["completion_rate"], 0)
        self.assertLess(r["completion_rate"], 1)

    def test_training_profile_normalized(self):
        self.assertAlmostEqual(self.profile.sum(), 1)
        self.assertEqual(len(self.profile), 390)

class CostSensitivityTests(unittest.TestCase):
    def test_higher_cost_assumptions_increase_shortfall(self):
        example = day("2026-03-24")
        curve = volume_profile([day("2026-03-23")])
        low = simulate(example, "VWAP", 1000, .10, curve, Assumptions(1, 5))
        high = simulate(example, "VWAP", 1000, .10, curve, Assumptions(4, 20))
        self.assertGreater(high["implementation_shortfall_bps"], low["implementation_shortfall_bps"])


class SessionCoverageTests(unittest.TestCase):
    def test_default_excludes_partial_sessions_but_legacy_retains_them(self):
        dates = pd.bdate_range("2024-01-02", periods=7)
        times = []
        for date in dates:
            bars = pd.date_range(date + pd.Timedelta(hours=9, minutes=30), periods=390, freq="min")
            times.extend(bars.delete(140) if date == dates[-1] else bars)
        raw = pd.DataFrame({"timestamp": times, "open": 100, "high": 101,
                            "low": 99, "close": 100, "volume": 10})
        with TemporaryDirectory() as temp:
            path = Path(temp) / "minute.csv"
            raw.to_csv(path, index=False)
            complete = load_sessions(path)
            legacy = load_sessions(path, 300)
        self.assertEqual([len(d) for d in complete], [390] * 6)
        self.assertEqual([len(d) for d in legacy], [390] * 6 + [389])
        self.assertAlmostEqual(volume_profile(complete)[140], 1 / 390)
        self.assertLess(volume_profile(legacy)[140], 1 / 390)

    def test_invalid_minimum_is_rejected_before_reading(self):
        with self.assertRaisesRegex(ValueError, "between 1 and 390"):
            load_sessions(Path("unused.csv"), 391)


if __name__ == "__main__":
    unittest.main()
