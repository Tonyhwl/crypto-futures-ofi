from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from crypto_ofi.bars import SAMPLE, BarSet
from crypto_ofi.models import Fit, Moments, PowerLaw, forecast_detail
from crypto_ofi.panel import LEVEL
from crypto_ofi.study import Window


class SamplingTests(TestCase):
    def setUp(self):
        self.rows = np.zeros(7, LEVEL)
        self.rows["ts"] = np.arange(7) * 60
        self.rows["mid"] = 40 + np.arange(7)
        self.rows["usd"] = [60, 50, 40, 50, 15, 105, 2]
        self.rows["flow"] = np.arange(1, 8)
        self.rows["reset"][0] = True

    def test_crossing_minute_included(self):
        first = BarSet.close(self.rows[:4], 100)
        self.assertEqual(first.total, 1)
        self.assertAlmostEqual(first.fraction, 0.55)
        bars = BarSet.close(self.rows, 100)
        self.assertEqual(bars.total, 3)
        self.assertEqual(bars.sample["lag"].tolist(), [3, 12])
        self.assertEqual(bars.sample["flow"].tolist(), [12, 6])
        self.assertEqual(bars.sample["dp"].tolist(), [3, 1])
        self.assertEqual(bars.sample["buckets"].tolist(), [3, 1])

    def test_drop_partial_at_break(self):
        self.rows["reset"][4] = True
        bars = BarSet.close(self.rows, 100)
        self.assertEqual(bars.total, 2)
        self.assertEqual(len(bars.sample), 0)
        self.assertAlmostEqual(bars.fraction, 230 / 322)

    def test_empty_and_invalid_thresholds(self):
        self.assertFalse(BarSet.close(self.rows, 1000).total)
        for threshold in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                BarSet.close(self.rows, threshold)

    def test_consecutive_ten_second_buckets(self):
        rows = np.zeros(12, LEVEL)
        rows["ts"] = [0, 10, 20, 30, 40, 90, 100, 110, 120, 130, 140, 150]
        rows["mid"] = np.arange(12) + 1
        rows["flow"] = np.arange(12) + 10
        rows["reset"][8] = True
        chunks = [rows[:3], rows[3:4], rows[4:7], rows[7:]]
        series = SimpleNamespace(chunks=lambda _: iter(chunks))
        actual = Moments.seconds(series, [])
        i = np.array([2, 3, 4, 7, 10, 11])
        expected = Moments()
        expected.update(rows["flow"][i], rows["flow"][i - 1],
                        np.ones(len(i)), 1e4 / rows["mid"][i - 1])
        np.testing.assert_allclose(actual.gram, expected.gram)

    def test_chronological_split(self):
        window = Window.split("matched", list(range(306)))
        self.assertEqual(window.train, list(range(183)))
        self.assertEqual(window.test, list(range(183, 306)))


class ModelTests(TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        rows = np.zeros(600, SAMPLE)
        rows["day"] = np.arange(len(rows)) // 8
        rows["block"] = np.arange(len(rows)) // 25
        rows["flow"], rows["lag"] = rng.normal(size=(2, len(rows)))
        rows["dp"] = (0.4 + 1.3 * rows["flow"] - 0.7 * rows["lag"]
                      + rng.normal(size=len(rows)))
        rows["bp"] = 2 * rows["dp"]
        self.train, self.test = rows[:360], rows[360:]

    def test_fixed_forecast_matches_direct_ols(self):
        train, test = self.train, self.test
        x = np.column_stack((np.ones(len(train)), train["lag"]))
        alpha, beta = np.linalg.lstsq(x, train["bp"], rcond=None)[0]
        errors = test["bp"] - alpha - beta * test["lag"]
        baseline = test["bp"] - train["bp"].mean()
        r2 = 1 - (errors @ errors) / (baseline @ baseline)
        stats = Moments.bars(test).compare(Moments.bars(train))
        self.assertAlmostEqual(stats["next_bar_r2"], r2)
        detail = forecast_detail(train, test)
        self.assertAlmostEqual(detail["forecast_rmse_bp"],
                               np.sqrt(np.mean(errors**2)))
        self.assertLess(detail["next_bar_r2_low"], detail["next_bar_r2_high"])

    def test_forecast_does_not_use_concurrent_flow(self):
        original = forecast_detail(self.train, self.test)
        self.test["flow"] = np.arange(len(self.test)) * 1000
        self.assertEqual(forecast_detail(self.train, self.test), original)
        self.test["bp"] += 50
        changed = forecast_detail(self.train, self.test)
        for key in ("forecast_intercept_bp", "forecast_bp_per_contract"):
            self.assertEqual(original[key], changed[key])

    def test_newey_west_block_boundaries(self):
        rows = self.train
        y = rows["dp"]
        block = rows["block"]
        x = np.column_stack((np.ones(len(y)), rows["flow"], rows["lag"]))
        inverse = np.linalg.inv(x.T @ x)
        beta = inverse @ x.T @ y
        score = x * (y - x @ beta)[:, None]
        steps = np.arange(len(y))
        distance = np.abs(steps[:, None] - steps)
        weights = np.maximum(0, 1 - distance / 6)
        weights[block[:, None] != block] = 0
        cov = inverse @ score.T @ weights @ score @ inverse
        fit = Fit.estimate(y, (rows["flow"], rows["lag"]), block)
        np.testing.assert_allclose(fit.coef, beta)
        np.testing.assert_allclose(fit.t, beta / np.sqrt(np.diag(cov)))

    def test_singular_fit(self):
        y = self.train["dp"]
        self.assertIsNone(Fit.estimate(y, (y, y), self.train["block"]))
        self.train["lag"] = 0
        self.assertFalse(forecast_detail(self.train, self.test))

    def test_power_law_recovers_known_curve(self):
        x = self.train["flow"]
        self.train["dp"] = 5 + 2 * np.sign(x) * abs(x)**0.62
        result = PowerLaw.estimate(self.train)
        self.assertAlmostEqual(result["power"], 0.62)
        self.assertAlmostEqual(result["power_r2"], 1)
        self.assertEqual(result["power_low"], result["power_high"])
