import unittest

import numpy as np
import pandas as pd

from reversal.portfolio import formation, simulate
from reversal.research import diagnostics, summarize
from reversal.signals import event_labels, prepare, score


def prices(n=84):
    rng = np.random.default_rng(91)
    dates = pd.bdate_range("2020-01-01", periods=n)
    market, sector = rng.normal(0, 0.01, (2, n))
    parts = []
    for j in range(10):
        close = 100 * np.cumprod(
            1 + market * 0.6 + sector * 0.5 + rng.normal(0, 0.01, n)
        )
        parts.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "asset": f"A{j}",
                    "sector": "S",
                    "open": close,
                    "close": close,
                    "market_return": market,
                    "sector_return": sector,
                }
            )
        )
    return prepare(pd.concat(parts))


class SignalTests(unittest.TestCase):
    def test_regression_matches_independent_window(self):
        p = prices()
        g = p[p.asset == "A1"]
        y = g.close.pct_change().to_numpy()
        X = np.column_stack([np.ones(len(g)), g.market_return, g.sector_return])
        beta = np.linalg.solve(X[1:61].T @ X[1:61], X[1:61].T @ y[1:61])
        std = np.sqrt(np.sum((y[1:61] - X[1:61] @ beta) ** 2) / 57)
        scores = score(p).query("asset == 'A1'").residual
        self.assertTrue(scores.iloc[:61].isna().all())
        self.assertAlmostEqual(scores.iloc[61], (y[61] - X[61] @ beta) / std)

    def test_future_changes_leave_prior_scores_unchanged(self):
        p = prices()
        cutoff = sorted(p.date.unique())[70]
        before = score(p)
        p.loc[p.date > cutoff, "close"] *= 1.5
        np.testing.assert_allclose(
            before.loc[p.date <= cutoff, "residual"],
            score(p).loc[p.date <= cutoff, "residual"],
            equal_nan=True,
        )

    def test_gap_restarts_warmup(self):
        p = prices()
        p = prepare(p.drop(p.index[(p.asset == "A1")][62]))
        self.assertTrue(score(p).query("asset=='A1'").residual.iloc[62:].isna().all())

    def test_no_double_count_or_invalid_prices(self):
        p = prices()
        with self.assertRaises(ValueError):
            prepare(pd.concat([p, p.iloc[:1]]))
        p.loc[0, "open"] = 0
        with self.assertRaises(ValueError):
            prepare(p)

    def test_earnings_after_early_close(self):
        dates = pd.to_datetime(["2020-11-25", "2020-11-27", "2020-11-30"])
        p = pd.DataFrame(
            {
                "date": dates,
                "session_close": [
                    "2020-11-25T21:00:00Z",
                    "2020-11-27T18:00:00Z",
                    "2020-11-30T21:00:00Z",
                ],
                "asset": "A",
                "event_covered": True,
            }
        )
        e = pd.DataFrame({"asset": ["A"], "known_at": ["2020-11-27T13:01:00-05:00"]})
        self.assertEqual(
            event_labels(p, e).tolist(), ["unclassified", "other", "earnings"]
        )
        e["known_at"] = "2020-11-27T13:00:00-05:00"
        self.assertEqual(
            event_labels(p, e).tolist(), ["unclassified", "earnings", "other"]
        )
        p["event_covered"] = False
        self.assertEqual(set(event_labels(p, e)), {"unclassified"})

    def test_naive_release_rejected(self):
        p = prices(3)
        p["session_close"] = p.date.astype(str) + "T21:00:00Z"
        e = pd.DataFrame({"asset": ["A1"], "known_at": ["2020-01-01 08:00"]})
        with self.assertRaises(ValueError):
            event_labels(p, e)


class PortfolioTests(unittest.TestCase):
    def setUp(self):
        self.p = prices(10)
        self.p["market_beta"] = 1.0
        self.p["residual"] = self.p.asset.str[-1].astype(float)
        self.p["benchmark"] = self.p.residual
        self.p["event"] = "unclassified"
        self.p["open"] = 100.0
        self.p["close"] = 100.0
        self.days = sorted(self.p.date.unique())

    def test_market_cap_and_sector_balance(self):
        cross = self.p[self.p.date == self.days[0]].copy()
        cross.loc[cross.asset == "A0", "market_beta"] = 3.0
        weights = formation(cross, "residual")
        self.assertAlmostEqual(sum(weights.values()), 0)
        self.assertAlmostEqual(weights["A0"] * 3 + weights["A9"], 0.1)

    def test_three_open_intervals_and_terminal_liquidation(self):
        # One signal only. A gap before entry must earn zero.
        self.p.loc[self.p.date != self.days[2], "residual"] = np.nan
        for day, px in zip(self.days[3:8], [200, 210, 220, 230, 300]):
            self.p.loc[(self.p.asset == "A0") & (self.p.date == day), "open"] = px
        d = simulate(self.p, "residual", self.days[2], cost_bps=0)
        self.assertAlmostEqual(d.net_return.iloc[0], 0)
        self.assertAlmostEqual(d.nav.iloc[-1], 1 + (0.2 / 3 / 100) * (230 - 200))
        self.assertEqual(d.gross_exposure.iloc[-1], 0)
        self.assertAlmostEqual(d.turnover.iloc[0], 0.6 / 3)

    def test_second_cohort_uses_closing_equity_before_overnight_gap(self):
        # First long enters at 100. Its 20-point intraday gain is known when
        # sizing the next cohort. The subsequent gap to 150 is still unknown.
        first_fill, second_fill = self.days[3:5]
        long_name = self.p.asset == "A0"
        self.p.loc[long_name & (self.p.date == first_fill), "close"] = 120.0
        self.p.loc[long_name & (self.p.date == second_fill), "open"] = 150.0
        d = simulate(self.p, "residual", self.days[2], cost_bps=0)
        first_shares = 0.2 / (3 * 100)
        closing_equity = 1.0 + first_shares * 20
        target_per_side = closing_equity * 0.2 / 3
        second_order_value = target_per_side * (150 / 120 + 100 / 100)
        self.assertAlmostEqual(d.turnover.iloc[1], second_order_value)
        self.assertAlmostEqual(d.nav.iloc[1], 1.0 + first_shares * 50)

    def test_cost_accounting_and_crossing(self):
        d = simulate(self.p, "residual", self.days[2], cost_bps=0)
        self.assertAlmostEqual(d.turnover.iloc[3], 0)
        d = simulate(self.p, "residual", self.days[2], cost_bps=5)
        np.testing.assert_allclose(d.cost, d.turnover * 0.0005, atol=1e-12)
        np.testing.assert_allclose(d.net_return, d.gross_return - d.cost, atol=1e-12)
        self.assertLess(summarize(d)["max_drawdown"], 0)

    def test_missing_held_asset_fails(self):
        bad = self.p.drop(
            self.p[(self.p.date == self.days[4]) & (self.p.asset == "A0")].index
        )
        with self.assertRaisesRegex(ValueError, "held asset"):
            simulate(bad, "residual", self.days[2])

    def test_forward_return_starts_next_open(self):
        self.p.loc[(self.p.asset == "A0") & (self.p.date == self.days[5]), "open"] = (
            120.0
        )
        diag = diagnostics(self.p, self.days[1])
        q = diag.query(
            "model=='residual' and event=='all' and horizon==3 and quintile==1"
        ).iloc[0]
        self.assertEqual(q.observations, 10)
        self.assertAlmostEqual(q.mean_return, (0.2 + (1 / 1.2 - 1)) / 10)


if __name__ == "__main__":
    unittest.main()
