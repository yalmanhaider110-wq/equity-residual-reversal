"""Reconcile the published research tables against the daily portfolio records."""
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from reversal.research import interval, summarize

RESULTS = Path(__file__).resolve().parents[1] / "results"


class PublishedResultsTests(unittest.TestCase):
    def test_portfolio_tables(self):
        summary = pd.read_csv(RESULTS / "summary.csv", index_col="model")
        years = pd.read_csv(RESULTS / "periods.csv")
        scenarios = pd.read_csv(RESULTS / "cost_sensitivity.csv")
        config = json.loads((RESULTS / "run.json").read_text())
        net = {}
        for model in summary.index:
            daily = pd.read_csv(RESULTS / f"daily_{model}.csv", parse_dates=["date"])
            np.testing.assert_allclose((1 + daily.net_return).cumprod(), daily.nav)
            np.testing.assert_allclose(daily.gross_return - daily.cost, daily.net_return, atol=1e-12)
            for metric, value in summarize(daily).items():
                self.assertAlmostEqual(summary.loc[model, metric], value)
            by_year = years.loc[years.model == model].set_index("year")
            returns = (1 + daily.net_return).groupby(daily.date.dt.year).prod() - 1
            np.testing.assert_allclose(by_year.net_return.loc[returns.index], returns)
            base = scenarios[(scenarios.model == model) & (scenarios.cost_bps == config["one_way_cost_bps"])]
            self.assertAlmostEqual(base.total_net_return.item(), daily.nav.iloc[-1] - 1)
            net[model] = daily.set_index("date").net_return
        spread = net["residual"] - net["benchmark"]
        np.testing.assert_allclose(interval(spread) * 10000, config["paired_95pct_interval_bps"])
