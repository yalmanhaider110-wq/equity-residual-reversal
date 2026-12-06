"""Open-to-open, fixed-share cohort accounting with crossing of offsetting orders."""

import numpy as np
import pandas as pd


def formation(rows, signal, cap=0.20, beta_limit=0.10):
    weights = {}
    sectors = []
    for _, group in rows.dropna(subset=[signal]).groupby("sector"):
        g = group.sort_values([signal, "asset"])
        k = len(g) // 10
        if k and g[signal].iloc[k - 1] < g[signal].iloc[-k]:
            sectors.append((g, k))
    for g, k in sectors:
        size = min(cap, 0.5 / (len(sectors) * k))
        weights.update(dict.fromkeys(g.asset.iloc[:k], size))
        weights.update(dict.fromkeys(g.asset.iloc[-k:], -size))
    if weights:
        beta = rows.set_index("asset").market_beta
        exposure = sum(weight * beta.at[symbol] for symbol, weight in weights.items())
        if abs(exposure) > beta_limit:
            weights = {s: w * beta_limit / abs(exposure) for s, w in weights.items()}
    return weights


def simulate(panel, signal, start, hold=3, cost_bps=5):
    if hold < 1 or not 0 <= cost_bps < 10000:
        raise ValueError("Invalid hold or trading cost")
    opens = panel.pivot(index="date", columns="asset", values="open")
    dates, names = opens.index, opens.columns
    prices = opens.to_numpy()
    closes = panel.pivot(index="date", columns="asset", values="close").reindex_like(opens).to_numpy()
    groups = {d: g for d, g in panel.groupby("date")}
    first = dates.searchsorted(pd.Timestamp(start))
    if first < 1 or first + hold + 1 >= len(dates):
        raise ValueError("Evaluation interval too short or missing prehistory")
    cohorts = {}
    shares = np.zeros(len(names))
    nav = 1.0
    records = []
    for i in range(first + 1, len(dates)):
        px = prices[i]
        if any(np.any((lot != 0) & ~np.isfinite(px)) for lot in cohorts.values()):
            raise ValueError(
                f"Missing open on held asset at {dates[i].date()}; supply exit data"
            )
        before = nav
        pnl = np.sum(shares[shares != 0] * (px - prices[i - 1])[shares != 0])
        marked = nav + pnl
        if marked <= 0:
            raise ValueError("Insolvent portfolio")
        cohorts.pop(i, None)
        if i + hold < len(dates):
            prior_close = closes[i - 1]
            held = shares != 0
            close_nav = before + np.dot(shares[held], (prior_close - prices[i - 1])[held])
            if not np.isfinite(close_nav) or close_nav <= 0:
                raise ValueError("Cannot size orders from previous closing NAV")
            weights = formation(groups[dates[i - 1]], signal)
            cohort = np.zeros(len(names))
            indices = names.get_indexer(list(weights))
            if not np.isfinite(px[indices]).all():
                raise ValueError(
                    f"Missing entry open at {dates[i].date()}; resolve execution"
                )
            cohort[indices] = (
                np.array(list(weights.values())) * close_nav / (hold * prior_close[indices])
            )
            cohorts[i + hold] = cohort
        target = sum(cohorts.values(), start=np.zeros(len(names)))
        delta = target - shares
        traded = np.dot(abs(delta[delta != 0]), px[delta != 0])
        fees = traded * cost_bps / 10000
        nav = marked - fees
        if nav <= 0:
            raise ValueError("Trading costs exhausted NAV")
        exposure = target[target != 0] * px[target != 0]
        records.append(
            (
                dates[i],
                pnl / before,
                traded / before,
                fees / before,
                nav / before - 1,
                nav,
                abs(exposure).sum() / nav,
                exposure.sum() / nav,
            )
        )
        shares = target
    return pd.DataFrame(
        records,
        columns=[
            "date",
            "gross_return",
            "turnover",
            "cost",
            "net_return",
            "nav",
            "gross_exposure",
            "net_exposure",
        ],
    ).set_index("date")
