"""Holdout diagnostics, paired block bootstrap, and reproducible artifacts."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .portfolio import simulate
from .signals import event_labels, prepare, score

MODELS = ("residual", "benchmark")
COLORS = {"residual": "#156c72", "benchmark": "#a35825"}
LABELS = {"residual": "Residual reversal", "benchmark": "Sector-relative reversal"}


def diagnostics(panel, start):
    opens = panel.pivot(index="date", columns="asset", values="open")
    columns = []
    for h in (1, 3, 5):
        forward = opens.shift(-(h + 1)).div(opens.shift(-1)).sub(1)
        columns.append(forward.stack().rename(f"r{h}"))
    g = panel.loc[panel.date >= pd.Timestamp(start)].join(
        pd.concat(columns, axis=1), on=["date", "asset"]
    )
    rows = []
    for model in MODELS:
        valid = (
            g.dropna(subset=[model])
            .sort_values(["date", "sector", model, "asset"])
            .copy()
        )
        sectors = valid.groupby(["date", "sector"])[model]
        valid = valid.loc[
            (sectors.transform("size") >= 10) & (sectors.transform("nunique") > 1)
        ].copy()
        groups = valid.groupby(["date", "sector"])
        valid["quintile"] = (
            groups.cumcount() * 5 // groups[model].transform("size")
        ) + 1
        for group, subset in [("all", valid), *valid.groupby("event")]:
            for h in (1, 3, 5):
                for q, block in subset.groupby("quintile"):
                    returns = block[f"r{h}"].dropna()
                    rows.append((model, group, h, q, len(returns), returns.mean()))
    return pd.DataFrame(
        rows,
        columns=[
            "model",
            "event",
            "horizon",
            "quintile",
            "observations",
            "mean_return",
        ],
    )


def summarize(d):
    r = d.net_return
    path = np.r_[1.0, d.nav.to_numpy()]
    mean_turn = d.turnover.mean()
    return {
        "sessions": len(d),
        "total_net_return": d.nav.iloc[-1] - 1,
        "annualized_net_return": d.nav.iloc[-1] ** (252 / len(d)) - 1,
        "annualized_vol": r.std() * np.sqrt(252),
        "sharpe_zero_rf": r.mean() / r.std() * np.sqrt(252) if r.std() else np.nan,
        "max_drawdown": np.min(path / np.maximum.accumulate(path) - 1),
        "daily_turnover": mean_turn,
        "mean_gross_exposure": d.gross_exposure.mean(),
        "break_even_bps": 10000 * d.gross_return.sum() / d.turnover.sum()
        if mean_turn
        else np.nan,
    }


def interval(series, length=10):
    """Paired circular moving-block bootstrap of the arithmetic daily mean."""
    rng = np.random.default_rng(732)
    x = np.asarray(series)
    n = len(x)
    starts = rng.integers(0, n, (2000, int(np.ceil(n / length))))
    indices = (starts[:, :, None] + np.arange(length)) % n
    means = x[indices.reshape(2000, -1)[:, :n]].mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def figures(results, diag, out):
    fig, axes = plt.subplots(
        2, 1, figsize=(9, 6), sharex=True, height_ratios=[2, 1], constrained_layout=True
    )
    for model, d in results.items():
        color = COLORS[model]
        axes[0].plot(d.index, d.nav, label=LABELS[model], color=color)
        peak = d.nav.cummax().clip(lower=1)
        axes[1].plot(d.index, 100 * (d.nav / peak - 1), color=color)
    axes[0].set(
        title="One dollar invested at the start of the holdout",
        ylabel="Net asset value ($)",
    )
    axes[1].set(ylabel="Drawdown (%)")
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(out / "performance.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for model in MODELS:
        block = diag.query("model == @model and event == 'all' and horizon == 3")
        ax.plot(
            block.quintile,
            block.mean_return * 10000,
            marker="o",
            label=LABELS[model],
            color=COLORS[model],
        )
    ax.axhline(0, color="#596264", linewidth=0.7)
    ax.set(
        xticks=range(1, 6),
        xlabel="Signal quintile  (1 = largest losers)",
        ylabel="Mean forward return (bp)",
        title="Three-session forward returns by sector rank",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(out / "quintiles.png", dpi=160)
    plt.close(fig)


def run(prices, out, start, events=None, cost=5):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    p = prepare(pd.read_csv(prices))
    p["event"] = event_labels(p, pd.read_csv(events) if events else None)
    p = score(p)
    eligible = p.loc[p.date >= pd.Timestamp(start)]
    if not eligible.residual.notna().any():
        raise ValueError("No valid holdout signals")
    results = {m: simulate(p, m, start, cost_bps=cost) for m in MODELS}
    if not all(d.turnover.sum() > 0 for d in results.values()):
        raise ValueError(
            "No tradable baskets; need at least ten scored names per sector"
        )
    for m, d in results.items():
        d.to_csv(out / f"daily_{m}.csv")
    stats = pd.DataFrame({m: summarize(d) for m, d in results.items()}).T.rename_axis(
        "model"
    )
    stats.to_csv(out / "summary.csv")
    periods = []
    for model, daily in results.items():
        for year, block in daily.groupby(daily.index.year):
            periods.append((model, year, len(block), (1 + block.net_return).prod() - 1,
                            block.turnover.mean()))
    pd.DataFrame(periods, columns=["model", "year", "sessions", "net_return",
                                  "daily_turnover"]).to_csv(out / "periods.csv", index=False)
    scenarios = []
    for bps in sorted({0, 2, 5, 10, cost}):
        for m in MODELS:
            d = results[m] if bps == cost else simulate(p, m, start, cost_bps=bps)
            scenarios.append((m, bps, d.nav.iloc[-1] - 1))
    pd.DataFrame(scenarios, columns=["model", "cost_bps", "total_net_return"]).to_csv(
        out / "cost_sensitivity.csv", index=False
    )
    opens = p.pivot(index="date", columns="asset", values="open")
    event_rows = eligible.loc[
        eligible.event == "earnings", ["date", "asset", "residual", "benchmark"]
    ]
    event_rows.join(
        (opens.shift(-4) / opens.shift(-1) - 1).stack().rename("three_day_return"),
        on=["date", "asset"],
    ).to_csv(out / "earnings_cases.csv", index=False)
    diag = diagnostics(p, start)
    diag.to_csv(out / "quintiles.csv", index=False)
    delta = results["residual"].net_return - results["benchmark"].net_return
    ci = interval(delta) * 10000
    manifest = {
        "signal_start": start,
        "last_open": str(p.date.max().date()),
        "one_way_cost_bps": cost,
        "evaluation_assets": int(eligible.asset.nunique()),
        "hold_sessions": 3,
        "lookback_sessions": 60,
        "price_sha256": hashlib.sha256(Path(prices).read_bytes()).hexdigest(),
        "event_sha256": hashlib.sha256(Path(events).read_bytes()).hexdigest()
        if events
        else None,
        "scored_holdout_rows_by_event": eligible.dropna(subset=["residual"])
        .event.value_counts()
        .to_dict(),
        "mean_daily_net_difference_bps": delta.mean() * 10000,
        "paired_95pct_interval_bps": ci.tolist(),
    }
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    figures(results, diag, out)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", default="data/panel.csv")
    parser.add_argument("--out", default="results")
    parser.add_argument("--start", default="2016-01-04")
    parser.add_argument(
        "--events", help="CSV of asset,known_at with a declared coverage mask"
    )
    parser.add_argument("--cost-bps", type=float, default=5.0)
    args = parser.parse_args()
    print(
        run(args.prices, args.out, args.start, args.events, args.cost_bps)
        .round(4)
        .to_string()
    )
