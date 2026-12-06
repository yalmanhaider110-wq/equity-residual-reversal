"""Point-in-time signal construction and event alignment."""

import numpy as np
import pandas as pd

FIELDS = {"date", "asset", "sector", "open", "close", "market_return", "sector_return"}


def prepare(frame):
    missing = FIELDS - set(frame)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    p = frame.copy()
    p["date"] = pd.to_datetime(p.date, format="%Y-%m-%d", errors="raise")
    if p[list(FIELDS)].isna().any().any() or p.duplicated(["date", "asset"]).any():
        raise ValueError("Null required field or duplicate asset/session")
    for col in ["open", "close", "market_return", "sector_return"]:
        p[col] = pd.to_numeric(p[col])
        if not np.isfinite(p[col]).all():
            raise ValueError(f"Nonfinite {col}")
    if (p[["open", "close"]] <= 0).any().any():
        raise ValueError("Adjusted prices must be positive")
    if p.groupby("date").market_return.nunique().max() != 1:
        raise ValueError("Inconsistent market return within session")
    return p.sort_values(["asset", "date"]).reset_index(drop=True)


def event_labels(p, events):
    labels = pd.Series("unclassified", index=p.index)
    if events is None:
        return labels

    def timestamps(values):
        if (
            not values.astype(str)
            .str.contains(r"(?:Z|[+-]\d\d:\d\d)$", regex=True)
            .all()
        ):
            raise ValueError("Timestamp needs explicit UTC offset")
        return pd.to_datetime(values, utc=True, format="mixed")

    if "session_close" not in p:
        raise ValueError("Supply exchange session_close with events")
    close = timestamps(p.session_close)
    calendar = (
        pd.DataFrame({"date": p.date, "cutoff": close})
        .drop_duplicates()
        .sort_values("date")
    )
    if calendar.date.duplicated().any() or not calendar.cutoff.is_monotonic_increasing:
        raise ValueError("Inconsistent exchange close times")
    if not (
        calendar.cutoff.dt.tz_convert("America/New_York").dt.date
        == calendar.date.dt.date
    ).all():
        raise ValueError("Exchange close must match session date")
    cutoff = calendar.cutoff.astype("int64").to_numpy()
    dates = calendar.date.to_numpy()
    release = timestamps(events["known_at"]).astype("int64").to_numpy()
    pos = np.searchsorted(cutoff, release, side="left")
    valid = (pos > 0) & (pos < len(dates))
    pairs = pd.MultiIndex.from_arrays([events.asset[valid], dates[pos[valid]]])
    if "event_covered" not in p or not p.event_covered.isin([True, False]).all():
        raise ValueError("Supply a boolean event_covered for each price row")
    labels.loc[p.event_covered] = "other"
    labels.loc[
        pd.MultiIndex.from_frame(p[["asset", "date"]]).isin(pairs) & p.event_covered
    ] = "earnings"
    labels.loc[p.date == dates[0]] = "unclassified"
    return labels


def score(p, window=60):
    if window < 5:
        raise ValueError("At least five training sessions required")
    sessions = pd.Index(p.date.unique()).sort_values()
    scores = np.full(len(p), np.nan)
    raw = np.full(len(p), np.nan)
    market_beta = np.full(len(p), np.nan)
    for _, g in p.groupby("asset", sort=False):
        days = sessions.get_indexer(g.date)
        y = g.close.pct_change().to_numpy()
        x = np.column_stack((np.ones(len(g)), g.market_return, g.sector_return))
        for i in range(window + 1, len(g)):
            # The first training return also needs a consecutive prior close.
            if days[i] - days[i - window - 1] != window + 1:
                continue
            train = slice(i - window, i)
            beta, _, rank, _ = np.linalg.lstsq(x[train], y[train], rcond=None)
            if rank != 3:
                continue
            errors = y[train] - x[train] @ beta
            sigma = np.sqrt(errors @ errors / (window - 3))
            if sigma <= 1e-10:
                continue
            scores[g.index[i]] = (y[i] - x[i] @ beta) / sigma
            market_beta[g.index[i]] = beta[1]
            raw[g.index[i]] = y[i] - x[i, 2]
    return p.assign(residual=scores, benchmark=raw, market_beta=market_beta)
