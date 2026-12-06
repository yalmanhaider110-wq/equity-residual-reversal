# Research specification

## Timeline and estimation

At close t the model observes stock return y and contemporaneous market and peer returns. The explanatory variables are observed at the same close and the trade begins at the following open. On the preceding 60 sessions, ordinary least squares estimates an intercept and two factor loadings. Residual volatility uses 57 degrees of freedom. The surprise is the current residual divided by training residual volatility. It measures surprise size and is not a predictive t-statistic.

The market factor is an equal-weight basket of 12 disjoint names. Each sector factor averages the other nine stocks in the same research basket. Both use adjusted close-to-close returns. Singular fits, gaps in training sessions, and effectively zero residual scales make a name ineligible for both signals. The portfolio uses only sectors with at least ten eligible names. Equal signal values sort by asset identifier. A sector with indistinguishable tail boundaries is skipped.

The universe, lookback, holding period and cost assumption are fixed for the reported comparison. The holdout was evaluated retrospectively. The paired interval uses the same resampled dates for both strategies, circular blocks of ten sessions, 2,000 draws and seed 732. It addresses time dependence over short blocks and does not quantify uncertainty about universe choice or costs.

## Execution and accounting

For each new cohort, allocate 50% long and 50% short across qualifying sectors, subject to the name cap. Compute the signed portfolio loading using the market coefficient from each stock's two-factor fit. If its magnitude exceeds 0.10, scale the whole cohort proportionally. This bounds exposure to the fitted market factor conditional on the sector term. It does not control every common risk factor.

At the signal close, mark outstanding shares from that morning’s open to the close. Allocate one third of closing NAV to the new cohort and divide each target dollar position by its closing price. At the next open, mark existing shares, expire completed cohorts and fill the predetermined share orders. Overnight gaps change realized exposure. Preserve shares of surviving cohorts. Buy or sell the difference between target and current shares and charge the assumed cost on the absolute net order value. Drift, offsetting positions and the beta limit cause actual gross exposure to vary. The last three sessions wind down existing positions. Input adjusted prices imply fractional total-return units and reinvested distributions. Missing entry or held-position opens halt the run. Historical halts and delistings require an explicit execution and terminal-settlement dataset before extending the universe.

Daily gross contribution, costs and absolute dollars traded all use previous NAV as denominator. Net daily return equals gross contribution less cost. Cumulative return compounds daily net returns. Drawdown includes initial capital. Sharpe and annualized volatility use 252 sessions and a zero cash rate. Break-even bp equals 10,000 times summed gross daily return divided by summed turnover. This is an arithmetic estimate at the base trajectory. The cost grid separately resimulates holdings and compounded NAV.

## Input data

Supply one CSV row per U.S. equity per exchange session. Maintain one continuous session grid across the panel and include a sufficient training history before the chosen evaluation date.

| Column | Meaning |
|---|---|
| date | New York trading date, YYYY-MM-DD |
| asset | Stable security identifier |
| sector | Classification known on that date |
| open, close | Positive, consistently adjusted opening and closing prices |
| market_return | Same-session broad-market return as a decimal |
| sector_return | Same-session peer return as a decimal, ideally excluding this security |
| session_close | Actual exchange close as an offset-aware timestamp, required for event studies |
| event_covered | Boolean indicating verified earnings-calendar coverage for this asset and date, required for event studies |

For custom events, supply `asset,known_at`. Use the first verified publication time or a documented conservative upper bound. A release published after a close maps to the next observed close, including early closes and intervening holidays. A release exactly at the close is included in that close. Event attribution is used only in diagnostics. The trading rules do not access event labels. False coverage leaves the row unclassified. Omitting the event file leaves every event label unclassified.

```bash
python -m reversal.research --prices data/custom.csv --events data/events.csv --start 2020-01-02 --out scratch-results
```

Quintile diagnostics form buckets within sector and date, before splitting on event status. Forward returns run from open t+1 to open t+1+h. Each table cell reports the arithmetic mean across available observations and its observation count. Overlapping outcomes are dependent. Missing forward endpoints are excluded from the diagnostics and invisible cells have zero observations. The portfolio engine independently rejects missing prices required for trading.

## Source preparation

The reference downloader converts raw opens to the adjusted-close basis by multiplying each raw open by adjusted close divided by raw close. It uses historical symbols as supplied in the frozen archive, including CELG and UTX. It computes returns after aligning the 42 histories and rejects incomplete rows across the fixed period. The New York Stock Exchange calendar supplies early-close and daylight-saving timestamps. The reference universe starts in February 2013 and the published signal evaluation begins in January 2016.

