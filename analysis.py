"""Demand forecasting and capacity planning for a services marketplace.

Daily orders by category are SIMULATED (seeded, labelled as such) with trend,
day-of-week, monthly seasonality and festival spikes. A driver-based
regression forecast (trend + Fourier seasonality + day-of-week + festival
flag) is backtested on a 90-day holdout against a seasonal-naive baseline,
then translated into required partner capacity and scenario plans.
Run: python3 analysis.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(11)
ROOT = Path(__file__).parent
DAYS = pd.date_range("2024-04-01", periods=730, freq="D")  # 2 years
CATS = {  # category: (base daily orders, annual growth, hours per job, seasonal amp)
    "Cleaning": (5200, 0.28, 2.5, 0.16), "Salon": (3600, 0.24, 1.5, 0.12),
    "AC Repair": (2400, 0.20, 1.8, 0.55), "Plumbing": (1900, 0.18, 1.2, 0.08),
    "Painting": (700, 0.30, 14.0, 0.20), "Pest Control": (1800, 0.22, 1.0, 0.18),
}
# Festival windows (Diwali / festive cleaning and salon peak), day offsets.
festival = np.zeros(len(DAYS))
for start in (205, 570):  # late Oct each year in this simulated calendar
    festival[start:start + 14] = 1

frames = []
for cat, (base, growth, hours, amp) in CATS.items():
    t = np.arange(len(DAYS))
    trend = base * (1 + growth) ** (t / 365)
    dow = np.array([0.92, 0.90, 0.94, 0.98, 1.05, 1.28, 1.22])[DAYS.dayofweek]
    season = 1 + amp * np.sin(2 * np.pi * (DAYS.dayofyear - 100) / 365)
    fest = 1 + festival * (0.45 if cat in ("Cleaning", "Salon", "Painting") else 0.10)
    orders = trend * dow * season * fest * rng.normal(1, 0.045, len(DAYS))
    frames.append(pd.DataFrame({"date": DAYS, "category": cat,
                                "orders": np.round(orders).astype(int), "hours_per_job": hours}))
df = pd.concat(frames, ignore_index=True)
df.to_csv(ROOT / "data" / "daily_orders_by_category_simulated.csv", index=False)


def design(dates, fest_flags):
    dates = pd.DatetimeIndex(dates)
    t = (dates - DAYS[0]).days.to_numpy(dtype=float)
    cols = [np.ones(len(dates)), t / 365]
    for k in (1, 2):  # Fourier annual seasonality
        cols += [np.sin(2 * np.pi * k * dates.dayofyear / 365.25),
                 np.cos(2 * np.pi * k * dates.dayofyear / 365.25)]
    for d in range(1, 7):  # day-of-week dummies (Mon = base)
        cols.append((dates.dayofweek == d).astype(float))
    cols.append(np.asarray(fest_flags, dtype=float))
    return np.column_stack(cols)


HOLDOUT, HORIZON = 90, 90
future_dates = pd.date_range(DAYS[-1] + pd.Timedelta(days=1), periods=HORIZON, freq="D")
future_fest = np.zeros(HORIZON)  # next festival window is outside this horizon
results, forecasts = [], []
for cat, (base, growth, hours, amp) in CATS.items():
    s = df[df.category == cat].sort_values("date")
    y = s.orders.to_numpy(dtype=float)
    X = design(s.date, festival)
    beta, *_ = np.linalg.lstsq(X[:-HOLDOUT], y[:-HOLDOUT], rcond=None)
    pred_hold = X[-HOLDOUT:] @ beta
    naive_hold = y[-HOLDOUT - 7:-7]  # same weekday last week
    mape = lambda p: np.mean(np.abs(y[-HOLDOUT:] - p) / y[-HOLDOUT:]) * 100
    beta_full, *_ = np.linalg.lstsq(X, y, rcond=None)
    fut = design(future_dates, future_fest) @ beta_full
    resid_sd = np.std(y[-HOLDOUT:] - pred_hold)
    forecasts.append(pd.DataFrame({
        "date": future_dates, "category": cat, "forecast_orders": np.round(fut).astype(int),
        "lower_80": np.round(fut - 1.28 * resid_sd).astype(int),
        "upper_80": np.round(fut + 1.28 * resid_sd).astype(int), "hours_per_job": hours}))
    results.append(dict(category=cat, holdout_mape_pct=mape(pred_hold),
                        seasonal_naive_mape_pct=mape(naive_hold),
                        forecast_90d_orders=int(fut.sum()),
                        last_90d_actual=int(y[-90:].sum())))
res = pd.DataFrame(results)
res.to_csv(ROOT / "data" / "backtest_and_forecast_summary.csv", index=False)
fc = pd.concat(forecasts, ignore_index=True)
fc.to_csv(ROOT / "data" / "forecast_next_90_days.csv", index=False)

# Capacity plan: partner-hours at 7 productive hours/day, 85% target utilisation.
fc["partner_hours"] = fc.forecast_orders * fc.hours_per_job
daily = fc.groupby("date").partner_hours.sum()
partners_needed = daily / (7 * 0.85)
current_partners = 11200  # simulated current active supply assumption
scenarios = {}
for name, mult in [("base", 1.0), ("marketing_push_+10pct_demand", 1.10),
                   ("price_hike_-6pct_demand", 0.94), ("festival_spike_+25pct_peak_week", None)]:
    need = partners_needed * mult if mult else partners_needed.copy()
    if mult is None:
        need.iloc[60:67] *= 1.25
    scenarios[name] = dict(avg_partners_needed=int(need.mean()), peak_partners_needed=int(need.max()),
                           shortfall_days_vs_current=int((need > current_partners).sum()))
scen = pd.DataFrame(scenarios).T
scen.to_csv(ROOT / "data" / "capacity_scenarios.csv")

print(res.round(2).to_string(index=False))
w_mape = np.average(res.holdout_mape_pct, weights=res.forecast_90d_orders)
w_naive = np.average(res.seasonal_naive_mape_pct, weights=res.forecast_90d_orders)
print(f"\nOrder-weighted holdout MAPE: model {w_mape:.2f}% vs seasonal-naive {w_naive:.2f}%")
print(f"Forecast next 90 days: {fc.forecast_orders.sum():,} orders vs last 90 days "
      f"{res.last_90d_actual.sum():,} ({(fc.forecast_orders.sum()/res.last_90d_actual.sum()-1)*100:+.1f}%)")
print(f"\nCapacity at 7 productive hrs/day, 85% utilisation, current supply {current_partners:,}:")
print(scen.to_string())
peak_day = partners_needed.idxmax()
print(f"\nPeak day {peak_day.date()}: {partners_needed.max():,.0f} partners needed; "
      f"average {partners_needed.mean():,.0f}; shortfall days {(partners_needed > current_partners).sum()} of 90")
