# Services Marketplace Demand Forecasting and Capacity-Planning Model

Driver-based forecasting for a services marketplace: daily orders by
category forecast 90 days ahead, backtested honestly against a baseline,
then translated into partner capacity and scenario plans. Built for Business
Finance / FP&A work: forecasting, scenario planning, and linking operating
metrics to financial planning and resource allocation.

**Data: simulated and labelled as such.** 730 days x 6 categories of daily
orders with trend, day-of-week, annual seasonality and festival spikes,
generated with a fixed seed in `analysis.py`. No company data are used and
no production result is claimed.

## Method
- Per-category regression on trend, Fourier annual seasonality (2 harmonics),
  day-of-week dummies and a festival flag, fit by least squares in NumPy.
- 90-day holdout backtest against a seasonal-naive baseline (same weekday
  last week), reported per category, not just in aggregate.
- Capacity translation: forecast orders x hours per job, at 7 productive
  hours per partner-day and 85% target utilisation, against a simulated
  current supply of 11,200 partners. Scenarios: base, +10% marketing push,
  -6% demand from a price hike, and a +25% festival peak week.

## Findings (simulated data, real arithmetic)
- Order-weighted holdout MAPE 5.59% for the model vs 5.75% seasonal-naive.
  The model wins in 5 of 6 categories (Salon 3.96%, Plumbing 3.95%,
  Pest Control 4.10%, Painting 4.17%, Cleaning 4.70%) and loses badly in
  AC Repair (12.19% vs 6.98% naive): weather-driven demand needs a
  temperature driver the calendar alone cannot supply. Reporting only the
  aggregate would have hidden the one category that needs different data.
- Next-90-day forecast is 2,458,707 orders, 30.9% above the last 90 days,
  driven by seasonal uplift into summer categories rather than trend alone.
  A flat run-rate plan would under-supply the peak.
- Capacity: average need 11,109 partners but peak-day need 13,916, with
  36 of 90 days above current supply. The constraint is peak days, not the
  average. A +10% marketing push lifts shortfall days to 65 and peak need
  to 15,307, so marketing spend should be gated on partner onboarding;
  a price hike that trims demand 6% cuts shortfall days to 24.

## Decision use
Hire and roster to the peak-week forecast with the 80% interval as buffer,
sequence marketing pushes after supply is onboarded, and add weather data
before trusting the AC Repair forecast for capacity commitments.

## Limitations
Simulated demand with known structure, so MAPE is optimistic versus real
marketplace data; no price, marketing-spend, weather or competitor drivers;
hours per job and utilisation are fixed assumptions; festival dates are
illustrative.

## Run
```bash
pip install pandas numpy
python3 analysis.py
```
Outputs in `data/`: daily orders, backtest and forecast summary, 90-day
forecast with 80% intervals, capacity scenarios.
