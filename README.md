# prepay-oas: from loan tape to option-adjusted value

An end-to-end agency MBS analytics pipeline on 200,000 Freddie Mac loans:
**loan data → realized prepayment research → loan-level prepayment model → Hull-White Monte Carlo → OAS, duration, convexity.**

## Results at a glance

- **Refi incentive dominates prepayment.** Speeds are flat at 6–7 CPR when out of the money, climb steeply between +25 and +100bp, and peak at about 44 CPR. Large loans prepay **2.5×** faster than small ones when in the money, and slower when out of the money.
- **The model tracks a full rate cycle, and a regime change shows where it breaks.** LightGBM trained on the 2019–21 refi wave tracks it closely but overpredicts post-2023 speeds by **4.3 CPR points**: lock-in at 200–300bp out of the money never appears in that training data. Retraining with one year of rate-shock data cuts the bias to **0.7 points** (RMSE from 4.3 to 1.1).
- **Pricing on Hull-White paths shows negative convexity.** For a 6.0% pool at 101: OAS **25.7bp**, of which the borrower's option costs **60.5bp** of an 86bp static spread. Effective duration is 3.78 and convexity **−2.27**. Down 200bp the pool gains 3.4 points while a non-callable equivalent gains 27.4, and WAL swings from 1.9 to 10.5 years.
![Negative convexity](output/chart10_price_vs_shift.png)

---

## 1. Data

- **Freddie Mac Single-Family Loan-Level Dataset**, sample files for the 2018–2021 vintages: 200,000 loans and 9.33M loan-months of performance from Jan 2018 to Jun 2026, using the July 2026 file layout (31 origination fields, 35 performance fields).
  These vintages span the 2020–21 refi wave and the 2022 rate shock, which makes a natural regime-change test.
- **Rates (FRED):** `MORTGAGE30US` (weekly 30-year mortgage rate from the PMMS survey, averaged to monthly) and the daily Treasury curve `DGS1MO`–`DGS30`.
- **Data handling:**
  - Vintage comes from the loan ID (`F19Q1…`), not the first-payment date, which lags origination by 1–2 months.
  - Balances reported as $0 in a loan's early months are filled with the original balance.
  - In the payoff month, the prepaid amount is the prior month's balance.
  - Exits for credit events (`02`/`03`/`09`), loan sales (`15`/`16`) and removals (`96`) are **censored**, not counted as prepayments.
- **Freddie's terms prohibit redistribution, so the loan data is not in this repo.** Registering at Freddie Mac's Clarity site gives access to the same files.

## 2. Realized prepayment research

| | Finding |
|---|---|
| ![](output/chart1_cpr_by_vintage.png) | **CPR by vintage.** In the same calendar months (2020–21), four coupons prepaid at very different speeds: the 4.67% (2018) and 4.42% (2019) vintages peaked near **54 CPR**, 3.37% (2020) near 25, and 2.93% (2021) near 6. After the 2022 shock every vintage converges to a **3–7 CPR turnover floor**. |
| ![](output/chart2_scurve.png) | **S-curve.** Flat at 6–7 CPR below 0bp of incentive. About a 25bp threshold before borrowers react, roughly a tripling of speeds from +25 to +100bp, and a peak near 44 CPR at +160bp. It turns down at the top, where the remaining loans are partly ones that already passed on refinancing. |
| ![](output/chart3_scurve_by_size.png) | **Loan size.** At +112bp, small / medium / large loans run 19.8 / 35.1 / **48.7** CPR, since fixed refi costs matter less on large balances. At −200bp the order reverses (5.5 / 4.5 / 3.7): bigger balances are more locked in. |

**Seasoning** (chart 4): speeds ramp from about 0.5 to 7 CPR over the first year, much faster than the 30-month PSA convention, then plateau around 4.5–5.

**Burnout** (chart 5) came out reversed versus the textbook, for two reasons:
- Loans in their first month in the money are slowest, because a refi takes 30–60 days to close.
- Loans with 13+ prior in-the-money months are fastest at very high incentive, which is a 2021 calendar effect.

Once those are separated, burnout does appear at moderate incentive: 7–12 prior months runs 38.5–43.8 CPR versus 34.5–37.8 for 13+. That's why the model uses separate response-ramp and burnout features rather than one.

## 3. Loan-level prepayment model

**Target:** monthly voluntary payoff (a hazard model). The predicted probability is the loan's SMM.

**Features:**
- incentive (note rate − last month's mortgage rate)
- loan age
- current in-the-money streak
- burnout (prior months more than 50bp in the money without prepaying)
- a media-effect term: how far rates sit above their 12-month low
- log loan size, FICO, LTV, DTI, month of year, purpose, occupancy, channel, state, property type

**Models:**
- A **logistic regression with splines** as the interpretable baseline.
- **LightGBM with monotone constraints**: more incentive can never slow prepays, and more burnout can never speed them up.

Non-prepay months are downsampled 1-in-10 and weighted back up.

**Validation is out of time**, and models are judged mainly on **aggregate CPR tracking**, as desks do, with AUC as secondary.

![Tracking](output/chart6_tracking_by_month.png)

**Two feature-design lessons from the test period:**
1. *Ramp and burnout features leaked the refi era into the lock-in era.* After 2022 the model still saw loans with long in-the-money histories and predicted refi-wave speeds. Fix: those features only act while the loan is in the money.
2. *The media effect misfired.* In 2024–26, rates hit new 12-month lows around 6%, which means nothing to a borrower with a 3% mortgage, but in training "new low" always coincided with big refi incentive. Fix: the feature only applies when incentive > 0. This removed overprediction spikes at every rate dip (`chart6_v1` vs `chart6`).

**Recalibration test** (`compare.py`): same Jan 2023+ evaluation window for both runs; actual CPR 4.32.

| Trained through | Model | Predicted CPR | Bias (pts) | RMSE (pts) |
|---|---|---|---|---|
| Dec 2021 | logit | 12.78 | +8.46 | 8.62 |
| Dec 2021 | LightGBM | 8.57 | +4.26 | 4.32 |
| Dec 2022 | logit | 6.47 | +2.16 | 2.26 |
| Dec 2022 | **LightGBM** | **5.01** | **+0.70** | **1.08** |

![Recalibration](output/chart9_recalibration.png)

The miss came from **regime coverage, not model form**: one year of lock-in data was enough to track the next three and a half years, including the seasonal cycle. The remaining error is at winter troughs. Under lock-in, prepayment is almost entirely home sales, which are more seasonal than refis.

## 4. Hull-White Monte Carlo OAS engine

1. **Curve:** the Treasury curve as of 2026-11-10 (1y 4.56%, 10y 4.98%, 30y 5.35%), interpolated monthly.
2. **Rates:** Hull-White one-factor, `dr = (θ(t) − a·r)dt + σ dW` with a = 0.05 and σ = 1%. It's simulated in shifted form (r = x + φ) with 1,000 antithetic paths over 348 months.
3. **Repricing test:** the Monte Carlo average discount factor matches the input curve to within **3.5bp** at 1y+ before correction, and exactly after moment matching.
4. **Mortgage rate on each path:** today's mortgage rate (7.14%) + (B(10)/10)·x(t), i.e. the 10-year yield drives mortgage rates at a constant spread.
5. **Prepayments:** the recalibrated LightGBM is scored on every path and month. Burnout and the in-the-money streak are **tracked along each path**, and that path dependence is why MBS are priced with Monte Carlo rather than a tree.
6. **Pricing:** the investor receives the net coupon plus scheduled and prepaid principal. OAS is solved at the market price. Option cost = static spread (prepayments frozen at the base-case average path) − OAS. Duration and convexity come from ±25bp shocks at constant OAS using **the same random draws**.

**Pool:** WAC 6.50%, net coupon 6.00%, 12 months seasoned, price 101.

| OAS | Static spread | Option cost | Eff. duration | Eff. convexity | DV01 / $1MM | WAL |
|---|---|---|---|---|---|---|
| 25.7bp | 86.2bp | 60.5bp | 3.78 | −2.27 | $381 | 5.87y |

| Shift | −200 | −100 | 0 | +100 | +200 |
|---|---|---|---|---|---|
| Pool price | 104.35 | 103.52 | 101.00 | 96.18 | 89.89 |
| Non-callable | 133.44 | 118.59 | 106.07 | 95.46 | 86.42 |
| CPR | 38.1 | 29.5 | 20.8 | 13.9 | 9.0 |
| WAL (yrs) | 1.9 | 3.4 | 5.9 | 8.2 | 10.5 |

![CPR paths](output/chart11_cpr_paths.png)

Across paths, speeds split between a **3–10 CPR lock-in regime** and **40–65 CPR refi waves**. Because the S-curve is convex in rates, average speed rises with rate volatility alone, which is why OAS is so sensitive to the volatility assumption.

## Limitations

- **Agency fixed-rate loans only.** Non-agency and re-performing borrowers respond less to refi incentive because they're credit-constrained.
- **No current-LTV feature.** Home price appreciation drives cash-out refis and turnover; adding it would use the FHFA house price index.
- **Representative-loan pricing.** The pool is priced as one $300K CA loan with FICO 750, not loan by loan, so pool-level burnout from borrower heterogeneity isn't captured.
- **Assumed price.** OAS is solved from a price of 101. With mortgage rates at 7.14%, a 6.5% WAC pool is about 64bp out of the money and would likely trade below par.
- **Simplified rates:**
  - Hull-White a and σ are fixed rather than calibrated to swaption volatilities.
  - Par yields are treated as zero rates.
  - The mortgage–Treasury spread is constant.
- **Hard 50bp threshold** on the in-the-money streak makes individual paths spiky. A decaying streak would be more realistic.
- **Full payoffs only.** Partial prepayments (curtailments) are not modeled.

## Next steps

- A coupon stack at constant OAS: price, duration and convexity across 5.5–8% WACs, to show premium price compression without assuming a price.
- Calibrate Hull-White to the swaption volatility surface and bootstrap a proper zero curve.
- Add current LTV, a seasonality × lock-in interaction and a decaying streak.
- Extend to credit: default and loss severity by FICO and LTV, using the excluded zero-balance codes.

## Running it

```bash
pip install -r requirements.txt
# put Freddie sample_orig_YYYY.txt / sample_perf_YYYY.txt in data/raw/sample_YYYY/,
# MORTGAGE30US.csv and treasury.csv (DGS1MO..DGS30) in data/raw/
python src/load.py                       # raw pipe-delimited files -> named, typed parquet
python src/panel.py                      # loan-month panel, prepay flags, censoring
python src/cpr.py                        # chart 1
python src/scurve.py                     # charts 2-3
python src/seasoning_burnout.py          # charts 4-5, feature panel
python src/model.py                      # train <= 2021, test 2022+ (charts 6-8)
python src/model.py --train-end 202212   # recalibrated model
python src/compare.py                    # chart 9
python src/rates.py                      # Hull-White curve-repricing test
python src/oas.py                        # OAS, option cost, duration, convexity (charts 10-11)
```

Stack: DuckDB (SQL over the 9.3M-row panel), pandas, NumPy, SciPy, scikit-learn, LightGBM, matplotlib.
