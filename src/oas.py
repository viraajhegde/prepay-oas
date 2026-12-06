"""Module 3, part 2: price a mortgage pool with the Module 2 prepayment model on Hull-White paths.

For each rate path:
  mortgage rate_t  = PMMS_today + dy + (B(10)/10) * x_t        (10y yield drives mortgage rates; constant spread)
  incentive_t      = WAC - mortgage rate_{t-1}
  SMM_t            = LightGBM(incentive, age, in-the-money streak, burnout, media effect, ...)  <- tracked ALONG the path
  cash flows       = scheduled interest at the net coupon + scheduled principal + SMM x remaining balance
Price(OAS)         = mean over paths of sum_t CF_t * D_t * exp(-OAS * t)

Burnout and the ITM streak depend on each path's history. That path dependence is why MBS are priced
with Monte Carlo instead of a lattice.

Outputs: OAS at the market price; option cost (static spread minus OAS); effective duration, convexity
and DV01 at constant OAS (+/-25bp, same random draws); price vs parallel shift for the pool and for the
same pool with no prepayment (a non-callable amortizer). Expect NEGATIVE convexity.

Usage (from project root):  python src/oas.py [--price 101] [--wac 6.5] [--net 6.0] [--age 12] [--model models/lgbm_te202212.txt]
Reads:  data/raw/treasury.csv, data/processed/pmms_monthly.parquet, models/lgbm*.txt
Writes: output/chart10_price_vs_shift.png, output/chart11_cpr_paths.png
"""
import argparse
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from model import FEATURES, CAT, PROC, OUT, MODELS
from rates import load_curve, simulate, discount_factors, B, DT

POOL = dict(log_upb=np.log(300_000), fico=750, ltv=75, dti=36, num_units=1,
            purpose="P", occupancy="P", channel="R", first_time_buyer="N", state="CA", property_type="SF")


# ---------------------------------------------------------------- prepayment along paths
def smm_paths(booster, mort, hist, wac, age0, month0):
    """mort: (paths x T) mortgage rate during each future month. hist: last 12 actual PMMS values.
    Builds the path-dependent features month by month, then scores every path-month in one call."""
    n, T = mort.shape
    prev = np.hstack([np.tile(hist, (n, 1)), mort])[:, 11:11 + T]          # rate in month t-1
    inc = 100 * (wac - prev)                                               # incentive, bp
    win = np.hstack([np.tile(hist, (n, 1)), mort])
    rolling_min = np.stack([win[:, t:t + 12].min(1) for t in range(T)], axis=1)
    rate_vs_low = np.where(inc > 0, prev - rolling_min, 1.0)              # gated media effect, as in training

    itm = inc > 50
    streak = np.zeros((n, T))
    burn = np.zeros((n, T))
    run, count = np.zeros(n), np.zeros(n)
    for t in range(T):
        burn[:, t] = np.where(inc[:, t] > 0, count, 0)                   # prior ITM months, only counts if ITM now
        run = np.where(itm[:, t], run + 1, 0)
        streak[:, t] = run
        count += itm[:, t]

    X = pd.DataFrame({
        "incentive_bp": inc.ravel(),
        "loan_age": np.tile(age0 + np.arange(1, T + 1), n),
        "burnout_itm": burn.ravel(),
        "itm_streak": streak.ravel(),
        "rate_vs_12m_low": rate_vs_low.ravel(),
        "moy": np.tile((month0 - 1 + np.arange(T)) % 12 + 1, n),
        **{k: v for k, v in POOL.items() if k not in CAT},
    })
    cats = dict(zip(CAT, booster.pandas_categorical))
    for c in CAT:
        X[c] = pd.Categorical([POOL[c]] * len(X), categories=cats[c])
    return booster.predict(X[FEATURES]).reshape(n, T)


# ---------------------------------------------------------------- cash flows and pricing
def cash_flows(smm, wac, net, term_left, face=100.0):
    """Pool cash flows per path and month for a level-pay pool; also returns balance for WAL."""
    n, T = smm.shape
    c = wac / 1200
    bal = np.full(n, face)
    cf, bals = np.zeros((n, T)), np.zeros((n, T))
    for t in range(T):
        rem = term_left - t
        pmt = bal * c / (1 - (1 + c) ** -rem)
        sched = pmt - bal * c
        prepay = smm[:, t] * (bal - sched)
        cf[:, t] = bal * net / 1200 + sched + prepay      # investor receives the NET coupon
        bal = bal - sched - prepay
        bals[:, t] = bal
    return cf, bals


def price(cf, D, oas):
    t = np.arange(1, cf.shape[1] + 1) * DT
    return (cf * D * np.exp(-oas * t)).sum(1).mean()


def wal(cf_principal_bal, face=100.0):
    """Weighted average life (years) from the balance path: sum of principal paid x time / face."""
    bal = np.hstack([np.full((cf_principal_bal.shape[0], 1), face), cf_principal_bal])
    prin = -np.diff(bal, axis=1)
    t = np.arange(1, prin.shape[1] + 1) * DT
    return ((prin * t).sum(1) / face).mean()


def cpr(smm):
    return 1 - (1 - smm) ** 12


# ---------------------------------------------------------------- scenarios
class Engine:
    def __init__(self, booster, curve, pmms, wac, net, age, n_paths):
        self.booster, self.curve, self.wac, self.net, self.age = booster, curve, wac, net, age
        self.T = 360 - age
        self.curve = curve.__class__(curve.t[:self.T], curve.z[:self.T], curve.asof)
        self.hist = pmms["pmms"].to_numpy()[-12:]
        self.pmms0 = self.hist[-1]
        self.month0 = pd.Timestamp(pmms["month"].iloc[-1]).month % 12 + 1
        self.n_paths = n_paths
        self.z = None

    def run(self, dy=0.0, prepay=True):
        r, x, err, self.z = simulate(self.curve.shifted(dy), self.n_paths, z=self.z)
        D = discount_factors(r)
        mort = self.pmms0 + 100 * dy + 100 * (B(10) / 10) * x               # percent
        smm = smm_paths(self.booster, mort, self.hist, self.wac, self.age, self.month0) if prepay \
            else np.zeros_like(mort)
        cf, bals = cash_flows(smm, self.wac, self.net, self.T)
        return dict(D=D, smm=smm, cf=cf, bals=bals, err=err, mort=mort)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--price", type=float, default=101.0)
    ap.add_argument("--wac", type=float, default=6.5)
    ap.add_argument("--net", type=float, default=6.0)
    ap.add_argument("--age", type=int, default=12)
    ap.add_argument("--paths", type=int, default=1000)
    ap.add_argument("--model", default=None)
    a = ap.parse_args()

    model_file = a.model or next(str(p) for p in [MODELS / "lgbm_te202212.txt", MODELS / "lgbm.txt"] if p.exists())
    booster = lgb.Booster(model_file=model_file)
    pmms = pd.read_parquet(PROC / "pmms_monthly.parquet")
    eng = Engine(booster, load_curve(), pmms, a.wac, a.net, a.age, a.paths)

    base = eng.run()
    oas = brentq(lambda s: price(base["cf"], base["D"], s) - a.price, -0.05, 0.15)

    # option cost: same cash flows with SMM frozen at the base-case average path (no rate response)
    smm_static = np.tile(base["smm"].mean(0), (eng.n_paths, 1))
    cf_static, _ = cash_flows(smm_static, a.wac, a.net, eng.T)
    static = brentq(lambda s: price(cf_static, base["D"], s) - a.price, -0.05, 0.15)

    # effective duration / convexity at constant OAS
    dy = 0.0025
    up, dn = eng.run(+dy), eng.run(-dy)
    p0, pu, pd_ = a.price, price(up["cf"], up["D"], oas), price(dn["cf"], dn["D"], oas)
    dur = (pd_ - pu) / (2 * p0 * dy)
    cvx = (pu + pd_ - 2 * p0) / (p0 * dy ** 2) / 100      # market convention (per 100bp^2)

    print(f"Model: {model_file}   curve as of {eng.curve.asof}   PMMS today {eng.pmms0:.2f}%")
    print(f"Pool: ${a.price:.2f} price, WAC {a.wac:.2f}%, net {a.net:.2f}%, age {a.age}m, "
          f"{eng.n_paths} paths x {eng.T} months")
    print(f"Curve repricing error before moment matching, max |bp|: {np.abs(base['err']).max():.2f}\n")
    print(f"  OAS               {1e4 * oas:8.1f} bp")
    print(f"  Static spread     {1e4 * static:8.1f} bp   (SMM frozen at the base-case average path)")
    print(f"  Option cost       {1e4 * (static - oas):8.1f} bp")
    print(f"  Eff. duration     {dur:8.2f}")
    print(f"  Eff. convexity    {cvx:8.2f}")
    print(f"  DV01 per $1MM     ${p0 * dur * 1e-4 / 100 * 1e6:8,.0f}")
    print(f"  Lifetime CPR      {100 * cpr(base['smm']).mean():8.1f}   WAL {wal(base['bals']):.2f}y")

    # price vs parallel shift at constant OAS: pool vs the same pool with no prepayment option
    shifts = np.arange(-200, 201, 50)
    rows = []
    for s in shifts:
        sc = base if s == 0 else eng.run(s / 1e4)
        nc = eng.run(s / 1e4, prepay=False)
        rows.append(dict(shift_bp=s, mbs=price(sc["cf"], sc["D"], oas), noncall=price(nc["cf"], nc["D"], oas),
                         cpr=100 * cpr(sc["smm"]).mean(), wal=wal(sc["bals"])))
    t = pd.DataFrame(rows)
    print("\n", t.round(2).to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t["shift_bp"], t["mbs"], marker="o", lw=2, label="Mortgage pool (prepayment model)")
    ax.plot(t["shift_bp"], t["noncall"], marker="o", lw=2, ls="--", label="Same pool, no prepayment (non-callable)")
    ax.axhline(100, color="grey", lw=0.8)
    ax.set_title(f"Negative convexity: price vs parallel rate shift at constant OAS ({1e4 * oas:.0f}bp)")
    ax.set_xlabel("Parallel shift in the Treasury curve (bp)")
    ax.set_ylabel("Price (per 100 face)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "chart10_price_vs_shift.png", dpi=150)

    fig, ax = plt.subplots(figsize=(9, 5))
    yrs = np.arange(1, eng.T + 1) / 12
    c = 100 * cpr(base["smm"])
    for i in range(0, eng.n_paths, max(1, eng.n_paths // 40)):
        ax.plot(yrs, c[i], color="tab:blue", alpha=0.15, lw=0.8)
    ax.plot(yrs, c.mean(0), color="black", lw=2, label="mean across paths")
    ax.fill_between(yrs, *np.percentile(c, [5, 95], axis=0), color="tab:blue", alpha=0.15, label="5th-95th pct")
    ax.set_title("Projected CPR along Hull-White rate paths (base case)")
    ax.set_xlabel("Years from today")
    ax.set_ylabel("CPR (%)")
    ax.set_xlim(0, 15)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "chart11_cpr_paths.png", dpi=150)


if __name__ == "__main__":
    main()