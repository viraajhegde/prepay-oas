"""Module 3, part 1: today's Treasury curve + Hull-White one-factor Monte Carlo.

Curve:  latest FRED constant-maturity Treasury yields (DGS1MO ... DGS30), treated as continuously
        compounded zero rates and interpolated monthly. (Simplification: these are par yields; a proper
        build bootstraps zeros from them. The difference is a few bp at the long end.)
Model:  dr = (theta(t) - a r) dt + sigma dW, simulated in shifted form so theta never has to be computed:
            r(t) = x(t) + phi(t),   x_{k+1} = x_k e^{-a dt} + sigma sqrt((1 - e^{-2a dt}) / (2a)) Z,   x_0 = 0
            phi(t) = f(0,t) + sigma^2 / (2 a^2) (1 - e^{-a t})^2
        a and sigma are fixed (0.05, 1%). A desk calibrates them to swaption vols.
Test:   the simulation must reprice the input curve: mean_paths exp(-sum r dt) ~= P(0,t). An engine that
        fails this creates fake P&L. Remaining discretization error is removed by moment matching.

Usage (from project root):  python src/rates.py      -> prints the curve-repricing test
Reads:  data/raw/treasury.csv  (FRED: observation_date, DGS1MO, DGS3MO, ..., DGS30)
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TENORS = {"DGS1MO": 1 / 12, "DGS3MO": 0.25, "DGS6MO": 0.5, "DGS1": 1, "DGS2": 2, "DGS5": 5,
          "DGS7": 7, "DGS10": 10, "DGS20": 20, "DGS30": 30}
DT = 1 / 12
A, SIGMA = 0.05, 0.01


@dataclass
class Curve:
    t: np.ndarray       # month-end times in years: 1/12 ... N/12
    z: np.ndarray       # continuously compounded zero rates (decimal)
    asof: str

    @property
    def P(self):        # discount factors P(0, t)
        return np.exp(-self.z * self.t)

    def shifted(self, dy):
        """Parallel shift of the zero curve by dy (decimal)."""
        return Curve(self.t, self.z + dy, self.asof)

    def forwards(self):
        """Instantaneous forwards f(0,t) = -d ln P / dt, by finite difference on the monthly grid."""
        lnP = np.concatenate([[0.0], -self.z * self.t])
        tt = np.concatenate([[0.0], self.t])
        return -np.gradient(lnP, tt)[:-1]       # forward at the START of each month: f(0, t_k), k = 0..N-1


def load_curve(n_months=360):
    df = pd.read_csv(ROOT / "data" / "raw" / "treasury.csv")
    df = df.rename(columns={df.columns[0]: "date"})
    for c in TENORS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    row = df.dropna(subset=list(TENORS)).iloc[-1]          # latest day with every tenor reported
    knots_t = np.array(list(TENORS.values()))
    knots_y = row[list(TENORS)].to_numpy(float) / 100
    t = np.arange(1, n_months + 1) * DT
    return Curve(t, np.interp(t, knots_t, knots_y), str(row["date"]))


def B(tau, a=A):
    return (1 - np.exp(-a * tau)) / a


def simulate(curve, n_paths=1000, a=A, sigma=SIGMA, seed=42, z=None):
    """Hull-White short-rate paths. Returns r (paths x months, rate over month k), x (OU factor at the
    start of each month), and the curve-repricing error before moment matching (bp of yield).
    Pass the same z (standard normals) to every scenario: common random numbers, or noise swamps the risk."""
    n = len(curve.t)
    if z is None:
        h = np.random.default_rng(seed).standard_normal((n_paths // 2, n))
        z = np.vstack([h, -h])                              # antithetic pairs
    x = np.zeros((z.shape[0], n))
    decay, vol = np.exp(-a * DT), sigma * np.sqrt((1 - np.exp(-2 * a * DT)) / (2 * a))
    for k in range(1, n):
        x[:, k] = x[:, k - 1] * decay + vol * z[:, k - 1]
    t_start = curve.t - DT                                  # start of each month
    phi = curve.forwards() + sigma ** 2 / (2 * a ** 2) * (1 - np.exp(-a * t_start)) ** 2
    r = x + phi

    # repricing test, then moment matching: shift each month's rate so mean discount factors hit P(0,t)
    D = np.exp(-np.cumsum(r * DT, axis=1))
    raw_err_bp = 1e4 * (np.log(D.mean(0)) - np.log(curve.P)) / -curve.t     # >0: MC yields above curve
    c = np.log(D.mean(0)) - np.log(curve.P)
    r = r + np.diff(np.concatenate([[0.0], c])) / DT
    return r, x, raw_err_bp, z


def discount_factors(r):
    """D[:, k] = exp(-sum_{u<=k} r_u dt): discounts a cash flow paid at the END of month k."""
    return np.exp(-np.cumsum(r * DT, axis=1))


def main():
    curve = load_curve()
    r, x, err, _ = simulate(curve)
    D = discount_factors(r)
    print(f"Curve as of {curve.asof}:  " + "  ".join(
        f"{m}y {100 * curve.z[12 * m - 1]:.2f}%" for m in (1, 2, 5, 10, 30)))
    print(f"\nHull-White a={A}, sigma={SIGMA:.2%}, {r.shape[0]} paths x {r.shape[1]} months (antithetic)")
    print("Curve repricing, MC yield minus curve yield (bp):")
    for m in (12, 60, 120, 240, 360):
        print(f"  {m // 12:>2}y   raw {err[m - 1]:+6.2f}   after moment matching "
              f"{1e4 * (np.log(D[:, m - 1].mean()) - np.log(curve.P[m - 1])) / -curve.t[m - 1]:+6.2f}")
    print(f"\nShort rate distribution at 5y: 5th/50th/95th pct = "
          + " / ".join(f"{100 * q:.2f}%" for q in np.percentile(r[:, 59], [5, 50, 95])))


if __name__ == "__main__":
    main()