"""Recalibration test: how much does one extra year of rate-shock data fix the lock-in miss?

Compares the model trained through Dec 2021 with the one trained through Dec 2022, on the same 2023+ window.

Usage (from project root):
    python src/model.py
    python src/model.py --train-end 202212
    python src/compare.py
Writes: output/chart9_recalibration.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from model import PROC, OUT, agg

RUNS = {"trained thru 2021": "", "trained thru 2022": "_te202212"}
EVAL_FROM = pd.Timestamp("2023-01-01")


def main():
    series, rows = {}, []
    for label, tag in RUNS.items():
        df = pd.read_parquet(PROC / f"model_preds{tag}.parquet")
        df["month"] = pd.to_datetime(df["month"])
        t = agg(df[df["month"] >= "2022-01-01"], "month", ["logit", "lgbm"])
        series[label] = t
        e = t[t.index >= EVAL_FROM]
        for m in ["logit", "lgbm"]:
            err = 100 * (e[m] - e["actual"])
            rows.append({"run": label, "model": m, "actual_CPR": 100 * e["actual"].mean(),
                         "pred_CPR": 100 * e[m].mean(), "bias_pts": err.mean(),
                         "RMSE_pts": np.sqrt((err ** 2).mean())})

    print(f"\nEvaluation window: {EVAL_FROM:%b %Y} onward (out-of-sample for both runs)\n")
    print(pd.DataFrame(rows).round(2).to_string(index=False))

    fig, ax = plt.subplots(figsize=(11, 5))
    base = next(iter(series.values()))
    ax.plot(base.index, 100 * base["actual"], color="black", lw=2.2, label="actual")
    styles = {"trained thru 2021": ("tab:orange", "--"), "trained thru 2022": ("tab:orange", "-")}
    for label, t in series.items():
        c, ls = styles[label]
        ax.plot(t.index, 100 * t["lgbm"], color=c, ls=ls, lw=1.8, label=f"LightGBM, {label}")
    ax.axvspan(pd.Timestamp("2022-01-01"), EVAL_FROM, color="grey", alpha=0.12)
    ax.text(pd.Timestamp("2022-02-01"), ax.get_ylim()[1] * 0.93,
            "2022: in-sample for\nthe recalibrated run", color="grey", fontsize=9)
    ax.set_title("Recalibration: does one year of rate-shock data close the lock-in gap?")
    ax.set_ylabel("CPR (%)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "chart9_recalibration.png", dpi=150)


if __name__ == "__main__":
    main()
    