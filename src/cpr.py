"""Realized SMM/CPR by vintage over calendar time (Chart 1).

Usage (from project root):  python src/cpr.py
Reads:  data/processed/panel.parquet
Writes: data/processed/cpr_by_vintage.parquet, output/chart1_cpr_by_vintage.png
"""
from pathlib import Path
import duckdb
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "output"
MIN_LOANS = 1000   # drop months where a vintage has too few live loans for a stable rate


def cpr_by(con, group_cols):
    """Balance-weighted SMM and CPR: SMM = prepaid UPB / UPB alive at start of month."""
    g = ", ".join(group_cols)
    return con.sql(f"""
        SELECT {g},
               count(*)                          AS loans,
               sum(prev_upb)                     AS start_upb,
               sum(prepay_upb)                   AS prepaid_upb,
               sum(prepay_upb) / sum(prev_upb)   AS smm,
               1 - pow(1 - sum(prepay_upb) / sum(prev_upb), 12) AS cpr
        FROM '{PROC / "panel.parquet"}'
        GROUP BY {g} HAVING count(*) >= {MIN_LOANS}
        ORDER BY {g}""").df()


def main():
    OUT.mkdir(exist_ok=True)
    con = duckdb.connect()
    df = cpr_by(con, ["vintage", "month"])
    df.to_parquet(PROC / "cpr_by_vintage.parquet")

    fig, ax = plt.subplots(figsize=(11, 5))
    for v, d in df.groupby("vintage"):
        ax.plot(d["month"], 100 * d["cpr"], label=str(v), lw=1.6)
    ax.set_title("Realized CPR by vintage — Freddie Mac 30yr fixed, 50K-loan samples")
    ax.set_ylabel("CPR (%)")
    ax.legend(title="Vintage")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "chart1_cpr_by_vintage.png", dpi=150)

    # peak and recent CPR per vintage, for the README
    print(df.groupby("vintage").apply(lambda d: d.loc[d["cpr"].idxmax(), ["month", "cpr"]]))
    print(df[df["month"] >= "2023-01-01"].groupby("vintage")["cpr"].mean().rename("avg_cpr_2023+"))


if __name__ == "__main__":
    main()