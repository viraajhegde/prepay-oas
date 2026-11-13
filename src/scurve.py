"""S-curve: CPR vs refi incentive (Chart 2), and split by loan-size tercile (Chart 3).

incentive = loan's current rate - PMMS 30yr rate, lagged one month (refis take 30-60 days to close)

Usage (from project root):  python src/scurve.py
Reads:  data/processed/panel.parquet, orig.parquet, data/raw/MORTGAGE30US.csv
Writes: data/processed/pmms_monthly.parquet, output/chart2_scurve.png, output/chart3_scurve_by_size.png
"""
from pathlib import Path
import duckdb
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "output"
BUCKET_BP = 25
CLIP_BP = 200
MIN_LOANS = 2000


def load_pmms():
    df = pd.read_csv(ROOT / "data" / "raw" / "MORTGAGE30US.csv")
    df.columns = ["date", "pmms"]                       # FRED: observation_date / DATE, MORTGAGE30US
    df["date"] = pd.to_datetime(df["date"])
    df["pmms"] = pd.to_numeric(df["pmms"], errors="coerce")
    m = df.set_index("date")["pmms"].resample("MS").mean().dropna().reset_index()
    m.columns = ["month", "pmms"]
    m.to_parquet(PROC / "pmms_monthly.parquet")
    return m


def build(con):
    """Panel + incentive (bp, bucketed) + loan-size tercile."""
    return con.sql(f"""
        WITH x AS (
            SELECT p.*, o.orig_upb,
                   round((p.current_rate - r.pmms) * 100) AS incentive_bp,
                   ntile(3) OVER (ORDER BY o.orig_upb)   AS size_tercile
            FROM '{PROC / "panel.parquet"}' p
            JOIN '{PROC / "orig.parquet"}' o USING (loan_id)
            JOIN '{PROC / "pmms_monthly.parquet"}' r ON r.month = p.month - INTERVAL 1 MONTH
        )
        SELECT *, greatest(-{CLIP_BP}, least({CLIP_BP},
                  floor(incentive_bp / {BUCKET_BP}) * {BUCKET_BP} + {BUCKET_BP} / 2)) AS bucket
        FROM x""")


def cpr_by(con, rel, cols):
    g = ", ".join(cols)
    return con.sql(f"""
        SELECT {g}, count(*) AS loans,
               1 - pow(1 - sum(prepay_upb) / sum(prev_upb), 12) AS cpr
        FROM rel GROUP BY {g} HAVING count(*) >= {MIN_LOANS} ORDER BY {g}""").df()


def main():
    OUT.mkdir(exist_ok=True)
    load_pmms()
    con = duckdb.connect()
    rel = build(con)
    con.register("rel", rel)

    s = cpr_by(con, rel, ["bucket"])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(s["bucket"], 100 * s["cpr"], marker="o", lw=2)
    ax.axvline(0, color="grey", lw=0.8, ls="--")
    ax.set_title("Prepayment S-curve: CPR vs refi incentive")
    ax.set_xlabel("Incentive = note rate − PMMS(t−1), bp  (ends clipped at ±200)")
    ax.set_ylabel("CPR (%)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "chart2_scurve.png", dpi=150)

    t = cpr_by(con, rel, ["size_tercile", "bucket"])
    labels = {1: "Small", 2: "Medium", 3: "Large"}
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, d in t.groupby("size_tercile"):
        ax.plot(d["bucket"], 100 * d["cpr"], marker="o", lw=1.8, label=labels[k])
    ax.axvline(0, color="grey", lw=0.8, ls="--")
    ax.set_title("S-curve by original loan size (terciles)")
    ax.set_xlabel("Incentive, bp")
    ax.set_ylabel("CPR (%)")
    ax.legend(title="Loan size")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "chart3_scurve_by_size.png", dpi=150)

    print(s.to_string(index=False))
    print(t.pivot(index="bucket", columns="size_tercile", values="cpr").rename(columns=labels).round(3))
    print(con.sql("SELECT size_tercile, min(orig_upb) lo, max(orig_upb) hi FROM rel GROUP BY 1 ORDER BY 1").df())


if __name__ == "__main__":
    main()