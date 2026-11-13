"""Seasoning ramp (Chart 4) and burnout (Chart 5). Also saves the feature panel Module 2 trains on.

Seasoning: CPR vs loan age, out-of-the-money months only (incentive < 0) -> isolates turnover from refis.
Burnout:   burnout_months = # of PRIOR months the loan had incentive > 50bp and didn't prepay.
           Compare S-curves across burnout groups: same incentive, more missed chances -> slower.

Usage (from project root):  python src/seasoning_burnout.py   (run scurve.py first: it builds pmms_monthly.parquet)
Writes: data/processed/panel_feat.parquet, output/chart4_seasoning.png, output/chart5_burnout.png
"""
from pathlib import Path
import duckdb
import matplotlib.pyplot as plt
from scurve import build, PROC, OUT

MIN_LOANS = 2000
BURNOUT_BINS = """CASE WHEN burnout_months = 0 THEN '0'
                       WHEN burnout_months <= 6 THEN '1-6'
                       WHEN burnout_months <= 12 THEN '7-12'
                       ELSE '13+' END"""


def save_features(con):
    rel = build(con)
    con.register("rel", rel)
    out = PROC / "panel_feat.parquet"
    con.execute(f"""
        COPY (
            SELECT *,
                   coalesce(sum((incentive_bp > 50)::INTEGER) OVER (
                       PARTITION BY loan_id ORDER BY period
                       ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0) AS burnout_months
            FROM rel ORDER BY loan_id, period
        ) TO '{out}' (FORMAT parquet)""")
    return out


def cpr_sql(src, cols, where="TRUE"):
    g = ", ".join(cols)
    return f"""
        SELECT {g}, count(*) AS loans,
               1 - pow(1 - sum(prepay_upb) / sum(prev_upb), 12) AS cpr
        FROM {src} WHERE {where}
        GROUP BY {g} HAVING count(*) >= {MIN_LOANS} ORDER BY {g}"""


def main():
    OUT.mkdir(exist_ok=True)
    con = duckdb.connect()
    feat = f"'{save_features(con)}'"

    # Chart 4: seasoning ramp
    s = con.sql(cpr_sql(feat, ["loan_age"], "incentive_bp < 0 AND loan_age <= 60")).df()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(s["loan_age"], 100 * s["cpr"], marker="o", ms=3, lw=1.8)
    ax.set_title("Seasoning ramp: CPR vs loan age (out-of-the-money months only)")
    ax.set_xlabel("Loan age (months)")
    ax.set_ylabel("CPR (%)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "chart4_seasoning.png", dpi=150)

    # Chart 5: burnout — S-curve by number of prior in-the-money months
    b = con.sql(cpr_sql(f"(SELECT *, {BURNOUT_BINS} AS burnout_grp FROM {feat})",
                        ["burnout_grp", "bucket"], "bucket > 0")).df()
    fig, ax = plt.subplots(figsize=(9, 5))
    for grp in ["0", "1-6", "7-12", "13+"]:
        d = b[b["burnout_grp"] == grp]
        ax.plot(d["bucket"], 100 * d["cpr"], marker="o", lw=1.8, label=grp)
    ax.set_title("Burnout: S-curve by prior months in the money (>50bp) without prepaying")
    ax.set_xlabel("Incentive, bp")
    ax.set_ylabel("CPR (%)")
    ax.legend(title="Prior ITM months")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "chart5_burnout.png", dpi=150)

    print(s[s["loan_age"].isin([1, 3, 6, 12, 18, 24, 36, 48, 60])].to_string(index=False))
    print(b.pivot(index="bucket", columns="burnout_grp", values="cpr")[["0", "1-6", "7-12", "13+"]].round(3))


if __name__ == "__main__":
    main()