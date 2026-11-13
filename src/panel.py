"""Build the loan-month panel: one row per loan per month the loan was alive at the start of the month.

Usage (from project root):  python src/panel.py
Reads:  data/processed/orig.parquet, perf.parquet
Writes: data/processed/panel.parquet
"""
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

PANEL_SQL = f"""
WITH p AS (
    SELECT p.loan_id, p.period, p.loan_age, p.months_to_maturity, p.current_rate, p.zero_bal_code,
           p.dq_status, o.orig_upb,
           -- UPB can be 0 in a loan's first months before it's reported; fill with original UPB
           CASE WHEN p.current_upb = 0 AND p.zero_bal_code IS NULL THEN o.orig_upb
                ELSE p.current_upb END AS upb
    FROM '{PROC / "perf.parquet"}' p
    JOIN '{PROC / "orig.parquet"}' o USING (loan_id)
),
l AS (
    SELECT *,
           -- balance at start of month; first observed month falls back to original UPB
           COALESCE(LAG(upb) OVER (PARTITION BY loan_id ORDER BY period), orig_upb) AS prev_upb
    FROM p
)
SELECT loan_id,
       2000 + CAST(substr(loan_id, 2, 2) AS INTEGER) AS vintage,   -- F19Q1... -> 2019
       period,
       make_date(period // 100, period % 100, 1)       AS month,
       loan_age, months_to_maturity, current_rate, dq_status,
       prev_upb, upb,
       -- voluntary payoff, excluding loans that simply matured
       coalesce(zero_bal_code = '01' AND months_to_maturity > 1, FALSE)::INTEGER AS prepay_flag,
       CASE WHEN zero_bal_code = '01' AND months_to_maturity > 1 THEN prev_upb ELSE 0 END AS prepay_upb
FROM l
-- censor non-prepay exits (credit events 02/03/09, loan sales 15/16, removals 96):
-- the loan leaves the panel without counting as a prepay
WHERE zero_bal_code IS NULL OR zero_bal_code = '01'
ORDER BY loan_id, period
"""


def main():
    con = duckdb.connect()
    out = PROC / "panel.parquet"
    con.execute(f"COPY ({PANEL_SQL}) TO '{out}' (FORMAT parquet)")

    print(con.sql(f"""
        SELECT vintage, count(DISTINCT loan_id) AS loans, count(*) AS loan_months,
               sum(prepay_flag) AS prepays,
               round(100.0 * sum(prepay_flag) / count(DISTINCT loan_id), 1) AS pct_prepaid
        FROM '{out}' GROUP BY 1 ORDER BY 1""").df())


if __name__ == "__main__":
    main()
