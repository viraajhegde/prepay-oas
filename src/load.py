"""Load Freddie Mac SFLLD sample files (July 2026 layout, Release 47) into named, typed parquet.

Usage (from the project root):  python src/load.py
Reads:  data/raw/**/sample_orig_*.txt, data/raw/**/sample_perf_*.txt
Writes: data/processed/orig.parquet, data/processed/perf.parquet
"""
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

# Origination: 31 fields, one row per loan
ORIG_COLS = {
    "fico": "INTEGER",                  # 9999 = not available
    "first_pay_date": "INTEGER",        # YYYYMM
    "first_time_buyer": "VARCHAR",      # Y / N / 9
    "maturity_date": "INTEGER",         # YYYYMM
    "msa": "INTEGER",
    "mi_pct": "INTEGER",                # 999 = not available
    "num_units": "INTEGER",
    "occupancy": "VARCHAR",             # P / I / S
    "orig_cltv": "INTEGER",
    "orig_dti": "INTEGER",              # 999 = not available
    "orig_upb": "DOUBLE",
    "orig_ltv": "INTEGER",
    "orig_rate": "DOUBLE",
    "channel": "VARCHAR",               # R / B / C / T
    "ppm_flag": "VARCHAR",
    "amort_type": "VARCHAR",
    "state": "VARCHAR",
    "property_type": "VARCHAR",
    "zip": "VARCHAR",
    "loan_id": "VARCHAR",
    "purpose": "VARCHAR",               # P = purchase, C = cash-out refi, N = no-cash-out refi
    "orig_term": "INTEGER",
    "num_borrowers": "INTEGER",
    "seller": "VARCHAR",
    "super_conforming": "VARCHAR",
    "pre_harp_loan_id": "VARCHAR",
    "special_program": "VARCHAR",
    "harp_flag": "VARCHAR",
    "valuation_method": "VARCHAR",
    "io_flag": "VARCHAR",
    "vantage_score": "INTEGER",         # 9999 = not available
}

# Monthly performance: 35 fields, one row per loan per month
PERF_COLS = {
    "loan_id": "VARCHAR",
    "period": "INTEGER",                # YYYYMM
    "current_upb": "DOUBLE",            # rounded to $1K in early months; 0 in payoff month
    "dq_status": "VARCHAR",             # 0,1,2,... months delinquent; 'RA' = REO acquisition
    "loan_age": "INTEGER",
    "months_to_maturity": "INTEGER",
    "defect_settle_date": "INTEGER",
    "mod_flag": "VARCHAR",
    "zero_bal_code": "VARCHAR",         # 01 = prepaid/matured; 02,03,09 = involuntary (credit)
    "zero_bal_date": "INTEGER",         # YYYYMM
    "current_rate": "DOUBLE",
    "non_int_bearing_upb": "DOUBLE",
    "ddlpi": "INTEGER",
    "mi_recoveries": "DOUBLE",
    "net_sale_proceeds": "VARCHAR",     # can be 'C' (covered) or 'U' (unknown)
    "non_mi_recoveries": "DOUBLE",
    "total_expenses": "DOUBLE",
    "legal_costs": "DOUBLE",
    "maint_costs": "DOUBLE",
    "taxes_insurance": "DOUBLE",
    "misc_expenses": "DOUBLE",
    "actual_loss": "DOUBLE",
    "cum_mod_cost": "DOUBLE",
    "step_mod_flag": "VARCHAR",
    "deferral_flag": "VARCHAR",
    "eltv": "DOUBLE",
    "zero_bal_removal_upb": "DOUBLE",
    "dq_accrued_interest": "DOUBLE",
    "dq_disaster": "VARCHAR",
    "assistance_plan": "VARCHAR",
    "period_mod_cost": "DOUBLE",
    "int_bearing_upb": "DOUBLE",
    "mi_cancel_flag": "VARCHAR",
    "servicer": "VARCHAR",
    "cramdown_costs": "DOUBLE",
}


def read(con, pattern, cols):
    spec = "{" + ", ".join(f"'{k}': '{v}'" for k, v in cols.items()) + "}"
    return f"read_csv('{pattern}', delim='|', header=false, columns={spec}, nullstr='')"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    orig_src = read(con, RAW / "**" / "sample_orig_*.txt", ORIG_COLS)
    perf_src = read(con, RAW / "**" / "sample_perf_*.txt", PERF_COLS)

    con.execute(f"COPY (SELECT * FROM {orig_src}) TO '{OUT / 'orig.parquet'}' (FORMAT parquet)")
    con.execute(f"COPY (SELECT * FROM {perf_src} ORDER BY loan_id, period) TO '{OUT / 'perf.parquet'}' (FORMAT parquet)")

    orig, perf = OUT / "orig.parquet", OUT / "perf.parquet"

    # sanity checks
    print(con.sql(f"""
        SELECT left(first_pay_date::VARCHAR, 4) AS first_pay_year, count(*) AS loans,
               round(avg(orig_rate), 2) AS avg_rate, round(avg(orig_upb)) AS avg_upb
        FROM '{orig}' GROUP BY 1 ORDER BY 1""").df())

    print(con.sql(f"""
        SELECT count(*) AS loan_months, count(DISTINCT loan_id) AS loans,
               min(period) AS first_period, max(period) AS last_period
        FROM '{perf}'""").df())

    print(con.sql(f"""
        SELECT zero_bal_code, count(*) AS n FROM '{perf}'
        WHERE zero_bal_code IS NOT NULL GROUP BY 1 ORDER BY 1""").df())

    print(con.sql(f"""
        SELECT count(*) AS perf_loans_missing_from_orig FROM
        (SELECT DISTINCT loan_id FROM '{perf}') p ANTI JOIN '{orig}' o USING (loan_id)""").df())


if __name__ == "__main__":
    main()