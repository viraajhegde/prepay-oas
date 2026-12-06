"""Module 2: loan-level prepayment model. Logistic regression baseline vs LightGBM, out-of-time validation.

Target: prepay_flag (voluntary payoff this month). A monthly hazard: the predicted probability IS the loan's SMM.
Split:  train on periods <= Dec 2021 (refi wave), test on 2022+ (rate shock / lock-in), a full regime change.
Sample: keep every prepay; keep 1 in SAMPLE_EVERY non-prepay loan-months with weight SAMPLE_EVERY.
        Weighted fits and weighted aggregates stay unbiased, and ~1M rows fits on a laptop.

Usage (from project root):  python src/model.py                      (train through Dec 2021)
                            python src/model.py --train-end 202212   (recalibration: one year of rate-shock data)
Non-default --train-end writes every output with a suffix (e.g. _te202212) so runs don't overwrite each other.
Reads:  data/processed/panel_feat.parquet, orig.parquet, pmms_monthly.parquet
Features: burnout_itm and itm_streak only act while the loan is in the money, so 2020-21 refi
          history doesn't leak into 2022+ lock-in predictions.
Writes: models/lgbm.txt, models/logit.joblib, data/processed/model_preds.parquet,
        output/chart6_tracking_by_month.png, chart7_tracking_by_incentive.png, chart8_incentive_response.png
"""
import argparse
from pathlib import Path
import duckdb
import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROC, OUT, MODELS = ROOT / "data" / "processed", ROOT / "output", ROOT / "models"
SAMPLE_EVERY = 10
TRAIN_END = 202112          # overridden by --train-end
TAG = ""                    # output-file suffix for non-default runs
EVAL_FROM = 202301          # common evaluation window so runs with different splits are comparable

NUM = ["incentive_bp", "loan_age", "burnout_itm", "itm_streak", "rate_vs_12m_low",
       "log_upb", "fico", "ltv", "dti", "num_units", "moy"]
CAT = ["purpose", "occupancy", "channel", "first_time_buyer", "state", "property_type"]
FEATURES = NUM + CAT

FEATURE_SQL = f"""
WITH pm AS (
    SELECT month, pmms,
           -- media effect: how far last month's rate sits above its trailing 12-month low (0 = new low)
           pmms - min(pmms) OVER (ORDER BY month ROWS BETWEEN 11 PRECEDING AND CURRENT ROW) AS rate_vs_12m_low
    FROM '{PROC / "pmms_monthly.parquet"}'
),
f0 AS (
    SELECT f.*, (f.incentive_bp > 50)::INTEGER AS itm,
           -- running count of NOT-in-the-money months: each in-the-money streak shares one value
           sum((f.incentive_bp <= 50)::INTEGER) OVER (
               PARTITION BY f.loan_id ORDER BY f.period ROWS UNBOUNDED PRECEDING) AS episode
    FROM '{PROC / "panel_feat.parquet"}' f
),
f AS (
    SELECT *,
           -- response ramp: consecutive months currently >50bp in the money; resets to 0 when out
           CASE WHEN itm = 1 THEN sum(itm) OVER (
               PARTITION BY loan_id, episode ORDER BY period ROWS UNBOUNDED PRECEDING) ELSE 0 END AS itm_streak,
           -- burnout only dampens REFIS: switch it off when the loan has no refi incentive
           CASE WHEN incentive_bp > 0 THEN burnout_months ELSE 0 END AS burnout_itm
    FROM f0
)
SELECT f.loan_id, f.period, f.month, coalesce(f.prepay_flag, 0) AS prepay_flag, f.prev_upb, f.prepay_upb, f.bucket,
       f.incentive_bp, f.loan_age, f.burnout_itm, f.itm_streak,
       -- media effect only matters if a refi actually saves money: a new 12-month low at 6% means
       -- nothing to a 3% borrower. Out of the money, pin it at a neutral "not near a low" value.
       CASE WHEN f.incentive_bp > 0 THEN pm.rate_vs_12m_low ELSE 1.0 END AS rate_vs_12m_low,
       month(f.month) AS moy,
       ln(o.orig_upb) AS log_upb,
       nullif(o.fico, 9999) AS fico, nullif(o.orig_ltv, 999) AS ltv, nullif(o.orig_dti, 999) AS dti,
       o.num_units, o.purpose, o.occupancy, o.channel, o.first_time_buyer, o.state, o.property_type,
       CASE WHEN coalesce(f.prepay_flag, 0) = 1 THEN 1 ELSE {SAMPLE_EVERY} END AS w
FROM f
JOIN '{PROC / "orig.parquet"}' o USING (loan_id)
JOIN pm ON pm.month = f.month - INTERVAL 1 MONTH
WHERE coalesce(f.prepay_flag, 0) = 1 OR hash(f.loan_id, f.period) % {SAMPLE_EVERY} = 0
"""


# ---------------------------------------------------------------- data
def load():
    df = duckdb.connect().sql(FEATURE_SQL).df()
    for c in CAT:
        df[c] = df[c].fillna("NA").astype("category")
    df["train"] = df["period"] <= TRAIN_END
    return df


# ---------------------------------------------------------------- models
def logit_matrix(df, med):
    """Logit can't take NaN: fill with train medians, flag never-ITM, clip tails."""
    X = df[FEATURES].copy()
    # hold incentive flat outside the range the training data actually covers (1st-99th pct):
    # a spline fit on a handful of edge points wiggles, and extrapolating it is pure noise
    X["incentive_bp"] = X["incentive_bp"].clip(med["inc_lo"], med["inc_hi"])
    X["itm_streak"] = X["itm_streak"].clip(0, 24)
    X["loan_age"] = X["loan_age"].clip(0, 120)
    X["burnout_itm"] = X["burnout_itm"].clip(0, 36)
    for c in ["fico", "ltv", "dti"]:
        X[c] = X[c].fillna(med[c])
    X["moy"] = X["moy"].astype(str)
    for c in CAT:
        X[c] = X[c].astype(str)
    return X


def fit_logit(tr):
    med = tr[["fico", "ltv", "dti"]].median()
    med["inc_lo"], med["inc_hi"] = tr["incentive_bp"].quantile([0.01, 0.99])
    ct = ColumnTransformer([
        # splines let the logit bend into an S-curve / seasoning ramp without hand-picked buckets
        # splines bend into an S-curve / seasoning ramp; outside the training range they stay flat
        ("spl", SplineTransformer(n_knots=8, degree=3, extrapolation="constant"),
         ["incentive_bp", "loan_age", "itm_streak"]),
        ("lin", StandardScaler(),
         ["burnout_itm", "rate_vs_12m_low", "log_upb", "fico", "ltv", "dti", "num_units"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=200), CAT + ["moy"]),
    ])
    pipe = make_pipeline(ct, LogisticRegression(C=1.0, max_iter=2000))
    pipe.fit(logit_matrix(tr, med), tr["prepay_flag"], logisticregression__sample_weight=tr["w"])
    return pipe, med


def fit_lgbm(tr):
    # early-stop on 10% of training LOANS held out (in-time); the test period is never touched
    hold = pd.util.hash_array(tr["loan_id"].to_numpy()) % 10 == 0
    # economic sense enforced: more incentive never slows prepays; more burnout / rates further
    # above their recent low never speed them up
    mono = {"incentive_bp": 1, "burnout_itm": -1, "rate_vs_12m_low": -1}
    m = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.03, num_leaves=63, min_child_samples=500,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                           monotone_constraints=[mono.get(f, 0) for f in FEATURES],
                           monotone_constraints_method="advanced", verbose=-1)
    m.fit(tr.loc[~hold, FEATURES], tr.loc[~hold, "prepay_flag"], sample_weight=tr.loc[~hold, "w"],
          eval_set=[(tr.loc[hold, FEATURES], tr.loc[hold, "prepay_flag"])],
          eval_sample_weight=[tr.loc[hold, "w"]],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


# ---------------------------------------------------------------- evaluation
def cpr(smm):
    return 1 - (1 - smm) ** 12


def agg(df, by, models):
    """Balance-weighted actual vs predicted CPR. Predicted SMM = sum(p * UPB) / sum(UPB), sample-weighted."""
    d = df.assign(wu=df["w"] * df["prev_upb"])
    g = d.groupby(by, observed=True)
    out = pd.DataFrame({"actual": cpr(g.apply(lambda x: (x["w"] * x["prepay_upb"]).sum() / x["wu"].sum()))})
    for m in models:
        out[m] = cpr(g.apply(lambda x, m=m: (x["wu"] * x[f"p_{m}"]).sum() / x["wu"].sum()))
    out["loans"] = g["w"].sum()
    return out


def metrics(df, models):
    rows = []
    splits = [(f"train <={TRAIN_END}", df[df["train"]]), (f"test >{TRAIN_END}", df[~df["train"]]),
              (f"eval >={EVAL_FROM}", df[df["period"] >= EVAL_FROM])]
    for split, d in splits:
        by_month = agg(d, "month", models)
        for m in models:
            err = 100 * (by_month[m] - by_month["actual"])
            rows.append({"model": m, "split": split,
                         "AUC": roc_auc_score(d["prepay_flag"], d[f"p_{m}"], sample_weight=d["w"]),
                         "logloss": log_loss(d["prepay_flag"], d[f"p_{m}"], sample_weight=d["w"]),
                         "actual_CPR": 100 * by_month["actual"].mean(),
                         "pred_CPR": 100 * by_month[m].mean(),
                         "bias_pts": err.mean(),
                         "RMSE_pts": np.sqrt((err ** 2).mean())})
    return pd.DataFrame(rows).round(4)


def incentive_response(df, models, predict):
    """Model S-curve for a defined borrower state: sample loan-months, sweep incentive, average predicted SMM.
    Path features are set consistently with the swept incentive: no burnout, 3 months into the incentive."""
    s = df.sample(20000, weights="w", random_state=0)
    grid = np.arange(-200, 201, 25)
    res = {m: [] for m in models}
    for g in grid:
        x = s.copy()
        x["incentive_bp"] = g
        x["itm_streak"] = 3 if g > 50 else 0
        x["burnout_itm"] = 0
        for m in models:
            res[m].append(cpr(np.average(predict[m](x), weights=x["prev_upb"])))
    return pd.DataFrame(res, index=grid)


# ---------------------------------------------------------------- charts
def charts(df, models, resp):
    colors = {"actual": "black", "logit": "tab:blue", "lgbm": "tab:orange"}

    t = agg(df, "month", models)
    fig, ax = plt.subplots(figsize=(11, 5))
    for c in ["actual"] + models:
        ax.plot(t.index, 100 * t[c], label=c, color=colors[c], lw=2 if c == "actual" else 1.6)
    split_month = pd.Timestamp(year=TRAIN_END // 100, month=TRAIN_END % 100, day=1) + pd.DateOffset(months=1)
    ax.axvline(split_month, color="grey", ls="--")
    ax.text(split_month + pd.DateOffset(months=1), ax.get_ylim()[1] * 0.92, "out-of-time test →", color="grey")
    ax.set_title(f"Model tracking: actual vs predicted CPR by month (trained through {TRAIN_END})")
    ax.set_ylabel("CPR (%)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / f"chart6_tracking_by_month{TAG}.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (name, d) in zip(axes, [(f"Train ≤{TRAIN_END}", df[df["train"]]), (f"Test >{TRAIN_END}", df[~df["train"]])]):
        b = agg(d, "bucket", models)
        b = b[b["loans"] >= 0.005 * b["loans"].sum()]   # drop buckets under 0.5% of the split
        for c in ["actual"] + models:
            ax.plot(b.index, 100 * b[c], marker="o", label=c, color=colors[c])
        ax.set_title(f"{name}: CPR by incentive bucket")
        ax.set_xlabel("Incentive, bp")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("CPR (%)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / f"chart7_tracking_by_incentive{TAG}.png", dpi=150)

    fig, ax = plt.subplots(figsize=(9, 5))
    for m in models:
        ax.plot(resp.index, 100 * resp[m], marker="o", label=m, color=colors[m])
    ax.set_title("Model S-curve: fresh borrower, 3 months into the incentive")
    ax.set_xlabel("Incentive, bp")
    ax.set_ylabel("Predicted CPR (%)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / f"chart8_incentive_response{TAG}.png", dpi=150)


# ---------------------------------------------------------------- main
def main():
    global TRAIN_END, TAG
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-end", type=int, default=TRAIN_END, help="last training period, YYYYMM")
    TRAIN_END = ap.parse_args().train_end
    TAG = "" if TRAIN_END == 202112 else f"_te{TRAIN_END}"
    for d in (OUT, MODELS):
        d.mkdir(exist_ok=True)
    df = load()
    tr = df[df["train"]]
    print(f"rows: {len(df):,} (train {len(tr):,}, test {len(df) - len(tr):,}); prepays: {int(df['prepay_flag'].sum()):,}")

    logit, med = fit_logit(tr)
    lgbm = fit_lgbm(tr)
    print(f"LightGBM trees (early-stopped): {lgbm.best_iteration_}")

    predict = {"logit": lambda x: logit.predict_proba(logit_matrix(x, med))[:, 1],
               "lgbm": lambda x: lgbm.predict_proba(x[FEATURES])[:, 1]}
    models = list(predict)
    for m in models:
        df[f"p_{m}"] = predict[m](df)

    print("\n", metrics(df, models).to_string(index=False))

    resp = incentive_response(df, models, predict)
    charts(df, models, resp)
    print("\nModel S-curve (predicted CPR %):\n", (100 * resp).round(1).T.to_string())

    imp = pd.Series(lgbm.booster_.feature_importance("gain"), index=FEATURES)
    print("\nLightGBM feature importance (share of gain):\n", (imp / imp.sum()).sort_values(ascending=False).round(3).to_string())

    lgbm.booster_.save_model(str(MODELS / f"lgbm{TAG}.txt"))
    joblib.dump({"pipe": logit, "med": med}, MODELS / f"logit{TAG}.joblib")
    df[["loan_id", "period", "month", "train", "w", "prepay_flag", "prev_upb", "prepay_upb", "bucket", "p_logit", "p_lgbm"]] \
        .to_parquet(PROC / f"model_preds{TAG}.parquet")


if __name__ == "__main__":
    main()
