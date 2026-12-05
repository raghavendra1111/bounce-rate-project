"""
STEP: clean up the data.   data/raw/medical_requests_v1.csv  ->  data/clean/medical_requests_v2.csv   (+ results/cleaning_log.json)
Deterministic row-level fixes only. Statistical steps (capping, imputation, scaling) are learnt on TRAIN data inside experiments.py to avoid leakage.
"""
import json, re, sys
import numpy as np, pandas as pd
from rules import *
SRC = sys.argv[1] if len(sys.argv) > 1 else "data/raw/medical_requests_v1.csv"
df = pd.read_csv(SRC); log = {"rows_in": len(df)}
n = len(df); df = df.drop_duplicates().reset_index(drop=True); log["duplicate_rows_removed"] = n - len(df)
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
fixed = 0
for col, allowed in ALLOWED.items():
    mp = {norm(a): a for a in allowed}; new = df[col].map(lambda v: mp.get(norm(v), np.nan) if pd.notna(v) else np.nan)
    fixed += int((new.notna() & (new != df[col])).sum()); df[col] = new
df["store_id"] = df["store_id"].astype(str).str.upper().str.strip(); df.loc[~df["store_id"].isin(STORE_IDS), "store_id"] = np.nan
log["category_values_standardised"] = fixed
d = pd.to_datetime(df["request_date"], errors="coerce"); bad_date = d.isna() | (d > pd.Timestamp(TODAY))
log["rows_dropped_invalid_date"] = int(bad_date.sum()); df = df[~bad_date].copy(); df["request_date"] = d[~bad_date].dt.date
n = len(df); df = df[df[TARGET].notna()].copy(); log["rows_dropped_missing_target"] = n - len(df)
inv = {}
for col, (lo, hi) in RANGES.items():
    v = pd.to_numeric(df[col], errors="coerce"); m = (v < lo) | (v > hi); inv[col] = int(m.sum()); df[col] = v.mask(m)
log["invalid_values_set_to_missing"] = {k: v for k, v in inv.items() if v}
# feature engineering (row-wise, no leakage; all known at the time of the request)
df["stock_cover_days"] = df["stock_on_hand"] / df["avg_daily_demand"]
df["demand_surge_ratio"] = df["demand_last_7d"] / (7 * df["avg_daily_demand"])
df["stock_gap"] = df["stock_on_hand"] - df["quantity_requested"]
df["stock_short"] = (df["stock_on_hand"] < df["quantity_requested"]).astype(float).where(df["stock_on_hand"].notna() & df["quantity_requested"].notna())
df["ticket_value"] = df["unit_price"] * df["quantity_requested"] * (1 - df["discount_pct"].fillna(0) / 100)
df = df.replace([np.inf, -np.inf], np.nan).sort_values("request_date").reset_index(drop=True)
df["bounced"] = df["bounced"].astype(int)
log.update(rows_out=len(df), columns_out=df.shape[1], bounce_rate=float(df.bounced.mean()), new_features=["stock_cover_days", "demand_surge_ratio", "stock_gap", "stock_short", "ticket_value"])
df.to_csv("data/clean/medical_requests_v2.csv", index=False); json.dump(log, open("results/cleaning_log.json", "w"), indent=1); print(json.dumps(log, indent=1))
