"""
Generates a SYNTHETIC pharmacy/clinic request dataset  ->  data/raw/medical_requests_v1.csv  (raw data, version 1)
One row = one patient request for a medicine at a store. bounced = 1 means the patient left unserved (stock-out, long wait, invalid prescription ...).
Replace the CSV with the real data later; every downstream step reads only the CSV.
"""
import numpy as np, pandas as pd
from rules import STORE_IDS, ALLOWED
rng = np.random.default_rng(2026)
N = 120_000
dates = pd.Timestamp("2025-11-01") + pd.to_timedelta(rng.integers(0, 365, N), unit="D")
dates = pd.Series(dates).sort_values().reset_index(drop=True)
t = ((dates - dates.min()).dt.days / 364).values                 # 0..1 time index (drives the rising bounce trend)
month = dates.dt.month.values
store = rng.choice(STORE_IDS, N)
stype_map = dict(zip(STORE_IDS, ["Hospital Pharmacy"] * 4 + ["Clinic Pharmacy"] * 4 + ["Retail Pharmacy"] * 4))
store_type = pd.Series(store).map(stype_map).values
tier_map = dict(zip(STORE_IDS, [1, 1, 2, 2, 1, 2, 2, 3, 1, 2, 3, 3])); city_tier = pd.Series(store).map(tier_map).values
age = np.clip(rng.normal(44, 18, N), 1, 95).round().astype(int)
gender = rng.choice(["Male", "Female"], N, p=[0.47, 0.53])
visit = rng.choice(ALLOWED["visit_type"], N, p=[0.38, 0.34, 0.10, 0.18])
cats = ALLOWED["medicine_category"]
cat = rng.choice(cats, N, p=[0.15, 0.13, 0.13, 0.17, 0.10, 0.12, 0.07, 0.13])
price_c = dict(zip(cats, [160, 280, 420, 55, 210, 140, 190, 350]))
price = (pd.Series(cat).map(price_c).values * rng.lognormal(0, 0.35, N)).round(2)
qty = np.clip(rng.poisson(1.8, N) + 1, 1, 12)
disc = rng.choice([0, 5, 10, 15, 20], N, p=[0.45, 0.2, 0.15, 0.1, 0.1])
base_dem = pd.Series(cat).map(dict(zip(cats, [3.0, 2.5, 2.5, 5.0, 2.0, 3.0, 1.5, 2.0]))).values * rng.lognormal(0, 0.3, N)
flu = np.isin(month, [6, 7, 8, 9]).astype(int)                       # monsoon/flu season
surge = np.where(np.isin(cat, ["Antibiotics", "Respiratory"]), 1 + 0.5 * flu, 1.0) * (1 + 0.25 * t)   # demand rising through the year
avg_dem = (base_dem * surge).round(2)
d7 = np.maximum(0, avg_dem * 7 * rng.lognormal(0, 0.25, N)).round()
cover = np.clip(rng.gamma(2.0, 1.5, N) * (1 - 0.22 * t) * np.where(np.isin(cat, ["Antibiotics", "Respiratory"]) & (flu == 1), 0.75, 1), 0, 30)
stock = np.floor(avg_dem * cover).astype(int)
reorder = np.round(avg_dem * 3).astype(int)
since = np.clip(rng.gamma(2.0, 2.5, N) + 2 * t, 0, 40).round().astype(int)
lead = np.clip(rng.gamma(3.0, 1.1, N) + 1.8 * t, 0.5, 30).round().astype(int)
rel = np.clip(rng.beta(7, 2, N) - 0.12 * t, 0.2, 1).round(3)
peak = (rng.random(N) < 0.32).astype(int); weekend = (dates.dt.dayofweek >= 5).astype(int).values
staff = np.clip(rng.poisson(4.0, N) - (store_type == "Retail Pharmacy") * 1 - np.round(1.0 * t), 1, 12)
wait = np.clip(rng.gamma(2.2, 7.5, N) * (1 + 0.55 * peak) * (5.0 / staff) ** 0.6 * (1 + 0.15 * t), 1, 200).round(1)
insured = (rng.random(N) < 0.46).astype(int)
rx_valid = np.where(np.isin(visit, ["Prescription Refill", "Emergency"]), (rng.random(N) > 0.04), (rng.random(N) > 0.015)).astype(int)
visits6 = rng.poisson(3.0, N); prior_b = np.minimum(rng.poisson(0.35, N), 6)

short = (stock < qty).astype(int)
logit0 = (3.0 * short + 0.55 * (stock / np.maximum(avg_dem, .01) < 1.5) + 0.015 * np.maximum(wait - 15, 0) + 2.0 * (0.85 - rel)
          + 0.07 * lead + 0.55 * (visit == "Emergency") + 1.3 * (1 - rx_valid) + 0.30 * np.minimum(prior_b, 4)
          + 0.28 * peak + 0.15 * weekend + 0.2 * (store_type == "Retail Pharmacy") - 0.2 * insured
          - 0.06 * staff + 0.15 * (d7 > 7 * avg_dem * 1.3) + rng.normal(0, 0.45, N))
lo, hi = -12, 2
for _ in range(60):                                                   # calibrate the intercept so overall bounce rate is about 11-12%
    mid = (lo + hi) / 2
    if (1 / (1 + np.exp(-(logit0 + mid)))).mean() > 0.115: hi = mid
    else: lo = mid
bounced = (rng.random(N) < 1 / (1 + np.exp(-(logit0 + mid)))).astype(int)

df = pd.DataFrame(dict(request_id=[f"RQ{1000000+i}" for i in range(N)], request_date=dates.dt.date, store_id=store, store_type=store_type, city_tier=city_tier,
    patient_age=age, patient_gender=gender, visit_type=visit, medicine_category=cat, unit_price=price, quantity_requested=qty, discount_pct=disc,
    stock_on_hand=stock, reorder_level=reorder, avg_daily_demand=avg_dem, demand_last_7d=d7, days_since_last_restock=since, supplier_lead_time_days=lead,
    supplier_reliability=rel, wait_time_min=wait, staff_on_duty=staff.astype(int), is_peak_hour=peak, is_weekend=weekend, is_flu_season=flu, has_insurance=insured,
    prescription_valid=rx_valid, patient_visits_last_6m=visits6, patient_prior_bounces=prior_b, bounced=bounced))

# ---- inject realistic data-quality problems ----
def blank(col, frac): df.loc[rng.random(N) < frac, col] = np.nan
for c, f in [("stock_on_hand", .03), ("wait_time_min", .04), ("supplier_reliability", .05), ("patient_age", .02), ("has_insurance", .03), ("avg_daily_demand", .015), ("supplier_lead_time_days", .02)]: blank(c, f)
def put(col, k, vals): df.loc[rng.choice(N, k, replace=False), col] = rng.choice(vals, k)
put("patient_age", 25, [-3, 150, 199, 240]); put("quantity_requested", 30, [0, -2, 500, 999]); put("discount_pct", 20, [150, -10, 999])
put("stock_on_hand", 40, [-5, -40, -120]); put("wait_time_min", 25, [-10, 900, 1500]); put("unit_price", 10, [0, -50])
put("supplier_reliability", 15, [1.5, -0.2, 7])
df["request_date"] = df["request_date"].astype(object); df.loc[rng.choice(N, 20, replace=False), "request_date"] = "2027-03-15"
i = rng.choice(N, 900, replace=False)                                  # inconsistent spellings
df.loc[i[:300], "medicine_category"] = df.loc[i[:300], "medicine_category"].str.upper()
df.loc[i[300:450], "medicine_category"] = "Anti biotics"; df.loc[i[450:600], "visit_type"] = "walk in"; df.loc[i[600:750], "visit_type"] = "WALK-IN"
df.loc[i[750:], "store_id"] = df.loc[i[750:], "store_id"].str.lower()
df = pd.concat([df, df.sample(150, random_state=3)], ignore_index=True)   # duplicate rows
df.to_csv("data/raw/medical_requests_v1.csv", index=False)
print(df.shape, "bounce rate %.3f" % df.bounced.mean(), "stock<qty share %.3f" % (df.stock_on_hand < df.quantity_requested).mean())
m = df.assign(m=pd.to_datetime(df.request_date, errors="coerce").dt.to_period("M")).groupby("m").bounced.mean().round(3); print(m.to_dict())
