"""Shared validation rules (used by validation.py and clean_data.py)."""
TARGET = "bounced"
EXPECTED_COLUMNS = ["request_id","request_date","store_id","store_type","city_tier","patient_age","patient_gender","visit_type","medicine_category",
    "unit_price","quantity_requested","discount_pct","stock_on_hand","reorder_level","avg_daily_demand","demand_last_7d","days_since_last_restock",
    "supplier_lead_time_days","supplier_reliability","wait_time_min","staff_on_duty","is_peak_hour","is_weekend","is_flu_season","has_insurance",
    "prescription_valid","patient_visits_last_6m","patient_prior_bounces","bounced"]
ALLOWED = {
    "store_type": ["Hospital Pharmacy", "Clinic Pharmacy", "Retail Pharmacy"],
    "visit_type": ["Walk-in", "Prescription Refill", "Emergency", "Online Order"],
    "medicine_category": ["Antibiotics", "Cardiac", "Diabetes", "Painkillers", "Vitamins", "Respiratory", "Dermatology", "Chronic Care"],
    "patient_gender": ["Male", "Female"],
}
STORE_IDS = [f"ST{str(i).zfill(2)}" for i in range(1, 13)]
# numeric range rules: column -> (min, max, inclusive description)
RANGES = {"patient_age": (0, 100), "quantity_requested": (1, 50), "unit_price": (0.01, 50000), "discount_pct": (0, 100),
          "stock_on_hand": (0, 100000), "wait_time_min": (0, 480), "supplier_reliability": (0, 1), "staff_on_duty": (1, 50),
          "supplier_lead_time_days": (0, 60), "avg_daily_demand": (0.01, 10000), "demand_last_7d": (0, 100000),
          "days_since_last_restock": (0, 365), "reorder_level": (0, 100000), "patient_visits_last_6m": (0, 100), "patient_prior_bounces": (0, 100)}
BINARY = ["is_peak_hour", "is_weekend", "is_flu_season", "has_insurance", "prescription_valid", "bounced"]
CRITICAL = ["stock_on_hand", "quantity_requested", "wait_time_min", "supplier_reliability", "avg_daily_demand"]
TODAY = "2026-11-29"
