"""
STEP: validation rules on RAW data (CSV v1)  ->  reports/validation_report.html  (+ results/validation_summary.json)
The HTML report is what is shared with the data owner / loaded into Power BI for transformation planning. This script does NOT change the data.
"""
import json, sys, html
import numpy as np, pandas as pd
from rules import *
PATH = sys.argv[1] if len(sys.argv) > 1 else "data/raw/medical_requests_v1.csv"
df = pd.read_csv(PATH); N = len(df)
rows = []   # (id, rule, column, severity, violations)
def add(rid, rule, col, sev, n): rows.append(dict(id=rid, rule=rule, column=col, severity=sev, violations=int(n), pct=100 * n / N, status="PASS" if n == 0 else ("WARN" if sev == "Warning" else "FAIL")))

missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
add("V01", "All expected columns are present", "schema", "Error", len(missing_cols))
add("V02", "request_id is unique (no duplicate records)", "request_id", "Error", df.duplicated().sum())
d = pd.to_datetime(df["request_date"], errors="coerce")
add("V03", "request_date is a valid date and not in the future", "request_date", "Error", (d.isna() | (d > pd.Timestamp(TODAY))).sum())
k = 4
for col, (lo, hi) in RANGES.items():
    if col in df:
        v = pd.to_numeric(df[col], errors="coerce"); bad = ((v < lo) | (v > hi)).sum()
        add(f"V{k:02d}", f"{col} within [{lo}, {hi}]", col, "Error", bad); k += 1
for col in BINARY:
    if col in df: add(f"V{k:02d}", f"{col} is 0/1", col, "Error", (df[col].notna() & ~df[col].isin([0, 1])).sum()); k += 1
for col, allowed in ALLOWED.items():
    add(f"V{k:02d}", f"{col} has only allowed values {allowed}", col, "Warning", (df[col].notna() & ~df[col].isin(allowed)).sum()); k += 1
add(f"V{k:02d}", "store_id matches ST01-ST12", "store_id", "Warning", (~df["store_id"].isin(STORE_IDS)).sum()); k += 1
add(f"V{k:02d}", "Target 'bounced' has no missing values", "bounced", "Error", df["bounced"].isna().sum()); k += 1
for col in CRITICAL:
    pct = df[col].isna().mean() * 100
    add(f"V{k:02d}", f"Completeness: {col} missing <= 2%", col, "Warning", int(df[col].isna().sum()) if pct > 2 else 0); k += 1
R = pd.DataFrame(rows)
summary = dict(file=PATH, rows=N, columns=df.shape[1], rules=len(R), passed=int((R.status == "PASS").sum()), warnings=int((R.status == "WARN").sum()), failed=int((R.status == "FAIL").sum()),
               bounce_rate=float(df["bounced"].mean()), missing_pct={c: round(float(v), 2) for c, v in (df.isna().mean() * 100).items() if v > 0}, rules_detail=R.to_dict("records"))
json.dump(summary, open("results/validation_summary.json", "w"), indent=1)

col = {"PASS": "#1E8449", "WARN": "#B9770E", "FAIL": "#B03A2E"}
trs = "".join(f"<tr><td>{r.id}</td><td>{html.escape(r.rule)}</td><td>{r.column}</td><td>{r.severity}</td><td style='text-align:right'>{r.violations:,}</td><td style='text-align:right'>{r.pct:.2f}%</td>"
              f"<td style='color:white;background:{col[r.status]};text-align:center;font-weight:bold'>{r.status}</td></tr>" for r in R.itertuples())
mt = "".join(f"<tr><td>{c}</td><td style='text-align:right'>{v:.2f}%</td></tr>" for c, v in sorted(summary["missing_pct"].items(), key=lambda x: -x[1]))
page = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>Data Validation Report</title><style>
body{{font-family:Calibri,Arial,sans-serif;margin:30px;color:#222}} h1{{color:#1F4E79}} table{{border-collapse:collapse;margin:10px 0 24px}}
td,th{{border:1px solid #bbb;padding:5px 9px;font-size:13px}} th{{background:#1F4E79;color:white}} .k{{display:inline-block;margin:6px 10px 6px 0;padding:12px 20px;background:#EAF1F8;border-radius:6px;text-align:center}}
.k b{{font-size:24px;color:#1F4E79;display:block}}</style></head><body>
<h1>Data Validation Report - medical requests (raw CSV v1)</h1><p>File: <code>{PATH}</code> &nbsp;|&nbsp; Validation date: {TODAY}</p>
<div><span class='k'><b>{N:,}</b>rows</span><span class='k'><b>{df.shape[1]}</b>columns</span><span class='k'><b>{summary['passed']}</b>rules passed</span>
<span class='k'><b>{summary['warnings']}</b>warnings</span><span class='k'><b>{summary['failed']}</b>rules failed</span><span class='k'><b>{summary['bounce_rate']:.1%}</b>bounce rate</span></div>
<h2>Validation rules</h2><table><tr><th>ID</th><th>Rule</th><th>Column</th><th>Severity</th><th>Violations</th><th>% rows</th><th>Status</th></tr>{trs}</table>
<h2>Missing values</h2><table><tr><th>Column</th><th>% missing</th></tr>{mt}</table>
<p><i>Next step: clean_data.py applies the fixes and writes CSV v2 (data/clean/medical_requests_v2.csv).</i></p></body></html>"""
open("reports/validation_report.html", "w", encoding="utf-8").write(page)
print({k: summary[k] for k in ["rows", "rules", "passed", "warnings", "failed"]})
print(R[R.status != "PASS"][["id", "rule", "violations"]].to_string())
