"""
STEP: EDA -> preprocessing -> experiments (dataset - model - evaluation) -> business impact -> robustness -> dashboard data.
Input : data/clean/medical_requests_v2.csv   (CSV v2)
Output: charts/, results/results.json, results/experiments.csv (experiment log), results/scored_requests_for_powerbi.csv
Goal  : predict whether a request will BOUNCE (patient leaves unserved) so that stock/staff action can be taken BEFORE it happens,
        minimising bounce rate under an inventory-cost constraint.
"""
import json, time, hashlib, os, sqlite3, datetime, warnings
import numpy as np, pandas as pd, yaml
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, RandomizedSearchCV, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, confusion_matrix, precision_score, recall_score, f1_score, brier_score_loss
warnings.filterwarnings("ignore")
P = yaml.safe_load(open("params.yaml")); SEED = P["seed"]; E = P["intervention"]
DATA = "data/clean/medical_requests_v2.csv"; TARGET = "bounced"; OUT = "charts"
PROTECTED = ["patient_gender"]; DROP = ["request_id", "request_date", "patient_gender", "bounced"]
R = {}; plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9}); C1, C2, C3 = "#1F4E79", "#C0392B", "#7F8C8D"
def save(n): plt.tight_layout(); plt.savefig(f"{OUT}/{n}.png"); plt.close()

# ================= load, time-based split =================
df = pd.read_csv(DATA, parse_dates=["request_date"]).sort_values("request_date").reset_index(drop=True)
sha = hashlib.sha256(open(DATA, "rb").read()).hexdigest()[:12]
R["dataset"] = dict(file=DATA, sha256_12=sha, rows=len(df), cols=df.shape[1], bounce_rate=float(df[TARGET].mean()), date_min=str(df.request_date.min().date()), date_max=str(df.request_date.max().date()))
cut = int(len(df) * (1 - P["test_fraction"])); tr, te = df.iloc[:cut].copy(), df.iloc[cut:].copy()
R["split"] = dict(train=len(tr), test=len(te), train_from=str(tr.request_date.min().date()), train_to=str(tr.request_date.max().date()), test_from=str(te.request_date.min().date()), test_to=str(te.request_date.max().date()),
                  train_bounce=float(tr[TARGET].mean()), test_bounce=float(te[TARGET].mean()))
feat = [c for c in df.columns if c not in DROP + ["month", "day_of_week"]]
num_cols = [c for c in feat if pd.api.types.is_numeric_dtype(df[c])]; cat_cols = [c for c in feat if c not in num_cols]
R["features"] = dict(numeric=num_cols, categorical=cat_cols, excluded=DROP)
X_tr, y_tr, X_te, y_te = tr[feat], tr[TARGET], te[feat], te[TARGET]

# ================= EDA =================
miss = df[feat].isna().mean().mul(100); miss = miss[miss > 0].sort_values(); R["missing_pct_v2"] = miss.round(2).to_dict()
fig, ax = plt.subplots(figsize=(4.2, 3.2)); vc = df[TARGET].value_counts().sort_index(); ax.bar(["Served (0)", "Bounced (1)"], vc.values, color=[C1, C2])
for i, v in enumerate(vc.values): ax.text(i, v, f"{v:,}\n({v/len(df):.1%})", ha="center", va="bottom")
ax.set_ylim(0, vc.max() * 1.2); ax.set_title("Target distribution"); save("01_target_distribution")
fig, ax = plt.subplots(figsize=(5, 2.8)); ax.barh(miss.index, miss.values, color=C1); ax.set_xlabel("% missing (after cleaning, before imputation)"); ax.set_title("Missing values in CSV v2"); save("02_missing_values")
mon = df.groupby(df.request_date.dt.to_period("M"))[TARGET].agg(["mean", "size"]); mon.index = mon.index.astype(str); R["monthly_bounce"] = {k: float(v) for k, v in mon["mean"].items()}
fig, ax = plt.subplots(figsize=(7, 3.2)); ax.plot(mon.index, mon["mean"] * 100, "o-", color=C2); ax.axvline(str(te.request_date.min().to_period("M")), color=C3, ls="--"); ax.text(str(te.request_date.min().to_period("M")), mon["mean"].max() * 100, " test period", color=C3, va="top")
ax.set_ylabel("Bounce rate %"); ax.set_title("Bounce rate by month - the business problem (rising)"); plt.xticks(rotation=45); save("03_monthly_bounce")
fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
for ax, c in zip(axs, ["medicine_category", "visit_type", "store_type"]):
    r = df.groupby(c)[TARGET].mean().sort_values(); ax.barh(r.index, r.values * 100, color=C1); ax.axvline(df[TARGET].mean() * 100, color=C2, ls="--", lw=1); ax.set_title(f"Bounce % by {c}")
save("04_bounce_by_segment")
tmp = df.assign(short=df.stock_short, wait=pd.cut(df.wait_time_min, [0, 10, 20, 30, 45, 60, 500]), cover=pd.cut(df.stock_cover_days, [-.01, .5, 1, 2, 3, 5, 100]))
fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
for ax, c, t in zip(axs, ["short", "wait", "cover"], ["Stock < quantity requested", "Waiting time (min)", "Stock cover (days)"]):
    r = tmp.groupby(c, observed=True)[TARGET].mean() * 100; ax.bar([str(i) for i in r.index], r.values, color=C1); ax.set_title(f"Bounce % vs {t}"); ax.tick_params(axis="x", rotation=30)
save("05_bounce_drivers")
corr = df[num_cols + [TARGET]].corr(); R["corr_with_target"] = corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).head(8).round(3).to_dict()
fig, ax = plt.subplots(figsize=(7.5, 6)); im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1); ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90, fontsize=6); ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=6)
plt.colorbar(im, shrink=.7); ax.set_title("Correlation matrix"); save("06_correlation")

# ================= preprocessing =================
class Winsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, lo=0.01, hi=0.99): self.lo, self.hi = lo, hi
    def fit(self, X, y=None): X = np.asarray(X, float); self.l_ = np.nanquantile(X, self.lo, axis=0); self.h_ = np.nanquantile(X, self.hi, axis=0); return self
    def transform(self, X): return np.clip(np.asarray(X, float), self.l_, self.h_)
    def get_feature_names_out(self, names=None): return names
def make_pre(scale):
    ns = [("cap", Winsorizer()), ("imp", SimpleImputer(strategy="median", add_indicator=True))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([("num", Pipeline(ns), num_cols), ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01))]), cat_cols)])

# ================= experiments =================
tscv4, tscv3 = TimeSeriesSplit(4), TimeSeriesSplit(3)
cands = {
 "Logistic Regression": (Pipeline([("pre", make_pre(True)), ("clf", LogisticRegression(class_weight="balanced", max_iter=3000))]), GridSearchCV, {"clf__C": [0.01, 0.1, 1, 10]}, False),
 "Decision Tree": (Pipeline([("pre", make_pre(False)), ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=SEED))]), GridSearchCV, {"clf__max_depth": [4, 6, 8, 12], "clf__min_samples_leaf": [50, 100, 200]}, False),
 "Random Forest": (Pipeline([("pre", make_pre(False)), ("clf", RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED))]), RandomizedSearchCV,
                   {"clf__max_depth": [8, 12], "clf__min_samples_leaf": [20, 50], "clf__max_features": ["sqrt", 0.3]}, True),
 "Gradient Boosting": (Pipeline([("pre", make_pre(False)), ("clf", HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED))]), RandomizedSearchCV,
                       {"clf__learning_rate": [0.03, 0.06, 0.1], "clf__max_leaf_nodes": [8, 15, 31], "clf__min_samples_leaf": [50, 100, 200], "clf__l2_regularization": [0, 1, 5], "clf__max_iter": [150, 300]}, True),
}
def ks_stat(y, p): f, t, _ = roc_curve(y, p); return float(np.max(t - f))
LOG = "results/experiments.csv"
if os.path.exists(LOG): os.remove(LOG)
def log_exp(row): pd.DataFrame([row]).to_csv(LOG, mode="a", header=not os.path.exists(LOG), index=False)
# experiment 0: simple business rule baseline (stock < quantity)
rule_p = X_te["stock_short"].fillna(0).values
log_exp(dict(experiment_id="exp_000", timestamp=datetime.datetime.now().isoformat(timespec="seconds"), dataset=f"medical_requests_v2.csv@{sha}", model="Rule: stock < quantity", params="-", cv_auc=np.nan, cv_auc_std=np.nan, train_auc=np.nan,
             test_auc=roc_auc_score(y_te, rule_p), test_pr_auc=average_precision_score(y_te, rule_p), test_ks=ks_stat(y_te, rule_p), seconds=0))
R["rule_baseline_auc"] = float(roc_auc_score(y_te, rule_p))
models, comp = {}, []
sub = slice(None, None, 3)     # systematic 1/3 sample (keeps time order) for the slow hyper-parameter searches
for k, (name, (pipe, Srch, grid, use_sub)) in enumerate(cands.items(), 1):
    t0 = time.time(); kw = dict(n_iter=5, random_state=SEED) if Srch is RandomizedSearchCV else {}
    s = Srch(pipe, grid, scoring="roc_auc", cv=tscv3, n_jobs=1, refit=False, **kw).fit(X_tr.iloc[sub] if use_sub else X_tr, y_tr.iloc[sub] if use_sub else y_tr)
    best = clone(pipe).set_params(**s.best_params_).fit(X_tr, y_tr)
    cv = cross_validate(clone(pipe).set_params(**s.best_params_), X_tr, y_tr, cv=tscv4, n_jobs=1, scoring={"auc": "roc_auc", "pr": "average_precision"})
    p_te, p_tr = best.predict_proba(X_te)[:, 1], best.predict_proba(X_tr)[:, 1]; models[name] = best
    row = dict(model=name, best_params={a.replace("clf__", ""): (b.item() if hasattr(b, "item") else b) for a, b in s.best_params_.items()}, cv_auc_mean=cv["test_auc"].mean(), cv_auc_std=cv["test_auc"].std(), cv_pr_mean=cv["test_pr"].mean(),
               train_auc=roc_auc_score(y_tr, p_tr), test_auc=roc_auc_score(y_te, p_te), test_pr_auc=average_precision_score(y_te, p_te), test_ks=ks_stat(y_te, p_te), seconds=time.time() - t0)
    comp.append(row); print(name, round(row["cv_auc_mean"], 4), round(row["test_auc"], 4), f"{row['seconds']:.0f}s", flush=True)
    log_exp(dict(experiment_id=f"exp_{k:03d}", timestamp=datetime.datetime.now().isoformat(timespec="seconds"), dataset=f"medical_requests_v2.csv@{sha}", model=name, params=json.dumps(row["best_params"]), cv_auc=row["cv_auc_mean"], cv_auc_std=row["cv_auc_std"],
                 train_auc=row["train_auc"], test_auc=row["test_auc"], test_pr_auc=row["test_pr_auc"], test_ks=row["test_ks"], seconds=row["seconds"]))
cdf = pd.DataFrame(comp); cdf["gap"] = cdf.train_auc - cdf.test_auc; R["model_comparison"] = cdf.to_dict("records")
best_name = cdf.sort_values("cv_auc_mean", ascending=False).iloc[0].model; lr_auc = cdf.set_index("model").loc["Logistic Regression", "cv_auc_mean"]
champ_name = "Logistic Regression" if cdf.cv_auc_mean.max() - lr_auc <= 0.005 else best_name; champ = models[champ_name]
R["best_by_cv"], R["champion"], R["lr_gap_to_best"] = best_name, champ_name, float(cdf.cv_auc_mean.max() - lr_auc); print("CHAMPION", champ_name, flush=True)

fig, ax = plt.subplots(figsize=(6, 3.4)); xx = np.arange(len(cdf)); w = .27
ax.bar(xx - w, cdf.cv_auc_mean, w, yerr=cdf.cv_auc_std, label="CV ROC-AUC", color=C1); ax.bar(xx, cdf.test_auc, w, label="Test ROC-AUC", color="#5DADE2"); ax.bar(xx + w, cdf.test_pr_auc, w, label="Test PR-AUC", color=C2)
ax.set_xticks(xx); ax.set_xticklabels(cdf.model, rotation=12); ax.set_ylim(0, 1); ax.legend(fontsize=7); ax.set_title("Experiment results"); save("07_model_comparison")
fig, ax = plt.subplots(figsize=(4.8, 4))
for n_, m_ in models.items(): pp = m_.predict_proba(X_te)[:, 1]; f, t, _ = roc_curve(y_te, pp); ax.plot(f, t, label=f"{n_} ({roc_auc_score(y_te, pp):.3f})")
ax.plot([0, 1], [0, 1], "--", color=C3); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(fontsize=7); ax.set_title("ROC curves (test)"); save("08_roc_curves")

# ================= calibrate champion =================
cal = CalibratedClassifierCV(champ, method="sigmoid", cv=3).fit(X_tr, y_tr); p_te = cal.predict_proba(X_te)[:, 1]
tm = dict(roc_auc=roc_auc_score(y_te, p_te), gini=2 * roc_auc_score(y_te, p_te) - 1, pr_auc=average_precision_score(y_te, p_te), ks=ks_stat(y_te, p_te), brier=brier_score_loss(y_te, p_te), base_rate=float(y_te.mean()), train_base_rate=float(y_tr.mean()))
fr, mp = calibration_curve(y_te, p_te, n_bins=10, strategy="quantile"); R["calibration_mean_pred"], R["calibration_mean_obs"] = float(p_te.mean()), float(y_te.mean())
fig, ax = plt.subplots(figsize=(4, 3.6)); ax.plot(mp, fr, "o-", color=C1); lim = max(mp.max(), fr.max()) * 1.05; ax.plot([0, lim], [0, lim], "--", color=C3); ax.set_xlabel("Predicted bounce probability"); ax.set_ylabel("Observed bounce rate"); ax.set_title("Calibration (test period)"); save("09_calibration")
pr_, rc_, _ = precision_recall_curve(y_te, p_te); fig, ax = plt.subplots(figsize=(4.3, 3.4)); ax.plot(rc_, pr_, color=C1); ax.axhline(y_te.mean(), color=C3, ls="--"); ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(f"Precision-Recall (AP={tm['pr_auc']:.3f})"); save("10_pr_curve")
res = pd.DataFrame({"p": p_te, "y": y_te.values}); res["decile"] = pd.qcut(res.p.rank(method="first", ascending=False), 10, labels=range(1, 11))
dec = res.groupby("decile", observed=True).agg(n=("y", "size"), bounces=("y", "sum"), avg_p=("p", "mean")); dec["rate"] = dec.bounces / dec.n; dec["cum_capture"] = dec.bounces.cumsum() / dec.bounces.sum(); dec["lift"] = dec.rate / y_te.mean()
R["decile_table"] = dec.reset_index().round(4).to_dict("records"); tm["lift_top_decile"] = float(dec.lift.iloc[0])
fig, axs = plt.subplots(1, 2, figsize=(9, 3.3)); axs[0].bar(dec.index.astype(str), dec.rate * 100, color=C1); axs[0].axhline(y_te.mean() * 100, color=C2, ls="--"); axs[0].set_title("Bounce % by risk decile (1 = riskiest)")
axs[1].plot([0] + list(range(1, 11)), [0] + list(dec.cum_capture * 100), "o-", color=C1); axs[1].plot([0, 10], [0, 100], "--", color=C3); axs[1].set_title("Cumulative % of bounces captured"); axs[1].set_xlabel("Decile"); save("11_gains_lift")

# ================= business simulation (decision rule driven by money) =================
tick_med = tr.groupby("medicine_category").ticket_value.median()
def ticket(d): return d.ticket_value.fillna(d.medicine_category.map(tick_med)).fillna(tr.ticket_value.median()).values
T = ticket(te); yv = y_te.values; nrows = len(te)
days = (te.request_date.max() - te.request_date.min()).days + 1; ANN = 365 / days; R["annual_factor"] = ANN; R["test_days"] = days
def policy(flag, eff):
    cost = (E["cost_pct_of_ticket"] * T + E["fixed_cost_inr"]) * flag; caught = flag & (yv == 1)
    prevented = eff * caught.sum(); recov = eff * T[caught].sum()
    return dict(flagged=int(flag.sum()), flag_rate=float(flag.mean()), bounces_caught=int(caught.sum()), recall=float(caught.sum() / yv.sum()), precision=float(caught.sum() / max(flag.sum(), 1)),
                bounce_reduction=float(prevented / yv.sum()), bounce_rate_after=float((yv.sum() - prevented) / nrows), revenue_recovered=float(recov), action_cost=float(cost.sum()), net_gain=float(recov - cost.sum()))
def model_flag(p, eff): return p * eff * T > (E["cost_pct_of_ticket"] * T + E["fixed_cost_inr"])
eff = E["effectiveness"]; flag_m = model_flag(p_te, eff)
rule_flag = ((te.stock_short.fillna(0) == 1) | (te.stock_cover_days.fillna(99) < 1.5)).values
pols = {"Do nothing": policy(np.zeros(nrows, bool), eff), "Blanket (act on every request)": policy(np.ones(nrows, bool), eff), "Rule (stock short / cover < 1.5 d)": policy(rule_flag, eff), "ML model (value-based)": policy(flag_m, eff)}
lost_rev = float(T[yv == 1].sum()); tot_rev = float(T.sum())
for k_, v in pols.items():
    for f_ in ["revenue_recovered", "action_cost", "net_gain"]: v[f_ + "_annual"] = v[f_] * ANN
R["policies"] = pols; R["economics_meta"] = dict(test_revenue=tot_rev, test_lost_revenue=lost_rev, lost_annual=lost_rev * ANN, test_bounces=int(yv.sum()), base_bounce_rate=float(yv.mean()), assumptions=E)
sens = []
for e_ in [0.3, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8]:
    pm = policy(model_flag(p_te, e_), e_); sens.append(dict(effectiveness=e_, bounce_reduction=pm["bounce_reduction"], net_gain_annual=pm["net_gain"] * ANN, recovered_annual=pm["revenue_recovered"] * ANN, cost_annual=pm["action_cost"] * ANN))
R["sensitivity"] = sens
S = pd.DataFrame(sens); fig, axs = plt.subplots(1, 2, figsize=(9, 3.2)); axs[0].plot(S.effectiveness * 100, S.bounce_reduction * 100, "o-", color=C1); axs[0].axhline(30, color=C2, ls="--"); axs[0].set_title("Bounce reduction % vs action effectiveness"); axs[0].set_xlabel("Effectiveness %")
axs[1].plot(S.effectiveness * 100, S.net_gain_annual / 1e5, "o-", color=C1); axs[1].axhline(20, color=C2, ls="--"); axs[1].set_title("Annual net revenue gain (Rs. lakh)"); axs[1].set_xlabel("Effectiveness %"); save("14_sensitivity")
pn = list(pols); fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
axs[0].bar(range(4), [pols[k]["bounce_reduction"] * 100 for k in pn], color=[C3, "#F39C12", "#5DADE2", C1]); axs[0].set_xticks(range(4)); axs[0].set_xticklabels([k.split(" (")[0] for k in pn], rotation=12); axs[0].set_title("Bounce reduction %")
axs[1].bar(np.arange(4) - .2, [pols[k]["revenue_recovered_annual"] / 1e5 for k in pn], .4, label="Revenue recovered", color=C1); axs[1].bar(np.arange(4) + .2, [pols[k]["action_cost_annual"] / 1e5 for k in pn], .4, label="Inventory/action cost", color=C2)
axs[1].set_xticks(range(4)); axs[1].set_xticklabels([k.split(" (")[0] for k in pn], rotation=12); axs[1].set_title("Annualised, Rs. lakh"); axs[1].legend(fontsize=7); save("13_policy_comparison")
pred = flag_m.astype(int); tn, fp, fn, tp = confusion_matrix(yv, pred).ravel()
tm.update(precision=precision_score(yv, pred), recall=recall_score(yv, pred), f1=f1_score(yv, pred), accuracy=(tp + tn) / len(yv), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), flag_rate=float(pred.mean())); R["test_metrics"] = tm
fig, ax = plt.subplots(figsize=(3.8, 3.4)); cm = np.array([[tn, fp], [fn, tp]]); ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2): ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
ax.set_xticks([0, 1]); ax.set_xticklabels(["No action", "Action"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Served", "Bounced"]); ax.set_title("Decisions vs outcome (test)"); save("12_confusion_matrix")

# explainability
sm = X_te.sample(20000, random_state=SEED); perm = permutation_importance(champ, sm, y_te.loc[sm.index], scoring="roc_auc", n_repeats=3, random_state=SEED, n_jobs=1)
imp = pd.Series(perm.importances_mean, index=sm.columns).sort_values(ascending=False); R["perm_importance"] = imp.head(10).round(4).to_dict()
fig, ax = plt.subplots(figsize=(5, 3.6)); imp.head(10).iloc[::-1].plot.barh(ax=ax, color=C1); ax.set_xlabel("Drop in ROC-AUC when shuffled"); ax.set_title("What drives bounces"); save("15_feature_importance")
if champ_name == "Logistic Regression":
    nm = champ.named_steps["pre"].get_feature_names_out(); co = pd.Series(champ.named_steps["clf"].coef_[0], index=nm); od = np.exp(co)
    R["odds_up"] = od.sort_values(ascending=False).head(6).round(3).to_dict(); R["odds_down"] = od.sort_values().head(6).round(3).to_dict()

# ================= robustness =================
rob = {}; rng = np.random.default_rng(SEED); stds = X_tr[num_cols].std()
rob["cv_auc_folds"] = None
rob["noise_auc"] = {}
for k_ in [0, .05, .1, .2, .5]:
    Xn = X_te.copy(); Xn[num_cols] = Xn[num_cols] + rng.normal(0, 1, Xn[num_cols].shape) * stds.values * k_; rob["noise_auc"][k_] = float(roc_auc_score(y_te, champ.predict_proba(Xn)[:, 1]))
rob["missing_auc"] = {}
for k_ in [0, .1, .2, .3]:
    Xm = X_te.copy(); Xm[num_cols] = Xm[num_cols].mask(rng.random(Xm[num_cols].shape) < k_); rob["missing_auc"][k_] = float(roc_auc_score(y_te, champ.predict_proba(Xm)[:, 1]))
fig, axs = plt.subplots(1, 2, figsize=(8, 3)); axs[0].plot([k * 100 for k in rob["noise_auc"]], list(rob["noise_auc"].values()), "o-", color=C1); axs[0].set_title("AUC vs noise (% of feature std)"); axs[0].set_ylim(.5, 1)
axs[1].plot([k * 100 for k in rob["missing_auc"]], list(rob["missing_auc"].values()), "o-", color=C2); axs[1].set_title("AUC vs % values missing"); axs[1].set_ylim(.5, 1); save("16_robustness")
te2 = te.assign(p=p_te, flag=flag_m.astype(int), m=te.request_date.dt.to_period("M").astype(str)); rob["monthly_test_auc"] = {k_: float(roc_auc_score(g.bounced, g.p)) for k_, g in te2.groupby("m") if g.bounced.nunique() > 1}
rob["monthly_test_bounce"] = te2.groupby("m").bounced.mean().to_dict(); rob["monthly_test_pred"] = te2.groupby("m").p.mean().to_dict()
te2["age_group"] = pd.cut(te2.patient_age, [0, 17, 59, 120], labels=["<18", "18-59", "60+"]).astype(str)
seg = {}
for c in ["patient_gender", "age_group", "store_type", "visit_type", "city_tier"]:
    rows = []
    for k_, g in te2.groupby(c):
        rows.append(dict(segment=str(k_), n=len(g), bounce_rate=float(g.bounced.mean()), auc=float(roc_auc_score(g.bounced, g.p)) if g.bounced.nunique() > 1 else None, action_rate=float(g.flag.mean()), recall=float(g.loc[g.bounced == 1, "flag"].mean())))
    seg[c] = rows
rob["segments"] = seg; gm = seg["patient_gender"]; rob["fairness"] = dict(action_gap=abs(gm[0]["action_rate"] - gm[1]["action_rate"]), recall_gap=abs(gm[0]["recall"] - gm[1]["recall"])); R["robustness"] = rob

# ================= dashboard data, SQL, dashboard image, wireframe =================
bands = pd.cut(p_te, [0, .05, .15, .30, 1.01], labels=["Low (<5%)", "Medium (5-15%)", "High (15-30%)", "Very High (>30%)"], include_lowest=True)
bt = pd.DataFrame({"band": bands, "y": yv, "p": p_te}).groupby("band", observed=True).agg(requests=("y", "size"), actual_bounce_rate=("y", "mean"), avg_predicted=("p", "mean")).reset_index(); R["risk_bands"] = bt.round(4).to_dict("records")
sc = te[["request_id", "request_date", "store_id", "store_type", "visit_type", "medicine_category", "stock_cover_days", "wait_time_min"]].copy(); sc["ticket_value"] = T.round(2); sc["bounce_probability"] = p_te.round(4); sc["risk_band"] = np.asarray(bands.astype(str))
sc["recommended_action"] = np.where(flag_m, "Pre-position stock / expedite", "No action"); sc["bounced"] = yv; sc.to_csv("results/scored_requests_for_powerbi.csv", index=False)
con = sqlite3.connect(":memory:"); sc.to_sql("scored_requests", con, index=False)
sql = {"Portfolio KPIs": "SELECT COUNT(*) AS requests, ROUND(AVG(bounced)*100,2) AS bounce_rate_pct, ROUND(SUM(ticket_value)/100000.0,1) AS revenue_lakh FROM scored_requests;",
       "Bounce by risk band": "SELECT risk_band, COUNT(*) AS requests, ROUND(AVG(bounced)*100,2) AS actual_bounce_pct, ROUND(AVG(bounce_probability)*100,2) AS avg_predicted_pct FROM scored_requests GROUP BY risk_band ORDER BY avg_predicted_pct;",
       "Action summary": "SELECT recommended_action, COUNT(*) AS requests, ROUND(AVG(bounced)*100,2) AS bounce_pct, ROUND(SUM(CASE WHEN bounced=1 THEN ticket_value ELSE 0 END)/100000.0,2) AS lost_revenue_lakh FROM scored_requests GROUP BY recommended_action;",
       "Worst store-category combos": "SELECT store_id, medicine_category, COUNT(*) AS requests, ROUND(AVG(bounced)*100,2) AS bounce_pct FROM scored_requests GROUP BY store_id, medicine_category HAVING COUNT(*) >= 100 ORDER BY bounce_pct DESC LIMIT 5;"}
R["sql"] = {k_: dict(query=q, result=pd.read_sql(q, con).to_dict("records")) for k_, q in sql.items()}
pm = pols["ML model (value-based)"]
fig = plt.figure(figsize=(13, 8)); gs = fig.add_gridspec(3, 4, height_ratios=[.55, 1.2, 1.2]); fig.suptitle("Patient Bounce-Rate Dashboard (sample data)", fontsize=15, fontweight="bold", color=C1)
for i, (k_, v) in enumerate([("Bounce rate (test period)", f"{y_te.mean():.1%}"), ("Model ROC-AUC", f"{tm['roc_auc']:.3f}"), ("Bounce reduction", f"{pm['bounce_reduction']:.0%}"), ("Net revenue gain / yr", f"Rs. {pm['net_gain_annual']/1e5:.0f} lakh")]):
    ax = fig.add_subplot(gs[0, i]); ax.axis("off"); ax.add_patch(plt.Rectangle((0, 0), 1, 1, color="#EAF1F8", transform=ax.transAxes)); ax.text(.5, .6, v, ha="center", fontsize=20, fontweight="bold", color=C1); ax.text(.5, .2, k_, ha="center", fontsize=10)
ax = fig.add_subplot(gs[1, 0:2]); ax.plot(mon.index, mon["mean"] * 100, "o-", color=C2); ax.set_title("Bounce rate % by month"); ax.tick_params(axis="x", rotation=45, labelsize=7)
ax = fig.add_subplot(gs[1, 2]); r = df.groupby("medicine_category")[TARGET].mean().sort_values() * 100; ax.barh(r.index, r.values, color=C1); ax.set_title("Bounce % by category")
ax = fig.add_subplot(gs[1, 3]); ax.bar(dec.index.astype(str), dec.rate * 100, color=C2); ax.set_title("Bounce % by risk decile")
ax = fig.add_subplot(gs[2, 0:2]); imp.head(8).iloc[::-1].plot.barh(ax=ax, color=C1); ax.set_title("Top bounce drivers")
ax = fig.add_subplot(gs[2, 2]); ax.bar([k.split(" (")[0].replace("Blanket", "Blanket") for k in pn[1:]], [pols[k]["action_cost_annual"] / 1e5 for k in pn[1:]], color=[C3, "#5DADE2", C1]); ax.set_title("Annual action cost (Rs. lakh)"); ax.tick_params(axis="x", rotation=15, labelsize=7)
ax = fig.add_subplot(gs[2, 3]); ax.pie([1 - tm["flag_rate"], tm["flag_rate"]], labels=["No action", "Pre-position stock"], colors=[C1, C2], autopct="%1.0f%%"); ax.set_title("Requests flagged")
plt.tight_layout(rect=[0, 0, 1, .95]); plt.savefig(f"{OUT}/17_dashboard.png"); plt.close()
fig, ax = plt.subplots(figsize=(10, 6)); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
def box(x, y, w, h, t, fc="#FFFFFF"): ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec="#333", lw=1.2, ls="--")); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
box(.2, 5.2, 9.6, .6, "TITLE | Filters: Month, Store, Store type, Medicine category, Visit type", "#EEEEEE")
for i, t in enumerate(["KPI: Bounce rate", "KPI: Model AUC", "KPI: Bounce reduction", "KPI: Net revenue gain"]): box(.2 + i * 2.43, 4.2, 2.3, .85, t, "#EAF1F8")
box(.2, 2.3, 3.8, 1.75, "Line: Bounce rate by month\n(trend + forecast after action)"); box(4.1, 2.3, 2.9, 1.75, "Bar: Bounce % by medicine\ncategory / store"); box(7.1, 2.3, 2.7, 1.75, "Bounce % by risk decile")
box(.2, .2, 3.8, 1.9, "Top bounce drivers\n(stock cover, wait time ...)"); box(4.1, .2, 2.9, 1.9, "Table: highest-risk store x\ncategory, recommended action"); box(7.1, .2, 2.7, 1.9, "Inventory/action cost vs\nrevenue recovered")
ax.set_title("Rough sketch (wireframe) of the Power BI dashboard", fontsize=11); plt.savefig(f"{OUT}/18_dashboard_sketch.png", bbox_inches="tight"); plt.close()
def clean(o):
    if isinstance(o, dict): return {str(k_): clean(v) for k_, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    return o
json.dump(clean(R), open("results/results.json", "w"), indent=1, default=str); print("DONE", flush=True)
