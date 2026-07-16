"""Builds the Delos Advisors AML assessment notebook (nbformat).

Run: python build_notebook.py  ->  writes AML_Risk_Model.ipynb
"""
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

nb = new_notebook()
cells = []


def md(text):
    cells.append(new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(new_code_cell(text.strip("\n")))


def NEXT_STEPS_CELLS():
    """Sections 7-13: implementation of the Next-Steps roadmap."""

    # ===================================================================== 7
    md(r"""
---
## 7. Advanced Feature Engineering - Graph & Temporal Signals

Money-laundering is fundamentally a *network* and *timing* phenomenon. Behavioral aggregates (§3)
miss the **topology** of how money moves and the **rhythm** at which it moves. Here I build:

- **Graph features** (`networkx`): PageRank (influence in the money-flow graph), k-core number
  (embeddedness in dense subgraphs), clustering coefficient & triangle count (cycle/mule rings),
  and reciprocal-partner count (back-and-forth layering).
- **Temporal features**: number of active time-steps, mean inter-transaction gap (velocity),
  and maximum single-step burst (structuring / smurfing).

All features remain **leakage-safe** - derived purely from `transactions.csv` structure and timing.
""")
    code(r"""
import networkx as nx

# ---- build the directed money-flow graph (aggregated edges) ----------------
edges = (transactions
         .groupby(["SENDER_ACCOUNT_ID", "RECEIVER_ACCOUNT_ID"])
         .agg(w=("TX_AMOUNT", "sum"), c=("TX_AMOUNT", "size"))
         .reset_index())

G = nx.DiGraph()
G.add_nodes_from(accounts["ACCOUNT_ID"].tolist())          # include inactive accounts
for s, r, w, c in edges[["SENDER_ACCOUNT_ID", "RECEIVER_ACCOUNT_ID", "w", "c"]].itertuples(index=False):
    G.add_edge(int(s), int(r), w=float(w), c=int(c))

print(f"Graph: {G.number_of_nodes():,} nodes | {G.number_of_edges():,} edges")

# undirected view WITHOUT self-loops (core_number / clustering require this)
Gu = G.to_undirected()
Gu.remove_edges_from(nx.selfloop_edges(Gu))

pagerank   = nx.pagerank(G, weight="w")
core_num   = nx.core_number(Gu)
clustering = nx.clustering(Gu)
triangles  = nx.triangles(Gu)

# reciprocal partners: accounts we both send to AND receive from (layering rings)
reciprocal = {}
for n in G.nodes():
    succ = set(G.successors(n))
    pred = set(G.predecessors(n))
    reciprocal[n] = len(succ & pred)

gfeat = pd.DataFrame({
    "g_pagerank":   pd.Series(pagerank),
    "g_core":       pd.Series(core_num),
    "g_clustering": pd.Series(clustering),
    "g_triangles":  pd.Series(triangles),
    "g_reciprocal": pd.Series(reciprocal),
}).reindex(accounts["ACCOUNT_ID"]).fillna(0.0)
gfeat.index.name = "ACCOUNT_ID"
gfeat.head()
""")
    code(r"""
# ---- temporal features -----------------------------------------------------
snd = transactions[["SENDER_ACCOUNT_ID",   "TIMESTAMP"]].rename(columns={"SENDER_ACCOUNT_ID":   "ACCOUNT_ID"})
rcv = transactions[["RECEIVER_ACCOUNT_ID", "TIMESTAMP"]].rename(columns={"RECEIVER_ACCOUNT_ID": "ACCOUNT_ID"})
events = pd.concat([snd, rcv], ignore_index=True)

def _temporal(ts):
    ts = np.sort(ts.values)
    uniq = np.unique(ts)
    gap_mean = float(np.mean(np.diff(uniq))) if uniq.size > 1 else 0.0
    max_burst = int(pd.Series(ts).value_counts().max())
    return pd.Series({"t_active_steps": uniq.size,
                      "t_gap_mean":     gap_mean,
                      "t_max_burst":    max_burst,
                      "t_first":        float(uniq.min()),
                      "t_last":         float(uniq.max())})

tfeat = events.groupby("ACCOUNT_ID")["TIMESTAMP"].apply(_temporal).unstack()
tfeat = tfeat.reindex(accounts["ACCOUNT_ID"]).fillna(0.0)
tfeat.index.name = "ACCOUNT_ID"

# ---- enriched feature matrix ----------------------------------------------
feat_ext = feat.join(gfeat).join(tfeat)
print("Enriched feature matrix:", feat_ext.shape)

Xtr_e = feat_ext.loc[X_train.index]
Xte_e = feat_ext.loc[X_test.index]
tfeat.head()
""")

    # ===================================================================== 8
    md(r"""
---
## 8. Extended Model Zoo (EPG4001 - Supervised Learning)

Beyond the baseline, I compare the full family of classifiers from my supervised-learning course on
the **enriched** feature set. Non-tree models are wrapped in a scaling `Pipeline`; tree ensembles use
`class_weight`/`scale_pos_weight` to respect the imbalance.
""")
    code(r"""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

def scaled(est):
    return Pipeline([("sc", StandardScaler()), ("clf", est)])

pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

zoo = {
    "LogReg-L2":     scaled(LogisticRegression(max_iter=2000, class_weight="balanced")),
    "LogReg-L1":     scaled(LogisticRegression(max_iter=2000, penalty="l1", solver="liblinear", class_weight="balanced")),
    "LogReg-Elastic":scaled(LogisticRegression(max_iter=5000, penalty="elasticnet", solver="saga", l1_ratio=0.5, class_weight="balanced")),
    "LDA":           scaled(LinearDiscriminantAnalysis()),
    "QDA":           scaled(QuadraticDiscriminantAnalysis(reg_param=0.1)),
    "GaussianNB":    scaled(GaussianNB()),
    "KNN":           scaled(KNeighborsClassifier(n_neighbors=15)),
    "SVM-RBF":       scaled(SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=RANDOM_STATE)),
    "RandomForest":  RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                            n_jobs=-1, random_state=RANDOM_STATE),
}
if HAS_XGB:
    from xgboost import XGBClassifier
    zoo["XGBoost"] = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                                   subsample=0.9, colsample_bytree=0.9, scale_pos_weight=pos_weight,
                                   eval_metric="aucpr", random_state=RANDOM_STATE, n_jobs=-1)

zoo_rows = []
zoo_proba = {}
for name, est in zoo.items():
    est.fit(Xtr_e, y_train)
    proba = est.predict_proba(Xte_e)[:, 1]
    zoo_proba[name] = proba
    m = evaluate(y_test, proba)
    m["Model"] = name
    zoo_rows.append(m)

zoo_df = pd.DataFrame(zoo_rows).set_index("Model").sort_values("PR-AUC", ascending=False)
zoo_df.round(3)
""")
    code(r"""
fig, ax = plt.subplots(figsize=(9, 4.5))
zoo_df["PR-AUC"].sort_values().plot.barh(ax=ax, color=NAVY)
ax.set_title("Model zoo - PR-AUC on enriched features (higher = better)", fontweight="bold")
ax.set_xlabel("PR-AUC"); ax.grid(axis="x", alpha=.3)
for i, v in enumerate(zoo_df["PR-AUC"].sort_values()):
    ax.text(v + .005, i, f"{v:.3f}", va="center", fontsize=9)
plt.tight_layout(); plt.show()

zoo_best = zoo_df.index[0]
print("Best model on enriched features:", zoo_best)
""")

    # ===================================================================== 9
    md(r"""
---
## 9. Robust Validation - Cross-Validation & Bootstrap Confidence Intervals

A single train/test split can be optimistic. I estimate generalisation with **stratified 5-fold CV**
(mean ± std of PR-AUC and ROC-AUC) and quantify uncertainty on the test PR-AUC with a
**bootstrap 95 % confidence interval** (IMT3850 - statistical inference).
""")
    code(r"""
from sklearn.model_selection import StratifiedKFold, cross_val_score

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
X_all_e, y_all = feat_ext, y

cv_rows = []
for name in list(zoo_df.index[:4]):          # top-4 models
    est = zoo[name]
    ap  = cross_val_score(est, X_all_e, y_all, cv=cv, scoring="average_precision", n_jobs=-1)
    roc = cross_val_score(est, X_all_e, y_all, cv=cv, scoring="roc_auc",           n_jobs=-1)
    cv_rows.append({"Model": name,
                    "PR-AUC (mean)": ap.mean(),  "PR-AUC (std)": ap.std(),
                    "ROC-AUC (mean)": roc.mean(), "ROC-AUC (std)": roc.std()})
cv_df = pd.DataFrame(cv_rows).set_index("Model")
cv_df.round(3)
""")
    code(r"""
# ---- bootstrap 95% CI on best-model test PR-AUC ----------------------------
from sklearn.metrics import average_precision_score

best_proba = zoo_proba[zoo_best]
rng = np.random.default_rng(RANDOM_STATE)
y_arr = y_test.values
n = len(y_arr)
boot = []
for _ in range(2000):
    idx = rng.integers(0, n, n)
    if y_arr[idx].sum() == 0:
        continue
    boot.append(average_precision_score(y_arr[idx], best_proba[idx]))
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"{zoo_best} test PR-AUC = {average_precision_score(y_arr, best_proba):.3f} "
      f"(95% bootstrap CI: {lo:.3f} - {hi:.3f})")

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist(boot, bins=40, color=NAVY, alpha=.8)
ax.axvline(lo, color=RED, ls="--"); ax.axvline(hi, color=RED, ls="--")
ax.set_title(f"Bootstrap distribution of PR-AUC - {zoo_best}", fontweight="bold")
ax.set_xlabel("PR-AUC"); plt.tight_layout(); plt.show()
""")

    # ===================================================================== 10
    md(r"""
---
## 10. Imbalance Handling & Probability Calibration (EPG4001)

The target is imbalanced (≈17 % positive). I compare resampling strategies from `imbalanced-learn`
- **SMOTE**, **random undersampling**, and **SMOTE-Tomek** - against the `class_weight` baseline,
then **calibrate** the winning model's probabilities (isotonic) so that predicted scores can be read
as genuine risk probabilities for the compliance team.
""")
    code(r"""
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek

base_clf = lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE)

strategies = {
    "class_weight":   RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                             n_jobs=-1, random_state=RANDOM_STATE),
    "SMOTE":          ImbPipeline([("s", SMOTE(random_state=RANDOM_STATE)),            ("c", base_clf())]),
    "UnderSampling":  ImbPipeline([("s", RandomUnderSampler(random_state=RANDOM_STATE)),("c", base_clf())]),
    "SMOTE-Tomek":    ImbPipeline([("s", SMOTETomek(random_state=RANDOM_STATE)),        ("c", base_clf())]),
}
imb_rows = []
for name, est in strategies.items():
    est.fit(Xtr_e, y_train)
    m = evaluate(y_test, est.predict_proba(Xte_e)[:, 1]); m["Strategy"] = name
    imb_rows.append(m)
imb_df = pd.DataFrame(imb_rows).set_index("Strategy").sort_values("PR-AUC", ascending=False)
imb_df.round(3)
""")
    code(r"""
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

rf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                            n_jobs=-1, random_state=RANDOM_STATE)
cal = CalibratedClassifierCV(rf, method="isotonic", cv=3)
cal.fit(Xtr_e, y_train)

p_raw = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                               n_jobs=-1, random_state=RANDOM_STATE
                               ).fit(Xtr_e, y_train).predict_proba(Xte_e)[:, 1]
p_cal = cal.predict_proba(Xte_e)[:, 1]

fig, ax = plt.subplots(figsize=(6, 5))
for p, lab, col in [(p_raw, "Uncalibrated", RED), (p_cal, "Calibrated (isotonic)", GREEN)]:
    ft, fp = calibration_curve(y_test, p, n_bins=10)
    ax.plot(fp, ft, "o-", color=col, label=lab)
ax.plot([0, 1], [0, 1], "k:", label="Perfect")
ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed fraction")
ax.set_title("Reliability curve - probability calibration", fontweight="bold")
ax.legend(); plt.tight_layout(); plt.show()
""")

    # ===================================================================== 11
    md(r"""
---
## 11. Cost-Based Threshold Optimisation

In AML the cost of a **missed launderer (false negative)** vastly exceeds the cost of an analyst
reviewing a **false positive**. I encode this in an explicit cost matrix and choose the decision
threshold that **minimises expected cost** - a far more defensible operating point than the default 0.5.
""")
    code(r"""
COST_FN = 100.0   # missed suspicious account (regulatory / reputational)
COST_FP = 1.0     # analyst reviews a clean account

thr_grid = np.linspace(0.01, 0.99, 99)
proba = zoo_proba[zoo_best]
costs, recalls, precisions = [], [], []
for t in thr_grid:
    pred = (proba >= t).astype(int)
    fn = int(((pred == 0) & (y_test.values == 1)).sum())
    fp = int(((pred == 1) & (y_test.values == 0)).sum())
    tp = int(((pred == 1) & (y_test.values == 1)).sum())
    costs.append(fn * COST_FN + fp * COST_FP)
    recalls.append(tp / max((y_test.values == 1).sum(), 1))
    precisions.append(tp / max(tp + fp, 1))

best_t = thr_grid[int(np.argmin(costs))]
print(f"Cost-optimal threshold = {best_t:.2f} "
      f"(recall={recalls[int(np.argmin(costs))]:.2%}, precision={precisions[int(np.argmin(costs))]:.2%})")

fig, ax1 = plt.subplots(figsize=(8, 4.5))
ax1.plot(thr_grid, costs, color=NAVY, label="Expected cost")
ax1.axvline(best_t, color=RED, ls="--", label=f"Optimal = {best_t:.2f}")
ax1.set_xlabel("Threshold"); ax1.set_ylabel("Expected cost", color=NAVY)
ax2 = ax1.twinx()
ax2.plot(thr_grid, recalls, color=GREEN, alpha=.6, label="Recall")
ax2.set_ylabel("Recall", color=GREEN)
ax1.set_title(f"Cost-optimal threshold (FN:FP = {int(COST_FN)}:{int(COST_FP)})", fontweight="bold")
ax1.legend(loc="upper right"); plt.tight_layout(); plt.show()
""")

    # ===================================================================== 12
    md(r"""
---
## 12. Unsupervised Behavioral Profiling (EPG4002 - Unsupervised Learning)

Even without labels, structure in account behavior is informative. I use **PCA** for 2-D visualisation,
**K-means** (choosing *k* via elbow + silhouette) to discover behavioral segments and profile their
fraud rates, and **DBSCAN** for density-based anomaly detection - a fully unsupervised complement to
the supervised model.
""")
    code(r"""
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score

Xs = StandardScaler().fit_transform(feat_ext.values)

pca = PCA(n_components=2, random_state=RANDOM_STATE)
P = pca.fit_transform(Xs)
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.scatter(P[y.values == 0, 0], P[y.values == 0, 1], s=6, alpha=.3, color="#9AA7B5", label="Normal")
ax.scatter(P[y.values == 1, 0], P[y.values == 1, 1], s=10, alpha=.6, color=RED, label="Fraud")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
ax.set_title("PCA projection of account behavior", fontweight="bold")
ax.legend(); plt.tight_layout(); plt.show()
""")
    code(r"""
ks = range(2, 9)
inertias, sils = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(Xs, km.labels_, sample_size=3000, random_state=RANDOM_STATE))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
a1.plot(list(ks), inertias, "o-", color=NAVY); a1.set_title("Elbow (inertia)"); a1.set_xlabel("k")
a2.plot(list(ks), sils, "o-", color=GREEN);   a2.set_title("Silhouette"); a2.set_xlabel("k")
for a in (a1, a2): a.grid(alpha=.3)
plt.tight_layout(); plt.show()

best_k = list(ks)[int(np.argmax(sils))]
km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
prof = pd.DataFrame({"cluster": km.labels_, "fraud": y.values})
cluster_profile = prof.groupby("cluster")["fraud"].agg(["mean", "size"]).rename(
    columns={"mean": "fraud_rate", "size": "n_accounts"}).sort_values("fraud_rate", ascending=False)
print(f"Chosen k = {best_k}")
cluster_profile.round(3)
""")
    code(r"""
# ---- DBSCAN density-based anomaly detection --------------------------------
Pn = PCA(n_components=5, random_state=RANDOM_STATE).fit_transform(Xs)
db = DBSCAN(eps=1.5, min_samples=10).fit(Pn)
is_outlier = db.labels_ == -1
print(f"DBSCAN outliers: {is_outlier.sum():,} accounts")
print(f"Fraud rate among outliers: {y.values[is_outlier].mean():.2%}  "
      f"vs baseline {y.values.mean():.2%}")
""")

    # ===================================================================== 13
    md(r"""
---
## 13. Explainability for Analysts - SHAP & LIME (Ética en IA)

A compliance analyst must understand *why* an account was flagged. I provide **global** SHAP importance
and a **local** explanation for a single high-risk account using both **SHAP** (waterfall) and **LIME**.
This supports auditability, regulatory defensibility and fairness (XAI).
""")
    code(r"""
rf_x = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                              n_jobs=-1, random_state=RANDOM_STATE).fit(Xtr_e, y_train)
proba_x = rf_x.predict_proba(Xte_e)[:, 1]
top_idx = int(np.argmax(proba_x))
top_account = Xte_e.index[top_idx]
print(f"Explaining highest-risk flagged account: ACCOUNT_ID={top_account} "
      f"(risk score={proba_x[top_idx]:.3f})")
""")
    code(r"""
if HAS_SHAP:
    import shap
    bg = shap.utils.sample(Xtr_e, 200, random_state=RANDOM_STATE)
    explainer = shap.TreeExplainer(rf_x, bg)
    sv = explainer(Xte_e.iloc[[top_idx]], check_additivity=False)
    # binary classifier -> take positive class slice
    sv_pos = sv[..., 1] if sv.values.ndim == 3 else sv
    shap.plots.waterfall(sv_pos[0], max_display=12, show=False)
    plt.title(f"SHAP local explanation - account {top_account}", fontweight="bold")
    plt.tight_layout(); plt.show()
else:
    print("shap not available")
""")
    code(r"""
import lime.lime_tabular

lime_exp = lime.lime_tabular.LimeTabularExplainer(
    training_data=Xtr_e.values,
    feature_names=list(Xtr_e.columns),
    class_names=["Normal", "Fraud"],
    discretize_continuous=True,
    random_state=RANDOM_STATE)

exp = lime_exp.explain_instance(Xte_e.iloc[top_idx].values, rf_x.predict_proba, num_features=10)
fig = exp.as_pyplot_figure()
fig.set_size_inches(8, 5)
plt.title(f"LIME local explanation - account {top_account}", fontweight="bold")
plt.tight_layout(); plt.show()
""")




# ----------------------------------------------------------------------------- title
md(r"""
<div style="padding:14px 22px;background:#F4F7FB;">

# Account-Level AML Risk Model
### Identifying suspicious accounts from transaction behavior - IBM AMLSim dataset

**Author:** Armando Arredondo Valle  
**Prepared for:** Delos Advisors - Data Scientist / AI-Engineer Assessment  
**Date:** July 2026

</div>

---

## Objective

> **Based only on an account's transaction activity, which accounts are most likely to be suspicious?**

This is framed as a **binary classification / risk-ranking** problem at the **account level**. For every
account we produce a **risk score** in `[0, 1]`, allowing analysts to rank and triage accounts. The goal
is a *clear, practical and well-reasoned* baseline for an AML transaction-monitoring solution - not a
production system.

**Notebook roadmap**

| # | Section | Assessment ref |
|---|---------|----------------|
| 1 | Data analysis & EDA | III.A |
| 2 | Feature engineering (leakage-safe) | III.B |
| 3 | Model development (Logistic Regression + tree ensembles) | III.C |
| 4 | Model evaluation & metric prioritization | III.D |
| 5 | Results interpretation (importance, SHAP) | III.E |
| 6 | Next steps | IV.C.7 |
""")

# ----------------------------------------------------------------------------- setup
md(r"""
## 0. Setup

Standard scientific-Python stack. `xgboost` and `shap` are optional; the notebook degrades
gracefully if they are unavailable.
""")

code(r"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve,
)

RANDOM_STATE = 42
sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["figure.dpi"] = 110
NAVY, RED, GREEN = "#1F4E79", "#C0392B", "#27AE60"

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

print(f"xgboost available: {HAS_XGB}  |  shap available: {HAS_SHAP}")
""")

# ----------------------------------------------------------------------------- 1. EDA
md(r"""
---
## 1. Data Analysis (III.A)

We load the three provided files and characterise them before any modeling.
""")

code(r"""
accounts = pd.read_csv("accounts.csv")
transactions = pd.read_csv("transactions.csv")
alerts = pd.read_csv("alerts.csv")

print("accounts     :", accounts.shape)
print("transactions :", transactions.shape)
print("alerts       :", alerts.shape)
accounts.head()
""")

md(r"""
### 1.1 What each file contains

- **`accounts.csv`** - one row per account (customer). Columns: `ACCOUNT_ID`, `CUSTOMER_ID`,
  `INIT_BALANCE`, `COUNTRY`, `ACCOUNT_TYPE`, `IS_FRAUD` (**our target**), `TX_BEHAVIOR_ID`
  (AMLSim generator profile).
- **`transactions.csv`** - one row per transfer. Columns: `TX_ID`, `SENDER_ACCOUNT_ID`,
  `RECEIVER_ACCOUNT_ID`, `TX_TYPE`, `TX_AMOUNT`, `TIMESTAMP`, `IS_FRAUD`, `ALERT_ID`.
- **`alerts.csv`** - transaction-level suspicious events raised by AMLSim, with an `ALERT_TYPE`
  (`fan_in`, `cycle`). This is a **label artifact** - see the leakage note below.
""")

code(r"""
for name, df in [("accounts", accounts), ("transactions", transactions), ("alerts", alerts)]:
    print(f"\n===== {name} =====")
    print(df.dtypes)
""")

md(r"""
### 1.2 Number of accounts and transactions
""")

code(r"""
n_accounts = accounts["ACCOUNT_ID"].nunique()
n_tx = len(transactions)
active = set(transactions.SENDER_ACCOUNT_ID) | set(transactions.RECEIVER_ACCOUNT_ID)
print(f"Accounts            : {n_accounts:,}")
print(f"Transactions        : {n_tx:,}")
print(f"Accounts with >=1 tx : {len(active):,}")
print(f"Accounts with 0 tx   : {n_accounts - len(active):,}")
print(f"Timestamp range      : {transactions.TIMESTAMP.min()} .. {transactions.TIMESTAMP.max()} (synthetic steps)")
""")

md(r"""
### 1.3 Suspicious / SAR accounts (target definition)

> **Target = `accounts.IS_FRAUD`** - an account is *suspicious* if AMLSim flagged it as involved in a
> laundering typology. This is the label the model must predict from behavior.
""")

code(r"""
n_fraud = int(accounts.IS_FRAUD.sum())
rate = accounts.IS_FRAUD.mean()
print(f"Suspicious accounts : {n_fraud:,} / {n_accounts:,}  ({rate:.2%})")
print(f"Legitimate accounts : {n_accounts - n_fraud:,}  ({1-rate:.2%})")
print(f"\nFraud transactions  : {int(transactions.IS_FRAUD.sum()):,} / {n_tx:,}  ({transactions.IS_FRAUD.mean():.4%})")
print("\nAlert types:")
print(alerts.ALERT_TYPE.value_counts())
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
accounts.IS_FRAUD.value_counts().rename({False: "Legit", True: "Suspicious"}).plot(
    kind="bar", color=[GREEN, RED], ax=ax[0])
ax[0].set_title("Account-level class balance")
ax[0].set_ylabel("Accounts"); ax[0].tick_params(axis="x", rotation=0)

tv = pd.Series({"Legit": (~transactions.IS_FRAUD).sum(), "Suspicious": transactions.IS_FRAUD.sum()})
tv.plot(kind="bar", color=[GREEN, RED], ax=ax[1], logy=True)
ax[1].set_title("Transaction-level class balance (log scale)")
ax[1].set_ylabel("Transactions (log)"); ax[1].tick_params(axis="x", rotation=0)
plt.tight_layout(); plt.show()
""")

md(r"""
### 1.4 Class imbalance

- **Account level (~16.9% positive):** moderate imbalance - manageable with `class_weight="balanced"`
  and by prioritising imbalance-aware metrics (PR-AUC, recall) over raw accuracy.
- **Transaction level (~0.13% positive):** *severe* imbalance. We do **not** model at this level; we
  aggregate to the account level, where the signal is denser and matches the objective.

A naive "predict everyone legitimate" classifier would reach ~83% accuracy while catching **zero**
launderers - which is why accuracy is the wrong headline metric here.
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
amt = transactions.TX_AMOUNT.clip(lower=1e-2)
ax[0].hist(np.log10(amt), bins=60, color=NAVY, alpha=.85)
ax[0].set_title("log10(TX_AMOUNT) distribution")
ax[0].set_xlabel("log10(amount)"); ax[0].set_ylabel("transactions")

ts = transactions.TIMESTAMP.value_counts().sort_index()
ax[1].plot(ts.index, ts.values, color=NAVY)
ax[1].set_title("Transaction volume over time")
ax[1].set_xlabel("timestamp step"); ax[1].set_ylabel("transactions")
plt.tight_layout(); plt.show()

print(transactions.TX_AMOUNT.describe())
""")

md(r"""
### 1.5 Limitations of the synthetic dataset

1. **No real-world heterogeneity:** `COUNTRY` is always `US`, `ACCOUNT_TYPE` always `I`, and
   `TX_TYPE` always `TRANSFER` - these columns carry **zero signal** and are dropped.
2. **Generator artifacts:** `TX_BEHAVIOR_ID` and the `alerts.csv` typologies encode how AMLSim
   *created* the data. Using them would leak the label (see §2) and inflate results.
3. **Abstract time:** `TIMESTAMP` is an integer step (0-199), not a real datetime - limits
   seasonality / velocity features.
4. **Clean data:** no missing values, no fraud noise, and labels are perfectly known - real AML data
   is noisy, partially labelled and delayed.
5. **Balanced typologies:** each `TX_BEHAVIOR_ID` profile has exactly 2,000 accounts - unrealistically
   uniform. Real fraud is rarer and more heterogeneous, so metrics here are optimistic.
""")

# ----------------------------------------------------------------------------- 2. FE
md(r"""
---
## 2. Feature Engineering (III.B)

**Design principle - leakage-safe.** The objective is to predict suspicion *from transaction activity
alone*. We therefore derive features **only** from `transactions.csv`, and we **exclude**:

| Excluded field | Why (leakage / no signal) |
|----------------|---------------------------|
| `transactions.IS_FRAUD`, `ALERT_ID` | Direct label / label-derived |
| `alerts.csv` (all) | Ground-truth typologies (`fan_in`, `cycle`) - the answer key |
| `accounts.TX_BEHAVIOR_ID` | Generator profile → encodes fraud typology |
| `COUNTRY`, `ACCOUNT_TYPE`, `TX_TYPE` | Constant → no information |
| `INIT_BALANCE` | Account attribute, not *transaction activity* |

We instead engineer behavioral features capturing **volume, value, counterparties, network shape
(fan-in / fan-out), timing and flow imbalance** - the behaviors laundering typologies exhibit.
""")

code(r"""
tx = transactions[["SENDER_ACCOUNT_ID", "RECEIVER_ACCOUNT_ID", "TX_AMOUNT", "TIMESTAMP"]].copy()

# ---- Outgoing (as sender) -------------------------------------------------
out = tx.groupby("SENDER_ACCOUNT_ID").agg(
    out_count=("TX_AMOUNT", "size"),
    out_amt_sum=("TX_AMOUNT", "sum"),
    out_amt_mean=("TX_AMOUNT", "mean"),
    out_amt_std=("TX_AMOUNT", "std"),
    out_amt_max=("TX_AMOUNT", "max"),
    out_amt_min=("TX_AMOUNT", "min"),
    out_partners=("RECEIVER_ACCOUNT_ID", "nunique"),
    out_ts_min=("TIMESTAMP", "min"),
    out_ts_max=("TIMESTAMP", "max"),
).rename_axis("ACCOUNT_ID")

# ---- Incoming (as receiver) ----------------------------------------------
inc = tx.groupby("RECEIVER_ACCOUNT_ID").agg(
    in_count=("TX_AMOUNT", "size"),
    in_amt_sum=("TX_AMOUNT", "sum"),
    in_amt_mean=("TX_AMOUNT", "mean"),
    in_amt_std=("TX_AMOUNT", "std"),
    in_amt_max=("TX_AMOUNT", "max"),
    in_amt_min=("TX_AMOUNT", "min"),
    in_partners=("SENDER_ACCOUNT_ID", "nunique"),
    in_ts_min=("TIMESTAMP", "min"),
    in_ts_max=("TIMESTAMP", "max"),
).rename_axis("ACCOUNT_ID")

# ---- Self-loops (sender == receiver): possible structuring ---------------
self_tx = tx[tx.SENDER_ACCOUNT_ID == tx.RECEIVER_ACCOUNT_ID]
self_loops = self_tx.groupby("SENDER_ACCOUNT_ID").size().rename("self_loop_count").rename_axis("ACCOUNT_ID")

# ---- Assemble on the full account index ----------------------------------
feat = pd.DataFrame(index=accounts["ACCOUNT_ID"]).rename_axis("ACCOUNT_ID")
feat = feat.join(out).join(inc).join(self_loops)
feat = feat.fillna(0)  # inactive accounts / one-directional accounts -> 0
print("feature matrix (raw aggregates):", feat.shape)
feat.head()
""")

code(r"""
eps = 1.0  # smoothing to avoid divide-by-zero

# Totals & flow imbalance
feat["total_count"]   = feat.out_count + feat.in_count
feat["total_partners"] = feat.out_partners + feat.in_partners
feat["net_flow"]      = feat.in_amt_sum - feat.out_amt_sum
feat["flow_ratio"]    = feat.out_amt_sum / (feat.in_amt_sum + eps)          # >1 => net sender
feat["in_out_cnt_ratio"] = feat.in_count / (feat.out_count + eps)

# Network shape (fan-in / fan-out concentration)
feat["fan_in_ratio"]  = feat.in_partners  / (feat.in_count + eps)           # ->1 many unique senders
feat["fan_out_ratio"] = feat.out_partners / (feat.out_count + eps)
feat["reuse_out"]     = feat.out_count / (feat.out_partners + eps)          # repeated transfers to same partner
feat["reuse_in"]      = feat.in_count  / (feat.in_partners + eps)

# Value concentration (a single large transfer vs many)
feat["out_amt_concentration"] = feat.out_amt_max / (feat.out_amt_sum + eps)
feat["in_amt_concentration"]  = feat.in_amt_max  / (feat.in_amt_sum + eps)

# Timing / velocity
ts_min = feat[["out_ts_min", "in_ts_min"]].replace(0, np.nan).min(axis=1).fillna(0)
ts_max = feat[["out_ts_max", "in_ts_max"]].max(axis=1)
feat["active_span"]   = (ts_max - ts_min).clip(lower=0)
feat["tx_velocity"]   = feat.total_count / (feat.active_span + eps)         # tx per active step

# Self-loop rate
feat["self_loop_rate"] = feat.self_loop_count / (feat.total_count + eps)

# Log-transform heavy-tailed magnitude features (helps Logistic Regression)
for c in ["out_amt_sum", "in_amt_sum", "out_amt_max", "in_amt_max",
          "out_amt_mean", "in_amt_mean", "net_flow"]:
    feat[f"log_{c}"] = np.sign(feat[c]) * np.log1p(feat[c].abs())

feat = feat.drop(columns=["out_ts_min", "out_ts_max", "in_ts_min", "in_ts_max"])
feat = feat.replace([np.inf, -np.inf], 0).fillna(0)

# Target
y = accounts.set_index("ACCOUNT_ID")["IS_FRAUD"].astype(int)
feat = feat.loc[y.index]

print("Final feature matrix:", feat.shape)
print(f"Features: {feat.shape[1]}  |  Accounts: {feat.shape[0]:,}")
feat.describe().T.head(15)
""")

md(r"""
A quick look at how a few behavioral features separate the two classes (median per class):
""")

code(r"""
probe = ["total_count", "in_partners", "out_partners", "fan_in_ratio",
         "log_in_amt_sum", "log_out_amt_sum", "tx_velocity", "self_loop_count"]
comp = feat[probe].assign(IS_FRAUD=y.values).groupby("IS_FRAUD").median().T
comp.columns = ["Legit (median)", "Suspicious (median)"]
comp
""")

# ----------------------------------------------------------------------------- 3. Models
md(r"""
---
## 3. Model Development (III.C)

We train and compare:

1. **Logistic Regression** - interpretable linear baseline (standardised features, `class_weight="balanced"`).
2. **Random Forest** - non-linear ensemble, robust to scale and interactions.
3. **XGBoost** - gradient-boosted trees, typically the strongest tabular model *(if available)*.

**Leakage control:** features are account-level aggregates (no labels used). We use a single
**stratified 70/30 train/test split**; the scaler is fit **inside a pipeline on the training fold only**.
Each model outputs a per-account **risk score** via `predict_proba`.
""")

code(r"""
X_train, X_test, y_train, y_test = train_test_split(
    feat, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)

print(f"Train: {X_train.shape[0]:,} accounts  ({y_train.mean():.2%} suspicious)")
print(f"Test : {X_test.shape[0]:,} accounts  ({y_test.mean():.2%} suspicious)")
""")

code(r"""
models = {}

# 1) Logistic Regression (scaled) -----------------------------------------
logit = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                               random_state=RANDOM_STATE)),
])
logit.fit(X_train, y_train)
models["Logistic Regression"] = logit

# 2) Random Forest ---------------------------------------------------------
rf = RandomForestClassifier(
    n_estimators=400, max_depth=None, min_samples_leaf=5, n_jobs=-1,
    class_weight="balanced", random_state=RANDOM_STATE)
rf.fit(X_train, y_train)
models["Random Forest"] = rf

# 3) XGBoost ---------------------------------------------------------------
if HAS_XGB:
    spw = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    xgb = XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.08,
        subsample=0.9, colsample_bytree=0.9, eval_metric="aucpr",
        scale_pos_weight=spw, n_jobs=-1, random_state=RANDOM_STATE)
    xgb.fit(X_train, y_train)
    models["XGBoost"] = xgb

# Risk scores on the held-out test set
scores = {name: m.predict_proba(X_test)[:, 1] for name, m in models.items()}
print("Trained models:", list(models.keys()))
""")

# ----------------------------------------------------------------------------- 4. Eval
md(r"""
---
## 4. Model Evaluation (III.D)

We report **Precision, Recall, F1, ROC-AUC and PR-AUC**. For imbalanced detection, **PR-AUC** and
**Recall** are the most informative. Threshold-based metrics use the default `0.50` cut-off; the ROC /
PR curves summarise performance across *all* thresholds (i.e. the quality of the risk ranking itself).
""")

code(r"""
def evaluate(y_true, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    return {
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall":    recall_score(y_true, pred, zero_division=0),
        "F1":        f1_score(y_true, pred, zero_division=0),
        "ROC-AUC":   roc_auc_score(y_true, proba),
        "PR-AUC":    average_precision_score(y_true, proba),
    }

results = pd.DataFrame({name: evaluate(y_test, sc) for name, sc in scores.items()}).T
results = results.round(4).sort_values("PR-AUC", ascending=False)
results
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))

for name, sc in scores.items():
    fpr, tpr, _ = roc_curve(y_test, sc)
    ax[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_auc_score(y_test, sc):.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=1)
ax[0].set(title="ROC curves", xlabel="False Positive Rate", ylabel="True Positive Rate")
ax[0].legend(fontsize=11, loc="lower right")

base = y_test.mean()
for name, sc in scores.items():
    prec, rec, _ = precision_recall_curve(y_test, sc)
    ax[1].plot(rec, prec, lw=2, label=f"{name} (AP={average_precision_score(y_test, sc):.3f})")
ax[1].axhline(base, color="k", ls="--", lw=1, label=f"baseline ({base:.2f})")
ax[1].set(title="Precision-Recall curves", xlabel="Recall", ylabel="Precision")
ax[1].legend(fontsize=11, loc="upper right")
plt.tight_layout(); plt.show()
""")

code(r"""
best_name = results.index[0]
best_scores = scores[best_name]
pred = (best_scores >= 0.5).astype(int)

cm = confusion_matrix(y_test, pred)
fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False,
            xticklabels=["Legit", "Suspicious"], yticklabels=["Legit", "Suspicious"], ax=ax)
ax.set(title=f"Confusion matrix - {best_name} (thr=0.50)", xlabel="Predicted", ylabel="Actual")
plt.tight_layout(); plt.show()

print(f"Classification report - {best_name}\n")
print(classification_report(y_test, pred, target_names=["Legit", "Suspicious"], digits=3))
""")

md(r"""
### 4.1 Which metric would I prioritise in a real AML context?

In real transaction monitoring the costs are **highly asymmetric**: a *missed* launderer (false
negative) can mean regulatory penalties, reputational damage and enabling crime, whereas a *false
positive* costs analyst review time. I would therefore **prioritise Recall** (sensitivity) on the
suspicious class - subject to keeping the alert volume within the compliance team's review capacity.

Concretely:

- **PR-AUC** is my primary *model-selection* metric: it summarises the precision/recall trade-off
  across thresholds and, unlike ROC-AUC, is not flattered by the large legitimate majority.
- **Recall** is the primary *operational* metric - "what fraction of launderers did we catch?".
- **Precision @ k / alert rate** governs the deployed threshold: teams can only review so many alerts,
  so the threshold is tuned to the review budget rather than fixed at 0.50.
- **Accuracy is explicitly avoided** - 83% is achievable by flagging nobody.

Below we illustrate tuning the threshold to hit a target recall (e.g. 90%) and read off the resulting
precision / alert volume.
""")

code(r"""
prec, rec, thr = precision_recall_curve(y_test, best_scores)
target_recall = 0.90
# thr has len-1 vs prec/rec; align by dropping the last prec/rec point
idx = np.where(rec[:-1] >= target_recall)[0]
if len(idx):
    j = idx[-1]  # highest precision point still meeting the recall target
    t = thr[j]
    flagged = int((best_scores >= t).sum())
    print(f"[{best_name}] to reach Recall>={target_recall:.0%}:")
    print(f"  threshold      = {t:.3f}")
    print(f"  precision      = {prec[j]:.3f}")
    print(f"  recall         = {rec[j]:.3f}")
    print(f"  accounts flagged = {flagged:,} / {len(best_scores):,} test accounts "
          f"({flagged/len(best_scores):.1%} alert rate)")
""")

# ----------------------------------------------------------------------------- 5. Interp
md(r"""
---
## 5. Results Interpretation (III.E)

### 5.1 Which model performed best?
""")

code(r"""
print("Ranking by PR-AUC:\n")
print(results[["PR-AUC", "ROC-AUC", "Recall", "Precision", "F1"]].to_string())
print(f"\nBest model: {best_name}")
""")

md(r"""
### 5.2 Most important features

We inspect (a) Logistic Regression standardised coefficients - direction & magnitude of linear effect -
and (b) tree-ensemble impurity importances. They should broadly agree on the drivers.
""")

code(r"""
# Logistic Regression coefficients (standardised space -> comparable)
lr = models["Logistic Regression"]
coef = pd.Series(lr.named_steps["clf"].coef_[0], index=feat.columns).sort_values()
top = pd.concat([coef.head(8), coef.tail(8)])

fig, ax = plt.subplots(figsize=(9, 6))
colors = [RED if v > 0 else NAVY for v in top.values]
top.plot(kind="barh", color=colors, ax=ax)
ax.set(title="Logistic Regression coefficients (red = ↑ risk)", xlabel="standardised coefficient")
plt.tight_layout(); plt.show()
""")

code(r"""
# Tree-ensemble importances (best available tree model)
tree_model = models.get("XGBoost", models["Random Forest"])
tree_name = "XGBoost" if "XGBoost" in models else "Random Forest"
imp = pd.Series(tree_model.feature_importances_, index=feat.columns).sort_values(ascending=False).head(15)

fig, ax = plt.subplots(figsize=(9, 6))
imp[::-1].plot(kind="barh", color=NAVY, ax=ax)
ax.set(title=f"{tree_name} - top 15 feature importances", xlabel="importance")
plt.tight_layout(); plt.show()
""")

code(r"""
# SHAP summary (global explanation) for the tree model, if available
if HAS_SHAP and tree_name == "XGBoost":
    sample = X_test.sample(min(2000, len(X_test)), random_state=RANDOM_STATE)
    explainer = shap.TreeExplainer(tree_model)
    shap_values = explainer.shap_values(sample)
    shap.summary_plot(shap_values, sample, plot_size=(10, 6), show=True)
else:
    print("SHAP summary skipped (shap unavailable or non-XGB best tree).")
""")

md(r"""
### 5.3 What behavior did the model identify?

The strongest risk drivers are consistent with classic laundering typologies present in AMLSim:

- **High counterparty counts (`in_partners` / `out_partners`) and fan-in ratios** - accounts receiving
  from *many distinct* senders (collector / **fan-in** accounts) or dispersing to many receivers.
- **High transaction volume and velocity (`total_count`, `tx_velocity`)** - bursty, rapid activity.
- **Large aggregated value (`log_in_amt_sum` / `log_out_amt_sum`) and value concentration** - moving
  large sums, sometimes in a single dominant transfer.
- **Flow imbalance (`net_flow`, `flow_ratio`)** - funds passing *through* pass-through / mule accounts
  (consistent with **cycle** typologies).

### 5.4 Main limitations of the approach

1. **Synthetic optimism:** clean, fully-labelled, uniform data → metrics are upper bounds vs. reality.
2. **Static aggregation:** features summarise the whole history; no explicit temporal/sequence modeling.
3. **Node-level only:** individual account aggregates approximate but don't fully capture the **graph**
   structure (true cycles, multi-hop layering) that alerts encode.
4. **Single split:** one 70/30 split; no cross-validated confidence intervals on the metrics.
5. **Fixed 0.50 threshold** for reported point metrics - operationally the threshold must be tuned to
   analyst capacity.

### 5.5 What I would improve with more time - see Next Steps.
""")

# ----------------------------------------------------------------------------- 6. Next
md(r"""
---
## 6. Next Steps - Roadmap (IV.C.7)

The core assessment (§1-5) is deliberately a *clear, practical baseline*. Sections **7-13 below
implement** the improvements I would prioritise, drawing directly on my Magíster en IA toolkit
(supervised & unsupervised learning, PCA, resampling, XAI):

| # | Improvement | Maestría course |
|---|-------------|-----------------|
| 7 | **Graph / network** + **temporal** feature engineering | EPG4001 / IMT3860 |
| 8 | Extended model zoo - **LDA, QDA, Naive Bayes, KNN, SVM, regularized logistic** | EPG4001 |
| 9 | **Robust validation** - stratified k-fold CV + **bootstrap** confidence intervals | EPG4001 / IMT3850 |
| 10 | **Imbalance** - SMOTE / undersampling / SMOTE-Tomek + probability **calibration** | EPG4001 |
| 11 | **Cost-based threshold** optimisation | IMT3860 |
| 12 | **Unsupervised profiling** - PCA, K-means (elbow/silhouette), DBSCAN | EPG4002 |
| 13 | **Explainability** - SHAP + LIME (analyst auditability, fairness) | Ética en IA |
""")

# ============================================================================
#  NEXT-STEPS IMPLEMENTATION  (sections 7-13)
# ============================================================================
NEXT_STEPS_CELLS()

# --- final summary ----------------------------------------------------------
md(r"""
---

<div style="padding:10px 20px;background:#F4F7FB;">
<b>Summary.</b> Starting from raw AMLSim transactions we defined an account-level target, engineered
leakage-safe behavioral features, and compared a Logistic Regression baseline against a full model zoo.
Sections 7-13 extend the baseline with graph/temporal features, robust cross-validated evaluation,
imbalance handling, cost-based thresholds, unsupervised behavioral profiling and analyst-facing
explainability (SHAP + LIME). The ensemble models rank suspicious accounts well (high PR-AUC), and their
most important features map cleanly onto known laundering typologies (fan-in collectors, high-velocity
pass-through accounts). Together this is a clear, practical and extensible foundation for an AML
transaction-monitoring solution.
<br><br>
<i>Armando Arredondo Valle - Delos Advisors Assessment, July 2026.</i>
</div>
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "authors": [{"name": "Armando Arredondo Valle"}],
}

with open("AML_Risk_Model.ipynb", "w") as f:
    nbf.write(nb, f)
print(f"Wrote AML_Risk_Model.ipynb with {len(cells)} cells")
