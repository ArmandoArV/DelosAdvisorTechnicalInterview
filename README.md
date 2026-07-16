# Account-Level AML Risk Model

**Author: Armando Arredondo Valle**
Delos Advisors - Data Scientist / AI-Engineer Technical Assessment

Identifying suspicious **accounts** from transaction behavior on the IBM **AMLSim** synthetic dataset.
A leakage-safe, explainable, cost-aware machine-learning pipeline for Anti-Money-Laundering (AML)
transaction monitoring.

---

## Highlights

- **Account-level risk model** (not transaction-level) - matches how compliance teams investigate.
- **Leakage-safe by design** - features derived only from transaction structure and timing.
- **RandomForest** ranks suspicious accounts with **PR-AUC 0.979** (95% bootstrap CI 0.968-0.987).
- At a **cost-optimal threshold** it catches **~98%** of suspicious accounts.
- Full pipeline: EDA, feature engineering (behavioral + graph + temporal), a 10-model comparison,
  cross-validation + bootstrap CIs, imbalance handling, probability calibration, cost-based
  thresholding, unsupervised profiling, and per-account **SHAP + LIME** explanations.

---

## Repository structure

```
.
├── AML_Risk_Model.ipynb          # Main deliverable (executed: 0 errors, 15 plots)
├── build_notebook.py             # Source of truth - programmatically builds the notebook
├── build_pptx.py                 # Builds the PowerPoint deck from the exported figures
├── requirements.txt              # Python dependencies (pinned)
│
├── accounts.csv                  # 10,000 accounts (holds target IS_FRAUD)
├── transactions.csv              # 1,323,234 transfers
├── alerts.csv                    # ~1,700 alerts (NOT used as model input - leakage)
│
├── presentation_figures/         # 15 charts exported as PNG (for the deck)
├── exports/                      # Generated deliverables (PDF / DOCX / PPTX)
│
├── Elevator_Pitch.md             # 30-sec / 2-min pitch
├── Technical_Walkthrough.md      # Plain-language explanation of the whole project
├── Presentation_Script_20min.md  # Slide-by-slide ~20-min speaker script + Q&A
└── Defense_Drill_QA.md           # 25 graded interview questions with model answers
```

> `.md` documents are the editable sources; their `.pdf` and `.docx` versions live in `exports/`.

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested on **Python 3.14**.

---

## Reproduce the notebook

`build_notebook.py` is the single source of truth. Regenerate and execute end-to-end:

```bash
python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=1200 AML_Risk_Model.ipynb
```

Rebuild the slide deck (after the figures exist):

```bash
python build_pptx.py
```

---

## What the notebook covers

| # | Section | Techniques |
|---|---------|------------|
| 1 | Data analysis | EDA, class imbalance (16.85% positive), skew, synthetic-data limitations |
| 2 | Feature engineering | Leakage-safe behavioral aggregates (volume, amounts, counterparties, self-loops) |
| 3 | Model development | Stratified split, Logistic Regression baseline vs ensembles |
| 4 | Model evaluation | Precision/Recall/F1/ROC-AUC/**PR-AUC**, curves, confusion matrix, threshold tuning |
| 5 | Results interpretation | LR coefficients, tree importances, SHAP summary |
| 6 | Next steps (roadmap) | Overview of the extensions implemented below |
| 7 | Graph & temporal features | networkx PageRank, k-core, clustering, triangles, reciprocity; burst/gap/velocity |
| 8 | Extended model zoo | LogReg L1/L2/ElasticNet, LDA, QDA, Naive Bayes, KNN, SVM, RandomForest, XGBoost |
| 9 | Robust validation | Stratified 5-fold CV + bootstrap 95% confidence intervals |
| 10 | Imbalance & calibration | SMOTE / undersampling / SMOTE-Tomek + isotonic calibration |
| 11 | Cost-based threshold | Explicit cost matrix (FN >> FP), expected-cost minimization |
| 12 | Unsupervised profiling | PCA, K-means (elbow/silhouette), DBSCAN anomaly detection |
| 13 | Explainability | Per-account SHAP waterfall + LIME local explanation |

---

## Key results

- **Best model:** RandomForest, **PR-AUC 0.979** (CI 0.968-0.987).
- **Baseline:** Logistic Regression PR-AUC ~0.56 - the gap proves the signal is non-linear / network-based.
- **Cost-optimal threshold** (~0.05, FN:FP = 100:1): **~98% recall**.
- **DBSCAN** outliers show a **26.6% fraud rate** vs the **16.85%** baseline - independent corroboration.

---

## Note on data leakage (the core modeling decision)

The following were **deliberately excluded** to prevent leakage:
`transactions.IS_FRAUD`, `ALERT_ID` and all of `alerts.csv`, `accounts.TX_BEHAVIOR_ID`
(the synthetic generator's profile), constant columns, and `INIT_BALANCE`.
Every feature is derived **only** from transaction behavior.

---

*Armando Arredondo Valle - July 2026.*
