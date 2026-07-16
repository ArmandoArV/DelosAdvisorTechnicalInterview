# Technical Walkthrough - Account-Level AML Risk Model
### A plain-language explanation of everything in `AML_Risk_Model.ipynb`
**Author: Armando Arredondo Valle - Delos Advisors Data Scientist / AI-Engineer Assessment**

This document explains, in order, *what* the notebook does, *why* each choice was made, and *what
the results mean*. Read it top-to-bottom and you'll be able to defend every part of the project in
an interview.

---

## 0. The big picture

**Goal:** Given a synthetic bank (the IBM **AMLSim** dataset), identify which **accounts** are being
used for money laundering.

**Why account-level (not transaction-level)?** Compliance teams investigate *accounts/customers*,
not individual wire transfers. A single transfer tells you little; an account's *pattern of behavior
over time* is what reveals laundering. So the unit of prediction is the account.

**The data (3 files):**
| File | Rows | What it is |
|------|------|------------|
| `accounts.csv` | 10,000 | One row per account. Contains our **target** `IS_FRAUD`. |
| `transactions.csv` | 1,323,234 | One row per money transfer (sender → receiver, amount, timestamp). |
| `alerts.csv` | 1,719 | Pre-computed suspicious-activity alerts (we deliberately do **not** use these as inputs - see §2). |

**The target:** `accounts.IS_FRAUD`. **1,685 of 10,000 (16.85%)** accounts are suspicious. This is
an **imbalanced binary classification** problem.

---

## 1. Data Analysis (Notebook §1)

Before modeling, I explored the data to understand it and spot traps:

- **Confirmed the target**: 16.85% of accounts are suspicious → the "positive" class is the minority.
- **Class-balance chart**: shows the imbalance visually. This drives our metric choice later
  (accuracy would be misleading - a model that predicts "nobody launders" would be 83% accurate
  and useless).
- **Amount distribution**: transaction amounts are *heavily skewed* (a few huge transfers, many small
  ones), maxing around 21 million. Skew hurts linear models, so later I apply a **log transform**
  (`log1p`) to compress the scale.
- **Limitations noted**: the synthetic data has a single country, one account type, one transaction
  type, and abstract integer timestamps (0-199 "steps" instead of real dates). I flag these honestly
  because they limit how far conclusions generalize to real banks.

---

## 2. The single most important decision: avoiding data leakage (Notebook §2, §6-callout)

**Data leakage** = accidentally letting the model see information it wouldn't have at prediction
time (or information that trivially reveals the answer). A leaky model looks amazing in testing and
fails completely in production. Recruiters look for exactly this awareness.

**Fields I EXCLUDED and why:**
| Excluded field | Why it leaks |
|----------------|--------------|
| `transactions.IS_FRAUD` | It's essentially the answer stamped on each transaction. |
| `transactions.ALERT_ID` & all of `alerts.csv` | These are *outputs* of an existing detection system - using them is circular. |
| `accounts.TX_BEHAVIOR_ID` | The synthetic generator's hidden "recipe" for each account - a direct giveaway that wouldn't exist in real data. |
| `COUNTRY`, `ACCOUNT_TYPE`, `TX_TYPE` | Constant columns - zero information. |
| `INIT_BALANCE` | Static account attribute, not transaction *behavior*. |

**The rule I imposed:** every feature is derived **only** from the structure and timing of
transactions. This makes the model honest and realistic.

**The features I engineered** (aggregated per account):
- **Volume**: count of incoming/outgoing transactions.
- **Money**: sum / mean / max amounts sent and received (log-transformed).
- **Counterparties**: number of unique senders (fan-in) and receivers (fan-out) - collectors vs.
  distributors.
- **Self-loops**: transfers where sender == receiver (181 found) - a classic *structuring* trick.
- **Activity span**: first/last active timestep.

---

## 3. Advanced Feature Engineering - graph & temporal (Notebook §7)

Simple aggregates miss two things laundering depends on: **network topology** and **timing**. I added:

**Graph features** (using `networkx`, building a 10,000-node / 68,947-edge money-flow graph):
- **PageRank** - how "central" an account is in the flow of money (the same algorithm Google used
  for web pages).
- **k-core number** - how deeply embedded an account is in a dense cluster of mutual activity.
- **Clustering coefficient & triangle count** - detect *rings* of accounts cycling money among
  themselves (layering).
- **Reciprocal-partner count** - accounts you both send to *and* receive from (back-and-forth
  layering).
- *Technical note:* self-loops had to be removed before some of these metrics, because they
  mathematically break the calculations.

**Temporal features:**
- **Active steps** - how many distinct time periods the account transacts in.
- **Mean gap** - average time between transactions (velocity).
- **Max burst** - most transactions crammed into one time step (smurfing / structuring).

The enriched feature matrix ends up **10,000 accounts × 46 features**. Each feature maps to a known
laundering typology, which matters for explainability.

---

## 4. Modeling (Notebook §3, §8)

**Train/test split:** stratified **70/30** (`random_state=42` for reproducibility). "Stratified"
means both halves keep the same 16.85% fraud ratio, so evaluation is fair.

**Baseline - Logistic Regression:** a simple, fully interpretable linear model. Required by the
assessment as the transparent benchmark. It scores a PR-AUC of only ~0.56 - meaning the laundering
signal is **non-linear** and needs richer models.

**The model zoo (my Maestría-IA supervised-learning toolkit, EPG4001):** I compared a full family:
- Regularized Logistic Regression (L1 / L2 / ElasticNet)
- **LDA** and **QDA** (discriminant analysis)
- **Gaussian Naive Bayes**
- **K-Nearest Neighbors**
- **SVM** with an RBF kernel
- **RandomForest** (winner)
- **XGBoost** (gradient boosting)

Non-tree models are wrapped in a **scaling pipeline** (they need standardized inputs); tree models
use `class_weight` / `scale_pos_weight` to respect the imbalance. A **bar chart** compares them all
by PR-AUC. **RandomForest wins with PR-AUC ≈ 0.979.**

---

## 5. Evaluation - how good is it, really? (Notebook §4, §9)

**Which metric and why:**
- **PR-AUC (Precision-Recall AUC)** is the *primary* metric. For rare-event problems it's far more
  informative than accuracy or even ROC-AUC, because it focuses on the minority (fraud) class.
- I also report **Precision, Recall, F1, ROC-AUC**, plus **ROC and Precision-Recall curves** and a
  **confusion matrix**.

**Why recall matters most in AML:** missing a launderer (a false negative) is a regulatory and
reputational disaster, while a false positive just costs an analyst a few minutes. So we accept more
false positives to catch nearly all the real cases.

**Robust validation (this is what separates a hobby project from real work):**
- **Stratified 5-fold cross-validation** - trains/tests on 5 different splits and reports mean ± std,
  proving the result isn't a fluke of one split.
- **Bootstrap 95% confidence interval** - resamples the test set 2,000 times to put error bars on
  the score: **PR-AUC = 0.979, CI 0.968-0.987**. Tight interval = stable, trustworthy model.

---

## 6. Handling imbalance & calibrating probabilities (Notebook §10)

- Compared resampling strategies from `imbalanced-learn`: **SMOTE** (synthesize minority examples),
  **random undersampling**, **SMOTE-Tomek** (hybrid), vs. the simple `class_weight` approach.
- **Probability calibration** (isotonic): raw model scores aren't true probabilities. Calibration
  bends them so that "0.8" really means "80% likely fraud." The **reliability curve** shows the
  calibrated model tracks the diagonal (perfect calibration) much better. This matters because
  compliance teams act on *risk probabilities*, not arbitrary scores.

---

## 7. Cost-based threshold (Notebook §11)

A model outputs a probability; you still must pick a **cutoff** to decide "flag or not." The default
0.5 is arbitrary. Instead I built a **cost matrix**: a missed launderer (FN) costs **100×** a false
alarm (FP). Sweeping every threshold and minimizing total expected cost gives an **optimal threshold
of 0.05**, which catches **98% of suspicious accounts**. This ties the technical model directly to a
business/compliance decision - exactly how it'd be set in production.

---

## 8. Unsupervised profiling (Notebook §12 - Maestría EPG4002)

Even without labels, I looked for structure to corroborate the supervised model:
- **PCA** - projects the 46 features into 2D so we can *see* fraud vs. normal accounts separate.
- **K-means** clustering (picking k=3 via elbow + silhouette) - then profiled each cluster's fraud
  rate, showing some behavioral segments are far riskier than others.
- **DBSCAN** (density-based anomaly detection) - flags outliers; those outliers have a **26.6% fraud
  rate vs. 16.85% baseline**, independent confirmation that "unusual behavior" correlates with
  laundering.

---

## 9. Explainability for analysts (Notebook §13 - Ética en IA / XAI)

A flag an analyst can't understand is useless (and, for regulators, unacceptable). I provide:
- **Global** feature importance + a **SHAP summary** - which behaviors matter most overall.
- **Local** explanations for the single highest-risk account (risk score 1.000): a **SHAP
  waterfall** and a **LIME** explanation showing *exactly which of its behaviors* pushed it to
  "suspicious." This supports auditability, regulatory defensibility, and fairness.

---

## 10. What the results mean (bottom line)

1. **It works:** RandomForest ranks suspicious accounts with PR-AUC ~0.979 and, at the cost-optimal
   threshold, catches ~98% of them.
2. **The hard features matter:** the jump from Logistic Regression (~0.56) to RandomForest (~0.98)
   shows the graph/temporal and non-linear signals are the key - money laundering is a *network*
   phenomenon.
3. **It's honest:** no leakage, validated with CV + bootstrap, calibrated probabilities.
4. **It's usable:** every flag is explained; the threshold reflects real business costs; unsupervised
   analysis independently backs it up.

## 11. Honest limitations & next steps

- The data is **synthetic** - single country/type, abstract time. Real-world validation is essential
  before any production use.
- Next: temporal/sequence models (e.g. temporal Graph Neural Networks), production monitoring
  (precision@k, data drift), and fairness auditing.

---

## Appendix - how to reproduce

```bash
# from the project folder
python -m venv .venv && source .venv/bin/activate
pip install pandas numpy scikit-learn matplotlib seaborn jupyter nbformat \
            xgboost shap networkx imbalanced-learn lime

python build_notebook.py            # regenerates the notebook from source
jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=1200 AML_Risk_Model.ipynb
```

- `build_notebook.py` is the **single source of truth** - it programmatically builds all 60 cells.
- `AML_Risk_Model.ipynb` is the executed deliverable (0 errors, 15 embedded plots).
- `presentation_figures/` contains all 15 charts exported as PNGs for the slide deck.

*Armando Arredondo Valle - July 2026.*
