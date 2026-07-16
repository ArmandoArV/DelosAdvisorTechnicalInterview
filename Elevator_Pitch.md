# Elevator Pitch - Account-Level AML Risk Model
**Armando Arredondo Valle - Delos Advisors Technical Assessment**

---

## The 30-second version

> "Banks lose billions to money laundering, and compliance teams drown in false alarms.
> I built a model that looks only at how money *moves* between accounts and ranks the 10,000
> accounts in the IBM AMLSim dataset by how suspicious they are. It catches **98% of the
> truly suspicious accounts** while keeping the reviewable list small, it explains *why* each
> account was flagged so an analyst can act on it, and every design choice was made to avoid
> cheating - the model never sees the answer label hidden in the data. It's accurate,
> auditable, and ready to be pointed at real data."

---

## The 2-minute version

**The problem.** Anti-Money-Laundering (AML) teams must find the small fraction of bank accounts
being used to launder money, hidden among thousands of legitimate ones. In this dataset,
**1,685 of 10,000 accounts (16.85%)** are suspicious. Flag too few and criminals slip through;
flag too many and analysts waste time on false alarms.

**What I built.** An account-level risk model trained purely on **transaction behavior** - how
much money each account sends and receives, to how many partners, how fast, and its position in
the overall money-flow network. I deliberately excluded every field that would leak the answer
(the fraud label on transactions, alert tables, and the synthetic "behavior profile" tag), so the
model has to *earn* its predictions.

**The results.**
- **RandomForest** ranks accounts with a **PR-AUC of 0.979** (95% confidence interval 0.968-0.987).
- At a **cost-based threshold** (a missed launderer costs 100× a false alarm), it catches
  **98% of suspicious accounts**.
- A simple **Logistic Regression baseline** only reaches ~0.56 - proving the network and timing
  signals are what make the difference.
- **Unsupervised checks** agree: density-based anomaly detection finds a cluster with a
  **26.6% fraud rate vs. the 16.85% baseline**.

**Why it's trustworthy.** Every flag comes with a **SHAP and LIME explanation** showing exactly
which behaviors drove the decision - essential for regulators and analysts. Results are validated
with **cross-validation and bootstrap confidence intervals**, not a single lucky split.

**The differentiators.** Leakage-safe by design, explainable for compliance, calibrated so scores
are real probabilities, and tuned to the business cost of a mistake - not just raw accuracy.
