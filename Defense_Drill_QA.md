# Defense Drill - Tough Questions & Model Answers
### Be ready to present the AML Risk Model as your own understanding
**Armando Arredondo Valle - Delos Advisors Technical Assessment**

> **How to use this:** Cover the answer, read the question aloud, say your answer, then check. Aim to
> answer the *why*, not just the *what*. If you can handle the ★★★ questions, you own the project.
> The goal isn't memorizing these words - it's being able to reconstruct the reasoning yourself.

---

## A. Problem framing & data

**Q1 ★ - Why predict at the account level instead of the transaction level?**
Compliance teams investigate *customers/accounts*, not individual wires. A single transaction carries
almost no signal; laundering shows up as a *pattern of behavior over time*. So the account is the
natural unit of decision and the label (`IS_FRAUD`) is defined at the account level.

**Q2 ★★ - You have 1.3M transactions but only 10,000 rows to predict. How did you bridge that?**
I aggregated the transaction table *up* to the account level: for each account I computed volume,
amount statistics, counterparty counts, self-loops, plus graph and temporal features. So every
account becomes one feature vector summarizing all its transactions.

**Q3 ★★ - The data is synthetic. Why should we believe any of this transfers to a real bank?**
I don't claim it fully does - I flag that explicitly. What *does* transfer is the **methodology**:
leakage-safe feature design, the metric choice for imbalance, cost-based thresholding, validation,
and explainability. The specific coefficients would need re-fitting and validating on real data;
that's literally my first "next step."

**Q4 ★★★ - What's the target's base rate, and why does it matter so much?**
16.85% positive (1,685/10,000). It matters because it makes **accuracy meaningless** (an all-negative
model scores 83%), it makes **PR-AUC** the right headline metric, and it motivates **resampling** and
**cost-sensitive thresholds**. Almost every downstream decision traces back to this number.

---

## B. Data leakage (expect the hardest questions here)

**Q5 ★★ - Walk me through exactly what you excluded and why.**
`transactions.IS_FRAUD` (the answer stamped on rows), `ALERT_ID` and all of `alerts.csv` (outputs of
an existing detection system - circular), `accounts.TX_BEHAVIOR_ID` (the generator's hidden recipe,
non-existent in real data), constant columns (no information), and `INIT_BALANCE` (a static attribute,
not behavior). Rule: features come **only** from transaction structure and timing.

**Q6 ★★★ - Isn't `TX_BEHAVIOR_ID` just a useful feature? Real banks have customer segments too.**
Good challenge. The difference is that `TX_BEHAVIOR_ID` is the *simulator's ground-truth label for how
it generated the account* - it's a proxy for the answer, not an independently observed attribute. A
real customer-segment field observed *before* any laundering would be fair game; a field that encodes
the generative process is leakage. When in doubt, I ask: "would this value exist, and be untainted by
the label, at prediction time in production?" `TX_BEHAVIOR_ID` fails that test.

**Q7 ★★★ - How do you *know* you didn't leak? Prove it.**
Two signals. First, the baseline **Logistic Regression only reaches ~0.56** - a leaky feature would
have pushed even the linear model near 1.0, so the modest baseline is evidence of *no* trivial leak.
Second, the top features (fan-in, velocity, network centrality) are **behaviorally plausible**
typologies, not suspicious ID-like fields. If an opaque identifier had dominated importance, that
would be my red flag to investigate.

**Q8 ★★ - Could aggregating over the whole time range leak future info into the past?**
It's a fair concern. Because I predict a *static* account label (not a point-in-time decision), I
aggregate the full history, which is consistent with how the label is defined. For a *production*
system making decisions at time t, I'd switch to point-in-time features using only data up to t - I
call this out as a next step (time-based validation).

---

## C. Features

**Q9 ★ - Why log-transform amounts?**
Amounts are extremely right-skewed (max ~21M). Log compresses that range so a few whales don't
dominate distance-based and linear models, and it linearizes multiplicative relationships.

**Q10 ★★ - Explain PageRank to a non-technical stakeholder and why it helps here.**
It scores how "important" an account is in the money-flow network based on who sends to it and how
important *they* are - the same idea Google used for web pages. Laundering hubs that concentrate flows
tend to score high, so it captures structural importance a simple count can't.

**Q11 ★★★ - You added ~30 extra features. How do you avoid overfitting with so many?**
Three defenses: (1) tree ensembles are robust to irrelevant features and I use `class_weight`;
(2) I validate with 5-fold CV *and* a bootstrap CI, not a single split - overfitting would show as a
wide/unstable interval, but mine is tight (0.968-0.987); (3) feature *count* (46) is small relative to
7,000 training rows, so the ratio is healthy.

**Q12 ★★ - Which features actually mattered, and did that make sense?**
The tree importances and SHAP summary put fan-in/counterparty structure, transaction velocity/volume,
and network-centrality features on top - all consistent with known typologies (collector accounts,
high-velocity pass-through, layering rings). The alignment of *statistics* with *domain theory* is a
good sign the model learned something real.

---

## D. Modeling & metrics

**Q13 ★ - Why is Logistic Regression's 0.56 a *good* thing to report?**
It's an honest baseline and it's diagnostic: a linear model failing tells me the decision boundary is
non-linear, which *justifies* the ensembles. Reporting a weak baseline shows I'm measuring lift, not
cherry-picking.

**Q14 ★★ - Why PR-AUC over ROC-AUC? Aren't they similar?**
Under heavy imbalance, ROC-AUC can look flattering because the huge negative class makes the false-
positive rate move slowly. PR-AUC focuses on precision/recall of the *positive* class we care about,
so it's more sensitive to real performance on the rare fraud cases.

**Q15 ★★★ - RandomForest and XGBoost are almost tied. Justify picking RandomForest.**
On PR-AUC RandomForest edged ahead on this split, it's more robust out-of-the-box (fewer
hyperparameters to get wrong), and it trains reliably. But I'd treat XGBoost as a co-equal candidate
and, before production, pick between them with nested cross-validation and proper hyperparameter
tuning - the margin is within noise, so operational robustness breaks the tie.

**Q16 ★★★ - 98% recall implies a lot of false positives. Is that acceptable?**
That's a business dial, not a defect. The cost matrix (FN = 100× FP) *chose* that operating point.
In production you'd instead set the threshold to your analysts' actual review capacity - e.g., "we can
review the top 500 accounts/week" → pick the threshold giving ~500 flags and report precision@500. The
model supports either; the threshold is a policy decision.

**Q17 ★★ - What's a bootstrap confidence interval, in one breath?**
Resample the test set with replacement many times (2,000×), recompute PR-AUC each time, and take the
2.5th-97.5th percentiles. It puts error bars on the score so we know it's stable, not a lucky split.

---

## E. Calibration, unsupervised, explainability

**Q18 ★★ - Why calibrate probabilities if the ranking is already good?**
Ranking (AUC) and *probability accuracy* are different. Analysts and downstream rules act on the
number itself ("this is 80% likely"), so the number must be truthful. Isotonic calibration corrects
systematic over/under-confidence; the reliability curve shows the calibrated line tracking the
diagonal.

**Q19 ★★ - The unsupervised part has no labels. What's the point?**
It's an independent corroboration. If a purely label-free method (DBSCAN) flags outliers with a 26.6%
fraud rate vs. 16.85% baseline, that's evidence the "suspicious behavior" signal is real and not an
artifact of my supervised feature choices. It's also useful operationally for catching *novel*
patterns the supervised model hasn't seen.

**Q20 ★★★ - SHAP vs LIME - why both, and how do they differ?**
Both explain a single prediction locally. **SHAP** is grounded in game theory (Shapley values),
giving consistent, additive contributions that sum to the prediction - more theoretically rigorous.
**LIME** fits a simple local surrogate model around the instance - faster and model-agnostic but less
stable. I show both so an analyst gets a rigorous view (SHAP) and a quick intuitive view (LIME); when
they agree, confidence is higher.

**Q21 ★★★ - A regulator asks "is this model fair?" What do you say?**
Honestly: I haven't run a formal fairness audit yet because this synthetic data lacks protected
attributes. The *infrastructure* for it is in place - per-decision SHAP/LIME explanations give
auditability, and I'd add group-wise performance and disparate-impact checks on real data with the
relevant attributes. Explainability is necessary but not sufficient for fairness, and I'm clear about
that distinction.

---

## F. Curveballs & meta

**Q22 ★★ - If you had one more week, what's the single highest-value thing you'd do?**
Point-in-time / time-based validation on the transaction stream - because it's the biggest gap between
"good on this static label" and "trustworthy in production," and it directly tests generalization to
unseen periods.

**Q23 ★★★ - Where is this model most likely to fail in the real world?**
Concept drift and adversarial adaptation: launderers change tactics, so features that discriminate
today decay. Also real timestamps, multiple countries/products, and messier data would stress the
pipeline. Mitigation: monitoring (precision@k, drift detection), periodic re-training, and human-in-
the-loop review.

**Q24 ★★ - Why RandomForest and not a neural network / GNN?**
For tabular, moderate-size data with a need for explainability, tree ensembles usually win on
performance-per-effort and are far easier to explain and audit. A **temporal GNN** is genuinely
promising here (the data *is* a graph) and it's on my roadmap - but I'd introduce it only once I can
match it with proper validation and explanations.

**Q25 ★★★ - Suppose I tell you precision matters as much as recall now. What changes?**
I'd change the **cost matrix** (bring FP cost up toward FN cost), which shifts the optimal threshold
higher, flagging fewer but higher-confidence accounts. Nothing about the *model* changes - only the
operating point. That separation of "model" from "policy" is deliberate and is exactly why I built the
cost-based threshold step.

---

## Two-sentence project summary (memorize this)

> "I built a leakage-safe, account-level AML risk model that ranks suspicious accounts from
> transaction behavior - RandomForest reaches ~0.98 PR-AUC and catches ~98% of suspicious accounts at
> a cost-optimal threshold. Every decision is validated with cross-validation and bootstrap CIs,
> calibrated to real probabilities, corroborated by unsupervised analysis, and explained per-account
> with SHAP and LIME so a compliance analyst can act on and defend each flag."

*Armando Arredondo Valle - July 2026.*
