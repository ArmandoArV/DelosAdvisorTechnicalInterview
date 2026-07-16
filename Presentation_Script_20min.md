# Full Presentation Script (~20-25 minutes)
## Account-Level AML Risk Model - Speaker Notes
**Armando Arredondo Valle - Delos Advisors Data Scientist / AI-Engineer Assessment**

> **How to use this:** one section = one slide. The *[SLIDE]* line tells you which figure to show
> (from `presentation_figures/`). Text in normal type is what you *say*; **bold** are emphasis
> beats; *[pause]* marks where to breathe and let a number land. Total speaking time ≈ 20-25 min at
> a calm pace. Timings are cumulative.

---

### Slide 1 - Title  *(0:00-0:45)*
*[SLIDE: title]*

"Good morning, and thank you for the opportunity. My name is **Armando Arredondo Valle**, and over
the next twenty minutes I'll walk you through the account-level Anti-Money-Laundering risk model I
built for this assessment, using the IBM AMLSim dataset.

My goal today is not just to show you a good score - it's to show you the **reasoning** behind every
decision: how I framed the problem, how I avoided the traps in this data, what techniques I brought
in, and what the results actually mean for a compliance team. Let's start with the problem itself."

---

### Slide 2 - The business problem  *(0:45-3:00)*
*[SLIDE: title or a simple problem graphic]*

"Money laundering is the process of making criminal money look legitimate. Globally it's estimated
at **2 to 5 percent of world GDP** - trillions of dollars - and banks are legally required to detect
and report it. The challenge is a **needle-in-a-haystack** problem: a tiny number of accounts are
laundering money, hidden among thousands of ordinary customers.

Now, there's a tension every compliance team lives with. *[pause]* If you flag **too few** accounts,
criminals slip through and the bank faces regulatory fines and reputational damage. If you flag
**too many**, your analysts drown in false alarms and can't investigate anything properly.

So the real job is not 'predict fraud perfectly' - that's impossible. The job is to **rank accounts
by risk** so that the limited analyst time goes to the most suspicious ones first. That framing -
risk *ranking*, not binary guessing - shaped my entire approach.

One more critical decision up front: I model at the **account level**, not the transaction level.
Why? Because compliance teams investigate *customers and accounts*, not individual wire transfers.
A single transfer tells you almost nothing. It's the **pattern of an account's behavior over time**
that reveals laundering. So my unit of prediction is the account."

---

### Slide 3 - The data  *(3:00-5:00)*
*[SLIDE: 02_log10_tx_amount_distribution]*

"I was given three files. **`accounts.csv`** - 10,000 accounts, and crucially this is where the
target lives, a flag called `IS_FRAUD`. **`transactions.csv`** - over **1.3 million** individual
money transfers, each with a sender, a receiver, an amount, and a timestamp. And **`alerts.csv`** -
about 1,700 pre-computed suspicious-activity alerts.

I spent real time exploring before modeling, because understanding the data prevents mistakes later.
Two things stood out. First, on this chart you can see transaction amounts are **extremely skewed** -
most transfers are small, but a few reach into the tens of millions. Skew like this hurts linear
models, so later I apply a **logarithmic transform** to compress that scale.

Second - and I want to be honest about this - the data is **synthetic**. Every account is in one
country, one account type, one transaction type, and the timestamps are abstract integer steps from
0 to 199, not real calendar dates. I note these limitations explicitly because they affect how far
my conclusions can be trusted in the real world. A candidate who hides the weaknesses of their data
isn't someone you can trust with a compliance model."

---

### Slide 4 - Class imbalance  *(5:00-6:15)*
*[SLIDE: 01_account_level_class_balance]*

"Here's the target. **1,685 of the 10,000 accounts - 16.85 percent - are suspicious.** The other 83
percent are normal. This is what we call an **imbalanced** problem, and it has a very important
consequence for how we measure success.

Think about it: if I built a lazy model that simply said 'nobody is laundering money,' I'd be
**83 percent accurate** - and completely useless. So **accuracy is a trap here**. *[pause]* This
single fact drives two decisions I'll come back to: which *metric* I trust, and how I *rebalance*
the data during training. Hold that thought."

---

### Slide 5 - The most important decision: data leakage  *(6:15-9:00)*
*[SLIDE: a text/callout slide - no figure]*

"This is the slide I'd most want you to remember. In machine learning, the single fastest way to get
a spectacular-but-fake result is **data leakage** - letting the model peek at information it would
never actually have when making a real prediction, or information that just *is* the answer in
disguise.

This dataset is **full of leakage traps**, and spotting them is, in my view, the real test here.
Let me show you what I threw away on purpose:

- The transactions file has its **own fraud flag** - that's basically the answer stamped on the data.
  Gone.
- The **alerts file** and the **alert IDs** are the *output* of an existing detection system. Using
  them to predict fraud is circular reasoning. Gone.
- The accounts file has a field called `TX_BEHAVIOR_ID` - that's the synthetic generator's **hidden
  recipe** for each account. It would never exist in a real bank. Gone.
- Several columns are **constant** - same value for everyone - so they carry zero information.
- And the initial balance is a static attribute, not *behavior*.

*[pause]* So the rule I imposed on myself was strict: **every single feature must come only from the
structure and timing of transactions.** Nothing that reveals the answer. This makes the model work
*harder*, and my scores slightly less flashy than a leaky model - but it's the only honest way to
build something that would survive contact with real data. **This discipline is the core of the whole
project.**"

---

### Slide 6 - Feature engineering: behavioral  *(9:00-11:00)*
*[SLIDE: title or a features diagram]*

"So if I can't use the answer, what *can* I use? I turned 1.3 million raw transactions into a profile
for each account. The first layer is **behavioral aggregates**:

- **Volume** - how many transactions the account sends and receives.
- **Money** - the sum, average, and maximum amounts moved, log-transformed to handle that skew.
- **Counterparties** - how many *unique* partners it sends to and receives from. This distinguishes a
  **collector** account, where money fans *in* from many sources, versus a **distributor**, where it
  fans *out*.
- **Self-loops** - transfers where the sender and receiver are the same account. I found **181** of
  these. In the real world that's a classic **structuring** signal.

These already map onto how investigators think about laundering. But aggregates alone miss two things
that money laundering absolutely depends on - the **network** and the **timing** - so I went further."

---

### Slide 7 - Feature engineering: graph & temporal  *(11:00-13:30)*
*[SLIDE: title or a small network diagram]*

"Money laundering is fundamentally a **network phenomenon** - money moves through chains and rings of
accounts to obscure its origin. So I built the entire **money-flow graph**: 10,000 accounts as nodes,
about **69,000 connections** as edges, using the `networkx` library. Then I extracted graph features:

- **PageRank** - yes, the same algorithm Google used to rank web pages - here it measures how
  *central* an account is in the flow of money.
- **k-core** and **clustering coefficient** - these detect accounts embedded in **dense rings** that
  cycle money among themselves, which is exactly the *layering* stage of laundering.
- **Reciprocal partners** - accounts I both send to *and* receive from, a back-and-forth pattern.

Then the **temporal** layer, because *rhythm* matters:

- **Active steps** - how spread out the activity is.
- **Mean gap** - the velocity, how fast transactions come.
- **Max burst** - the most transactions crammed into one moment, which flags **smurfing**.

One honest technical note: some of these graph metrics mathematically break on self-loops, so I had
to remove those first - the kind of detail that only shows up when you actually implement it. The
result is a rich profile of **46 features per account**, and every one maps to a real laundering
typology, which becomes important when we explain the model later."

---

### Slide 8 - Modeling approach  *(13:30-15:00)*
*[SLIDE: title]*

"With features ready, I split the data **70/30**, using *stratified* sampling so both halves keep
that same 16.85 percent fraud ratio - otherwise the evaluation would be unfair.

The assessment asks for a **simple interpretable baseline** and a **more complex model**, and I agree
with that philosophy. My baseline is **Logistic Regression** - fully transparent, you can read its
coefficients. It scores a PR-AUC of only about **0.56**. *[pause]* And that low number is actually
*informative*: it tells me the laundering signal is **not linear** - a straight-line model can't
capture it. That justifies bringing in more powerful methods.

So I compared a whole **family** of models from my master's coursework: regularized logistic
regressions, LDA and QDA, Naive Bayes, K-Nearest-Neighbors, a Support Vector Machine, RandomForest,
and XGBoost. This breadth shows I'm choosing the best tool, not just defaulting to one."

---

### Slide 9 - Model comparison  *(15:00-16:30)*
*[SLIDE: 08_model_zoo_pr_auc]*

"Here's the head-to-head. Each bar is one model's **PR-AUC** - I'll explain that metric on the next
slide, but for now, higher is better. *[pause]*

The story is dramatic. The Logistic Regression baseline sits near the bottom around 0.56. The
tree-based ensembles - **RandomForest and XGBoost - jump to around 0.97 to 0.98.** RandomForest is my
winner at **0.979**.

That gap - from 0.56 to 0.98 - is the whole point. It proves that the **graph and timing features**,
combined with a model that can capture non-linear interactions, are what actually detect laundering.
The network structure is where the signal lives."

---

### Slide 10 - Evaluation & metrics  *(16:30-18:30)*
*[SLIDE: 03_roc_and_precision_recall_curves]*

"Let me justify how I measured success, because with imbalanced data the metric choice *is* the
analysis. My primary metric is **PR-AUC - the area under the Precision-Recall curve.** For rare-event
problems it's far more honest than accuracy, and even more focused than ROC-AUC, because it
concentrates on the minority class we actually care about - the fraud.

On the left you see ROC curves, on the right Precision-Recall curves, for the top models.

Now, **which do we prioritize - precision or recall?** In AML the answer is clear: **recall.** Missing
a real launderer - a false negative - is a regulatory catastrophe. A false positive just costs an
analyst a few minutes of review. So we deliberately accept more false alarms to catch nearly *all*
the real cases.

And critically - I didn't trust a single split. I validated with **5-fold cross-validation** and a
**bootstrap confidence interval**: the PR-AUC is **0.979 with a 95% interval of 0.968 to 0.987.**
That tight interval means the result is **stable and trustworthy**, not a lucky accident."

---

### Slide 11 - Imbalance handling & calibration  *(18:30-20:00)*
*[SLIDE: 10_reliability_curve_probability_calibration]*

"Two refinements that make this production-grade. First, **imbalance handling**: I compared several
rebalancing techniques - SMOTE, which synthesizes new minority examples; undersampling; and a hybrid
called SMOTE-Tomek - against simple class weighting, to make sure the model learns the rare class
well.

Second, **calibration**, shown on this chart. A raw model score of '0.8' doesn't necessarily mean
'80 percent likely fraud.' Calibration mathematically corrects that. You can see the calibrated line
in green hugs the perfect diagonal much more closely than the uncalibrated one in red. **This
matters because a compliance officer acts on a risk *probability*** - so that number needs to mean
what it says."

---

### Slide 12 - Cost-based threshold  *(20:00-21:30)*
*[SLIDE: 11_cost_optimal_threshold]*

"A model outputs a probability, but someone still has to pick the **cutoff** - flag, or don't flag.
The default of 0.5 is arbitrary and, frankly, wrong for this problem.

Instead I built an explicit **cost matrix**: I said a missed launderer costs **100 times** more than
a false alarm - reflecting the real asymmetry. Then I swept every possible threshold to find the one
that **minimizes total expected cost.** The answer, on this chart, is a threshold around **0.05**,
which catches **98 percent of the suspicious accounts.**

The reason I love this step is that it **connects the math directly to a business decision.** In a
real deployment, you'd tune that threshold to your compliance team's actual review capacity. The
model serves the operation, not the other way around."

---

### Slide 13 - Unsupervised profiling  *(21:30-23:00)*
*[SLIDE: 12_pca_projection_of_account_behavior]*

"I also asked a different question: **without using any labels at all, does the behavior alone reveal
structure?** This is a nice independent sanity check.

Using **PCA**, I projected all 46 features down to two dimensions - this plot - and you can see the
suspicious accounts in red do tend to occupy distinct regions. I ran **K-means** clustering and
profiled each cluster's fraud rate, finding some behavioral segments are far riskier than others.

And with **DBSCAN**, a density-based anomaly detector, the accounts it flags as outliers have a
**26.6 percent fraud rate - versus the 16.85 percent baseline.** *[pause]* That's completely
unsupervised, and it independently confirms what the main model learned: unusual behavior really does
correlate with laundering."

---

### Slide 14 - Explainability  *(23:00-24:30)*
*[SLIDE: 14_shap_local_explanation_account or 07_shap_summary_global]*

"Finally - and for a regulated industry this is non-negotiable - **explainability.** A flag that an
analyst can't understand, and can't defend to a regulator, is worthless.

So for every prediction I provide two views. **Globally**, which behaviors drive risk across all
accounts. And **locally**, for the single highest-risk account here - with a risk score of 1.0 - I
use **SHAP** and **LIME** to show *exactly which of its behaviors* pushed it over the line: the
fan-in pattern, the velocity, the network position. An investigator can read this and immediately
know *why* to open a case. That supports **auditability, regulatory defensibility, and fairness** -
the ethics side of AI that I studied directly in my master's."

---

### Slide 15 - Findings, limitations & next steps  *(24:30-26:00)*
*[SLIDE: title / summary]*

"Let me bring it together. **What works:** RandomForest ranks suspicious accounts with a PR-AUC
around 0.98 and, at the cost-optimal threshold, catches about 98 percent of them - with every flag
explained.

**What I learned:** the leap from Logistic Regression at 0.56 to the ensembles at 0.98 proves this is
a **network problem** - the graph and timing features are the key.

**And I'll be honest about the limits:** this data is synthetic, so before any production use it must
be validated on **real, less-idealized data.** My next steps would be temporal sequence models like
temporal Graph Neural Networks, production monitoring for data drift, and a formal fairness audit.

So to summarize: I built a model that is **accurate, honestly leakage-free, statistically validated,
calibrated, cost-aware, and fully explainable.** Thank you - I'd be glad to take your questions."

---

### Q&A preparation - likely questions and crisp answers

- **"Why not just use the alerts file?"** - Because it's the output of an existing system; training on
  it is circular and teaches the model to imitate, not to detect. Leakage.
- **"Why PR-AUC over ROC-AUC?"** - With 17% positives, PR-AUC focuses on the minority class we care
  about; ROC-AUC can look optimistic under imbalance.
- **"Why RandomForest over XGBoost if they're close?"** - RandomForest edged it on PR-AUC and is more
  robust to hyperparameters out-of-the-box; XGBoost is a strong, tunable alternative.
- **"Isn't 98% recall too many false positives?"** - That's a *business* dial, not a bug. The cost
  matrix sets it; you'd tune the threshold to analyst capacity in production.
- **"How do you know it's not overfitting?"** - 5-fold cross-validation plus a bootstrap 95% CI of
  0.968-0.987; the tight interval shows stability across resamples.
- **"What would break in the real world?"** - Real timestamps, multiple countries and product types,
  concept drift, and adversarial adaptation. That's why real-data validation and monitoring are the
  first next steps.

*Armando Arredondo Valle - July 2026.*
