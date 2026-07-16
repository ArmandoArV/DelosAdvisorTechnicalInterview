"""Builds the AML assessment PowerPoint deck (16:9) with embedded figures.

Layout: navy/red/green corporate theme, one idea per slide, bullets on the left,
figure on the right (when a figure is provided), speaker notes on every slide.
"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from PIL import Image

FIG = "presentation_figures"
NAVY = RGBColor(0x1F, 0x4E, 0x79)
RED = RGBColor(0xC0, 0x39, 0x2B)
GREEN = RGBColor(0x27, 0xAE, 0x60)
DARK = RGBColor(0x22, 0x22, 0x22)
GREY = RGBColor(0x66, 0x6E, 0x77)
LIGHT = RGBColor(0xF4, 0xF7, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]


def _set(run, size, color, bold=False, italic=False, font="Calibri"):
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.italic = italic
    run.font.name = font


def rect(slide, x, y, w, h, color):
    from pptx.enum.shapes import MSO_SHAPE
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def textbox(slide, x, y, w, h):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    return tb, tf


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def header(slide, kicker, title):
    """Top navy band + kicker + title. Returns bottom y of header."""
    rect(slide, 0, 0, SW, Inches(0.28), NAVY)
    tb, tf = textbox(slide, Inches(0.6), Inches(0.5), Inches(12.1), Inches(1.2))
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = kicker.upper(); _set(r, 13, RED, bold=True)
    p2 = tf.add_paragraph()
    r2 = p2.add_run(); r2.text = title; _set(r2, 30, NAVY, bold=True)
    return Inches(1.9)


def bullets(slide, items, x, y, w, h, size=18, gap=10):
    tb, tf = textbox(slide, x, y, w, h)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        # support (text, level) or (text, level, color)
        lvl = it[1] if len(it) > 1 else 0
        col = it[2] if len(it) > 2 else DARK
        bold = it[3] if len(it) > 3 else False
        p.level = lvl
        bullet = "•  " if lvl == 0 else "-  "
        r = p.add_run(); r.text = bullet + it[0]
        _set(r, size - lvl * 2, col, bold=bold)
    return tb


def add_figure(slide, path, x, y, max_w, max_h):
    img = Image.open(path)
    iw, ih = img.size
    ar = iw / ih
    w = max_w
    h = Emu(int(w / ar))
    if h > max_h:
        h = max_h
        w = Emu(int(h * ar))
    # center within the box
    cx = x + Emu(int((max_w - w) / 2))
    cy = y + Emu(int((max_h - h) / 2))
    slide.shapes.add_picture(path, cx, cy, width=w, height=h)


def footer(slide, n):
    tb, tf = textbox(slide, Inches(0.5), Inches(7.05), Inches(9), Inches(0.35))
    r = tf.paragraphs[0].add_run()
    r.text = "Account-Level AML Risk Model  ·  Armando Arredondo Valle"
    _set(r, 9, GREY)
    tb2, tf2 = textbox(slide, Inches(12.4), Inches(7.05), Inches(0.7), Inches(0.35))
    tf2.paragraphs[0].alignment = PP_ALIGN.RIGHT
    r2 = tf2.paragraphs[0].add_run(); r2.text = str(n); _set(r2, 9, GREY)


def content_slide(n, kicker, title, items, figure=None, notes="", size=18):
    slide = prs.slides.add_slide(BLANK)
    top = header(slide, kicker, title)
    if figure:
        bullets(slide, items, Inches(0.6), top, Inches(6.0), Inches(4.9), size=size)
        rect(slide, Inches(6.85), top, Inches(6.0), Inches(4.75), LIGHT)
        add_figure(slide, os.path.join(FIG, figure),
                   Inches(6.95), top + Inches(0.08), Inches(5.8), Inches(4.55))
    else:
        bullets(slide, items, Inches(0.6), top, Inches(12.1), Inches(4.9), size=size + 2)
    footer(slide, n)
    if notes:
        add_notes(slide, notes)
    return slide


# ============================================================== 1. TITLE
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, SW, SH, NAVY)
rect(s, 0, Inches(5.05), SW, Inches(0.09), RED)
tb, tf = textbox(s, Inches(0.9), Inches(1.6), Inches(11.5), Inches(3.2))
p = tf.paragraphs[0]; r = p.add_run()
r.text = "Account-Level AML Risk Model"; _set(r, 46, WHITE, bold=True)
p2 = tf.add_paragraph(); r2 = p2.add_run()
r2.text = "Identifying suspicious accounts from transaction behavior"
_set(r2, 22, RGBColor(0xBF, 0xD3, 0xE6))
p3 = tf.add_paragraph(); r3 = p3.add_run()
r3.text = "IBM AMLSim synthetic dataset"; _set(r3, 16, RGBColor(0x9A, 0xB4, 0xCE), italic=True)
tb4, tf4 = textbox(s, Inches(0.9), Inches(5.4), Inches(11.5), Inches(1.6))
p = tf4.paragraphs[0]; r = p.add_run()
r.text = "Armando Arredondo Valle"; _set(r, 22, WHITE, bold=True)
p = tf4.add_paragraph(); r = p.add_run()
r.text = "Data Scientist / AI-Engineer - Delos Advisors Technical Assessment  ·  July 2026"
_set(r, 14, RGBColor(0xBF, 0xD3, 0xE6))
add_notes(s, "Good morning, and thank you for the opportunity. My name is Armando Arredondo "
            "Valle. Over the next twenty minutes I'll walk you through the account-level AML "
            "risk model I built on the IBM AMLSim dataset, focusing on the reasoning behind "
            "every decision, not just the final score.")

# ============================================================== 2. PROBLEM
content_slide(2, "The business problem", "Finding the needle in the haystack",
    [("Money laundering ≈ 2-5% of global GDP - banks must detect & report it", 0),
     ("A tiny fraction of accounts launder money, hidden among thousands", 0),
     ("Flag too few → criminals slip through, regulatory fines", 0, RED),
     ("Flag too many → analysts drown in false alarms", 0, RED),
     ("Goal: RANK accounts by risk, not guess a perfect yes/no", 0, GREEN, True),
     ("Predict at the ACCOUNT level - behavior over time, not single transfers", 0, NAVY, True)],
    notes="Money laundering is making criminal money look legitimate - trillions globally, and "
          "banks are legally required to detect it. It's a needle-in-a-haystack problem with a "
          "core tension: too few flags lets criminals through; too many buries analysts. So the "
          "real job is to RANK accounts by risk so limited analyst time goes to the worst first. "
          "And I model at the account level, because compliance investigates customers, not "
          "individual wires - it's the pattern of behavior that reveals laundering.")

# ============================================================== 3. DATA
content_slide(3, "The data", "Three files, 1.3 million transactions",
    [("accounts.csv - 10,000 accounts; holds the target IS_FRAUD", 0, NAVY, True),
     ("transactions.csv - 1,323,234 transfers (sender, receiver, amount, time)", 0),
     ("alerts.csv - ~1,700 pre-computed alerts (NOT used as input)", 0),
     ("Amounts are heavily skewed → log transform applied", 0),
     ("Synthetic caveats: one country / type, abstract time steps 0-199", 0, RED),
     ("Explored data fully before modeling - honesty about weaknesses", 0, GREEN)],
    figure="02_log10_tx_amount_distribution.png",
    notes="Three files. accounts.csv (10,000 accounts) holds the target. transactions.csv has 1.3 "
          "million transfers. alerts.csv has pre-computed alerts I deliberately don't use as input. "
          "This chart shows amounts are extremely skewed - a few transfers reach tens of millions - "
          "so I log-transform them. And I'm honest: the data is synthetic (one country, one type, "
          "abstract timestamps), which limits real-world generalization.")

# ============================================================== 4. IMBALANCE
content_slide(4, "Class imbalance", "16.85% of accounts are suspicious",
    [("1,685 of 10,000 accounts flagged suspicious", 0, NAVY, True),
     ("The other 83% are normal → imbalanced problem", 0),
     ("Accuracy is a TRAP: 'nobody launders' = 83% accurate & useless", 0, RED, True),
     ("Drives two decisions:", 0),
     ("Which metric we trust (PR-AUC, not accuracy)", 1, GREEN),
     ("How we rebalance data during training", 1, GREEN)],
    figure="01_account_level_class_balance.png",
    notes="1,685 of 10,000 accounts - 16.85% - are suspicious. This imbalance matters: a lazy model "
          "predicting 'nobody launders' would be 83% accurate and useless. So accuracy is a trap. "
          "This single fact drives which metric I trust and how I rebalance during training.")

# ============================================================== 5. LEAKAGE
s = prs.slides.add_slide(BLANK)
top = header(s, "The most important decision", "Avoiding data leakage")
bullets(s, [
    ("Leakage = letting the model see the answer in disguise", 0, DARK, True),
    ("A leaky model looks amazing in testing and fails in production", 0, RED),
    ("What I EXCLUDED on purpose:", 0, NAVY, True),
    ("transactions.IS_FRAUD - the answer stamped on the data", 1),
    ("alerts.csv & ALERT_ID - output of an existing system (circular)", 1),
    ("accounts.TX_BEHAVIOR_ID - the generator's hidden recipe", 1),
    ("Constant columns & initial balance - no behavioral signal", 1),
    ("My rule: features come ONLY from transaction structure & timing", 0, GREEN, True),
], Inches(0.6), top, Inches(12.1), Inches(4.9), size=18)
footer(s, 5)
add_notes(s, "This is the slide I'd most want you to remember. Data leakage is letting the model "
             "peek at information it wouldn't really have, or that IS the answer in disguise. This "
             "dataset is full of traps. I threw away: the transaction fraud flag; the alerts file "
             "and alert IDs (output of an existing system - circular); TX_BEHAVIOR_ID (the "
             "generator's hidden recipe); constant columns; and initial balance. My strict rule: "
             "every feature comes only from transaction structure and timing. This makes the model "
             "work harder but it's the only honest approach.")

# ============================================================== 6. FEATURES BEHAVIORAL
content_slide(6, "Feature engineering - behavioral", "Turning 1.3M transactions into account profiles",
    [("Volume - count of incoming / outgoing transactions", 0),
     ("Money - sum / mean / max amounts (log-transformed for skew)", 0),
     ("Counterparties - unique senders (fan-in) vs receivers (fan-out)", 0),
     ("  → collector vs distributor accounts", 1, GREY),
     ("Self-loops - sender == receiver (181 found)", 0, RED),
     ("  → classic structuring signal", 1, GREY),
     ("Activity span - first / last active time step", 0)],
    figure="05_logistic_regression_coefficients.png",
    notes="If I can't use the answer, what can I use? I turn 1.3M transactions into a per-account "
          "profile: volume, money moved (log-transformed), unique counterparties (fan-in collectors "
          "vs fan-out distributors), self-loops (181 found - a structuring signal), and activity "
          "span. These already map onto how investigators think - but aggregates miss the network "
          "and timing, so I went further.")

# ============================================================== 7. GRAPH+TEMPORAL
content_slide(7, "Feature engineering - graph & temporal", "Laundering is a network phenomenon",
    [("Built the money-flow graph: 10,000 nodes, ~69,000 edges (networkx)", 0, NAVY, True),
     ("PageRank - centrality in the flow of money", 0),
     ("k-core & clustering - dense rings that cycle money (layering)", 0),
     ("Reciprocal partners - back-and-forth layering", 0),
     ("Temporal: active steps, mean gap (velocity), max burst (smurfing)", 0),
     ("Detail: removed self-loops first (they break graph metrics)", 0, GREY),
     ("Result: 46 features/account, each mapped to a typology", 0, GREEN, True)],
    figure="06_tree_feature_importances.png",
    notes="Money laundering is fundamentally a network phenomenon. I built the whole money-flow "
          "graph - 10,000 nodes, ~69,000 edges - and extracted PageRank (centrality), k-core and "
          "clustering (dense rings = layering), and reciprocal partners. Then temporal features: "
          "active steps, mean gap (velocity), max burst (smurfing). One honest note: some metrics "
          "break on self-loops, so I removed those first. The result is 46 features per account, "
          "each mapping to a real laundering typology.")

# ============================================================== 8. MODELING
content_slide(8, "Modeling approach", "Interpretable baseline vs a full model zoo",
    [("Stratified 70/30 split - keeps the 16.85% ratio in both halves", 0),
     ("Baseline: Logistic Regression - fully interpretable", 0, NAVY, True),
     ("  → only ~0.56 PR-AUC ⇒ signal is NON-linear", 1, RED),
     ("Model zoo (Maestría-IA / EPG4001):", 0, NAVY, True),
     ("LogReg L1/L2/ElasticNet, LDA, QDA, Naive Bayes, KNN, SVM", 1),
     ("RandomForest (winner), XGBoost", 1),
     ("Scaling pipeline for non-tree models; class_weight for imbalance", 0, GREEN)],
    notes="With features ready, I split 70/30 with stratified sampling so both halves keep the "
          "16.85% ratio. My baseline is Logistic Regression - fully interpretable - but it scores "
          "only ~0.56, which tells me the signal is non-linear and justifies stronger models. I "
          "compared a whole family from my master's coursework: regularized logistic, LDA, QDA, "
          "Naive Bayes, KNN, SVM, RandomForest and XGBoost - choosing the best tool, not defaulting.")

# ============================================================== 9. MODEL COMPARISON
content_slide(9, "Model comparison", "RandomForest wins - PR-AUC 0.979",
    [("Each bar = one model's PR-AUC (higher is better)", 0),
     ("Logistic Regression baseline ≈ 0.56", 0, RED),
     ("RandomForest & XGBoost jump to ≈ 0.97-0.98", 0, GREEN, True),
     ("Winner: RandomForest = 0.979", 0, NAVY, True),
     ("The 0.56 → 0.98 gap is the whole story:", 0),
     ("graph + timing + non-linear model = the signal", 1, GREY)],
    figure="08_model_zoo_pr_auc_on_enriched_features_higher_bette.png",
    notes="Here's the head-to-head - each bar is a model's PR-AUC. The story is dramatic: Logistic "
          "Regression near 0.56 at the bottom; RandomForest and XGBoost around 0.97-0.98. "
          "RandomForest wins at 0.979. That gap - from 0.56 to 0.98 - proves the graph and timing "
          "features plus a non-linear model are what actually detect laundering.")

# ============================================================== 10. EVALUATION
content_slide(10, "Evaluation & metrics", "Why PR-AUC, and why recall matters",
    [("Primary metric: PR-AUC - honest for rare events", 0, NAVY, True),
     ("Also report Precision, Recall, F1, ROC-AUC + curves", 0),
     ("Prioritize RECALL: a missed launderer ≫ a false alarm", 0, RED, True),
     ("Didn't trust one split:", 0),
     ("5-fold cross-validation", 1, GREEN),
     ("Bootstrap 95% CI: PR-AUC 0.979 (0.968-0.987)", 1, GREEN, True),
     ("Tight interval ⇒ stable, trustworthy", 0, GREY)],
    figure="03_roc_and_precision_recall_curves.png",
    notes="With imbalanced data, the metric choice IS the analysis. My primary metric is PR-AUC - "
          "more honest than accuracy, more focused than ROC-AUC on the minority class. Which do we "
          "prioritize? Recall - missing a launderer is a regulatory catastrophe; a false positive "
          "costs minutes. And I didn't trust one split: 5-fold cross-validation plus a bootstrap "
          "95% CI of 0.968 to 0.987. That tight interval means the result is stable, not luck.")

# ============================================================== 11. CALIBRATION
content_slide(11, "Imbalance & calibration", "Making scores production-grade",
    [("Compared SMOTE, undersampling, SMOTE-Tomek vs class_weight", 0),
     ("Ensures the model learns the rare class well", 0, GREY),
     ("Probability calibration (isotonic):", 0, NAVY, True),
     ("Raw '0.8' ≠ 80% likely - calibration fixes that", 1),
     ("Green curve hugs the perfect diagonal", 1, GREEN),
     ("Matters: compliance acts on a risk PROBABILITY", 0, RED, True)],
    figure="10_reliability_curve_probability_calibration.png",
    notes="Two production-grade refinements. First, imbalance handling - I compared SMOTE, "
          "undersampling and SMOTE-Tomek against class weighting. Second, calibration: a raw score "
          "of 0.8 doesn't mean 80% likely fraud. Calibration corrects it - the green calibrated "
          "line hugs the perfect diagonal much better. This matters because a compliance officer "
          "acts on a risk probability, so the number must mean what it says.")

# ============================================================== 12. THRESHOLD
content_slide(12, "Cost-based threshold", "Tying the model to a business decision",
    [("A probability still needs a cutoff - 0.5 is arbitrary", 0),
     ("Explicit cost matrix: missed launderer = 100× a false alarm", 0, NAVY, True),
     ("Sweep all thresholds → minimize expected cost", 0),
     ("Optimal threshold ≈ 0.05", 0, GREEN, True),
     ("Catches 98% of suspicious accounts", 0, GREEN, True),
     ("In production: tune to analyst review capacity", 0, GREY)],
    figure="11_cost_optimal_threshold_fn_fp.png",
    notes="A model outputs a probability, but someone must pick the cutoff - and 0.5 is arbitrary. "
          "I built a cost matrix where a missed launderer costs 100× a false alarm, then swept every "
          "threshold to minimize expected cost. The answer is around 0.05, catching 98% of "
          "suspicious accounts. I love this step because it connects the math to a business "
          "decision - you'd tune it to your team's review capacity.")

# ============================================================== 13. UNSUPERVISED
content_slide(13, "Unsupervised profiling", "Structure without labels (EPG4002)",
    [("Question: does behavior alone reveal structure? (no labels)", 0),
     ("PCA - project 46 features to 2D; fraud clusters visibly", 0),
     ("K-means - profile each cluster's fraud rate", 0),
     ("DBSCAN outliers: 26.6% fraud vs 16.85% baseline", 0, GREEN, True),
     ("Independent confirmation of the supervised model", 0, NAVY, True)],
    figure="12_pca_projection_of_account_behavior.png",
    notes="I also asked: without any labels, does behavior reveal structure? A nice independent "
          "check. With PCA I projected 46 features to 2D - suspicious accounts occupy distinct "
          "regions. K-means profiled cluster fraud rates. And DBSCAN's outliers have a 26.6% fraud "
          "rate versus the 16.85% baseline - completely unsupervised, independently confirming that "
          "unusual behavior correlates with laundering.")

# ============================================================== 14. XAI
content_slide(14, "Explainability", "Every flag is defensible (SHAP + LIME)",
    [("Regulated industry → a flag you can't explain is worthless", 0, RED, True),
     ("Global: which behaviors drive risk overall (SHAP summary)", 0),
     ("Local: highest-risk account (score 1.0)", 0, NAVY, True),
     ("SHAP + LIME show exactly which behaviors flagged it", 1, GREEN),
     ("fan-in pattern, velocity, network position", 1, GREY),
     ("Supports auditability, defensibility, fairness (AI ethics)", 0, NAVY, True)],
    figure="14_shap_local_explanation_account.png",
    notes="For a regulated industry this is non-negotiable. A flag an analyst can't understand or "
          "defend to a regulator is worthless. So globally I show which behaviors drive risk, and "
          "locally - for the highest-risk account, score 1.0 - SHAP and LIME show exactly which "
          "behaviors pushed it over: fan-in, velocity, network position. An investigator reads this "
          "and knows why to open a case. That's auditability, defensibility and fairness.")

# ============================================================== 15. CONCLUSIONS
content_slide(15, "Findings, limits & next steps", "Accurate, honest, explainable",
    [("Works: PR-AUC ≈ 0.98; ~98% recall at cost-optimal threshold", 0, GREEN, True),
     ("Learned: 0.56 → 0.98 proves it's a NETWORK problem", 0, NAVY, True),
     ("Honest limits: synthetic data → validate on real data first", 0, RED),
     ("Next: temporal GNNs, drift monitoring, fairness audit", 0),
     ("Summary: leakage-free, validated, calibrated, cost-aware, explainable", 0, NAVY, True)],
    figure="09_bootstrap_distribution_of_pr_auc.png",
    notes="Bringing it together. What works: RandomForest ranks with PR-AUC ~0.98 and catches ~98% "
          "at the cost-optimal threshold, every flag explained. What I learned: the leap from 0.56 "
          "to 0.98 proves this is a network problem. And the honest limits: synthetic data must be "
          "validated on real data before production. Next steps: temporal GNNs, drift monitoring, "
          "fairness audit. In summary: accurate, leakage-free, validated, calibrated, cost-aware "
          "and fully explainable.")

# ============================================================== 16. CLOSING
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, SW, SH, NAVY)
rect(s, 0, Inches(4.2), SW, Inches(0.09), RED)
tb, tf = textbox(s, Inches(0.9), Inches(2.6), Inches(11.5), Inches(2.0))
p = tf.paragraphs[0]; r = p.add_run(); r.text = "Thank you"; _set(r, 48, WHITE, bold=True)
p = tf.add_paragraph(); r = p.add_run(); r.text = "Questions?"; _set(r, 26, RGBColor(0xBF, 0xD3, 0xE6))
tb2, tf2 = textbox(s, Inches(0.9), Inches(4.5), Inches(11.5), Inches(1.0))
p = tf2.paragraphs[0]; r = p.add_run()
r.text = "Armando Arredondo Valle  ·  Delos Advisors Technical Assessment  ·  July 2026"
_set(r, 15, RGBColor(0xBF, 0xD3, 0xE6))
add_notes(s, "Thank you - I'd be glad to take your questions. (See the script's Q&A section for "
             "prepared answers on leakage, PR-AUC vs ROC-AUC, RandomForest vs XGBoost, false "
             "positives, overfitting, and real-world risks.)")

os.makedirs("exports", exist_ok=True)
out = "exports/AML_Risk_Model_Presentation.pptx"
prs.save(out)
print(f"Saved {out} with {len(prs.slides._sldIdLst)} slides")
