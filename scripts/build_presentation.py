"""Build the final presentation (python-pptx). Run from the repo root: python scripts/build_presentation.py ."""
import sys
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION

ROOT = Path(sys.argv[1])
FIG = ROOT / "report" / "figures"
OUT = ROOT / "report" / "slides" / "Final_Presentation_Group_DIA1.pptx"

NAVY = RGBColor(0x14, 0x21, 0x3D)
ORANGE = RGBColor(0xC8, 0x46, 0x1B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CARD = RGBColor(0xF1, 0xF3, 0xF7)
GREY = RGBColor(0x4A, 0x55, 0x68)
LIGHTTXT = RGBColor(0xD6, 0xDD, 0xEA)
FONT = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W = 13.333


def text(slide, x, y, w, h, runs, size=18, color=GREY, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, name=None):
    """runs: str or list of paragraphs; a paragraph is str or list of (text, dict) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = runs if isinstance(runs, list) else [runs]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(8)
        parts = p if isinstance(p, list) else [(p, {})]
        for t, o in parts:
            r = para.add_run()
            r.text = t
            f = r.font
            f.name = FONT
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.color.rgb = o.get("color", color)
    return tb


def box(slide, x, y, w, h, fill=CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    s.shadow.inherit = False
    return s


def bg(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def header(slide, title, presenter, dark=False, pill_w=1.45):
    text(slide, 0.6, 0.45, 12.1 - pill_w - 0.35, 1.1, title, size=32, bold=True, color=WHITE if dark else NAVY, anchor=MSO_ANCHOR.TOP)
    if presenter:
        px = 12.8 - pill_w
        pill = box(slide, px, 0.5, pill_w, 0.42, fill=ORANGE)
        text(slide, px, 0.5, pill_w, 0.42, presenter, size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def takeaway(slide, msg, y=6.55, dark=False):
    return  # key-message lines removed on request
    text(slide, 0.6, y, 12.1, 0.6, [[("Key message: ", {"bold": True, "color": ORANGE}), (msg, {"color": WHITE if dark else NAVY})]], size=18)


def card(slide, x, y, w, h, title, body, num=None):
    box(slide, x, y, w, h)
    tx = x + 0.3
    if num is not None:
        c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.3), Inches(y + 0.3), Inches(0.55), Inches(0.55))
        c.fill.solid(); c.fill.fore_color.rgb = NAVY; c.line.fill.background()
        text(slide, x + 0.3, y + 0.3, 0.55, 0.55, str(num), size=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        ty = y + 1.0
    else:
        ty = y + 0.3
    text(slide, tx, ty, w - 0.6, 0.5, title, size=20, bold=True, color=NAVY)
    text(slide, tx, ty + 0.55, w - 0.6, h - (ty - y) - 0.7, body, size=16, color=GREY)


def bar_chart(slide, x, y, w, h, cats, vals, title, highlight_last=True, fmt='0.000', maxv=0.7):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series(title, vals)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.has_legend = False
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    tp = ch.chart_title.text_frame.paragraphs[0]
    tp.runs[0].font.size = Pt(16); tp.runs[0].font.bold = True; tp.runs[0].font.color.rgb = NAVY; tp.runs[0].font.name = FONT
    plot = ch.plots[0]
    plot.gap_width = 60
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = fmt; dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(14); dl.font.bold = True; dl.font.color.rgb = NAVY; dl.font.name = FONT
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale = 0, maxv
    va.has_major_gridlines = False
    va.visible = False
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(15); ca.tick_labels.font.color.rgb = GREY; ca.tick_labels.font.name = FONT
    ca.format.line.color.rgb = RGBColor(0xC8, 0xCD, 0xD6)
    ser = plot.series[0]
    for i in range(len(vals)):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = ORANGE if (highlight_last and i == len(vals) - 1) else RGBColor(0x9A, 0xA5, 0xB8)
    return gf


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


def pic(slide, path, x, y, w=None, h=None):
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)



def section_tag(slide, label):
    if label.startswith("GROUP"):
        return  # group tag removed on request
    text(slide, 0.6, 0.2, 8, 0.3, label, size=12, bold=True, color=ORANGE)


def flow(slide, y, items, last_accent=True, h=0.85, size=17):
    n = len(items); gap = 0.35; w = (12.1 - gap * (n - 1)) / n
    for i, t in enumerate(items):
        x = 0.6 + i * (w + gap)
        box(slide, x, y, w, h, fill=ORANGE if (last_accent and i == n - 1) else NAVY)
        text(slide, x + 0.1, y, w - 0.2, h, t, size=size, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def table(slide, x, y, w, rows, widths, size=16, hl_col=None):
    t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.42 * len(rows))).table
    for j, wd in enumerate(widths):
        t.columns[j].width = Inches(wd)
    for i, r in enumerate(rows):
        t.rows[i].height = Inches(0.42)
        for j, v in enumerate(r):
            c = t.cell(i, j); c.fill.solid()
            c.fill.fore_color.rgb = NAVY if i == 0 else (CARD if i % 2 else WHITE)
            c.margin_top = c.margin_bottom = Inches(0.04)
            tf = c.text_frame; tf.text = v; tf.word_wrap = True
            p = tf.paragraphs[0]
            f = p.runs[0].font; f.name = FONT; f.size = Pt(size - 1 if i == 0 else size); f.bold = (i == 0 or j == hl_col)
            f.color.rgb = WHITE if i == 0 else (ORANGE if j == hl_col else NAVY)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
    return t


GROUP = "GROUP PRESENTATION · 5 MIN"

# 1 Title
s = prs.slides.add_slide(BLANK); bg(s, NAVY)
text(s, 0.8, 1.1, 11, 0.5, "ESILV A4 · Machine Learning · DIA - 1 · 2026–2027", size=16, bold=True, color=ORANGE)
text(s, 0.8, 1.8, 11.5, 1.2, "Road-Accident Severity Prediction", size=48, bold=True, color=WHITE)
text(s, 0.8, 3.1, 11, 1.2, "Which crash situations kill or seriously injure people in France, and where should road authorities act first?", size=24, color=LIGHTTXT)
text(s, 0.8, 5.2, 11.5, 0.5, "Sharan Raj JANAKIRAMAN · Xinyu ZHU · SONG Haoyu · FOTSING TANKOU DAN KATEL", size=18, color=WHITE)
text(s, 0.8, 5.8, 11.5, 0.5, "Part 1: group presentation (5 min) · Part 2: live demo · Part 3: individual walkthroughs (3 min each)", size=16, color=LIGHTTXT)
notes(s, "Sharan (15 s): Hello, we are Sharan, Xinyu, Song and Fotsing. Our project predicts which road-accident situations kill or seriously injure people in France, to help road authorities decide where to act first. We follow your structure: group presentation, live demo, then each of us walks through our own part.")

# 2 Business case
s = prs.slides.add_slide(BLANK); bg(s, WHITE); section_tag(s, GROUP + " · 1 / 7")
header(s, "Business case: help road authorities spend prevention money where it saves lives", "Sharan")
card(s, 0.6, 1.75, 3.9, 2.35, "Business problem", "Limited budgets: which roads, situations and road users should be treated first?")
card(s, 4.7, 1.75, 3.9, 2.35, "Dataset", "ONISR police records 2019–2025, 28 open CSV files, 871,115 people in 382,721 accidents.")
card(s, 8.8, 1.75, 3.9, 2.35, "ML problem", "Binary classification per person: killed or seriously injured (KSI) or not. 41 inputs.")
box(s, 0.6, 4.35, 12.1, 1.85, fill=CARD)
text(s, 0.9, 4.5, 11.5, 1.6, [[("Objective: ", {"bold": True, "color": NAVY}), ("beat a logistic baseline and an expert rule on PR-AUC on years the model has never seen, and produce a ranked risk map of situations.", {})],
                            [("Split: ", {"bold": True, "color": NAVY}), ("train on 2019–2023, test once on 2024–2025.  ", {}), ("Metric: ", {"bold": True, "color": NAVY}), ("PR-AUC, because only 18% of people are KSI.", {})]], size=18)
takeaway(s, "we predict severity once an accident has happened, to rank dangerous situations.")
notes(s, "Sharan (40 s): Road authorities have limited budgets. Our users are ONISR, the departments that manage rural roads and city councils. The data is the official police record of every injury accident, 871 thousand people. For each person we predict KSI: killed within 30 days or in hospital more than 24 hours. We learn on 2019 to 2023 and test once on 2024 and 2025, like real use. We use PR-AUC because the classes are imbalanced.")

# 3 EDA & preprocessing
s = prs.slides.add_slide(BLANK); bg(s, WHITE); section_tag(s, GROUP + " · 2 / 7")
header(s, "EDA and preprocessing: imbalanced data, messy codes, strong risk patterns", "Sharan + Xinyu", pill_w=2.2)
bar_chart(s, 0.6, 1.55, 6.3, 4.55, ["Night, no lights", "Age 75+", "Motorcyclist", "80 km/h road", "Hit a tree"],
          [0.29, 0.33, 0.36, 0.39, 0.56], "Share KSI by situation (average 18%)", fmt='0%', maxv=0.7)
text(s, 7.2, 1.65, 5.5, 4.6, [[("Imbalance: ", {"bold": True, "color": NAVY}), ("18% KSI, stable every year, so no accuracy.", {})],
                             [("Missing values: ", {"bold": True, "color": NAVY}), ("codes checked column by column (0 = “no obstacle”, not missing).", {})],
                             [("Outliers: ", {"bold": True, "color": NAVY}), ("speed limits under 10 or over 130 km/h and ages over 100 set to missing.", {})],
                             [("Transformations: ", {"bold": True, "color": NAVY}), ("median imputation, scaling, one-hot encoding: 394 columns, all fitted inside each training fold.", {})]], size=17)
takeaway(s, "preprocessing lives inside the pipeline, so no information leaks from validation data.")
notes(s, "Sharan (20 s, EDA, left chart): Only 18% of people are KSI, stable every year, so accuracy would be misleading. The chart shows strong raw patterns: hitting a tree 56%, 80 km/h roads 39%, motorcyclists 36%. Cleaning was hard: codes change between years and 0 does not always mean missing. Xinyu (20 s, preprocessing, right side): we set impossible speeds and ages to missing, then imputation, scaling and one-hot encoding give 394 columns. Everything is inside a scikit-learn Pipeline, fitted on each training fold only, so nothing leaks from validation data.")

# 4 Baseline
s = prs.slides.add_slide(BLANK); bg(s, WHITE); section_tag(s, GROUP + " · 3 / 7")
header(s, "Baseline: a simple logistic regression already doubles an expert rule", "Sharan")
bar_chart(s, 0.6, 1.6, 7.6, 4.6, ["Always “not severe”", "Expert rule", "Logistic regression"], [0.180, 0.251, 0.589], "PR-AUC, training years, 5 grouped folds")
card(s, 8.6, 1.7, 4.1, 2.1, "Expert rule", "Severe if pedestrian, motorcyclist or 80 km/h road. No machine learning.")
card(s, 8.6, 4.0, 4.1, 2.2, "Validation", "5 folds grouped by accident: people from one crash never split between train and test.")
takeaway(s, "every advanced model must beat 0.589 to be worth it.")
notes(s, "Sharan (35 s): Before any advanced model we built baselines. Always predicting not severe gives 0.18, the no-skill level. A road-safety expert rule gives 0.25. A logistic regression gives 0.589, more than double. All scores use five folds grouped by accident, because people in the same crash share the same circumstances.")

# 5 AutoML
s = prs.slides.add_slide(BLANK); bg(s, WHITE); section_tag(s, GROUP + " · 4 / 7")
header(s, "AutoML pipeline: feature selection, 5 models, grid search on equal data", "Sharan")
flow(s, 1.65, ["Preprocess (394 cols)", "Feature selection", "5 standard models", "Grid search, PR-AUC"])
table(s, 0.6, 2.85, 7.4, [("Model (tuned)", "Same 20k people", "All training years"),
                         ("Random forest", "0.584", "0.621"), ("SVM (RBF)", "0.582", "–"), ("Logistic regression", "0.576", "0.589"),
                         ("k-NN", "0.540", "–"), ("Decision tree", "0.520", "0.584")], [3.0, 2.2, 2.2], size=16, hl_col=2)
text(s, 8.3, 2.9, 4.4, 3.4, [[("Feature selection: ", {"bold": True, "color": NAVY}), ("L1 keeps 250 of 394 columns for −0.0004 PR-AUC.", {})],
                            [("Overfitting seen: ", {"bold": True, "color": NAVY}), ("a tree with no limit scores 1.00 on training folds, 0.30 on new ones.", {})],
                            [("Fair comparison: ", {"bold": True, "color": NAVY}), ("every model tuned on the same people (v0.2).", {})]], size=16)
takeaway(s, "with equal data, the random forest is the best standard model (0.621).")
notes(s, "Sharan (40 s): Our AutoML pipeline preprocesses, selects features, and tunes five standard models with GridSearchCV on PR-AUC. L1 feature selection keeps 250 columns for almost no loss. A decision tree with no limit overfits: 1.0 on training, 0.30 on new data. Our first search compared models on unequal samples, which we caught and corrected: on the same data the random forest wins, 0.621.")

# 6 Advanced models
s = prs.slides.add_slide(BLANK); bg(s, WHITE); section_tag(s, GROUP + " · 5 / 7")
header(s, "Advanced models: ensembles and CatBoost, our algorithm outside the course", "Song")
bar_chart(s, 0.6, 1.6, 7.6, 4.7, ["Logistic regression", "Random forest", "Voting / stacking", "Gradient boosting", "CatBoost"], [0.589, 0.614, 0.625, 0.630, 0.647], "PR-AUC, training years (unseen folds)")
card(s, 8.6, 1.7, 4.1, 2.2, "Ensembles", "Bagging, boosting, soft voting, and nested stacking that never sees validation labels.")
card(s, 8.6, 4.1, 4.1, 2.2, "CatBoost (NeurIPS 2018)", "Encodes categories using only earlier rows: no target leakage. Rebuilt independently: 0.6469 vs 0.6471.")
takeaway(s, "CatBoost is our final model.")
notes(s, "Song (40 s): We combined models with bagging, gradient boosting, soft voting and stacking; stacking is nested so the meta-model never sees validation labels. Our algorithm outside the course is CatBoost, from Prokhorenkova and colleagues, NeurIPS 2018. Most of our inputs are categories, and CatBoost encodes them using only earlier rows, so a row never uses its own label. Fotsing rebuilt it independently and got the same score.")

# 7 Evaluation
s = prs.slides.add_slide(BLANK); bg(s, NAVY); section_tag(s, GROUP + " · 6 / 7")
header(s, "Evaluation: CatBoost wins on years it never saw, with honest limits", "Song", dark=True)
box(s, 0.6, 1.65, 4.0, 2.6, fill=RGBColor(0x1E, 0x2D, 0x4F))
text(s, 0.9, 1.75, 3.5, 1.0, "0.630", size=54, bold=True, color=ORANGE)
text(s, 0.9, 2.75, 3.5, 1.5, ["test PR-AUC (95% CI 0.626–0.635)", "+0.055 vs baseline (CI 0.052–0.058)", "finds 88% of KSI people"], size=16, color=LIGHTTXT)
g = bar_chart(s, 4.9, 1.55, 7.8, 2.9, ["Logistic baseline", "Random forest", "Gradient boosting", "CatBoost"], [0.575, 0.604, 0.617, 0.630], "Test PR-AUC 2024–2025, scored once")
g.chart.chart_title.text_frame.paragraphs[0].runs[0].font.color.rgb = WHITE
g.chart.category_axis.tick_labels.font.color.rgb = LIGHTTXT
g.chart.plots[0].data_labels.font.color.rgb = WHITE
text(s, 0.6, 4.55, 12.1, 1.9, [[("Validation: ", {"bold": True, "color": ORANGE}), ("year split, grouped folds, test frozen and used once, bootstrap over whole accidents.", {"color": WHITE})],
                               [("Limits: ", {"bold": True, "color": ORANGE}), ("41% precision (ranks situations, cannot judge a person); no speed or alcohol in the data; weak for trucks and buses; slight drift 2024→2025.", {"color": WHITE})]], size=17)
takeaway(s, "the gain is real and the main limit comes from the data, not the model.", dark=True)
notes(s, "Song (45 s): We froze models and thresholds before touching the test years, then scored them once. CatBoost reaches 0.630, the baseline 0.575; the 95% interval of the gain is above zero, so the improvement is real. Test is close to training, 0.647, so no overfitting. Limits: precision is 41%, so it ranks situations but cannot judge one person; the data has no speed or alcohol; it is weaker for trucks and buses; and scores drop slightly in 2025.")

# 8 AI governance
s = prs.slides.add_slide(BLANK); bg(s, WHITE); section_tag(s, GROUP + " · 7 / 7")
header(s, "AI governance: every AI suggestion was checked by a person", "Fotsing")
for i, (n, l) in enumerate([("6", "prompts logged, short to constrained"), ("14", "AI mistakes caught and fixed"), ("20", "pull requests reviewed before merge")]):
    box(s, 0.6 + i * 4.1, 1.7, 3.8, 1.5)
    text(s, 0.85 + i * 4.1, 1.75, 3.4, 0.8, n, size=36, bold=True, color=ORANGE)
    text(s, 0.85 + i * 4.1, 2.55, 3.4, 0.6, l, size=16, color=GREY)
text(s, 0.6, 3.5, 12.1, 2.8, [[("Prompt engineering: ", {"bold": True, "color": NAVY}), ("vague prompts rewritten with schema, leakage rules and checks (PROMPT_LOG).", {})],
                             [("Error auditing: ", {"bold": True, "color": NAVY}), ("e.g. “0 always means missing” (A1), unfair model comparison (A12), “ordered boosting” claim (A11).", {})],
                             [("Statistical assumptions: ", {"bold": True, "color": NAVY}), ("people in one crash are not independent, so grouped folds and accident bootstrap; calibration checked.", {})],
                             [("Traceability and validation: ", {"bold": True, "color": NAVY}), ("Git history, tests, reviewed PRs, disclosure of every tool used.", {})]], size=17)
takeaway(s, "AI sped us up; people checked, fixed and own every result.")
notes(s, "Fotsing (35 s): AI tools helped us, but we controlled them. We logged six prompts showing how a vague prompt became a constrained one, and fourteen real AI mistakes with cause, fix and proof, like treating 0 as missing in every column, an unfair model comparison, or a wrong claim about ordered boosting. Statistical assumptions were checked: people in one crash are dependent, so we grouped folds and bootstrapped by accident. Every change went through a reviewed pull request, and every tool is disclosed.")

# 9 Live demo
s = prs.slides.add_slide(BLANK); bg(s, WHITE); section_tag(s, "LIVE DEMONSTRATION")
header(s, "Live demo: what the model says about real 2024–2025 accident victims", "Fotsing")
table(s, 0.6, 1.65, 12.1, [("Person (test years)", "Risk score", "Flagged?", "Real outcome", "Top factor raising the risk"),
                          ("Motorcyclist, 31, 80 km/h road, outside town", "0.654", "yes", "KSI", "motorcycle"),
                          ("Pedestrian, 22, 50 km/h road, in town", "0.419", "just below", "not KSI", "pedestrian"),
                          ("Cyclist, 32, 30 km/h road, in town", "0.344", "no", "KSI (missed)", "bicycle"),
                          ("Car driver, 50 km/h road, in town", "0.003", "no", "not KSI", "(all factors small)")],
      [4.6, 1.5, 1.6, 1.8, 2.6], size=16, hl_col=1)
text(s, 0.6, 4.0, 12.1, 2.3, [[("How to run: ", {"bold": True, "color": NAVY}), ("notebooks/06_demo.ipynb, final CatBoost with frozen settings, threshold 0.424.", {})],
                             [("Use case 1: ", {"bold": True, "color": NAVY}), ("a road authority checks which profile on which road is most at risk.", {})],
                             [("Use case 2: ", {"bold": True, "color": NAVY}), ("the risk map ranks situations, e.g. car hitting a tree on an 80 km/h road: 65% KSI.", {})],
                             [("Honest example: ", {"bold": True, "color": NAVY}), ("the cyclist in a 30 km/h street is missed: low-speed urban crashes are the model’s weak spot.", {})]], size=17)
takeaway(s, "each score comes with the factors that explain it.")
notes(s, "Fotsing (live, about 1 min): I open notebooks/06_demo.ipynb. It uses the final CatBoost with its frozen settings and threshold 0.424. People are picked at random, one per road-user type, without looking at the outcome. The motorcyclist on an 80 km/h road gets 0.654, flagged, and was really KSI. The car driver in town gets 0.003. The cyclist in a 30 km/h street is a missed case, which shows the model's weak spot. If the live run fails, this table shows the same output.")

# 10-13 Individual walkthroughs
people = [
    ("Sharan Raj JANAKIRAMAN", "M1 data + M3 baselines and AutoML",
     ["src/data/: load, clean, join, make_dataset", "src/evaluation/metrics.py", "src/models/: baseline, automl, automl_v2, error_analysis", "notebooks 01, 03, 03b"],
     ["Missing codes per column, one location per accident", "PR-AUC + F2 threshold chosen on training folds", "Grid search corrected to equal samples (v0.2)"],
     "Show A1: 0 = “no obstacle”, not missing; then v0.1 vs v0.2: forest 0.621 vs logistic 0.589.",
     "Sharan (3 min): I built the data pipeline in src/data: loading 28 files, cleaning year-specific codes, and joining into one row per person. Then the shared metrics, the baselines and both AutoML versions. Test scenario: I show that 0 in obs means no obstacle, and how equal samples changed the model ranking."),
    ("Xinyu ZHU", "M2 split, features, preprocessing",
     ["src/features/split.py, build_features.py", "src/features/preprocess.py, select.py", "notebooks 02, 02b", "tests/test_feature_selection.py"],
     ["Split by year + 5 folds grouped by accident", "Preprocessing and selection inside the Pipeline", "Leakage demo: 3 mistakes made on purpose"],
     "Show leakage case C: a row-level KFold puts 81% of validation people next to someone from the same crash (+0.0017).",
     "Xinyu (3 min): I built the split and the grouped folds, the features, the preprocessing pipeline and feature selection. Test scenario: I show the fold check that no accident is on both sides, and the leakage demo where a normal KFold looks better only because people from the same crash are split."),
    ("SONG Haoyu", "M4a ensembles, CatBoost, final test",
     ["src/models/ensembles.py, catboost_model.py", "src/evaluation/bootstrap.py, final_evaluation.py", "notebooks 04, 05, 05b", "tests/test_m4.py"],
     ["Nested stacking without validation labels", "Bootstrap over whole accidents", "Frozen plan: test scored once"],
     "Show that a changed plan is refused by the frozen-test guard, and the CatBoost gain interval +0.052 to +0.058.",
     "Song (3 min): I built the ensembles, the accident bootstrap, CatBoost and the frozen final evaluation. Test scenario: I show that the final evaluation refuses to run with a changed plan, so the test cannot be reused, and the paired bootstrap interval for CatBoost against the baseline."),
    ("FOTSING TANKOU DAN KATEL", "M4b CatBoost check, interpretation, demo",
     ["src/models/catboost_check.py, run_catboost_check.py", "src/evaluation/demo.py", "notebooks 05c, 06", "tests/test_catboost_check.py"],
     ["Independent CatBoost: 17 settings, 0.6471", "Importance measured on unseen accidents", "Risk map with 95% intervals"],
     "Run the demo for one person and read the top-3 SHAP factors; show the risk table row: car + tree at 80 km/h, 65%.",
     "Fotsing (3 min): I built an independent CatBoost that confirmed Song's score, the interpretation with permutation importance and SHAP on unseen accidents, the risk map and the demo. Test scenario: I run the demo for one person and explain the factors, then show the riskiest situations."),
]
for name, role, files, choices, scenario, note in people:
    s = prs.slides.add_slide(BLANK); bg(s, WHITE); section_tag(s, "INDIVIDUAL WALKTHROUGH · 3 MIN")
    header(s, f"{name}: {role}", None)
    card(s, 0.6, 1.65, 5.9, 3.0, "What I implemented", "\n".join(files))
    card(s, 6.8, 1.65, 5.9, 3.0, "Key technical choices", "\n".join(choices))
    box(s, 0.6, 4.9, 12.1, 1.35, fill=CARD)
    text(s, 0.9, 4.95, 11.5, 1.25, [[("Test scenario I will show: ", {"bold": True, "color": ORANGE}), (scenario, {"color": NAVY})]], size=17, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, note)

# 14 Q&A
s = prs.slides.add_slide(BLANK); bg(s, NAVY)
text(s, 0.8, 1.2, 11.5, 1.0, "Thank you. Questions?", size=44, bold=True, color=WHITE)
text(s, 0.8, 2.6, 11.5, 2.8, [[("Method: ", {"bold": True, "color": ORANGE}), ("year split, folds grouped by accident, test used once", {"color": WHITE})],
                             [("Result: ", {"bold": True, "color": ORANGE}), ("CatBoost 0.630 on unseen years, +0.055 over the baseline", {"color": WHITE})],
                             [("Use: ", {"bold": True, "color": ORANGE}), ("a ranked risk map for road authorities", {"color": WHITE})],
                             [("Code: ", {"bold": True, "color": ORANGE}), ("github.com/Sharankohli/road-accident-severity", {"color": WHITE})]], size=22)
notes(s, "Everyone: answer questions about your own module. Key concepts to be ready for: PR-AUC vs accuracy, data leakage and grouped CV, precision-recall trade-off and the F2 threshold, bias-variance, bootstrap confidence intervals, and behaviour under covariate shift (the 2025 drift).")
OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
