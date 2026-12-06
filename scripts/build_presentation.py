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


def header(slide, title, presenter, dark=False):
    text(slide, 0.6, 0.45, 10.6, 1.1, title, size=32, bold=True, color=WHITE if dark else NAVY, anchor=MSO_ANCHOR.TOP)
    if presenter:
        pill = box(slide, 11.35, 0.5, 1.45, 0.42, fill=ORANGE)
        text(slide, 11.35, 0.5, 1.45, 0.42, presenter, size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def takeaway(slide, msg, y=6.55, dark=False):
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


# 1 Title
s = prs.slides.add_slide(BLANK); bg(s, NAVY)
text(s, 0.8, 1.2, 11, 0.5, "ESILV A4 · Machine Learning · DIA - 1 · 2026–2027", size=16, bold=True, color=ORANGE)
text(s, 0.8, 1.9, 11.5, 1.6, "Road-Accident Severity Prediction", size=48, bold=True, color=WHITE)
text(s, 0.8, 3.3, 11, 1.2, "Which crash situations kill or seriously injure people in France, and how well can a model rank them?", size=24, color=LIGHTTXT)
text(s, 0.8, 5.4, 11.5, 0.9, ["Sharan Raj JANAKIRAMAN · Xinyu ZHU · SONG Haoyu · FOTSING TANKOU DAN KATEL"], size=18, color=WHITE)
notes(s, "Sharan: Good morning. We are Sharan, Xinyu, Song and Fotsing. Our project uses French police data on road accidents to find which crash situations are the most dangerous, so that road-safety authorities know where to act first.")

# 2 Problem in one picture
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
header(s, "Our goal: show road authorities where crashes are deadliest", "Sharan")
steps = [("Police records", "Every injury accident in France, 2019–2025"),
         ("Clean the data", "One row per person involved in a crash"),
         ("Train a model", "Learns which situations are severe"),
         ("Risk map", "Ranked list of dangerous situations")]
for i, (t, b) in enumerate(steps):
    x = 0.6 + i * 3.15
    box(s, x, 2.0, 2.75, 2.2, fill=CARD if i < 3 else ORANGE)
    col = WHITE if i == 3 else NAVY
    text(s, x + 0.25, 2.25, 2.25, 0.6, t, size=22, bold=True, color=col)
    text(s, x + 0.25, 2.95, 2.25, 1.1, b, size=16, color=WHITE if i == 3 else GREY)
    if i < 3:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.8), Inches(2.9), Inches(0.3), Inches(0.4))
        a.fill.solid(); a.fill.fore_color.rgb = NAVY; a.line.fill.background()
text(s, 0.6, 4.6, 12, 1.4, [[("Who uses it: ", {"bold": True, "color": NAVY}), ("ONISR (national road-safety observatory), departments that manage rural roads, city councils.", {})],
                            [("What we predict: ", {"bold": True, "color": NAVY}), ("for each person in an accident, are they killed or seriously injured (KSI)?", {})]], size=18)
takeaway(s, "the model helps decide where prevention money saves the most lives.")
notes(s, "Sharan: Road authorities have limited budgets. They must choose which roads and situations to treat first. We take every police-recorded injury accident, clean it into one row per person, train a model to recognise severe situations, and turn it into a ranked risk map. KSI means killed within 30 days or in hospital for more than 24 hours. It is offline planning, not real-time prediction.")

# 3 Data
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
header(s, "The data: 871,115 people from 382,721 accidents", "Sharan")
for i, (n, l) in enumerate([("871,115", "people involved"), ("7 years", "2019 to 2025, 28 files"), ("18%", "killed or seriously injured")]):
    box(s, 0.6, 1.75 + i * 1.5, 3.6, 1.3)
    text(s, 0.85, 1.85 + i * 1.5, 3.2, 0.7, n, size=34, bold=True, color=ORANGE if i == 2 else NAVY)
    text(s, 0.85, 2.55 + i * 1.5, 3.2, 0.4, l, size=16, color=GREY)
bar_chart(s, 4.6, 1.6, 8.1, 4.7, ["Night, no street lights", "Age 75+", "Motorcyclist", "80 km/h road", "No safety equipment", "Hit a tree"],
          [0.29, 0.33, 0.36, 0.39, 0.39, 0.56], "Share killed or seriously injured (average: 18%)", fmt='0%', maxv=0.7)
takeaway(s, "only 18% are severe, so accuracy is useless: saying “not severe” every time is already 82% right.")
notes(s, "Sharan: The data is the official open data of ONISR. Cleaning was the hard part: codes changed between years, zero did not always mean missing, and since 2023 some accidents have several location rows. The chart shows the raw severe rate by situation: hitting a tree, 80 km/h roads, motorcyclists and older people stand out. Because only 18% are severe, we cannot use accuracy.")

# 4 How we test fairly
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
header(s, "How we test fairly: the model is always scored on crashes it never saw", "Xinyu")
box(s, 0.6, 1.75, 8.1, 0.9, fill=NAVY)
text(s, 0.85, 1.75, 7.6, 0.9, "Train: 2019 to 2023  (619,552 people)", size=20, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
box(s, 8.9, 1.75, 3.8, 0.9, fill=ORANGE)
text(s, 9.1, 1.75, 3.4, 0.9, "Test: 2024–2025, used once", size=20, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
card(s, 0.6, 3.0, 3.9, 3.2, "Grouped by accident", "People in the same crash share the same road and speed. They always stay together, so the model cannot recognise a crash it trained on.", num=1)
card(s, 4.7, 3.0, 3.9, 3.2, "PR-AUC, not accuracy", "Measures how well the model puts severe cases at the top of its list. Random guessing scores 0.18.", num=2)
card(s, 8.8, 3.0, 3.9, 3.2, "Confidence intervals", "We resample whole accidents 1,000 times to see how much the score could vary.", num=3)
takeaway(s, "train on the past, test once on the future, never mix people from the same crash.")
notes(s, "Xinyu: To trust our scores, we split by year: we learn on 2019 to 2023 and test only once on 2024 and 2025, like real use. Inside the training years we use 5 folds grouped by accident, because 82% of accidents involve two or more people who share the same circumstances. Our main score is PR-AUC: it rewards putting severe cases first. A random model gets 0.18.")

# 5 Features and leakage
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
header(s, "Preparing the data inside each fold stops information leaking", "Xinyu")
flow = ["41 circumstances", "Fill gaps + encode", "394 columns", "Model"]
for i, t in enumerate(flow):
    x = 0.6 + i * 3.15
    box(s, x, 1.8, 2.7, 0.9, fill=NAVY if i < 3 else ORANGE)
    text(s, x, 1.8, 2.7, 0.9, t, size=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    if i < 3:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.75), Inches(2.05), Inches(0.35), Inches(0.4))
        a.fill.solid(); a.fill.fore_color.rgb = GREY; a.line.fill.background()
text(s, 0.6, 2.9, 12, 0.5, "All these steps are re-learned on the training part of every fold, never on the validation part.", size=16, color=GREY)
card(s, 0.6, 3.6, 5.9, 2.7, "Feature selection", "L1 regularisation keeps about 250 of the 394 columns and loses only 0.0004 PR-AUC. We kept all columns because the gain in speed was small.")
card(s, 6.8, 3.6, 5.9, 2.7, "Leakage test: we made 3 mistakes on purpose", "Each wrong version scored slightly better than it should. The biggest effect: splitting people of the same crash (+0.0017).")
takeaway(s, "small differences, but a score with leakage cannot be trusted to choose a model.")
notes(s, "Xinyu: The 41 circumstances become 394 columns after filling missing values and one-hot encoding. Everything is inside a scikit-learn Pipeline, so it is fitted on the training fold only. We also tried feature selection: L1 keeps 250 columns for almost no loss. Finally we ran three classic mistakes on purpose: fitting preprocessing on all data, selecting features with validation labels, and a normal KFold. The wrong versions look slightly better, which is exactly why they are dangerous.")

# 6 Baselines
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
header(s, "First benchmark: a simple model already doubles an expert rule", "Sharan")
bar_chart(s, 0.6, 1.6, 7.6, 4.6, ["Always “not severe”", "Expert rule", "Logistic regression"], [0.180, 0.251, 0.589], "PR-AUC on training years (higher is better)")
card(s, 8.6, 1.7, 4.1, 2.1, "Expert rule", "Severe if pedestrian, motorcyclist or road at 80 km/h or more. No machine learning.")
card(s, 8.6, 4.0, 4.1, 2.2, "Logistic regression", "Our baseline: finds 87% of severe cases at the chosen threshold.")
takeaway(s, "every advanced model must beat 0.589 to be worth it.")
notes(s, "Sharan: Before any advanced model, we built baselines. Always saying not severe scores 0.18. An expert rule, the kind of rule a road-safety expert could write, scores 0.25. A logistic regression scores 0.589, more than double. That is the bar every other model has to beat.")

# 7 Grid search and overfitting
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
header(s, "Grid search: a tree with no limits memorises instead of learning", "Sharan")
pic(s, FIG / "m3_tree_bias_variance.png", 0.6, 1.6, w=8.3)
text(s, 9.2, 1.8, 3.5, 4.4, [[("Left: ", {"bold": True, "color": NAVY}), ("one person per leaf. Deeper trees score 1.0 on training data but only 0.30 on new data.", {})],
                            [("Right: ", {"bold": True, "color": NAVY}), ("at least 100 people per leaf. Both lines stay close: the tree generalises.", {})],
                            [("We tuned 5 models ", {"bold": True, "color": NAVY}), ("with GridSearchCV, PR-AUC and grouped folds.", {})]], size=17)
takeaway(s, "we choose models by their score on unseen folds, never on training data.")
notes(s, "Sharan: For LAB 6 we tuned logistic regression, a decision tree, a random forest, kNN and an SVM with grid search. The tree shows the bias-variance trade-off: with no limits it scores 1.0 on training folds but 0.30 on new folds, that is overfitting. Forcing at least 100 people per leaf keeps both scores close.")

# 8 Mistake caught
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
header(s, "A mistake we caught: the first comparison was not fair", "Sharan")
card(s, 0.6, 1.7, 5.9, 2.3, "Before (v0.1)", "Each model tuned on a different amount of data: 100k, 30k, 20k or 10k people. Logistic regression looked best.")
card(s, 6.8, 1.7, 5.9, 2.3, "After (v0.2)", "Same people for every model, wider grids, retrained on all training years. Random forest is better.")
for i, (n, l) in enumerate([("0.589", "logistic regression"), ("0.621", "random forest (v0.2)")]):
    box(s, 0.6 + i * 6.2, 4.35, 5.9, 1.6, fill=NAVY if i == 0 else ORANGE)
    text(s, 0.9 + i * 6.2, 4.4, 2.4, 1.5, n, size=36, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 3.2 + i * 6.2, 4.4, 3.2, 1.5, l, size=18, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
takeaway(s, "compare models only on the same data; we logged this in our AI audit (A12).")
notes(s, "Sharan: Our first grid search was too slow, so the quick fix gave each model a different sample size. That made logistic regression look best. When we retrained on all the data, the forest overtook it. So we redid the search fairly: same people for every model. On all training years the forest reaches 0.621 against 0.589. Flexible models need more data; linear ones do not.")

# 9 Ensembles and CatBoost
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
header(s, "Ensembles and CatBoost: combining models gives the best scores", "Song")
bar_chart(s, 0.6, 1.6, 7.6, 4.7, ["Logistic regression", "Random forest", "Voting / stacking", "Gradient boosting", "CatBoost"], [0.589, 0.614, 0.625, 0.630, 0.647], "PR-AUC on training years (unseen folds)")
card(s, 8.6, 1.7, 4.1, 2.2, "Ensembles", "Bagging, voting and stacking combine several models. Stacking learns how to mix them.")
card(s, 8.6, 4.1, 4.1, 2.2, "Why CatBoost", "Most of our inputs are categories. CatBoost encodes them without using a row’s own answer.")
takeaway(s, "CatBoost is our best model; two of us built it separately and got the same score.")
notes(s, "Song: We built bagging, gradient boosting, soft voting and stacking. Stacking is nested so the final model never sees validation labels. CatBoost is our algorithm from outside the course, from Prokhorenkova et al., NeurIPS 2018. It handles categories with ordered target statistics, so a row's own label is never used to encode it. Fotsing built a second version independently: 0.6471 against my 0.6469, so the result is solid. One limit: our runs use Plain boosting, not ordered boosting.")

# 10 Final test
s = prs.slides.add_slide(BLANK); bg(s, NAVY)
header(s, "Final test on 2024–2025: CatBoost wins on years it never saw", "Song", dark=True)
box(s, 0.6, 1.7, 4.2, 4.5, fill=RGBColor(0x1E, 0x2D, 0x4F))
text(s, 0.9, 1.9, 3.7, 1.2, "0.630", size=60, bold=True, color=ORANGE)
text(s, 0.9, 3.05, 3.7, 3.0, ["test PR-AUC for CatBoost (95% interval 0.626 to 0.635)", "+0.055 over the baseline, clearly above zero", "Finds 88% of severe cases"], size=17, color=LIGHTTXT)
g = bar_chart(s, 5.2, 1.6, 7.5, 4.7, ["Logistic baseline", "Random forest", "Gradient boosting", "CatBoost"], [0.575, 0.604, 0.617, 0.630], "Test PR-AUC, 2024–2025, scored once")
ch = g.chart
ch.chart_title.text_frame.paragraphs[0].runs[0].font.color.rgb = WHITE
ch.category_axis.tick_labels.font.color.rgb = LIGHTTXT
ch.plots[0].data_labels.font.color.rgb = WHITE
takeaway(s, "the test score (0.630) is close to training (0.647): no overfitting.", dark=True)
notes(s, "Song: Before looking at the test years we froze the models and thresholds in a plan file. Then each model was scored once on 2024 and 2025. CatBoost reaches 0.630 against 0.575 for the baseline. The gain is 0.055 and its 95% interval, 0.052 to 0.058, is well above zero, so it is real. It finds 88% of severe cases. Scores are slightly lower in 2025 than 2024, a small drift.")

# 11 What drives risk
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
header(s, "What makes a crash severe: unprotected users on fast roads", "Fotsing")
card(s, 0.6, 1.7, 3.9, 3.0, "Who you are", "Motorcyclists, pedestrians and cyclists are most at risk. Bus, truck and van occupants are protected.", num=1)
card(s, 4.7, 1.7, 3.9, 3.0, "Where it happens", "Higher speed limits and trees by the road raise the risk most.", num=2)
card(s, 8.8, 1.7, 3.9, 3.0, "Read with care", "“Helmet” means two-wheeler. Night adds little once the road is known.", num=3)
box(s, 0.6, 4.95, 12.1, 1.35, fill=CARD)
text(s, 0.9, 5.05, 11.5, 1.15, [[("Where the model fails: ", {"bold": True, "color": NAVY}), ("trucks, vans and buses. Their severity depends on speed and impact force, which the police data does not record.", {})]], size=17, anchor=MSO_ANCHOR.MIDDLE)
takeaway(s, "these are associations, not proven causes.")
notes(s, "Fotsing: We measured which inputs matter with permutation importance and SHAP, on accidents the model never saw. Both agree: the type of road user, safety equipment, department and age come first. Safety equipment mostly tells who the person is, so it is not a cause. The model is weakest for trucks, vans and buses, because their severity depends on speed and crash energy, which are not in the data.")

# 12 Risk map table
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
header(s, "The risk map: on 80 km/h roads, two in three are badly hurt", "Fotsing")
rows = [("Road user", "Speed limit", "Obstacle hit", "People", "Killed or seriously injured"),
        ("Pedestrian", "90–110 km/h", "none", "565", "81%"),
        ("Motorcycle", "80 km/h", "obstacle", "2,375", "78%"),
        ("Pedestrian", "80 km/h", "none", "892", "76%"),
        ("Motorcycle", "80 km/h", "none", "7,933", "68%"),
        ("Bicycle", "80 km/h", "none", "2,519", "67%"),
        ("Car", "80 km/h", "tree", "4,502", "65%")]
tbl = s.shapes.add_table(len(rows), 5, Inches(0.6), Inches(1.7), Inches(12.1), Inches(4.3)).table
widths = [2.6, 2.3, 2.3, 1.7, 3.2]
for j, wd in enumerate(widths):
    tbl.columns[j].width = Inches(wd)
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        c = tbl.cell(i, j)
        c.fill.solid()
        c.fill.fore_color.rgb = NAVY if i == 0 else (CARD if i % 2 else WHITE)
        tf = c.text_frame
        tf.text = v
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT if j >= 3 else PP_ALIGN.LEFT
        f = p.runs[0].font
        f.name = FONT; f.size = Pt(17 if i else 16); f.bold = (i == 0 or j == 4)
        f.color.rgb = WHITE if i == 0 else (ORANGE if j == 4 else NAVY)
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
text(s, 0.6, 6.05, 12.1, 0.4, "Training years 2019–2023, situations with at least 300 people. Average for everyone: 18%.", size=14, color=GREY)
takeaway(s, "the average is 18%; these situations are almost four times worse.")
notes(s, "Fotsing: Here are the deadliest situations, combining road user, speed limit and obstacle. On 80 km/h rural roads, about two out of three people involved are killed or seriously injured, almost four times the average. A car hitting a tree is severe in 65% of cases. The model's predicted rates match the real ones for 9 of the 10 riskiest situations.")

# 13 Recommendations
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
header(s, "Five places where road authorities should look first", "Fotsing")
recs = [("Trees and obstacles on 80 km/h roads", "65% severe when a car hits a tree, 26% with no obstacle"),
        ("Motorcyclists on rural roads", "68% severe at 80 km/h, 27% at 50 km/h"),
        ("Separate pedestrians and cyclists from fast traffic", "76–81% severe for pedestrians on 80–110 km/h roads"),
        ("Pedestrians in towns, because of volume", "about 9,900 severe cases on 50 km/h roads in five years"),
        ("Rank situations, don’t blame places or people", "scores mix real risk with recording differences")]
for i, (t, b) in enumerate(recs):
    y = 1.65 + i * 0.95
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.6), Inches(y + 0.08), Inches(0.6), Inches(0.6))
    c.fill.solid(); c.fill.fore_color.rgb = ORANGE; c.line.fill.background()
    text(s, 0.6, y + 0.08, 0.6, 0.6, str(i + 1), size=20, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 1.45, y, 11.2, 0.85, [[(t, {"bold": True, "color": NAVY, "size": 20})], [(b, {"size": 16})]], size=16)
takeaway(s, "each one is a place to look first, to be checked locally before any road work.")
notes(s, "Fotsing: From the risk map we give five recommendations. First, roadside trees and obstacles on 80 km/h roads. Second, motorcyclists on rural roads. Third, separate pedestrians and cyclists from fast traffic. Fourth, in towns, pedestrians matter because there are so many of them. Fifth, use the model to rank situations, not to blame a department or a person.")

# 14 Limits
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
header(s, "Honest limits: it ranks situations, it cannot judge one person", "Song")
lims = [("41% precision", "Good for setting priorities, not for predicting one person’s outcome."),
        ("Missing information", "No real speed, alcohol or impact force in the data."),
        ("Scores are not %", "Class weights push scores up: read them against the threshold."),
        ("Small drift", "Slightly lower in 2025 than 2024: retrain on new years.")]
for i, (t, b) in enumerate(lims):
    x = 0.6 + (i % 2) * 6.2
    y = 1.7 + (i // 2) * 2.35
    card(s, x, y, 5.9, 2.1, t, b)
takeaway(s, "the main limit comes from the data, not from the model.")
notes(s, "Song: Our model has limits. With 41% precision it is a tool to set priorities, not to judge an individual. The data does not record the speed actually driven, alcohol or impact force, so several different models all stop at the same level. Scores from weighted models are not real probabilities. And there is a small drift between 2024 and 2025, so the model should be retrained on new years.")

# 15 Conclusion
s = prs.slides.add_slide(BLANK); bg(s, NAVY)
text(s, 0.8, 0.9, 11, 0.5, "Conclusion", size=16, bold=True, color=ORANGE)
text(s, 0.8, 1.4, 11.5, 1.0, "A careful method, a real gain, a clear use", size=40, bold=True, color=WHITE)
pts = [("Method: ", "split by year, folds grouped by accident, test used only once"),
       ("Result: ", "CatBoost 0.630 on unseen years, +0.055 over the baseline"),
       ("Use: ", "a ranked risk map for road authorities, with 5 recommendations"),
       ("Code and report: ", "github.com/Sharankohli/road-accident-severity")]
text(s, 0.8, 2.8, 11.5, 2.8, [[(a, {"bold": True, "color": ORANGE}), (b, {"color": WHITE})] for a, b in pts], size=22)
text(s, 0.8, 6.2, 11, 0.6, "Thank you. Questions?", size=26, bold=True, color=WHITE)
notes(s, "Sharan: To conclude: our method is careful, our gain is real and measured with confidence intervals, and the result is useful for road authorities. Thank you, we are happy to take your questions. Each of us can explain our own part of the code.")

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
