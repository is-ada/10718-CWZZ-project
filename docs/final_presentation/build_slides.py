"""Final presentation deck (10-718, Dec 1): CWZZ_final_presentation.pptx, ready to import into Google Slides.

    python docs/final_presentation/charts.py          # figures/ (needs matplotlib, pandas)
    python docs/final_presentation/build_slides.py    # needs python-pptx

Styled after the team's 3-minute pitch deck (docs/CWZZ 3 min pitch.pptx): white title page with the plane-cloud
motif, near-black titles, blue 1F5FD1 labels, white cards with a light border and soft shadow, light-blue panels.
Arial only and no theme-dependent colors, so Google Slides (open the .pptx from Drive) shows it as built.
Speaker notes carry the talk track and timing (about 9 minutes).
Sources for every number: docs/ml_revision/part1-3.tex, results/ml_v2/{frames_booking.csv, compliance_booking.csv,
pilot/results.json, pilot/label_pool.json, temporal/summary.json}.
"""
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "CWZZ_final_presentation.pptx"

NAVY, INK, MUTED, LINE = "181818", "373737", "696969", "DDE2E8"   # pitch deck: titles, body, muted, borders
ACCENT = "1F5FD1"                                                   # pitch deck blue: labels, numbers, bullets
BLUE, BLUE_LIGHT, BLUE_TINT = "2A78D6", "86B6EF", "E6EFFF"          # data series (charts); pitch light-blue panel
ORANGE, ORANGE_TINT = "EB6834", "FDEEE7"
GREEN, GREEN_TINT = "17784A", "E2F3E9"
GRAY_TINT, WHITE, STRIPE = "FFFFFF", "FFFFFF", "F5F7FA"             # cards are white, as in the pitch
FONT = "Arial"
W, H = 13.333, 7.5
TOTAL = 12

prs = Presentation()
prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)  # exact 16:9 widescreen (13.333" x 7.5")
BLANK = prs.slide_layouts[6]


# --- helpers -------------------------------------------------------------------------------------------

def rgb(h):
    return RGBColor.from_string(h)


def lines(text_, width, size):
    """Rough line count of Arial text in a box ``width`` inches wide (average glyph ~0.5 em)."""
    per_line = max(1, int(width * 72 / (size * 0.52)))
    words, n, cur = text_.split(), 1, 0
    for w_ in words:
        if cur and cur + 1 + len(w_) > per_line:
            n, cur = n + 1, len(w_)
        else:
            cur += (1 if cur else 0) + len(w_)
    return n


def height(size, n, after=0):
    """Height in inches of ``n`` lines at ``size`` pt (1.2 line spacing) plus ``after`` pt."""
    return (n * size * 1.2 + after) / 72


def R(text, **kw):
    """One run: R("text", bold=True, color=BLUE, size=14, italic=True)."""
    return (text, kw)


def P(*runs, bullet=False, **kw):
    """One paragraph of runs (str or R(...)); kw: size, color, bold, after (pt), before (pt), align, line."""
    return {"runs": [r if isinstance(r, tuple) else (r, {}) for r in runs], "bullet": bullet, **kw}


def _bullet(p, color):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(Inches(0.24))))
    pPr.set("indent", str(-Emu(Inches(0.24))))
    clr = etree.SubElement(pPr, qn("a:buClr"))
    etree.SubElement(clr, qn("a:srgbClr"), val=color)
    etree.SubElement(pPr, qn("a:buFont"), typeface=FONT)
    etree.SubElement(pPr, qn("a:buChar"), char="•")


def fill_tf(tf, paras, size=16, color=INK, bold=False, align="l", anchor="t", after=6, margin=0.0,
            bullet_color=ACCENT):
    tf.word_wrap = True
    m = Inches(margin) if not isinstance(margin, tuple) else None
    if m is not None:
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = m
    else:
        tf.margin_left, tf.margin_top, tf.margin_right, tf.margin_bottom = (Inches(v) for v in margin)
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    paras = [paras] if isinstance(paras, (str, dict)) else paras
    for i, para in enumerate(paras):
        para = P(para) if isinstance(para, str) else para
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[para.get("align", align)]
        p.space_after = Pt(para.get("after", after) if i < len(paras) - 1 else 0)
        if para.get("before"):
            p.space_before = Pt(para["before"])
        if para.get("line"):
            p.line_spacing = para["line"]
        if para["bullet"]:
            _bullet(p, bullet_color)
        for text, kw in para["runs"]:
            r = p.add_run()
            r.text = text
            f = r.font
            f.name = FONT
            f.size = Pt(kw.get("size", para.get("size", size)))
            f.bold = kw.get("bold", para.get("bold", bold))
            f.italic = kw.get("italic", False)
            f.color.rgb = rgb(kw.get("color", para.get("color", color)))
    return tf


def text(slide, x, y, w, h, paras, name=None, **kw):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    fill_tf(tb.text_frame, paras, **kw)
    return tb


def shape(slide, kind, x, y, w, h, fill=None, line=None, line_w=1.0, dash=False, radius=0.08, name=None):
    s = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    style = s._element.find(qn("p:style"))
    if style is not None:  # no theme-driven shadow or colors
        s._element.remove(style)
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(line_w)
        if dash:
            ln = s.line._get_or_add_ln()
            etree.SubElement(ln, qn("a:prstDash"), val="dash")
    else:
        s.line.fill.background()
    if kind == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if name:
        s.name = name
    return s


def soft_shadow(s):
    """The pitch deck's soft drop shadow (Google Slides keeps it)."""
    eff = etree.SubElement(s._element.spPr, qn("a:effectLst"))
    sh = etree.SubElement(eff, qn("a:outerShdw"), blurRad="30000", dist="17250", dir="5400000", rotWithShape="0")
    clr = etree.SubElement(sh, qn("a:srgbClr"), val="000000")
    etree.SubElement(clr, qn("a:alpha"), val="30000")


def card(slide, x, y, w, h, paras, fill=GRAY_TINT, line=None, pad=0.2, name=None, **kw):
    s = shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill=fill, line=line or (LINE if fill == WHITE else fill),
              line_w=0.9, radius=min(0.12, 0.12 / max(h, 0.1)), name=name)
    soft_shadow(s)
    fill_tf(s.text_frame, paras, margin=(pad, pad * 0.9, pad, pad * 0.9), **kw)
    return s


def pill(slide, x, y, w, h, label, fill, color, size=12, bold=True, line=None, align="c"):
    s = shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill=fill, line=line, radius=0.5)
    fill_tf(s.text_frame, P(label), size=size, color=color, bold=bold, align=align, anchor="m",
            margin=(0.08, 0.0, 0.08, 0.0))
    return s


def circle(slide, x, y, d, label, fill=BLUE_TINT, color=ACCENT, size=14):
    s = shape(slide, MSO_SHAPE.OVAL, x, y, d, d, fill=fill)
    soft_shadow(s)
    fill_tf(s.text_frame, P(label), size=size, color=color, bold=True, align="c", anchor="m", margin=0.0)
    return s


def line(slide, x1, y1, x2, y2, color=LINE, width=1.5):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    st = c._element.find(qn("p:style"))
    if st is not None:  # the theme's effect style would add a drop shadow
        c._element.remove(st)
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    return c


def image(slide, path, x, y, w=None, h=None, border=None):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if border:
        pic.line.color.rgb = rgb(border)
        pic.line.width = Pt(0.75)
    return pic


def content_slide(n, title, subtitle, notes):
    """Pitch-deck frame: a short Title Case title, an optional gray subtitle, and the page number."""
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(WHITE)
    text(s, 0.6, 0.45, 12.1, 0.65, P(title), size=30, bold=True, color=NAVY, name="Title")
    if subtitle:
        text(s, 0.6, 1.12, 12.1, 0.4, P(subtitle), size=16, color=MUTED, name="Subtitle")
    text(s, 11.73, 7.02, 1.0, 0.25, P(f"{n} / {TOTAL}"), size=10, color=MUTED, align="r")
    s.notes_slide.notes_text_frame.text = notes
    return s


def flight_row(slide, x, y, w, code, times, on_time, label=None, h=0.62, size=13):
    """A flight option as in the pilot form; ``label`` adds the green reliability label."""
    hh = h + (0.44 if label else 0)
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, hh, fill=WHITE, line=LINE, radius=0.12)
    text(slide, x + 0.16, y + 0.1, w - 0.32, 0.3, P(R(code, bold=True), R("   " + times)), size=size, color=INK)
    text(slide, x + 0.16, y + 0.36, w - 0.32, 0.25, P(f"On time {on_time} of the time"), size=size - 2, color=MUTED)
    if label:
        pill(slide, x + 0.16, y + 0.64, min(w - 0.32, 3.4), 0.28, label, GREEN_TINT, GREEN, size=size - 3)
    return hh


# --- 1. title ------------------------------------------------------------------------------------------

s = prs.slides.add_slide(BLANK)
s.background.fill.solid()
s.background.fill.fore_color.rgb = rgb(WHITE)
s.notes_slide.notes_text_frame.text = (
    "(0:15) Hi, we are team CWZZ. Our project helps travelers pick the flight least likely to cost them time: "
    "when you book, we mark the most reliable of the nonstop flights you are choosing between, and on the day "
    "you fly, we estimate how late your flight will arrive.")
text(s, 0.99, 1.85, 11.35, 1.45, [P("Weather-Aware Flight Delay", after=0), P("Prediction")], size=40, color=NAVY,
     align="c", anchor="m")
text(s, 4.3, 4.05, 4.73, 0.41, P("Team CWZZ"), size=18, color=MUTED, align="c")
text(s, 2.0, 4.48, 9.33, 0.37, P("Ada Chen · Frank Wu · Oliver Zhang · Tianjie Zhang"), size=16, color=MUTED, align="c")
dash = line(s, 5.23, 5.55, 8.1, 5.55, color=LINE, width=1.5)
etree.SubElement(dash.line._get_or_add_ln(), qn("a:prstDash"), val="dash")
for cx, glyph in [(4.75, "✈"), (8.1, "☁")]:
    c = shape(s, MSO_SHAPE.OVAL, cx, 5.31, 0.48, 0.48, fill=WHITE)
    soft_shadow(c)
    fill_tf(c.text_frame, P(glyph), size=18, bold=True, color=ACCENT, align="c", anchor="m", margin=0.0)
text(s, 2.0, 6.3, 9.33, 0.35, P("10-718 Final Project Presentation · December 1, 2026"), size=13, color=MUTED, align="c")


# --- 2. problem and users -------------------------------------------------------------------------------

s = content_slide(2, "Problem & Users", "Help travelers pick flights less likely to be delayed, and know how late theirs will be",
    "(1:00) Our users are travelers booking a domestic nonstop flight to or from one of 30 large US hubs, about "
    "1.5 million such choices in 2025. When they book, about 30 days ahead, they choose among nonstop flights on "
    "the same route, date and time of day. We put a label on the one least likely to be disrupted; the traveler "
    "still decides. On the travel day, two hours before departure, we estimate how late the flight will arrive. "
    "Each decision has its own task metric. For booking it is regret: how many more minutes late your flight was "
    "than the best flight you could have booked; a cancellation counts as 420 minutes, about seven hours. For "
    "the travel day it is how far our estimate was from the actual delay. Success means fewer minutes lost per "
    "trip.")
rows = [("Who", "Travelers booking a nonstop flight at 30 large US hubs"),
        ("At booking, 30 days ahead", "We label the most reliable flight among the options"),
        ("On the travel day, 2 hours before", "We estimate how late the flight will arrive")]
for i, (lead, body) in enumerate(rows):
    card(s, 0.6, 1.85 + i * 1.62, 6.4, 1.3, [P(R(lead, bold=True, color=NAVY), after=4), P(body)], size=17,
         fill=WHITE, pad=0.28, anchor="m")
card(s, 7.4, 1.85, 5.33, 4.54, [], fill=BLUE_TINT)
text(s, 7.7, 2.05, 4.8, 0.3, P("Task metrics"), size=14, bold=True, color=ACCENT)
text(s, 7.7, 2.35, 4.8, 0.4, P("Booking: regret"), size=20, bold=True, color=NAVY)
text(s, 7.7, 2.77, 4.8, 0.3, P("Extra minutes late vs. the best flight you could book"), size=14, color=INK)
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 7.7, 3.2, 4.73, 0.45, fill=WHITE, line=ORANGE, line_w=1.5, radius=0.2)
text(s, 7.88, 3.28, 4.4, 0.3, P(R("You booked  ", bold=True), R("arrives 50 min late")), size=14)
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 7.7, 3.75, 4.73, 0.45, fill=WHITE, line=LINE, radius=0.2)
text(s, 7.88, 3.83, 4.4, 0.3, P(R("Best option  ", bold=True), R("arrives 10 min late")), size=14)
text(s, 7.7, 4.3, 4.8, 0.35, P(R("Regret = ", bold=True), R("40 min", bold=True, color=ORANGE)), size=16)
line(s, 7.7, 4.92, 12.43, 4.92, color="C9D7F2", width=1.0)
text(s, 7.7, 5.1, 4.8, 0.4, P("Travel day: estimate error"), size=20, bold=True, color=NAVY)
text(s, 7.7, 5.52, 4.8, 0.3, P("How far our estimate is from the actual delay"), size=14, color=INK)
text(s, 7.7, 5.88, 4.8, 0.35, P(R("We say 30 min late, it is 45  →  "), R("error = 15 min", bold=True, color=ORANGE)),
     size=14)


# --- 3. what we built ------------------------------------------------------------------------------------

s = content_slide(3, "What We Built", "Two LightGBM models, each picked from ~40 setups and compared with 5–6 baselines",
    "(0:50) We built two LightGBM models. For booking, the model uses what is known a month ahead: the "
    "schedule, how reliable each flight, route and airport has been, using only published outcomes, and how "
    "busy the airports will be. It predicts the chance that a flight is cancelled, diverted or at least an "
    "hour late; the flight with the lowest chance gets the label. For the travel day, the same inputs plus "
    "the weather at both airports two hours before departure feed a LightGBM model that predicts each delay "
    "range and reports the median. Each is scored by its task metric; for booking that assumes the traveler "
    "books our pick, which the field trial tests. We compared about 40 model setups per decision, including "
    "logistic regression, random forests and neural networks, with five or six simple baselines.")
cols = [(2.55, 3.35, "1  Inputs", BLUE_TINT, ACCENT), (6.45, 3.0, "2  Model", GREEN_TINT, GREEN),
        (10.0, 2.73, "3  Output", ORANGE_TINT, "C2521F")]
for x, w, label, fill, color in cols:
    pill(s, x + (w - 2.0) / 2, 1.9, 2.0, 0.36, label, fill, color, size=12)
models = [("Booking", "30 days ahead",
           ["Schedule", "Reliability history", "Airport congestion"],
           "LightGBM classifier", "Chance of a cancellation, diversion or 60+ min delay",
           ("Label on the", "lowest-risk flight")),
          ("Travel day", "2 hours before",
           ["Everything above", "+ weather at both airports"],
           "LightGBM", "Chance of each delay range; reports the median", "Estimated minutes late")]
for i, (name, when, inputs, model, detail, output) in enumerate(models):
    y = 2.5 + i * 1.6
    text(s, 0.6, y, 1.85, 1.35, [P(name, size=17, bold=True, color=NAVY, after=2), P(when, size=13, color=MUTED)],
         anchor="m")
    card(s, 2.55, y, 3.35, 1.35, [P(t) for t in inputs], size=15, fill=WHITE, pad=0.2, anchor="m", after=3)
    card(s, 6.45, y, 3.0, 1.35, [P(model, bold=True, color=NAVY, after=4), P(detail, size=13, color=MUTED)],
         size=15, fill=WHITE, pad=0.2, anchor="m")
    out = P(output) if isinstance(output, str) else [P(output[0], after=0), P(output[1])]
    card(s, 10.0, y, 2.73, 1.35, out, size=15, bold=True, color=NAVY, fill=WHITE, pad=0.2, anchor="m")
    for ax in (5.98, 9.53):
        shape(s, MSO_SHAPE.CHEVRON, ax, y + 0.45, 0.38, 0.45, fill=BLUE_LIGHT)
card(s, 0.6, 5.9, 12.13, 0.7, P(R("Model metric = task metric ", bold=True, color=NAVY),
                                R("(for booking, this assumes travelers book our pick)")), size=16, fill=BLUE_TINT,
     pad=0.25, anchor="m")


# --- 4. booking results ---------------------------------------------------------------------------------

s = content_slide(4, "Results: Booking", "Our pick has the least avoidable delay in every test year",
    "(0:45) For booking, in every test year our pick had the least avoidable delay: about 14 to 15 minutes per "
    "trip, against 15 to 17 for logistic regression, the best baseline, and for picking the flight with the "
    "highest on-time rate, which is what travelers can do today. That saves 0.8 to 1.4 minutes per trip against "
    "the on-time rate. Why only about a minute? In 78 percent of 2025 trips no flight on offer was cancelled or an "
    "hour late, and in about half the trips our pick is the same flight as the on-time pick; where they differ, "
    "ours saves about 3 minutes. (If asked: against a random pick, ours removes 12 to 16 percent of the avoidable "
    "delay; the on-time rate 7 to 8.)")
image(s, FIG / "booking_averages.png", 0.6, 1.75, w=7.3)
text(s, 0.6, 6.25, 7.3, 0.3, P("Average per trip in each test year (2026 H1 = first half of 2026)."), size=11,
     color=MUTED)
card(s, 8.25, 1.85, 4.48, 1.95, [P(R("0.8–1.4 min", bold=True, size=36, color=ACCENT), after=4),
                                 P("saved per trip vs. picking the highest on-time rate")],
     size=16, fill=BLUE_TINT, pad=0.3, anchor="m")
card(s, 8.25, 4.05, 4.48, 2.15, [P("Why only about a minute?", size=17, bold=True, color=NAVY, after=8),
                                 P("78% of trips: no flight cancelled or an hour late", bullet=True),
                                 P("Half the time, we pick the same flight as the on-time rate", bullet=True),
                                 P("Otherwise, ours saves about 3 min", bullet=True)],
     size=15, after=5, fill=WHITE, pad=0.3, anchor="m")


# --- 5. travel-day results ------------------------------------------------------------------------------

s = content_slide(5, "Results: Travel Day", "Average error is 20–25 min per flight; ours is the lowest every year",
    "(0:45) For the travel day, every method is off by 20 to 25 minutes per flight on average, and ours is the "
    "closest every year: 0.5 to 1.1 minutes closer than assuming the flight is on time. 'On time' is hard to "
    "beat: 62 percent of flights arrive on time or early, and cancellations are rarely foreseeable. Where "
    "travelers need an estimate, the gain is larger: 3.8 minutes on flights the model expects to be late, 3.2 "
    "with bad weather at either airport, and 1.4 for evening flights.")
image(s, FIG / "travel_averages.png", 0.6, 1.75, w=7.3)
text(s, 0.6, 6.25, 7.3, 0.3, P("Average error per flight in each test year (2026 H1 = first half of 2026)."),
     size=11, color=MUTED)
card(s, 8.25, 1.85, 4.48, 1.95, [P(R("0.5–1.1 min", bold=True, size=36, color=ACCENT), after=4),
                                 P("closer per flight than assuming “on time”, which is hard to beat")],
     size=16, fill=BLUE_TINT, pad=0.3, anchor="m")
card(s, 8.25, 4.05, 4.48, 2.15, [], fill=WHITE)
text(s, 8.55, 4.25, 3.9, 0.35, P("Where it helps most (min closer)"), size=17, bold=True, color=NAVY)
for i, (lab, num) in enumerate([("Model expects a delay", "3.8"), ("Bad weather at either airport", "3.2"),
                                ("Evening flights", "1.4"), ("Calm weather", "0.3")]):
    y = 4.72 + i * 0.36
    text(s, 8.55, y, 3.2, 0.34, P(lab), size=15, color=INK, anchor="m")
    text(s, 11.75, y, 0.7, 0.34, P(num), size=15, bold=True, color=ACCENT, align="r", anchor="m")


# --- 6. field trial design ------------------------------------------------------------------------------

s = content_slide(6, "Field Trial Design", "The ideal test: our label live on a booking site, with real travelers and real bookings",
    "(0:55) This is how we would test the system if it were live. The label runs on a real booking site, where "
    "travelers search and book as usual, with real prices and times. Each traveler is randomly assigned to one of "
    "two groups and stays in it. Both groups see the same flights and the same label, most reliable option: in the "
    "control group it goes on the flight with the best on-time history, in the treatment group on our model's "
    "pick, so the only difference is which flight gets the label. We do not show on-time percentages, so nobody "
    "confuses them with our prediction. We compare searches where the two labels pick different flights, about "
    "half of them, and measure the avoidable delay of the flights people actually book, from public flight "
    "records. Success means the treatment group books flights with less avoidable delay. Because the effect is "
    "about a minute per trip, this needs thousands of travelers per group.")
for i, (arm, who, lab_on) in enumerate([("Control group", "label from on-time history", 0),
                                        ("Treatment group", "label from our model", 1)]):
    y0 = 1.85 + i * 2.2
    text(s, 0.6, y0, 5.2, 0.3, P(R(arm + ": ", bold=True, color=NAVY), R(who)), size=15)
    y = y0 + 0.42
    for j, (name, times, price) in enumerate([("Flight A", "19:00 → 20:33", "$129"), ("Flight B", "19:57 → 21:27", "$142")]):
        hh = 0.52 + (0.38 if j == lab_on else 0)
        shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.6, y, 4.9, hh, fill=WHITE, line=LINE, radius=0.12)
        text(s, 0.76, y + 0.11, 3.5, 0.3, P(R(name, bold=True), R("   " + times)), size=14, color=INK)
        text(s, 4.2, y + 0.11, 1.14, 0.3, P(price), size=14, bold=True, color=INK, align="r")
        if j == lab_on:
            pill(s, 0.76, y + 0.5, 2.4, 0.28, "Most reliable option", GREEN_TINT, GREEN, size=11)
        y += hh + 0.1
text(s, 0.6, 6.15, 4.9, 0.3, P("Illustration. No on-time percentages are shown."), size=11, color=MUTED)
rows = [("Real setting", "Travelers search and book on a booking site"),
        ("Two groups", "Each traveler randomly assigned, same group every time"),
        ("Fair comparison", "Searches where the two labels pick different flights"),
        ("Outcome", "Avoidable delay of the flights actually booked")]
for i, (q, a) in enumerate(rows):
    y = 1.95 + i * 0.95
    circle(s, 6.1, y + 0.05, 0.48, str(i + 1), size=15)
    text(s, 6.8, y, 5.93, 0.8, [P(R(q, bold=True, color=NAVY), after=2), P(a)], size=16)
card(s, 6.1, 5.85, 6.63, 0.7, P(R("Success: ", bold=True, color=NAVY),
                                R("the treatment group books less-delayed flights")),
     size=16, fill=BLUE_TINT, pad=0.25, anchor="m")


# --- 7. pilot -------------------------------------------------------------------------------------------

s = content_slide(7, "Pilot", "What we could run now: a four-person test (Nov 19)",
    "(0:50) What we could run now was much smaller: a four-person test on November 19, with six past trips whose "
    "outcomes we already knew, as a survey with nothing at stake. The control group saw no label, and the form "
    "showed on-time percentages, which the ideal design drops. The procedure worked end to end, from random "
    "assignment to scoring. With the label, people picked the labeled flight 9 of 12 times, against 5 of 12 "
    "without it, and departure time sometimes won over the label, for example a 06:00 flight. With more time we "
    "would run the ideal trial on a booking site. (If asked: regret was 58 vs. 36 minutes, driven by two trips "
    "with long delays; with four people, p = 1.)")
image(s, FIG / "pilot_ml_trip4_crop.png", 0.6, 1.85, w=4.3, border=LINE)
text(s, 0.6, 5.0, 4.3, 0.3, P("Pilot form, treatment group"), size=11, color=MUTED)
tbl = s.shapes.add_table(5, 3, Inches(5.3), Inches(1.85), Inches(7.43), Inches(2.25)).table
rows_ = [("", "Pilot (now)", "Ideal trial"), ("Flights", "6 past trips", "Real upcoming trips"),
         ("Choices", "Survey, nothing at stake", "Real bookings"), ("Control group", "No label", "Label from on-time history"),
         ("People", "4", "Thousands")]
for r_, row in enumerate(rows_):
    for c_, val in enumerate(row):
        cell = tbl.cell(r_, c_)
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(NAVY if r_ == 0 else (STRIPE if r_ % 2 else WHITE))
        color = WHITE if r_ == 0 else (NAVY if c_ == 0 else INK)
        fill_tf(cell.text_frame, P(val), size=14, bold=(r_ == 0 or c_ == 0), color=color,
                align="l" if c_ == 0 else "c", anchor="m", margin=(0.12, 0.03, 0.12, 0.03))
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = cell.margin_right = Inches(0.12)
        cell.margin_top = cell.margin_bottom = Inches(0.03)
tbl.columns[0].width, tbl.columns[1].width, tbl.columns[2].width = Inches(1.83), Inches(2.6), Inches(3.0)
text(s, 5.3, 4.45, 7.43, 1.9, [
    P("With the label, 9 of 12 picks took the labeled flight (5 of 12 without)", bullet=True),
    P("The procedure worked end to end; departure time sometimes won over the label", bullet=True),
    P("With more time: run the ideal trial on a booking site", bullet=True)],
    size=17, after=12)


# --- 8. module 2: temporal shift ---------------------------------------------------------------------------

s = content_slide(8, "Module 2: Temporal Shift", "Delay patterns shift over time. Do we need to retrain every quarter?",
    "(0:50) For Module 2 we chose temporal shift. Delay patterns change with seasons, airline schedules and the "
    "recovery after COVID, so our system retrains every quarter. Each quarterly model trains on up to five years "
    "of flights, uses the next 91 days to decide when to stop training, and never sees the last 120 days, whose "
    "outcomes are not yet published; then it is tested on the next quarter. The model is chosen only on quarters "
    "already published, and all our results come from repeating this over 30 quarters. To test whether "
    "retraining matters, we froze the booking model built for 2023 Q1 and never retrained it, then compared it with the "
    "retrained system in every quarter through mid-2026.")
text(s, 0.6, 1.8, 12.1, 0.35, P("How we retrain, and how we evaluate"), size=15, bold=True, color=ACCENT)
blocks = [(0.6, 5.0, BLUE, None, WHITE, "Train: up to 5 years"),
          (5.75, 1.95, BLUE_LIGHT, None, NAVY, ("Early stopping", "91 days")),
          (7.85, 2.3, WHITE, MUTED, MUTED, ("Not yet published", "120 days")),
          (10.3, 2.43, NAVY, None, WHITE, ("Test", "next quarter"))]
for x, w, fill, ln, color, label in blocks:
    b = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 2.2, w, 0.75, fill=fill, line=ln, dash=bool(ln), radius=0.15)
    paras = P(label) if isinstance(label, str) else [P(label[0], after=0), P(label[1])]
    fill_tf(b.text_frame, paras, size=15, bold=True, color=color, align="c", anchor="m", margin=(0.1, 0, 0.1, 0))
text(s, 0.6, 3.03, 12.1, 0.3, P("Repeated every quarter, using only data that was public at the time"),
     size=13, color=MUTED)
text(s, 0.6, 3.7, 12.1, 0.35, P("The test: what if we never retrain the booking model?"), size=15, bold=True, color=ACCENT)
x0, x1 = 3.0, 12.73
qw = (x1 - x0) / 14
for k, yr in enumerate(["2023", "2024", "2025", "2026"]):
    text(s, x0 + k * 4 * qw, 4.1, qw * min(4, 14 - 4 * k), 0.28, P(yr), size=12, color=MUTED)
text(s, 0.6, 4.47, 2.3, 0.35, P("Retrained", bold=True, color=BLUE), size=16)
for k in range(14):
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x0 + k * qw + 0.03, 4.45, qw - 0.06, 0.4, fill=BLUE, radius=0.15)
text(s, 0.6, 5.12, 2.3, 0.35, P("Frozen at 2023 Q1", bold=True, color=ORANGE), size=16)
shape(s, MSO_SHAPE.OVAL, x0 + 0.03, 5.08, 0.42, 0.42, fill=ORANGE)
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x0 + 0.5, 5.2, x1 - x0 - 0.53, 0.18, fill=ORANGE_TINT, line=ORANGE, radius=0.5)
card(s, 0.6, 5.85, 12.13, 0.7, P(R("Measure: ", bold=True, color=NAVY),
                                 R("minutes saved per trip vs. picking by on-time rate, every quarter 2023 Q1 – 2026 Q2")),
     size=16, fill=BLUE_TINT, pad=0.25, anchor="m")


# --- 9. frozen vs. retrained ---------------------------------------------------------------------------------

s = content_slide(9, "Frozen vs. Retrained", "Without retraining, most of the gain is gone within 3 years",
    "(1:00) Blue is the retrained system, orange the frozen model. In 2023 the frozen model was actually "
    "better, because the retrained system switched to weaker models that year. From 2024 the frozen model "
    "falls behind: by 2026 it saves only 0.2 minutes per trip, while the retrained system still saves 1.3. So "
    "retraining is what keeps the gain. We also found a failure mode: the model built for 2022 Q1 used summer "
    "2021, still a COVID period, to decide when to stop training, and stopped after a single tree, learning "
    "almost nothing. So we keep quarterly retraining, and we would check every new model before it goes live.")
image(s, FIG / "temporal_frozen_vs_retrained.png", 0.6, 1.75, w=7.3)
text(s, 0.6, 6.1, 7.3, 0.3, P("Shaded: 95% intervals."), size=11, color=MUTED)
text(s, 8.25, 1.85, 4.48, 0.3, P("Minutes saved per trip"), size=13, bold=True, color=NAVY, align="c")
tbl = s.shapes.add_table(5, 3, Inches(8.25), Inches(2.22), Inches(4.48), Inches(1.9)).table
data = [("Test year", "Retrained", "Frozen"), ("2023", "0.76", "1.33"), ("2024", "1.39", "0.66"),
        ("2025", "1.42", "0.60"), ("2026 H1", "1.32", "0.20")]
for r_, row in enumerate(data):
    for c_, val in enumerate(row):
        cell = tbl.cell(r_, c_)
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(NAVY if r_ == 0 else (STRIPE if r_ % 2 else WHITE))
        color = WHITE if r_ == 0 else (BLUE if c_ == 1 else ORANGE if c_ == 2 else INK)
        fill_tf(cell.text_frame, P(val), size=15, bold=(r_ == 0 or c_ > 0), color=color, align="c", anchor="m",
                margin=(0.06, 0.03, 0.06, 0.03))
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE  # PowerPoint and Google Slides read the cell's own anchor
        cell.margin_left = cell.margin_right = Inches(0.06)
        cell.margin_top = cell.margin_bottom = Inches(0.03)
for c_ in range(3):
    tbl.columns[c_].width = Inches(4.48 / 3)
text(s, 8.25, 4.55, 4.48, 1.8, [
    P("From 2024, retraining keeps the gain (in 2023 it picked weaker models)", bullet=True),
    P("Check each new model before use: one from 2022 learned almost nothing", bullet=True)], size=17, after=12)


# --- 10. recommendations ----------------------------------------------------------------------------------

s = content_slide(10, "Recommendations", None,
    "(1:00) First, use the booking label as a decision aid: if followed, it saves 0.8 to 1.4 minutes per trip "
    "over picking by on-time rate. Small, but free for the traveler. Second, keep retraining every quarter, "
    "with a check on each new model. Third, hide the label when the model rates two flights about the same; "
    "then it does no better than the on-time rate, while a clear preference saves about 4 minutes against the "
    "on-time rate, in trips with a delay. Fourth, run the field trial before claiming that travelers benefit. "
    "And for the travel day, show our estimate next to the airline's status; it helps most in bad weather.")
recs = [("Use the label as a decision aid", "Saves 0.8–1.4 min/trip if followed"),
        ("Keep retraining every quarter", "A frozen model lost most of its gain in 3 years"),
        ("Hide the label on near-ties", "When two flights look equally risky, it barely beats a random pick"),
        ("Test with travelers first", "Run the field trial before claiming a benefit")]
for i, (head, body) in enumerate(recs):
    x, y = 0.6 + (i % 2) * 6.17, 1.75 + (i // 2) * 2.0
    card(s, x, y, 5.95, 1.75, [], fill=WHITE)
    circle(s, x + 0.35, y + 0.35, 0.55, str(i + 1), size=17)
    text(s, x + 1.15, y + 0.37, 4.55, 1.3, [P(head, size=19, bold=True, color=NAVY, after=8),
                                            P(body, size=16, color=MUTED)])
card(s, 0.6, 5.85, 12.13, 0.7, P(R("Travel day: ", bold=True, color=NAVY),
                                 R("show our estimate beside the airline's status; most useful in bad weather")),
     size=16, fill=BLUE_TINT, pad=0.25, anchor="m")


# --- 11. caveats ----------------------------------------------------------------------------------------------

s = content_slide(11, "Caveats & Limitations", None,
    "(0:50) The evidence: our backtests assume travelers follow our pick, and the pilot was a four-person test run "
    "with nothing at stake. The data: we have no historical fares, so we could not test the trade-off with price, "
    "and no real-time airline status, so travel-day gains are an upper bound. The scope: only routes touching 30 "
    "large hubs, and cancellations are hard to foresee for a single flight. The biggest risk is that travelers "
    "ignore the label when price or departure time pull them elsewhere; only a trial with real choices can tell. "
    "Also, the on-time rate we compare with is rebuilt from public records, and under a third of flights have "
    "enough history for their own rate; the rest use their route's or airline's rate.")
cols = [("Evidence", ["Backtests assume travelers follow our pick", "4-person pilot, no stakes"]),
        ("Data", ["No historical fares", "No live airline status, so travel-day gains may be overstated"]),
        ("Scope", ["Only flights at 30 hubs", "Cancellations: rarely foreseeable"])]
for i, (head, items) in enumerate(cols):
    card(s, 0.6 + i * 4.12, 1.85, 3.88, 3.2, [P(head, size=20, bold=True, color=NAVY, after=14)]
         + [P(t, bullet=True) for t in items], size=17, after=12, fill=WHITE, pad=0.32)
card(s, 0.6, 5.4, 12.13, 0.7, P(R("Biggest risk: ", bold=True, color=NAVY),
                                R("travelers may ignore the label when price or departure time differ")),
     size=16, fill=BLUE_TINT, pad=0.25, anchor="m")


# --- 12. future extensions --------------------------------------------------------------------------------------

s = content_slide(12, "Future Extensions", None,
    "(0:45) With more time: first, a trial on a real booking site, with real purchases. Second, rank by expected "
    "cost, the fare plus the value of the time lost, not by risk alone. Third, retrain when the live gain starts "
    "to shrink, not only on a fixed schedule. Fourth, add real-time inputs for the travel day, such as airline "
    "status and how late the incoming aircraft is. And finally, cover connecting trips and routes between "
    "smaller airports. Each would be judged the same way, on quarters after the model was built.")
steps = [("Real bookings", "Trial on a booking site"),
         ("Price-aware ranking", "Fare plus the cost of delay"),
         ("Drift-triggered retraining", "Retrain when the live gain shrinks"),
         ("Real-time inputs", "Airline status, incoming aircraft"),
         ("Wider coverage", "Connections, smaller airports")]
sw = (12.13 - 4 * 0.25) / 5
for i, (head, body) in enumerate(steps):
    x = 0.6 + i * (sw + 0.25)
    card(s, x, 1.75, sw, 3.4, [], fill=WHITE)
    circle(s, x + 0.25, 2.05, 0.55, str(i + 1), size=16)
    text(s, x + 0.25, 2.85, sw - 0.5, 0.8, P(head), size=18, bold=True, color=NAVY)
    text(s, x + 0.25, 3.75, sw - 0.5, 1.2, P(body), size=16, color=MUTED)
card(s, 0.6, 5.5, 12.13, 0.7, P(R("Same test for each: ", bold=True, color=NAVY),
                                R("judged on later flights the model never saw")),
     size=16, fill=BLUE_TINT, pad=0.25, anchor="m")


assert len(prs.slides) == TOTAL
prs.save(OUT)
print(OUT)
