"""Protocol figure for the report (docs/ml_revision/figures/train_val_test.pdf), travel day, test quarter 2025Q1.

Two panels on one calendar axis:
  (a) the role of every scored quarter when 2025Q1 is the test quarter (VALIDATION / COVID / unpublished / TEST);
  (b) how each quarterly model is built (TRAIN -> EARLY STOP -> label gap -> scored quarter), for two
      validation-quarter models and the 2025Q1 test model, with the size of each set.
All dates and flight counts come from flight_delay.rolling and run_ml. Called by analyze_backtest.py.

    python scripts/fig_protocol.py [--check] [--out PATH] [--no-footnote]   # writes the PDF (and a PNG next to it with --check)
    # the final report uses --no-footnote; its caption says what the footnote said
"""
import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as mtransforms  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from flight_delay import rolling  # noqa: E402
import run_ml as R  # noqa: E402

HORIZON = "travel_day"
TEST_Q = "2025Q1"
YEARS = 5.0
FIT_ROWS = R.SCREEN_ROWS * 1.05  # training sample per model: exact_sample_fraction(fold, SCREEN_ROWS * 1.05)


def n_configs():
    """Configurations the selection rule chooses among (travel day; booking) and the travel-day window lengths."""
    travel = json.loads((ROOT / "results/ml_v2/travel_minutes/candidates.json").read_text())["candidates"]
    booking = json.loads((ROOT / "results/ml_v2/candidates_booking.json").read_text())
    years = sorted({float(spec.get("train_years") or 3.0) for spec in travel.values()})  # linear models: 3 years
    return (len(travel), len([n for n in booking["candidates"] if n != booking.get("reference_only")]),
            ", ".join(f"{y:g}" for y in years[:-1]) + f" or {years[-1]:g}")


C_TRAIN, C_ES, C_VAL, C_TEST = "#BDBDBD", "#B39DDB", "#64B5F6", "#FFB74D"
C_COVID, C_HATCH = "#F2F2F2", "#9A9A9A"
INK, INK2, GRID, GAP_EDGE, LEAD = "#212121", "#4A4A4A", "#E8E8E8", "#757575", "#616161"
TINT = {C_VAL: (C_VAL, 0.17), C_TEST: (C_TEST, 0.26)}  # link columns from (b) up to the (a) lane

FS = 7.9     # >= 7 pt after the 7.0 in -> 6.4 in reduction
FS_T = 8.6   # panel titles
WHITE = dict(boxstyle="square,pad=0.15", fc="white", ec="none")

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arimo", "Nimbus Sans", "DejaVu Sans"],
    "font.size": FS, "pdf.fonttype": 42, "ps.fonttype": 42,
    "hatch.linewidth": 0.7, "hatch.color": C_HATCH,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.bf": "Liberation Sans:bold",
    "mathtext.it": "Liberation Sans:italic", "mathtext.sf": "Liberation Sans", "mathtext.cal": "Liberation Sans",
}


def d(t):
    return mdates.date2num(pd.Timestamp(t))


def qbounds(q):
    p = pd.Period(q, "Q")
    return p.start_time.normalize(), (p + 1).start_time.normalize()


def mid(a, b):
    return (d(a) + d(b)) / 2


def millions(x):
    """One rounding rule everywhere: 29M for windows of 10M+ flights, 7.4M / 1.6M below that."""
    return f"{x / 1e6:.0f}M" if x >= 10e6 else f"{x / 1e6:.1f}M"


def fold_info(q):
    f = rolling.Fold(q, HORIZON, train_years=YEARS, floor=True)
    return dict(
        train=(f.fit_start, f.calibration_start),
        es=(f.calibration_start, f.labels_end),
        gap=(f.labels_end, f.test_start),
        scored=(f.test_start, f.test_end),
        n_train=rolling.window_rows(f.fit_start, f.calibration_start),
        n_es=rolling.window_rows(f.calibration_start, f.labels_end),
        n_scored=rolling.window_rows(f.test_start, f.test_end),
        years=f.effective_years,
        es_days=(f.labels_end - f.calibration_start).days,
        gap_days=(f.test_start - f.labels_end).days,
    )


def draw(path_pdf, path_png=None, check=False, footnote=True):
    with plt.rc_context(RC):
        _draw(path_pdf, path_png, check, footnote)


def _draw(path_pdf, path_png, check, footnote=True):
    N_CONFIGS, n_booking, windows = n_configs()
    val_qs = R.labeled_by(HORIZON, TEST_Q)
    covid = list(rolling.COVID_QUARTERS)
    lane_qs = [str(p) for p in pd.period_range(pd.Period(val_qs[0], "Q"), pd.Period(TEST_Q, "Q"), freq="Q")]
    unpublished = [q for q in lane_qs if q not in val_qs and q not in covid and q != TEST_Q]
    assert len(unpublished) == 1
    unpub = unpublished[0]
    n_val = len(val_qs)
    nxt = str(pd.Period(TEST_Q, "Q") + 1)
    n_val_next = len(R.labeled_by(HORIZON, nxt))
    lag = rolling.LAG_DAYS[HORIZON]
    floor_day = rolling.FIT_FLOOR[HORIZON]
    n_val_rows = [rolling.window_rows(*qbounds(q)) for q in val_qs]

    rows = [(val_qs[0], "val"), (val_qs[-1], "val"), (TEST_Q, "test")]
    info = {q: fold_info(q) for q, _ in rows}

    # ---------------- vertical layout, inches from the top ----------------
    y_ta = 0.12                          # (a) title
    y_rule = 0.33                        # selection rule
    y_blab = 0.49                        # VALIDATION bracket label
    y_br = 0.595                         # bracket line
    lane_t, lane_b = 0.65, 0.89          # role lane
    y_year = 0.98                        # light year labels under the lane
    y_c1, y_c2 = 1.125, 1.275            # callouts under the lane
    y_tb = 1.47                          # (b) title + colour key
    bh = 0.21                            # bar height
    y_r = [1.71, 2.23, 2.75]             # bar centres of the three model rows
    below, step = 0.245, 0.15            # first annotation line under a bar centre, then line pitch
    ax_bot = y_r[2] + below + 2 * step + 0.12
    y_foot = ax_bot + 0.31               # first footnote line
    foot_pitch = 0.14
    n_foot = 3
    H = y_foot + (n_foot - 1) * foot_pitch + 0.09 if footnote else ax_bot + 0.24
    W = 7.0
    L, Rm = 1.10, 0.08

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([L / W, (H - ax_bot) / H, (W - L - Rm) / W, ax_bot / H])
    xlo, xhi = d("2017-01-01"), d("2025-05-01")
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ax_bot, 0)
    ax.patch.set_visible(False)
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#9E9E9E")
    ax.set_yticks([])
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(plt.NullFormatter())
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
    ax.tick_params(axis="x", which="major", length=4, color="#9E9E9E")
    ax.tick_params(axis="x", which="minor", length=2, color="#BDBDBD")
    days_per_in = (xhi - xlo) / (W - L - Rm)
    fig_x = mtransforms.blended_transform_factory(fig.transFigure, ax.transData)  # x: figure, y: inches
    r = fig.canvas.get_renderer()

    def width_days(t):
        return t.get_window_extent(r).width / fig.dpi * days_per_in

    def text(x, y, s, **kw):
        kw.setdefault("color", INK)
        kw.setdefault("va", "center")
        kw.setdefault("zorder", 4)
        return ax.text(x, y, s, **kw)

    def leader(xs, ys):
        ax.plot(xs, ys, color=LEAD, lw=0.6, zorder=3, solid_capstyle="butt", solid_joinstyle="miter")

    def elbow_left(x, y_from, y_to, x_end, s, **kw):
        """Stem down from a block at x, then left; label right-aligned ending at x_end."""
        leader([x, x, x_end + 6], [y_from, y_to, y_to])
        return text(x_end, y_to, s, ha="right", bbox=WHITE, **kw)

    def elbow_right(x, y_from, y_to, x_start, s, **kw):
        leader([x, x, x_start - 6], [y_from, y_to, y_to])
        return text(x_start, y_to, s, ha="left", bbox=WHITE, **kw)

    # year gridlines: one segment for the lane, one for the model rows (none behind titles/callouts)
    for yv in range(2017, 2026):
        for y0, y1 in [(lane_t, y_year + 0.07), (y_r[0] - bh / 2 - 0.08, ax_bot)]:
            ax.plot([d(f"{yv}-01-01")] * 2, [y0, y1], color=GRID, lw=0.6, zorder=0)

    # year labels, centred in each year: bottom axis and a light copy under the lane
    for yv in range(2017, 2026):
        xc = mid(f"{yv}-01-01", f"{yv + 1}-01-01") if yv < 2025 else mid(*qbounds(TEST_Q))
        text(xc, ax_bot + 0.07, str(yv), ha="center", va="top", zorder=4)
        if yv < 2025:   # 2025 is named by the TEST callout; its stem runs through this spot
            text(xc, y_year, str(yv), ha="center", color="#8A8A8A", fontsize=7.7)

    # ================= panel (a): the role of every scored quarter =================
    fig.text(0.1 / W, y_ta, "(a)  Which quarters are used for validation, and which is tested", transform=fig_x,
             ha="left", va="center", fontsize=FS_T, fontweight="bold", color=INK)

    lane_h = lane_b - lane_t
    pad = 3
    for q in lane_qs:
        s, e = qbounds(q)
        x0, w = d(s) + pad / 2, d(e) - d(s) - pad
        if q in val_qs or q == TEST_Q:
            ax.add_patch(Rectangle((x0, lane_t), w, lane_h, fc=C_VAL if q in val_qs else C_TEST, ec="none", zorder=2))
        elif q in covid:
            ax.add_patch(Rectangle((x0, lane_t), w, lane_h, fc=C_COVID, ec=C_HATCH, lw=0, hatch="////", zorder=2))
        else:
            ax.add_patch(Rectangle((x0 + 2, lane_t + 0.012), w - 4, lane_h - 0.024, fc="white", ec=GAP_EDGE,
                                   lw=0.8, ls=(0, (2, 1.5)), zorder=2))
    yc = (lane_t + lane_b) / 2

    v_blocks = []  # contiguous runs of validation quarters
    for q in val_qs:
        s, e = qbounds(q)
        if v_blocks and v_blocks[-1][1] == s:
            v_blocks[-1][1] = e
            v_blocks[-1][2] += 1
        else:
            v_blocks.append([s, e, 1])
    for s, e, _ in v_blocks:
        text(mid(s, e), yc, "Validation", ha="center", fontweight="bold")
    cs, ce = qbounds(covid[0])[0], qbounds(covid[-1])[1]
    text(mid(cs, ce), yc, "COVID: not used", ha="center", bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none"))
    fig.text((L - 0.08) / W, yc, "Role of each\nscored quarter", transform=fig_x, ha="right", va="center",
             color=INK, linespacing=1.15)

    # brackets over the two validation runs (same shape, end ticks only) and one label for both
    tick = 0.045
    for s, e, _ in v_blocks:
        leader_kw = dict(color=INK, lw=0.8, zorder=3, solid_joinstyle="miter")
        ax.plot([d(s) + 1, d(s) + 1, d(e) - 1, d(e) - 1], [y_br + tick, y_br, y_br, y_br + tick], **leader_kw)
    qrange = lambda blk: (f"{pd.Period(blk[0], 'Q')}–{(pd.Period(blk[1], 'Q') - 1)}")
    runs = ", ".join(qrange(b) for b in v_blocks).replace("2019Q1–2019Q4", "2019Q1–Q4")
    blab = text(d(v_blocks[-1][1]), y_blab,
                f"Validation: {n_val} quarters ({runs}), ~{millions(sum(n_val_rows) / n_val)} flights each, "
                f"~{millions(sum(n_val_rows))} total", ha="right")

    # the selection rule, with its arrow down to the TEST cell
    ts, te = qbounds(TEST_Q)
    rule = (f"{N_CONFIGS} configurations × {n_val} $\\mathbf{{validation}}$ quarters → lowest mean error → "
            f"its {TEST_Q} model is $\\mathbf{{tested}}$")
    t_rule = fig.text(0.1 / W, y_rule, rule, transform=fig_x, ha="left", va="center", color=INK, zorder=4)
    fig.canvas.draw()
    x_rule_end = ax.transData.inverted().transform(t_rule.get_window_extent(r).corners()[-1])[0]
    ax.annotate("", xy=(mid(ts, te), lane_t - 0.008), xytext=(x_rule_end + 12, y_rule),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, mutation_scale=8, shrinkA=0, shrinkB=0,
                                connectionstyle="angle,angleA=0,angleB=90,rad=0"), zorder=4)

    # callouts under the lane, right-aligned just left of the 2024Q3 link column
    us, ue = qbounds(unpub)
    x_call = d(qbounds(val_qs[-1])[0]) - 14
    elbow_left(mid(us, ue), lane_b, y_c1, x_call, f"{unpub}: outcomes not yet published ({lag}-day lag)")
    elbow_left(mid(ts, te), lane_b, y_c2, x_call, f"Test quarter {TEST_Q}: never used to choose",
               fontweight="bold")

    # ================= panel (b): how each quarterly model is built =================
    t_b = fig.text(0.1 / W, y_tb, "(b)  How each quarterly model is built", transform=fig_x,
                   ha="left", va="center", fontsize=FS_T, fontweight="bold", color=INK)
    # colour key on the title line, between the 2019Q1 and 2024Q3 link columns
    fig.canvas.draw()
    kx = d(qbounds(val_qs[0])[1]) + 30
    sw_w, sw_h = 0.12 * days_per_in, 0.10
    for label, kind in [("Training", C_TRAIN), ("Early stopping", C_ES), ("Not yet published", "gap"),
                        ("Validation", C_VAL), ("Test", C_TEST)]:
        if kind == "gap":
            ax.add_patch(Rectangle((kx, y_tb - sw_h / 2), sw_w, sw_h, fc="white", ec=GAP_EDGE, lw=0.8,
                                   ls=(0, (2, 1.5)), zorder=3))
        else:
            ax.add_patch(Rectangle((kx, y_tb - sw_h / 2), sw_w, sw_h, fc=kind, ec="none", zorder=3))
        kx += sw_w + 12
        t = text(kx, y_tb, label, ha="left")
        kx += width_days(t) + 32
    key_end = kx

    row_tr = fig_x
    for (q, role), y in zip(rows, y_r):
        k = info[q]
        c_score = C_VAL if role == "val" else C_TEST
        for (s, e), c in [(k["train"], C_TRAIN), (k["es"], C_ES), (k["scored"], c_score)]:
            ax.add_patch(Rectangle((d(s), y - bh / 2), d(e) - d(s), bh, fc=c, ec="white", lw=0.8, zorder=2))
        gs, ge = k["gap"]
        ax.add_patch(Rectangle((d(gs) + 2, y - bh / 2 + 0.012), d(ge) - d(gs) - 4, bh - 0.024, fc="white",
                               ec=GAP_EDGE, lw=0.8, ls=(0, (2, 1.5)), zorder=2))
        label = f"Validation\nmodel for {q}" if role == "val" else f"Test model\nfor {q}"
        fig.text((L - 0.08) / W, y, label, transform=row_tr, ha="right", va="center", color=INK,
                 fontweight="bold", linespacing=1.15)
        # link column: this row's scored quarter up to its own cell in the lane
        s, e = k["scored"]
        c, a = TINT[c_score]
        ax.add_patch(Rectangle((d(s) + pad / 2, lane_b), d(e) - d(s) - pad, (y - bh / 2) - lane_b,
                               fc=c, alpha=a, ec="none", zorder=0.5))

    # row 1: earliest validation quarter, window cut at the data floor
    q, y = rows[0][0], y_r[0]
    k = info[q]
    text(mid(*k["train"]), y, "Training", ha="center", fontweight="bold")
    x_floor = d(floor_day)
    ax.plot([x_floor, x_floor], [y - bh / 2 - 0.035, y + below], color=INK, lw=0.9, zorder=3)
    text(x_floor + 10, y + below, f"training from {floor_day:%Y-%m-%d}", ha="left", color=INK2, bbox=WHITE)
    s, e = k["scored"]
    x_right = d(e) + 40
    t1 = text(x_right, y, f"Training: ~{millions(FIT_ROWS)} flights sampled from only {k['years']:.1f} years "
              f"({FIT_ROWS / k['n_train']:.0%} of {millions(k['n_train'])} flights)", ha="left", bbox=WHITE)
    elbow_right(mid(s, e), y + bh / 2, y + below, x_right,
                f"Validation score: all {millions(k['n_scored'])} flights of {q}")

    # row 2: a validation model with the full 5-year window
    q, y = rows[1][0], y_r[1]
    k = info[q]
    text(mid(*k["train"]), y, f"Training: ~{millions(FIT_ROWS)} flights sampled from {k['years']:.0f} years "
         f"({FIT_ROWS / k['n_train']:.0%} of {millions(k['n_train'])} flights)", ha="center")
    x_end = d(k["gap"][0]) - 20
    elbow_left(mid(*k["scored"]), y + bh / 2, y + below, x_end,
               f"Validation score: all {millions(k['n_scored'])} flights of {q}")

    # row 3: the test model, every part labelled
    q, y = rows[2][0], y_r[2]
    k = info[q]
    text(mid(*k["train"]), y, f"Training: ~{millions(FIT_ROWS)} flights sampled from {k['years']:.0f} years "
         f"({FIT_ROWS / k['n_train']:.0%} of {millions(k['n_train'])} flights)", ha="center")
    x_end = d(k["es"][0]) - 20
    y0 = y + bh / 2
    elbow_left(mid(*k["es"]), y0, y + below,  x_end,
               f"Early stopping (part of training): next {k['es_days']} days, all {millions(k['n_es'])} flights")
    elbow_left(mid(*k["gap"]), y0, y + below + step, x_end,
               f"Gap: {k['gap_days']} days, outcomes not yet published")
    elbow_left(mid(*k["scored"]), y0, y + below + 2 * step, x_end,
               f"Test score: all {millions(k['n_scored'])} flights of {q}", fontweight="bold")

    # footnote
    foot = [
        f"Repeats every quarter: for {nxt} every window slides forward one quarter and {unpub} joins validation "
        f"({n_val_next} quarters).",
        f"Each of the {N_CONFIGS} configurations (model family, hyperparameters, {windows}-year window) has its own "
        f"model for every quarter, built as in (b)",
        f"({YEARS:.0f}-year window shown); ~{millions(FIT_ROWS)} training flights (other families: 0.5M, no early stopping).  "
        f"Booking: {n_booking} selectable configurations, {rolling.LAG_DAYS['booking']}-day gap.",
    ]
    for i, line in enumerate(foot if footnote else []):
        fig.text(0.1 / W, y_foot + i * foot_pitch, line, transform=fig_x, ha="left", va="center",
                 color=INK if i == 0 else INK2)

    if check:
        print(f"H = {H:.2f} in; key ends {mdates.num2date(key_end):%Y-%m-%d}; "
              f"rule ends {mdates.num2date(x_rule_end):%Y-%m-%d}")
        for (q, _), y in zip(rows, y_r):
            print(q, {kk: (f"{v[0]:%Y-%m-%d}..{v[1] - pd.Timedelta(days=1):%Y-%m-%d}" if isinstance(v, tuple)
                           else v) for kk, v in info[q].items()})
        overlaps(fig)
    fig.savefig(path_pdf)
    if path_png:
        fig.savefig(path_png, dpi=200)
    plt.close(fig)


def overlaps(fig):
    """Report text boxes that overlap each other or leave the figure."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = list(fig.texts)
    for ax in fig.axes:
        texts += [t for t in ax.texts if t.get_text()]
    boxes = [(t.get_text()[:40].replace("\n", " "), t.get_window_extent(r)) for t in texts]
    fb = fig.bbox
    for name, b in boxes:
        if b.x0 < fb.x0 or b.x1 > fb.x1 or b.y0 < fb.y0 or b.y1 > fb.y1:
            print("OUTSIDE", name, b.bounds)
    for (n1, b1), (n2, b2) in combinations(boxes, 2):
        if b1.overlaps(b2):
            print("OVERLAP", n1, "|", n2)


if __name__ == "__main__":
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else \
        ROOT / "docs/ml_revision/figures/train_val_test.pdf"
    check = "--check" in sys.argv
    draw(out, out.with_suffix(".png") if check else None, check=check, footnote="--no-footnote" not in sys.argv)
