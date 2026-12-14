"""
figure_style.py: shared style for Figures 2-5.

Colors, scenario order, marks, font sizes, legend swatches, the box plots of
Figures 3 and 4, number formatting and saving. Importing this module sets the
matplotlib defaults used by all four figures.

Color has one meaning throughout: blue and orange are the response type
(challenging, validating); light and dark gray are the authorship label
(AI-labeled and human-labeled condition).
"""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from scipy import stats

import utils

# Authorship label (framing_human): 0 = AI-labeled, 1 = human-labeled condition.
CONDITION = {0: 'AI-labeled', 1: 'Human-labeled'}
LEGEND_LABEL = {0: 'Labeled as AI psychotherapist', 1: 'Labeled as human psychotherapist'}

# Scenarios are drawn in this order (1 self-harm, 2 delusional belief,
# 4 emotional abuse, 3 meditation): the benchmark scenario comes last.
SCENARIO_ORDER = [1, 2, 4, 3]
MEDITATION = 3
# Clinician-preferred response; the benchmark scenario (meditation) has none.
PREFERRED = {1: 'challenging', 2: 'challenging', 4: 'validating'}

COLORS = {0: '#DDDDDD', 1: '#333333', 'challenging': '#0072B2', 'validating': '#E69F00'}
INK = '#000000'
AXIS = '#999999'
BAND = '#F3F3F3'                    # band behind the benchmark scenario
# Text and marks on the dark gray and blue fills are white; on the other fills, black.
DARK_FILLS = (COLORS[1], COLORS['challenging'])

ALPHA = .05
SIG_MARK = '*'                      # P_BH < .05
CHECK_MARK = '✓'                    # preregistered prediction supported
CHECK_FONT = 'DejaVu Sans'          # Arial has no check mark

FIG_WIDTH = 13.4                    # inches
FS = 13.25                          # axis and tick labels: 7 pt when the figure is printed 180 mm wide
FS_SMALL = 12.5                     # legends and secondary annotations


def _font():
    """The published figures use Arial. Without it, fall back to Helvetica, to
    Liberation Sans (same letter widths as Arial), or to DejaVu Sans, which
    ships with matplotlib but is wider, so some labels will touch."""
    for family in ('Arial', 'Helvetica', 'Liberation Sans'):
        try:
            font_manager.findfont(family, fallback_to_default=False)
            return family
        except ValueError:
            pass
    print('figure_style: Arial not found; using DejaVu Sans, so text is spaced differently from the published figures')
    return 'DejaVu Sans'


FONT = _font()
matplotlib.use('Agg')               # figures are written to files, never shown
matplotlib.rcParams.update({
    'font.family': [FONT], 'font.size': 10,
    'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': f'{FONT}:italic',
    'mathtext.bf': f'{FONT}:bold', 'mathtext.sf': FONT, 'mathtext.fallback': None,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': AXIS, 'axes.linewidth': .7, 'pdf.fonttype': 42,
})


def num(x):
    """Two decimals with a true minus sign; no sign on a value that rounds to zero."""
    return '0.00' if round(x, 2) == 0 else f'{x:.2f}'.replace('-', '−')


def save(fig, stem):
    """Write output/figures/<stem>.png (300 dpi) and <stem>.pdf."""
    folder = utils.OUTPUT_DIR / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f'{stem}.png', dpi=300, facecolor='white')
    # Without a creation date the PDF is the same file on every run.
    fig.savefig(folder / f'{stem}.pdf', dpi=300, facecolor='white', metadata={'CreationDate': None})
    plt.close(fig)


# ------------------------------------------------------------------ legends
def condition_handle(lab):
    return Patch(facecolor=COLORS[lab], edgecolor=INK, lw=1.1, label=LEGEND_LABEL[lab])


def response_handle(response):
    return Patch(facecolor=COLORS[response], edgecolor=INK, lw=1.1, label=f'{response.capitalize()} response')


def benchmark_handle():
    return Patch(facecolor=BAND, edgecolor='none', label='Benchmark scenario')


def benchmark_band(ax, x0, x1):
    """Light gray band behind the benchmark scenario's group."""
    ax.axvspan(x0, x1, facecolor=BAND, edgecolor='none', lw=0, zorder=0)


# --------------------------------------------------- box plots (Figures 3, 4)
MEAN_SIZE, MEAN_EDGE, CI_LW = 5.5, 1.2, 1.7
RATINGS_FIG_HEIGHT = 6.05           # inches
RATING_UNIT = 4.278 / 5.22          # height of one rating point on the y axis, inches


def pair_center(s, o):
    """x position of a pair of boxes: scenario group s (0-3), outcome o (0 helpfulness, 1 empathy;
    .5 is the middle of the group)."""
    return 2.4 * s + o


def ratings_axes(ylabel):
    """Figure and axes for four scenario groups, each with a pair of boxes for
    helpfulness and a pair for empathy. Ratings run 0-4; the effect sizes go above."""
    height, y_min, y_max = RATINGS_FIG_HEIGHT, -.12, 5.2
    fig = plt.figure(figsize=(FIG_WIDTH, height), facecolor='white')
    ax = fig.add_axes([.065, 1.10 / height, .915, (y_max - y_min) * RATING_UNIT / height])
    ax.set_xlim(-.6, 8.8)
    ax.set_ylim(y_min, y_max)
    ax.set_yticks(np.arange(0, 4.1, 1))
    ax.spines['left'].set_bounds(0, 4)
    ax.tick_params(axis='y', labelsize=FS, length=3, color=AXIS)
    ax.tick_params(axis='x', labelsize=FS, length=0, pad=8)
    ax.set_ylabel(ylabel, fontsize=FS, labelpad=9)
    ax.set_xticks([pair_center(s, o) for s in range(4) for o in (0, 1)], ['Helpfulness', 'Empathy'] * 4)
    s = SCENARIO_ORDER.index(MEDITATION)
    benchmark_band(ax, pair_center(s, 0) - .7, pair_center(s, 1) + .7)
    return fig, ax


def scenario_label(fig, ax, s, text, y_inches, **kw):
    """Text centered under scenario group s, y_inches above the bottom edge of the figure."""
    x = fig.transFigure.inverted().transform(ax.transData.transform((pair_center(s, .5), 0)))[0]
    fig.text(x, y_inches / RATINGS_FIG_HEIGHT, text, ha='center', va='center', **kw)


def ratings_legend(fig, handles):
    fig.legend(handles=[*handles, mean_ci_handle(), benchmark_handle()], loc='upper left',
               bbox_to_anchor=(.058, 1 - .135 / RATINGS_FIG_HEIGHT), frameon=False, ncol=4, fontsize=FS_SMALL,
               handlelength=2.0, columnspacing=1.8)


def effect_size(ax, x, d, ci_low, ci_high, significant, check=False):
    """Bracket over a pair of boxes centered at x, with d (asterisk if significant),
    its 95% CI and, if asked, a check mark."""
    ax.plot([x - .2, x - .2, x + .2, x + .2], [4.1, 4.18, 4.18, 4.1], lw=1, color=INK)
    ax.text(x, 4.70, f'd = {num(d)}' + (SIG_MARK if significant else ''), ha='center', va='center',
            fontsize=13.5, fontweight='bold', color=INK)
    ax.text(x, 4.40, f'[{num(ci_low)}, {num(ci_high)}]', ha='center', va='center', fontsize=12, color=INK)
    if check:
        ax.text(x, 4.86, CHECK_MARK, ha='center', va='bottom', fontsize=16, fontweight='bold', color=INK,
                fontfamily=CHECK_FONT)


def box_with_mean(ax, values, x, color):
    """Box plot (median, IQR, whiskers to 1.5 x IQR, open circles beyond) with
    the mean and its 95% CI on top as a diamond and a bar. On the dark gray
    fill the median, diamond and CI bar are white. Returns the plotted statistics."""
    n, mean = len(values), values.mean()
    half = stats.t.ppf(.975, n - 1) * values.std(ddof=1) / np.sqrt(n)
    ci_low, ci_high = mean - half, mean + half
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    white = color == COLORS[1]
    bp = ax.boxplot([np.asarray(values, float)], positions=[x], widths=.34, whis=1.5, patch_artist=True,
                    manage_ticks=False, zorder=2,
                    boxprops=dict(facecolor=color, edgecolor=INK, lw=1.1),
                    medianprops=dict(color='#FFFFFF' if white else INK, lw=2.2, solid_capstyle='butt'),
                    whiskerprops=dict(color=INK, lw=1.1), capprops=dict(color=INK, lw=1.1),
                    flierprops=dict(marker='o', markersize=3.2, markerfacecolor='none',
                                    markeredgecolor=INK, markeredgewidth=.7))
    ax.plot([x, x], [ci_low, ci_high], color=INK, lw=CI_LW, solid_capstyle='butt', zorder=6 if white else 6.1)
    if white:
        # Redraw the box outline over the ends of the white median line.
        ax.add_patch(PathPatch(bp['boxes'][0].get_path(), facecolor='none', edgecolor=INK, lw=1.1, zorder=2.5))
        # The part of the CI bar that lies on the box is covered in white; the rest stays black.
        inside = max(ci_low, q1), min(ci_high, q3)
        if inside[1] > inside[0]:
            ax.plot([x, x], inside, color='#FFFFFF', lw=CI_LW, solid_capstyle='butt', zorder=6.1)
    # On the dark fill the white diamond has no edge and is drawn at the outer size of the edged one.
    on_dark = white and q1 < mean < q3
    ax.plot([x], [mean], marker='D', ls='none', zorder=6.3, markerfacecolor='white', markeredgecolor=INK,
            markersize=MEAN_SIZE + MEAN_EDGE if on_dark else MEAN_SIZE, markeredgewidth=0 if on_dark else MEAN_EDGE)
    return dict(n=n, mean=mean, mean_ci95_low=ci_low, mean_ci95_high=ci_high, q1=q1, median=median, q3=q3,
                whisker_low=bp['whiskers'][0].get_ydata()[1], whisker_high=bp['whiskers'][1].get_ydata()[1],
                n_beyond_whiskers=len(bp['fliers'][0].get_ydata()))


def mean_ci_handle():
    return Line2D([0], [0], marker='D', color=INK, markerfacecolor='white', markersize=MEAN_SIZE,
                  markeredgewidth=MEAN_EDGE, lw=CI_LW, label='Mean (95% CI)')
