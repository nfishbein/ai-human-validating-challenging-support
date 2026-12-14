"""
Figure 2: response chosen in each scenario, overall and by authorship label condition.

General sample (N = 383). Bars show the percentage of participants choosing
the clinician-preferred response (challenging for self-harm and delusional
belief, validating for emotional abuse) with 95% Wilson CIs. The benchmark
scenario (meditation) has no clinician-preferred response; its bars show the
percentage choosing the challenging response. Panel a: all participants.
Panel b: AI-labeled and human-labeled condition.

Writes
  output/figures/figure2_response_preferences.png and .pdf
  output/19_figure2_response_preferences__plotted_values.csv
      one row per bar; P_BH is the test against 50% in panel a and the
      comparison of the two label conditions in panel b
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

import utils
import figure_style as S

NAME = 'figure2_response_preferences'
# The response whose percentage each scenario's bars show.
COUNTED = {code: S.PREFERRED.get(code, 'challenging') for code in S.SCENARIO_ORDER}
GROUPS = {'All participants': [0, 1], S.CONDITION[0]: [0], S.CONDITION[1]: [1]}

data = utils.select_sample(utils.load_analysis_data(), 'general')

bars, tests = [], []
for code in S.SCENARIO_ORDER:
    sub = data[[f'sc{code}_is_val', 'framing_human']].dropna()
    chose = sub[f'sc{code}_is_val'].map({1: 'validating', 0: 'challenging'})
    sub['counted'] = (chose == COUNTED[code]).astype(int)
    # Against 50%: intercept-only logistic regression. One-tailed where a clinician-preferred
    # response was predicted to be chosen by the majority; two-tailed for the benchmark scenario.
    fit = smf.logit('counted ~ 1', sub).fit(disp=0)
    p_50 = utils.one_tailed_p(fit.pvalues['Intercept'], fit.params['Intercept'], +1 if code in S.PREFERRED else 0)
    # Between label conditions: logistic regression on the authorship label, two-tailed.
    p_label = utils.fit_logistic('counted ~ framing_human', sub).pvalues['framing_human']
    tests += [dict(panel='a', scenario_code=code, p=p_50), dict(panel='b', scenario_code=code, p=p_label)]
    for group, labels in GROUPS.items():
        counted = sub.counted[sub.framing_human.isin(labels)]
        k, n = int(counted.sum()), len(counted)
        low, high = utils.wilson_ci(k, n)
        bars.append(dict(panel='a' if group == 'All participants' else 'b', scenario_code=code,
                         scenario=utils.SCENARIO_NAMES[code], counted_response=COUNTED[code], group=group,
                         k=k, n=n, percent=100 * k / n, ci95_low=100 * low, ci95_high=100 * high))
# Benjamini-Hochberg across the four scenarios, separately for the two kinds of test.
tests = utils.bh(pd.DataFrame(tests), family_col='panel').drop(columns='p')
values = pd.DataFrame(bars).merge(tests, on=['panel', 'scenario_code'])
values['significant'] = values.p_bh < S.ALPHA
# Check mark (panel a): preregistered prediction supported. A clinician-preferred response was
# predicted to be chosen by more than 50%; in the benchmark scenario, neither response was
# predicted to be chosen more often than chance.
values['check_mark'] = (values.panel == 'a') & (values.significant == values.scenario_code.isin(S.PREFERRED))

# Layout in inches.
FIG_H, AX_W, AX_H, AX_BOTTOM = 6.55, 5.78, 4.45, .98
AX_LEFT = {'a': 1.02, 'b': S.FIG_WIDTH - .12 - AX_W}
TITLE = {'a': r'$\bf{a}$ Choices across all participants', 'b': r'$\bf{b}$ Choices by authorship label'}
EDGE_LW, ERROR_LW, CAP = 1.1, 1.2, 3.5
CHANCE = dict(color='#888888', lw=1, ls=(0, (4, 3)))

fig = plt.figure(figsize=(S.FIG_WIDTH, FIG_H), facecolor='white')
axes = {}
for panel, left in AX_LEFT.items():
    ax = axes[panel] = fig.add_axes([left / S.FIG_WIDTH, AX_BOTTOM / FIG_H, AX_W / S.FIG_WIDTH, AX_H / FIG_H])
    ax.set_ylim(0, 104)
    ax.spines['left'].set_bounds(0, 100)
    ax.set_xlim(-.5, 3.5)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.tick_params(axis='y', length=3, color=S.AXIS, labelsize=S.FS)
    ax.tick_params(axis='x', length=0, pad=8, labelsize=S.FS_SMALL)
    ax.axhline(50, zorder=3, **CHANCE)
    fig.text(left / S.FIG_WIDTH, (AX_BOTTOM + AX_H + .80) / FIG_H, TITLE[panel], fontsize=14.5)
axes['a'].set_ylabel('% of participants choosing the clinician-preferred response', fontsize=S.FS, labelpad=9)


def bar(ax, x, width, color, r):
    """One bar with its 95% CI and, inside it, its percentage."""
    # The outline is drawn inside the bar, so that the bar's outer edge is exactly at its value:
    # dx and dy are half the outline width in data units.
    dx, dy = (EDGE_LW / 2 / 72) / AX_W * 4, (EDGE_LW / 2 / 72) / AX_H * 104
    ax.bar(x, r.percent - dy, width=width - 2 * dx, color=color, zorder=2, edgecolor=S.INK, lw=EDGE_LW)
    if color == S.COLORS[1]:
        # Dark gray bar: the error bar is white where it lies on the bar and black above it.
        top = r.percent - 2 * dy
        for y0, y1, cap_y, c in [(r.ci95_low, top, r.ci95_low, '#FFFFFF'), (top, r.ci95_high, r.ci95_high, S.INK)]:
            ax.plot([x, x], [y0, y1], color=c, lw=ERROR_LW, solid_capstyle='butt', zorder=4)
            ax.plot([x], [cap_y], marker='_', markersize=2 * CAP, markeredgewidth=ERROR_LW, color=c, ls='none',
                    zorder=4)
    else:
        ax.errorbar(x, r.percent, yerr=[[r.percent - r.ci95_low], [r.ci95_high - r.percent]], fmt='none',
                    ecolor=S.INK, elinewidth=ERROR_LW, capsize=CAP, capthick=ERROR_LW, zorder=4)
    ax.text(x, r.percent - 12, f'{r.percent:.1f}%', ha='center', va='center', fontsize=S.FS, fontweight='bold',
            color='#FFFFFF' if color in S.DARK_FILLS else S.INK, zorder=5)


rows = values.set_index(['scenario_code', 'group'])
for x, code in enumerate(S.SCENARIO_ORDER):
    if code == S.MEDITATION:
        for ax in axes.values():
            S.benchmark_band(ax, x - .5, x + .5)
    # Panel a: one bar, in the color of the response it counts.
    ax, r = axes['a'], rows.loc[(code, 'All participants')]
    bar(ax, x, .55, S.COLORS[COUNTED[code]], r)
    if r.significant:
        # Bracket from the 50% line to the top of the bar.
        bx = x + .36
        ax.plot([bx - .06, bx, bx, bx - .06], [50, 50, r.percent, r.percent], lw=1, color=S.INK, zorder=5)
        ax.text(bx + .04, (50 + r.percent) / 2, S.SIG_MARK, ha='left', va='center', fontsize=18, fontweight='bold',
                color=S.INK)
    if r.check_mark:
        ax.text(x, r.ci95_high + 2.5, S.CHECK_MARK, ha='center', va='bottom', fontsize=18, fontweight='bold',
                color=S.INK, fontfamily=S.CHECK_FONT)
    # Panel b: one bar per label condition, joined by a bracket with the result of their comparison.
    ax, pair = axes['b'], [rows.loc[(code, S.CONDITION[lab])] for lab in (0, 1)]
    for lab, side in [(0, -1), (1, 1)]:
        bar(ax, x + side * .232, .44, S.COLORS[lab], pair[lab])
    y = max(pair[0].ci95_high, pair[1].ci95_high) + 3.5
    for side in (-1, 1):
        ax.plot([x + side * .232, x + side * .232, x + side * .095], [y - 1.3, y, y], lw=1, color=S.INK, zorder=5)
    ax.text(x, y, S.SIG_MARK if pair[0].significant else 'ns', ha='center', va='center', fontsize=S.FS_SMALL,
            color=S.INK)

ticklabels = [f'{utils.SCENARIO_NAMES[code]}\n({S.PREFERRED[code]})' if code in S.PREFERRED
              else f'{utils.SCENARIO_NAMES[code]}\n(benchmark;\n% challenging)' for code in S.SCENARIO_ORDER]
legend = dict(loc='lower left', bbox_to_anchor=(0, 1.03), frameon=False, fontsize=S.FS_SMALL, handlelength=2.0,
              columnspacing=1.8, labelspacing=.45, borderaxespad=0)
for ax in axes.values():
    ax.set_xticks(range(4), ticklabels)
axes['a'].legend(handles=[Line2D([0], [0], label='50% (chance)', **CHANCE), S.benchmark_handle(),
                          S.response_handle('challenging'), S.response_handle('validating')], ncol=2, **legend)
axes['b'].legend(handles=[S.condition_handle(0), S.condition_handle(1)], ncol=1, **legend)
S.save(fig, NAME)

values = values.drop(columns='scenario_code')
values.to_csv(utils.OUTPUT_DIR / f'19_{NAME}__plotted_values.csv', index=False)
print(values.to_string(index=False))
