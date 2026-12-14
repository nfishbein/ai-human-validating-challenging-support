"""
Figure 5: helpfulness ratings by preference for a human versus an AI
psychotherapist, in the AI-labeled and the human-labeled condition.

General sample pooled with the mental health specialist sample (N = 419). For
each scenario (panels a-d), helpfulness averaged over the two responses is
regressed on authorship label, therapist preference (z-scored) and their
interaction, adjusting for sample (OLS, HC3 standard errors). Lines show
predicted helpfulness with 95% CIs; points show participants. Each panel
gives the interaction effect (b per SD) with its 95% CI and, at the line
ends, the simple slope of preference within each condition.

Writes
  output/figures/figure5_therapist_preference_helpfulness.png and .pdf
  output/22_figure5_therapist_preference_helpfulness__plotted_values.csv   interaction effects and simple slopes
  output/22_figure5_therapist_preference_helpfulness__plotted_lines.csv    predicted helpfulness and its 95% CI
  output/22_figure5_therapist_preference_helpfulness__plotted_points.csv   participants, before and after jitter
"""
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

import utils
import figure_style as S

NAME = 'figure5_therapist_preference_helpfulness'
MODEL = 'helpfulness ~ framing_human * guidance_aiper_z + sample_clinician'
# The simple slope of preference is b[preference] in the AI-labeled condition (framing_human = 0)
# and b[preference] + b[interaction] in the human-labeled condition.
ESTIMATES = {'Interaction effect': 'framing_human:guidance_aiper_z',
             'Simple slope, AI-labeled': 'guidance_aiper_z',
             'Simple slope, human-labeled': 'guidance_aiper_z + framing_human:guidance_aiper_z'}
SLOPE = {0: 'Simple slope, AI-labeled', 1: 'Simple slope, human-labeled'}

data = utils.select_sample(utils.load_analysis_data(), 'general+specialist')
# guidance_aiper: -2 = strongly prefer a human psychotherapist ... +2 = strongly prefer an AI psychotherapist.
mean, sd = data.guidance_aiper.mean(), data.guidance_aiper.std(ddof=0)
data['guidance_aiper_z'] = (data.guidance_aiper - mean) / sd

tests, lines, points = [], [], []
# Scenarios in data order (1-4): the jitter below is drawn in this order.
for code in sorted(S.SCENARIO_ORDER):
    sub = data.assign(scenario_code=code, helpfulness=data[f'sc{code}_avg_helpful'])[
        ['scenario_code', 'participant_id', 'framing_human', 'guidance_aiper', 'guidance_aiper_z',
         'sample_clinician', 'helpfulness']].dropna()
    fit = utils.fit_ols(MODEL, sub)
    for estimate, contrast in ESTIMATES.items():
        test = fit.t_test(contrast)
        b, se = test.effect.item(), test.sd.item()
        # The interaction is tested one-tailed: the human-label advantage was predicted to be larger
        # for people who prefer a human psychotherapist, which is a negative interaction.
        p = utils.one_tailed_p(test.pvalue.item(), b, -1 if estimate == 'Interaction effect' else 0)
        tests.append(dict(scenario_code=code, estimate=estimate, n=len(sub), b=b, ci95_low=b - 1.96 * se,
                          ci95_high=b + 1.96 * se, p=p))
    for lab in (0, 1):
        # Predictions across the preference scale, with sample held at its mix in this model.
        grid = pd.DataFrame({'scenario_code': code, 'framing_human': lab, 'guidance_aiper': np.linspace(-2, 2, 161),
                             'sample_clinician': sub.sample_clinician.mean()})
        grid['guidance_aiper_z'] = (grid.guidance_aiper - mean) / sd
        prediction = fit.get_prediction(grid)
        grid['predicted_helpfulness'] = prediction.predicted_mean
        grid['ci95_low'] = prediction.predicted_mean - 1.96 * prediction.se_mean
        grid['ci95_high'] = prediction.predicted_mean + 1.96 * prediction.se_mean
        lines.append(grid)
        points.append(sub[sub.framing_human == lab])

# Benjamini-Hochberg across the four scenarios, separately for the three estimates.
tests = utils.bh(pd.DataFrame(tests), family_col='estimate')
tests['significant'] = tests.p_bh < S.ALPHA
# Check mark: preregistered prediction supported (the interaction).
tests['check_mark'] = tests.significant & (tests.estimate == 'Interaction effect')
lines = pd.concat(lines, ignore_index=True)
points = pd.concat(points, ignore_index=True)
# Points sit left (AI-labeled) or right (human-labeled) of their scale value, with jitter.
rng = np.random.default_rng(20260924)
points['x'] = points.guidance_aiper + points.framing_human.map({0: -.15, 1: .15}) + rng.uniform(-.10, .10, len(points))
points['y'] = points.helpfulness + rng.uniform(-.09, .09, len(points))

# Layout in inches.
PANEL_H, ROW_GAP, TOP, BOTTOM = 2.62, 1.18, 1.22, 1.30
FIG_H = TOP + 2 * PANEL_H + ROW_GAP + BOTTOM
POINT_FILL = {0: '#E4E4E4', 1: '#8F8F8F'}     # the two condition grays, lightened
MARKER = dict(marker='o', markersize=7.5, markeredgecolor=S.INK, markeredgewidth=1.1)
HUMAN_LINE = dict(color=S.COLORS[1], lw=2.6)
# The light gray AI line lies on a wider black line, which gives it a thin black outline.
AI_LINE = dict(color=S.COLORS[0], lw=2.6, solid_capstyle='projecting')
AI_OUTLINE = dict(color=S.INK, lw=2.6 + 2 * .8, solid_capstyle='projecting')

fig, axes = plt.subplots(2, 2, figsize=(S.FIG_WIDTH, FIG_H))
fig.subplots_adjust(left=.075, right=.98, top=1 - TOP / FIG_H, bottom=BOTTOM / FIG_H, wspace=.13,
                    hspace=ROW_GAP / PANEL_H)
for i, (ax, code) in enumerate(zip(axes.flat, S.SCENARIO_ORDER)):
    test = tests[tests.scenario_code == code].set_index('estimate')
    line = {lab: lines[(lines.scenario_code == code) & (lines.framing_human == lab)] for lab in (0, 1)}
    for lab in (0, 1):
        pts = points[(points.scenario_code == code) & (points.framing_human == lab)]
        ax.scatter(pts.x, pts.y, s=11, facecolors=[POINT_FILL[lab]], edgecolors=[to_rgba(S.INK, .60)],
                   linewidths=.35, zorder=1)
    # 95% CI: a gray fill in the human-labeled condition, dashed bounds in the AI-labeled condition.
    ax.fill_between(line[1].guidance_aiper, line[1].ci95_low, line[1].ci95_high, color=S.COLORS[1], alpha=.16, lw=0,
                    zorder=2)
    for bound in (line[0].ci95_low, line[0].ci95_high):
        ax.plot(line[0].guidance_aiper, bound, color=S.COLORS[1], lw=.9, ls=(0, (3.2, 2.2)), dash_capstyle='butt',
                zorder=3)
    ax.plot(line[1].guidance_aiper, line[1].predicted_helpfulness, zorder=4, **HUMAN_LINE)
    ax.plot(line[0].guidance_aiper, line[0].predicted_helpfulness, zorder=4.2, **AI_OUTLINE)
    ax.plot(line[0].guidance_aiper, line[0].predicted_helpfulness, zorder=4.3, **AI_LINE)
    for lab in (0, 1):
        at_scale_values = line[lab].iloc[::40]
        ax.plot(at_scale_values.guidance_aiper, at_scale_values.predicted_helpfulness, ls='none',
                markerfacecolor=S.COLORS[lab], zorder=5.1 if lab == 0 else 5, clip_on=False, **MARKER)
    ax.set_ylim(-.15, 4.15)
    ax.set_xlim(-2.4, 4.0)                      # the space right of +2 holds the simple slopes
    ax.set_yticks(range(5))
    ax.spines['left'].set_bounds(0, 4)
    ax.spines['bottom'].set_bounds(-2.4, 2.4)
    ax.set_xticks([-2, -1, 0, 1, 2], ['−2', '−1', '0', '1', '2'])
    ax.tick_params(length=3, color=S.AXIS, labelsize=S.FS)
    ax.set_title(f"{'abcd'[i]}  {utils.SCENARIO_NAMES[code]}", loc='left', fontsize=14, fontweight='bold', pad=30)
    r = test.loc['Interaction effect']
    text = ax.text(0, 1.04, f'Interaction effect = {S.num(r.b)}{S.SIG_MARK if r.significant else ""} '
                            f'[{S.num(r.ci95_low)}, {S.num(r.ci95_high)}]',
                   transform=ax.transAxes, ha='left', fontsize=S.FS_SMALL, color=S.INK)
    if r.check_mark:
        ax.annotate(f'  {S.CHECK_MARK}', xy=(1, 0), xycoords=text, ha='left', va='bottom', fontsize=S.FS_SMALL,
                    fontweight='bold', color=S.INK, fontfamily=S.CHECK_FONT)
    # Simple slopes at the line ends, moved apart if they would be closer than one line of text.
    y = {lab: line[lab].predicted_helpfulness.iloc[-1] for lab in (0, 1)}
    gap = (S.FS_SMALL + 4) * 4.3 / (PANEL_H * 72)
    low, high = sorted(y, key=y.get)
    if y[high] - y[low] < gap:
        middle = (y[high] + y[low]) / 2
        y[low], y[high] = middle - gap / 2, middle + gap / 2
    for lab in (0, 1):
        r = test.loc[SLOPE[lab]]
        ax.text(2.32, y[lab], f"{('AI', 'Human')[lab]}: b = {S.num(r.b)}{S.SIG_MARK if r.significant else ''}",
                ha='left', va='center', fontsize=S.FS_SMALL, fontweight='bold', color=S.INK, zorder=5,
                path_effects=[pe.withStroke(linewidth=2.5, foreground='white')])
    if i >= 2:
        kw = dict(transform=ax.get_xaxis_transform(), va='top', fontsize=S.FS_SMALL, linespacing=1.15)
        ax.text(-2, -.135, 'Strongly\nprefer human', ha='left', multialignment='left', **kw)
        ax.text(0, -.135, 'No\npreference', ha='center', multialignment='center', **kw)
        ax.text(2, -.135, 'Strongly\nprefer AI', ha='right', multialignment='right', **kw)

handles = [(Line2D([0], [0], **AI_OUTLINE), Line2D([0], [0], markerfacecolor=S.COLORS[0], **AI_LINE, **MARKER)),
           Line2D([0], [0], markerfacecolor=S.COLORS[1], **HUMAN_LINE, **MARKER)]
fig.legend(handles=handles, labels=[S.LEGEND_LABEL[0], S.LEGEND_LABEL[1]],
           handler_map={tuple: HandlerTuple(ndivide=1, pad=0)}, loc='upper left',
           bbox_to_anchor=(.058, 1 - .135 / FIG_H), frameon=False, ncol=2, fontsize=S.FS_SMALL, handlelength=5.3248,
           columnspacing=1.8)
fig.text(.022, (BOTTOM + PANEL_H + ROW_GAP / 2) / FIG_H, 'Scenario-average helpfulness (0–4)', rotation=90,
         va='center', fontsize=S.FS)
fig.text((.075 + .98) / 2, .20 / FIG_H, 'Preference for a human versus AI psychotherapist', ha='center',
         fontsize=S.FS)
S.save(fig, NAME)

for table in (tests, lines, points):
    table.insert(0, 'scenario', table.scenario_code.map(utils.SCENARIO_NAMES))
    if 'framing_human' in table:
        table.insert(1, 'condition', table.framing_human.map(S.CONDITION))
out = f'{utils.OUTPUT_DIR}/22_{NAME}__plotted'
tests.drop(columns=['scenario_code', 'p']).to_csv(f'{out}_values.csv', index=False)
lines[['scenario', 'condition', 'guidance_aiper', 'predicted_helpfulness', 'ci95_low', 'ci95_high']].to_csv(
    f'{out}_lines.csv', index=False)
points[['scenario', 'condition', 'participant_id', 'guidance_aiper', 'helpfulness', 'x', 'y']].to_csv(
    f'{out}_points.csv', index=False)
print(tests.drop(columns=['scenario_code', 'p']).to_string(index=False))
