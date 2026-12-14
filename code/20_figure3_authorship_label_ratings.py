"""
Figure 3: helpfulness and empathy ratings by authorship label condition.

General sample (N = 383). Each participant's ratings of the validating and the
challenging response are averaged within a scenario. Box plots compare the
AI-labeled and the human-labeled condition; d is Cohen's d (human - AI) with
its 95% CI.

Writes
  output/figures/figure3_authorship_label_ratings.png and .pdf
  output/20_figure3_authorship_label_ratings__plotted_values.csv
      one row per box; d, its CI and P_BH repeat on the two boxes of a pair
"""
import pandas as pd
from scipy import stats

import utils
import figure_style as S

NAME = 'figure3_authorship_label_ratings'
OUTCOMES = {'Helpfulness': 'avg_helpful', 'Empathy': 'avg_empathy'}

data = utils.select_sample(utils.load_analysis_data(), 'general')


def ratings(code, column, lab):
    return data.loc[data.framing_human == lab, f'sc{code}_{column}'].dropna()


tests = []
for outcome, column in OUTCOMES.items():
    for code in S.SCENARIO_ORDER:
        ai, human = ratings(code, column, 0), ratings(code, column, 1)
        d = utils.cohens_d_indep(ai, human)
        d_low, d_high = utils.d_indep_ci(d, len(ai), len(human))
        # Welch t test, one-tailed: ratings were predicted to be higher in the human-labeled condition.
        p = utils.one_tailed_p(stats.ttest_ind(ai, human, equal_var=False).pvalue, d, +1)
        tests.append(dict(outcome=outcome, scenario_code=code, d_human_minus_ai=d, d_ci95_low=d_low,
                          d_ci95_high=d_high, p=p))
# Benjamini-Hochberg across the four scenarios, separately for each outcome.
tests = utils.bh(pd.DataFrame(tests), family_col='outcome')
tests['significant'] = tests.p_bh < S.ALPHA
# Check mark: preregistered prediction supported. The preregistered hypothesis about these
# ratings concerns empathy, so only the empathy comparisons carry one.
tests['check_mark'] = tests.significant & (tests.outcome == 'Empathy')
tests = tests.drop(columns='p').set_index(['outcome', 'scenario_code'])

fig, ax = S.ratings_axes('Scenario-average rating (0–4)')
rows = []
for s, code in enumerate(S.SCENARIO_ORDER):
    for o, (outcome, column) in enumerate(OUTCOMES.items()):
        x, test = S.pair_center(s, o), tests.loc[(outcome, code)]
        for lab, offset in [(0, -.2), (1, .2)]:
            box = S.box_with_mean(ax, ratings(code, column, lab), x + offset, S.COLORS[lab])
            rows.append(dict(outcome=outcome, scenario=utils.SCENARIO_NAMES[code], condition=S.CONDITION[lab],
                             **box, **test))
        S.effect_size(ax, x, test.d_human_minus_ai, test.d_ci95_low, test.d_ci95_high, test.significant,
                      test.check_mark)
    S.scenario_label(fig, ax, s, utils.SCENARIO_NAMES[code], .50, fontsize=14, fontweight='bold')
S.ratings_legend(fig, [S.condition_handle(0), S.condition_handle(1)])
S.save(fig, NAME)

values = pd.DataFrame(rows)
values.to_csv(utils.OUTPUT_DIR / f'20_{NAME}__plotted_values.csv', index=False)
print(values[['outcome', 'scenario', 'condition', 'n', 'mean', 'median', 'd_human_minus_ai', 'p_bh',
              'check_mark']].to_string(index=False))
