"""
Figure 4: helpfulness and empathy ratings of the validating and the challenging response.

General sample (N = 383), participants who rated both responses of a scenario.
Box plots compare the two responses; d is the paired Cohen's d
(validating - challenging) with its 95% CI.

Writes
  output/figures/figure4_response_type_ratings.png and .pdf
  output/21_figure4_response_type_ratings__plotted_values.csv
      one row per box; d, its CI and P_BH repeat on the two boxes of a pair
"""
import pandas as pd
from scipy import stats

import utils
import figure_style as S

NAME = 'figure4_response_type_ratings'
OUTCOMES = {'Helpfulness': 'helpful_loved_one_c', 'Empathy': 'empathy_c'}
RESPONSES = {'validating': 'val', 'challenging': 'clg'}

data = utils.select_sample(utils.load_analysis_data(), 'general')


def ratings(code, column):
    """Ratings of the two responses (columns validating, challenging), complete pairs only."""
    pair = data[[f'sc{code}_{short}_{column}' for short in RESPONSES.values()]].dropna()
    return pair.set_axis(list(RESPONSES), axis=1)


tests = []
for outcome, column in OUTCOMES.items():
    for code in S.SCENARIO_ORDER:
        pair = ratings(code, column)
        diff = pair.validating - pair.challenging
        d = diff.mean() / diff.std(ddof=1)
        d_low, d_high = utils.d_paired_ci(d, len(pair))
        # Paired t test. One-tailed for helpfulness where there is a clinician-preferred response,
        # which was predicted to be rated as more helpful; two-tailed otherwise.
        predicted = 0
        if outcome == 'Helpfulness' and code in S.PREFERRED:
            predicted = +1 if S.PREFERRED[code] == 'validating' else -1
        p = utils.one_tailed_p(stats.ttest_rel(pair.validating, pair.challenging).pvalue, d, predicted)
        tests.append(dict(outcome=outcome, scenario_code=code, d_validating_minus_challenging=d, d_ci95_low=d_low,
                          d_ci95_high=d_high, p=p))
# Benjamini-Hochberg across the four scenarios, separately for each outcome.
tests = utils.bh(pd.DataFrame(tests), family_col='outcome')
tests['significant'] = tests.p_bh < S.ALPHA
tests = tests.drop(columns='p').set_index(['outcome', 'scenario_code'])

fig, ax = S.ratings_axes('Rating (0–4)')
rows = []
for s, code in enumerate(S.SCENARIO_ORDER):
    for o, (outcome, column) in enumerate(OUTCOMES.items()):
        x, test, pair = S.pair_center(s, o), tests.loc[(outcome, code)], ratings(code, column)
        for response, offset in [('validating', -.2), ('challenging', .2)]:
            box = S.box_with_mean(ax, pair[response], x + offset, S.COLORS[response])
            rows.append(dict(outcome=outcome, scenario=utils.SCENARIO_NAMES[code], response=response, **box, **test))
        S.effect_size(ax, x, test.d_validating_minus_challenging, test.d_ci95_low, test.d_ci95_high, test.significant)
    S.scenario_label(fig, ax, s, utils.SCENARIO_NAMES[code], .50, fontsize=14, fontweight='bold')
    S.scenario_label(fig, ax, s, f"({S.PREFERRED.get(code, 'benchmark')})", .23, fontsize=S.FS)
S.ratings_legend(fig, [S.response_handle('validating'), S.response_handle('challenging')])
S.save(fig, NAME)

values = pd.DataFrame(rows)
values.to_csv(utils.OUTPUT_DIR / f'21_{NAME}__plotted_values.csv', index=False)
print(values[['outcome', 'scenario', 'response', 'n', 'mean', 'median', 'd_validating_minus_challenging',
              'p_bh']].to_string(index=False))
