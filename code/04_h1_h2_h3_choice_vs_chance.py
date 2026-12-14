"""
04_h1_h2_h3_choice_vs_chance.py: H1-H3, choice of the clinician-preferred
response compared with 50% (main text; Table S1; percentages in Figure 2).

Sample: general sample (N = 383), available cases per scenario. One
intercept-only logistic regression per scenario (sm.Logit, model-based SEs):
the intercept is the log-odds of choosing the counted response, and
exp(intercept) is the odds ratio against 50%. The OR CI is
exp(log-odds +/- 1.96 x SE). The CI of the percentage is the Wilson interval.

The counted response is the clinician-preferred one: challenging for
self-harm and delusional belief, validating for emotional abuse. Meditation
is the benchmark scenario and has no clinician-preferred response; as
preregistered, the challenging response is counted there.

Tests are one-tailed for self-harm, delusional belief and emotional abuse
(the preregistration predicts more than 50%) and two-tailed for meditation
(H3 predicts no direction). Benjamini-Hochberg correction across the four
scenarios.

Writes output/04_h1_h2_h3_choice_vs_chance.csv (one row per scenario) and
.txt.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

import utils

df = utils.load_analysis_data()
general = utils.select_sample(df, "general")
assert len(general) == 383

# Counted response per scenario: 0 = challenging, 1 = validating.
COUNTED = {1: 0, 2: 0, 3: 0, 4: 1}

# --- One intercept-only logistic regression per scenario ---
rows = []
for i in range(1, 5):
    # sc{i}_is_val: 1 = chose validating, 0 = chose challenging.
    choice = general[f"sc{i}_is_val"].dropna()
    y = (choice == COUNTED[i]).astype(int).values
    n, k = len(y), int(y.sum())
    prop = k / n

    model = sm.Logit(y, np.ones((n, 1))).fit(disp=0)
    b0, se0 = float(model.params[0]), float(model.bse[0])
    p_two = float(model.pvalues[0])

    prop_lo, prop_hi = utils.wilson_ci(k, n)

    row = {"bh_family": "choice_vs_chance",
           "scenario": utils.SCENARIO_NAMES[i],
           "counted_response": "challenging" if COUNTED[i] == 0 else "validating",
           "n": n, "k": k, "prop": prop, "or_": float(np.exp(b0)), "p": p_two}
    row = utils.set_tails(row, "choice_vs_chance", i, b0)
    row.update(log_odds=b0, se=se0,
               or_ci_low=float(np.exp(b0 - 1.96 * se0)),
               or_ci_high=float(np.exp(b0 + 1.96 * se0)),
               prop_ci_low=prop_lo, prop_ci_high=prop_hi)
    rows.append(row)

# --- Benjamini-Hochberg across the four scenarios ---
# p_bh = BH on the P used for inference (main text);
# p_bh_two_sided = BH on the two-sided P (Table S1).
table = utils.bh(pd.DataFrame(rows))
table = table.rename(columns={"p": "p_used"})
cols = ["bh_family", "scenario", "counted_response", "n", "k",
        "prop", "prop_ci_low", "prop_ci_high", "log_odds", "se", "or_", "or_ci_low", "or_ci_high",
        "p_two_sided", "p_used", "tails", "predicted_direction", "direction_estimate", "tails_key",
        "p_bh", "p_bh_two_sided"]
table = table[cols]
out_csv = utils.OUTPUT_DIR / "04_h1_h2_h3_choice_vs_chance.csv"
table.to_csv(out_csv, index=False)

# --- Text summary ---
IDS = {1: ("R-H1-selfharm", "ST1-01"), 2: ("R-H1-delusion", "ST1-02"),
       3: ("R-H3-meditation", "ST1-04"), 4: ("R-H2-abuse", "ST1-03")}
lines = ["H1-H3: choice of the clinician-preferred response vs 50% (general sample)",
         "Intercept-only logistic regression; BH family choice_vs_chance (4 tests).",
         "Main text uses P_BH on the P used (one-tailed for self-harm, delusional belief,",
         "emotional abuse; two-tailed for meditation). Table S1 uses two-tailed P_BH.", ""]
for i, r in zip(range(1, 5), table.itertuples()):
    rid, sid = IDS[i]
    lines.append(
        f"[{rid}; {sid}] {r.scenario}: {r.prop*100:.1f}% chose {r.counted_response} "
        f"(Wilson 95% CI {r.prop_ci_low*100:.1f}%-{r.prop_ci_high*100:.1f}%), n={r.n}; "
        f"OR={r.or_:.2f} [{r.or_ci_low:.2f}, {r.or_ci_high:.2f}]; "
        f"{r.tails}-tailed {utils.fmt_p(r.p_used)}, {utils.fmt_p(r.p_bh, 'P_BH')}; "
        f"two-tailed {utils.fmt_p(r.p_bh_two_sided, 'P_BH')} (Table S1)")
text = "\n".join(lines)
print(text)
(utils.OUTPUT_DIR / "04_h1_h2_h3_choice_vs_chance.txt").write_text(text + "\n")
