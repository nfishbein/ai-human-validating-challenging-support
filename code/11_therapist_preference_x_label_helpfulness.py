"""
11_therapist_preference_x_label_helpfulness.py: do attitudes toward therapy
and AI moderate the effect of the authorship label on helpfulness ratings?
(Preregistered moderators; Table S2.)

Sample: general + mental health specialist samples (N = 419).
  1. Authorship label x attitude interaction on scenario-average helpfulness,
     for three attitudes and four scenarios (OLS, HC3 robust SEs, b per SD).
     All three attitudes have a preregistered direction: the main text reports
     the one-tailed P_BH (column p_bh), Table S2 the two-tailed P_BH
     (p_bh_two_sided).
  2. Simple slopes of therapist preference within each label condition
     (exploratory, two-tailed; Table S2).

Writes output/11_therapist_preference_x_label_helpfulness__interaction.csv,
__simple_slopes.csv and output/11_therapist_preference_x_label_helpfulness.txt.
"""
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

import utils

OUT = utils.OUTPUT_DIR
OUT.mkdir(exist_ok=True)
SC = utils.SCENARIO_NAMES
LINES = []


def say(s=""):
    print(s)
    LINES.append(s)


# Moderators, z-scored within these 419 participants:
#   guidance_aiper        therapist preference, -2 (strongly prefer a human
#                         therapist) to +2 (strongly prefer an AI therapist)
#   help_psychotherapist  perceived helpfulness of psychotherapy
#   help_ai               perceived helpfulness of AI chatbots
# Outcome: sc{i}_avg_helpful, the mean of the helpfulness ratings of the
# validating and the challenging response (missing if either is missing).
data = utils.select_sample(utils.load_analysis_data(), "general+specialist")
assert len(data) == 419
MODS = ["guidance_aiper", "help_psychotherapist", "help_ai"]
TAGS = {"guidance_aiper": "R-PREF-x-label", "help_psychotherapist": "R-ATT-x-label",
        "help_ai": "R-ATT-x-label"}
for mod in MODS:
    data[f"{mod}_z"] = utils.zscore(data[mod])

# --- 1. Authorship label x moderator interaction ---
#     avg_helpfulness ~ label * moderator_z + specialist_sample   (label: 0 = AI, 1 = human)
# Focal term: label x moderator_z. A positive b means a larger human-label
# advantage as the moderator increases. Predicted signs (one-tailed):
#   therapist preference: negative (higher = prefers AI)
#   psychotherapy helpfulness: positive
#   AI helpfulness: negative
# BH family: the four scenarios within each moderator.
rows = []
for mod in MODS:
    mz = f"{mod}_z"
    for i in range(1, 5):
        out = f"sc{i}_avg_helpful"
        sub = data[[out, "framing_human", mz, "sample_clinician"]].dropna()
        formula = f"{out} ~ framing_human * {mz} + sample_clinician"
        r = utils.fit_ols(formula, sub)
        row = utils.extract(r, f"framing_human:{mz}", "ols", {
            "bh_family": f"label_x_{mod}", "moderator": mod,
            "moderator_label": utils.MODERATOR_LABELS[mod], "scenario": SC[i],
            "formula": formula, "n": len(sub)})
        rows.append(utils.set_tails(row, f"label_x_{mod}", i, row["coef"]))
inter = utils.bh(pd.DataFrame(rows))
inter.to_csv(OUT / "11_therapist_preference_x_label_helpfulness__interaction.csv", index=False)

say("Authorship label x moderator on scenario-average helpfulness "
    "(OLS, HC3; b per SD; general + specialist samples, N=419)")
for mod in MODS:
    say(f"  [{TAGS[mod]}] {utils.MODERATOR_LABELS[mod]} (predicted sign "
        f"{inter.loc[inter['moderator'] == mod, 'predicted_direction'].iloc[0]}):")
    for _, r in inter[inter["moderator"] == mod].iterrows():
        say(f"    {r['scenario']:<18} n={int(r['n'])}  b={r['coef']:+.2f} [{r['ci_low']:.2f}, "
            f"{r['ci_high']:.2f}]  one-tailed {utils.fmt_p(r['p_bh'], 'P_BH')} (main text); "
            f"two-tailed {utils.fmt_p(r['p_bh_two_sided'], 'P_BH')} (Table S2)")

# --- 2. Simple slopes of therapist preference within each label condition ---
# From the therapist-preference model above:
#   AI label    (label = 0):  b[pref_z]
#   human label (label = 1):  b[pref_z] + b[label x pref_z]
# The SE of each slope comes from the HC3 covariance matrix (c' V c), with
# CI = slope +/- 1.96 SE. P is from statsmodels' t_test on the same contrast,
# which uses the normal distribution for a robust covariance.
# A positive slope in the AI-labeled condition means that a stronger
# preference for a human therapist goes with lower helpfulness ratings there.
# Two-tailed. BH family: the four scenarios within each label condition.
mz = "guidance_aiper_z"
foc = f"framing_human:{mz}"
srows = []
for i in range(1, 5):
    out = f"sc{i}_avg_helpful"
    sub = data[[out, "framing_human", mz, "sample_clinician"]].dropna()
    r = utils.fit_ols(f"{out} ~ framing_human * {mz} + sample_clinician", sub)
    ref = inter[(inter["moderator"] == "guidance_aiper") & (inter["scenario"] == SC[i])].iloc[0]
    assert np.isclose(r.params[foc], ref["coef"]) and np.isclose(r.bse[foc], ref["se"])
    names = list(r.params.index)
    V = r.cov_params().to_numpy()
    for lab, vec in [("AI label", {mz: 1}), ("Human label", {mz: 1, foc: 1})]:
        c = np.array([vec.get(n, 0) for n in names], float)
        est = float(c @ r.params.to_numpy())
        se = float(np.sqrt(c @ V @ c))
        t = r.t_test(c)
        srows.append(dict(scenario=SC[i],
                          condition=lab, n=int(r.nobs), slope=est, se=se,
                          ci_low=est - 1.96 * se, ci_high=est + 1.96 * se,
                          p_two_sided=float(np.squeeze(t.pvalue)),
                          interaction_b=ref["coef"], interaction_p_bh_one_tailed=ref["p_bh"],
                          interaction_p_bh_two_sided=ref["p_bh_two_sided"]))
slopes = pd.DataFrame(srows)
slopes["bh_family"] = "simple_slopes_" + slopes["condition"].str.replace(" ", "_")
slopes["p_bh_two_sided"] = np.nan
for lab, g in slopes.groupby("condition"):
    slopes.loc[g.index, "p_bh_two_sided"] = multipletests(g["p_two_sided"], method="fdr_bh")[1]
slopes.to_csv(OUT / "11_therapist_preference_x_label_helpfulness__simple_slopes.csv", index=False)

say("\nTable S2  Helpfulness by therapist preference within each label condition "
    "(simple slopes; b per SD; two-tailed P_BH; BH within condition)")
for lab in ["AI label", "Human label"]:
    say(f"  {lab}:")
    for _, r in slopes[slopes["condition"] == lab].iterrows():
        say(f"    {r['scenario']:<18} n={int(r['n'])}  b={r['slope']:+.2f} [{r['ci_low']:.2f}, "
            f"{r['ci_high']:.2f}]  {utils.fmt_p(r['p_bh_two_sided'], 'P_BH')}")

(OUT / "11_therapist_preference_x_label_helpfulness.txt").write_text("\n".join(LINES) + "\n",
                                                                       encoding="utf-8")
