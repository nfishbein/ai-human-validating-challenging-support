"""
13_label_x_outcome_empathy_vs_helpfulness.py: did the authorship label change
empathy ratings more than helpfulness ratings? (exploratory, not
preregistered; Table S4 and the label x outcome result in the main text)

Sample: general sample (N = 383). Long-format OLS, rating ~ label * outcome,
with SEs clustered by participant, for each scenario and pooled over the four
scenarios, on the z scale and on the raw 0-4 scale. P values are two-tailed.
BH across the four scenarios. The pooled model is a single test and is not
adjusted.

Writes output/13_label_x_outcome_empathy_vs_helpfulness.csv and .txt.
"""
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

import utils

gen = utils.select_sample(utils.load_analysis_data(), "general")
assert len(gen) == 383, len(gen)

FOCAL = "human_label:outcome"
# Outcome code: empathy = 0, helpfulness = 1. Both are the ratings averaged
# over the validating and challenging responses, as in H5.
OUTCOMES = [("empathy", "avg_empathy", 0), ("helpfulness", "avg_helpful", 1)]


def long_format(data, i):
    """Two rows per participant for scenario i: one empathy row (outcome = 0)
    and one helpfulness row (outcome = 1). Each outcome is z-scored within the
    scenario over all its non-missing values in the general sample, before
    participants lacking the other outcome are dropped."""
    s = data[["participant_id", "framing_human", f"sc{i}_avg_empathy", f"sc{i}_avg_helpful"]].copy()
    for _, col, _ in OUTCOMES:
        s[f"{col}_z"] = utils.zscore(s[f"sc{i}_{col}"])
    s = s.dropna()
    parts = [s[["participant_id"]].assign(human_label=s["framing_human"], outcome=code,
                                          rating=s[f"sc{i}_{col}"], rating_z=s[f"{col}_z"], scenario=i)
             for _, col, code in OUTCOMES]
    return pd.concat(parts, ignore_index=True)


def row_from(fit, term, **meta):
    """Coefficient, clustered SE, 95% CI and two-sided P of one term."""
    r = utils.extract(fit, term, "ols", meta)
    for k in ("or_", "or_ci_low", "or_ci_high"):
        r.pop(k, None)
    r["p_two_sided"] = r.pop("p")
    return r


longs = {i: long_format(gen, i) for i in range(1, 5)}

# --- Per scenario ---
# The model is saturated (2 x 2 cells), so the coefficients are contrasts of
# cell means:
#   human_label               = label effect (human - AI) on empathy
#   human_label + interaction = label effect on helpfulness
#   interaction b             = helpfulness label effect - empathy label effect
# A negative b means the label raised empathy more than helpfulness. BH across
# the four scenarios, separately for the z scale and the raw 0-4 scale.
rows = []
for scale, y in [("z", "rating_z"), ("raw 0–4", "rating")]:
    g = []
    for i in range(1, 5):
        L = longs[i]
        formula = f"{y} ~ human_label * outcome"
        fit = utils.fit_ols_cluster(formula, L, groups=L["participant_id"])
        r = row_from(fit, FOCAL, analysis="per_scenario", scale=scale,
                     scenario=utils.SCENARIO_NAMES[i],
                     formula=formula, se_type="cluster(participant_id)",
                     n=L["participant_id"].nunique(), n_obs=len(L), bh_family=f"per_scenario_{scale}")
        r["label_effect_empathy"] = float(fit.params["human_label"])
        r["label_effect_helpfulness"] = float(fit.params["human_label"] + fit.params[FOCAL])
        m = L.groupby(["outcome", "human_label"])[y].mean()
        assert abs(r["coef"] - ((m[1, 1] - m[1, 0]) - (m[0, 1] - m[0, 0]))) < 1e-10
        g.append(r)
    for r, pb in zip(g, multipletests([r["p_two_sided"] for r in g], method="fdr_bh")[1]):
        r["p_bh"] = pb
    rows += g

# --- Pooled over the four scenarios ---
# The four scenarios' long data stacked (up to 8 rows per participant), with
# scenario fixed effects. The z scores are the per-scenario z scores, not
# re-standardized after pooling.
stack = pd.concat(longs.values(), ignore_index=True)
for scale, y in [("z", "rating_z"), ("raw 0–4", "rating")]:
    formula = f"{y} ~ human_label * outcome + C(scenario)"
    fit = utils.fit_ols_cluster(formula, stack, groups=stack["participant_id"])
    r = row_from(fit, FOCAL, analysis="pooled", scale=scale, scenario="Pooled (all 4 scenarios)",
                 formula=formula,
                 se_type="cluster(participant_id)", n=stack["participant_id"].nunique(),
                 n_obs=len(stack), bh_family="none (single test)")
    r["label_effect_empathy"] = float(fit.params["human_label"])
    r["label_effect_helpfulness"] = float(fit.params["human_label"] + fit.params[FOCAL])
    r["p_bh"] = np.nan
    rows.append(r)

t = pd.DataFrame(rows)
t.insert(0, "status", "exploratory, not preregistered")
t["tails"] = 2
t.to_csv(utils.OUTPUT_DIR / "13_label_x_outcome_empathy_vs_helpfulness.csv", index=False)

# --- Summary in Table S4 layout ---
fp = lambda x: utils.fmt_p(x, "").lstrip("=")
n2 = lambda x: "0.00" if round(x, 2) == 0 else f"{x:.2f}"   # no negative zero
z, raw = t[t.scale == "z"].reset_index(drop=True), t[t.scale == "raw 0–4"].reset_index(drop=True)
out = ["13_label_x_outcome_empathy_vs_helpfulness (exploratory; general sample, N = 383)",
       "OLS, SEs clustered by participant; two-tailed; P_BH across the 4 scenarios (pooled row unadjusted).", "",
       "Table S4: Scenario | z: label effect empathy | z: label effect helpfulness | z: b | 95% CI | P_BH"
       " | raw: b | 95% CI | P_BH"]
for k in range(len(z)):
    a, b = z.iloc[k], raw.iloc[k]
    pz = fp(a.p_bh) if a.analysis == "per_scenario" else fp(a.p_two_sided) + " (unadjusted)"
    pr = fp(b.p_bh) if b.analysis == "per_scenario" else fp(b.p_two_sided) + " (unadjusted)"
    rid = f"ST4-0{k + 1}"
    out.append(f"  {rid} {a.scenario} | {n2(a.label_effect_empathy)} | {n2(a.label_effect_helpfulness)} | "
               f"{n2(a.coef)} | [{n2(a.ci_low)}, {n2(a.ci_high)}] | {pz} | {n2(b.coef)} | "
               f"[{n2(b.ci_low)}, {n2(b.ci_high)}] | {pr}   (n = {a.n}, {a.n_obs} rows)")
zp, zs = z[z.analysis == "pooled"].iloc[0], z[z.analysis == "per_scenario"]
out += ["",
        f"R-EXP-labelxoutcome-pooled: human label raised empathy by {zp.label_effect_empathy:.2f} SD and "
        f"helpfulness by {zp.label_effect_helpfulness:.2f} SD (label x outcome b={zp.coef:.2f}, 95% CI "
        f"{zp.ci_low:.2f} to {zp.ci_high:.2f}; {utils.fmt_p(zp.p_two_sided)})",
        f"R-EXP-labelxoutcome-sc: b={zs.coef.min():.2f} to {zs.coef.max():.2f}; "
        f"P_BH={fp(zs.p_bh.min())}-{fp(zs.p_bh.max())}"]
txt = "\n".join(out) + "\n"
(utils.OUTPUT_DIR / "13_label_x_outcome_empathy_vs_helpfulness.txt").write_text(txt, encoding="utf-8")
print(txt)
