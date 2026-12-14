"""
09_specialist_analyses.py: mental health specialist sample compared with the
general sample (preregistered secondary analyses; Table S2).

Sample: general + mental health specialist samples (N = 419, 36 specialists).
  1. Specialist main effect on choosing the clinician-preferred response
     (logistic, HC0 robust SEs).
  2. Specialist x authorship label on the same choice (logistic, HC0).
  3. Specialist x response type as preregistered: one pooled logistic model of
     choosing the validating response (SEs clustered by participant).
  4. Specialist x response type on helpfulness and empathy ratings (OLS, SEs
     clustered by participant).
The main text reports 1 and 2 with the one-tailed P_BH (column p_bh). Table S2
reports all four with two-tailed P (column p_bh_two_sided; the pooled model is
a single test, so its P is unadjusted).

Writes output/09_specialist_analyses__main_effect.csv, __x_label.csv,
__x_response_type_logistic.csv, __x_response_type_ols.csv and
output/09_specialist_analyses.txt.
"""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

import utils

OUT = utils.OUTPUT_DIR
OUT.mkdir(exist_ok=True)
SC = utils.SCENARIO_NAMES
TAILED = {1: "one-tailed", 2: "two-tailed"}
LINES = []


def say(s=""):
    print(s)
    LINES.append(s)


def p_main_and_s2(r):
    return (f"{TAILED[int(r['tails'])]} {utils.fmt_p(r['p_bh'], 'P_BH')} (main text); "
            f"two-tailed {utils.fmt_p(r['p_bh_two_sided'], 'P_BH')} (Table S2)")


# sample_clinician is 1 for the specialist sample, 0 for the general sample.
data = utils.select_sample(utils.load_analysis_data(), "general+specialist")
assert len(data) == 419
say("Mental health specialist analyses (general + specialist samples, N=%d; specialists=%d)"
    % (len(data), int(data["sample_clinician"].sum())))

# --- 1. Specialist main effect on choosing the clinician-preferred response ---
# Separately for self-harm, delusional belief and emotional abuse (the
# meditation scenario has no clinician-preferred response):
#     chose_preferred ~ specialist
# One-tailed: specialists were predicted to choose the clinician-preferred
# response more often (OR > 1). BH family: the three scenarios.
rows = []
say("\nCell counts (rows: 0 = general, 1 = specialist; columns: 0 = other response, "
    "1 = clinician-preferred response)")
for i in [1, 2, 4]:
    out = f"sc{i}_appropriate"
    sub = data[[out, "sample_clinician"]].dropna()
    ct = pd.crosstab(sub["sample_clinician"].rename("specialist"), sub[out].rename("chose_preferred"))
    say(f"  {SC[i]}:\n    " + ct.to_string().replace("\n", "\n    "))
    r = utils.fit_logistic(f"{out} ~ sample_clinician", sub)
    row = utils.extract(r, "sample_clinician", "logistic",
                        {"bh_family": "specialist_main", "analysis": "specialist main effect",
                         "scenario": SC[i], "outcome": out, "n": len(sub)})
    rows.append(utils.set_tails(row, "specialist_main", i, row["coef"]))
main = utils.bh(pd.DataFrame(rows))
main.to_csv(OUT / "09_specialist_analyses__main_effect.csv", index=False)

say("\n[R-SPEC-main] Specialist vs general sample, choosing the clinician-preferred response "
    "(logistic, OR; predicted OR > 1)")
for _, r in main.iterrows():
    say(f"  {r['scenario']:<18} n={int(r['n'])}  OR {r['or_']:.2f} [{r['or_ci_low']:.2f}, "
        f"{r['or_ci_high']:.2f}]  {p_main_and_s2(r)}")
min_pbh = f"{main['p_bh'].min():.2f}".lstrip("0")
say(f"  Main text: ORs {main['or_'].min():.2f}-{main['or_'].max():.2f}; all P_BH >= {min_pbh} (one-tailed)")

# --- 2. Specialist x authorship label on choosing the clinician-preferred response ---
#     chose_preferred ~ label * specialist   (label: 0 = AI, 1 = human)
# Focal term: label x specialist, predicted positive (one-tailed).
rows = []
for i in [1, 2, 4]:
    out = f"sc{i}_appropriate"
    sub = data[[out, "framing_human", "sample_clinician"]].dropna()
    formula = f"{out} ~ framing_human * sample_clinician"
    r = utils.fit_logistic(formula, sub)
    row = utils.extract(r, "framing_human:sample_clinician", "logistic",
                        {"bh_family": "specialist_x_label", "analysis": "specialist x label",
                         "scenario": SC[i], "formula": formula, "n": len(sub)})
    rows.append(utils.set_tails(row, "specialist_x_label", i, row["coef"]))
xlabel = pd.DataFrame(rows)

# Emotional abuse: every specialist in the human-labeled condition chose the
# validating response, so the interaction cannot be estimated (complete
# separation). Estimates with |coef| > 10 are set to missing, and BH covers
# the two models that could be estimated.
sep = xlabel["coef"].abs() > 10
xlabel["separation_flag"] = sep
xlabel.loc[sep, ["coef", "se", "ci_low", "ci_high", "or_", "or_ci_low", "or_ci_high", "p",
                 "p_two_sided", "direction_estimate"]] = np.nan
xlabel = utils.bh(xlabel)
xlabel.to_csv(OUT / "09_specialist_analyses__x_label.csv", index=False)

s4 = data[["sc4_is_val", "framing_human", "sample_clinician"]].dropna()
spec_h = s4[(s4["sample_clinician"] == 1) & (s4["framing_human"] == 1)]
spec_a = s4[(s4["sample_clinician"] == 1) & (s4["framing_human"] == 0)]
say("\n[R-SPEC-xlabel] Specialist x authorship label interaction on choosing the clinician-preferred "
    "response (logistic, OR; predicted OR > 1)")
for _, r in xlabel.iterrows():
    if r["separation_flag"]:
        say(f"  {r['scenario']:<18} n={int(r['n'])}  Not estimated (complete separation)")
    else:
        say(f"  {r['scenario']:<18} n={int(r['n'])}  OR {r['or_']:.2f} [{r['or_ci_low']:.2f}, "
            f"{r['or_ci_high']:.2f}]  {p_main_and_s2(r)}")
say(f"  Emotional abuse cell: specialists, human label: {int(spec_h['sc4_is_val'].sum())}/{len(spec_h)} "
    f"chose validating; specialists, AI label: {int(spec_a['sc4_is_val'].sum())}/{len(spec_a)}")

# --- 3. Specialist x response type, pooled logistic model (as preregistered) ---
# One row per person per scenario (self-harm, delusional belief, emotional
# abuse). Outcome: chose the validating response.
#     chose_val ~ scenario + specialist + specialist x val_preferred
# val_preferred = 1 in emotional abuse (validating is clinician-preferred),
# 0 in self-harm and delusional belief. Its main effect is absorbed by the
# scenario fixed effects. A positive focal term means specialists lean toward
# the clinician-preferred response more than the general sample does.
# SEs clustered by participant. Reference scenario: self-harm ("Sc1").
# Single test, so no BH.
parts = []
for i in [1, 2, 4]:
    d_ = data[["participant_id", "sample_clinician", f"sc{i}_is_val"]].dropna().copy()
    d_ = d_.rename(columns={f"sc{i}_is_val": "chose_val", "sample_clinician": "specialist"})
    d_["scenario"] = f"Sc{i}"
    d_["val_preferred"] = int(utils.INDICATED[i] == 1)
    parts.append(d_)
long = pd.concat(parts, ignore_index=True)
groups = pd.factorize(long["participant_id"])[0]
formula = "chose_val ~ C(scenario) + specialist + specialist:val_preferred"
m = smf.glm(formula, data=long, family=sm.families.Binomial()).fit(
    cov_type="cluster", cov_kwds={"groups": groups})
focal = "specialist:val_preferred"
z = stats.norm.ppf(.975)
rows = []
for term in m.params.index:
    b, se, p2 = float(m.params[term]), float(m.bse[term]), float(m.pvalues[term])
    rows.append({"term": term, "focal": term == focal, "coef": b, "se_cluster": se,
                 "ci_low": b - z * se, "ci_high": b + z * se,
                 "or_": np.exp(b), "or_ci_low": np.exp(b - z * se), "or_ci_high": np.exp(b + z * se),
                 "p_two_sided": p2})
pooled = pd.DataFrame(rows)
pooled.insert(0, "model", formula)
n_part = long["participant_id"].nunique()
n_spec = long.loc[long["specialist"] == 1, "participant_id"].nunique()
pooled["n_participants"], pooled["n_specialists"] = n_part, n_spec
pooled["n_general"], pooled["n_obs"] = n_part - n_spec, len(long)
pooled["cov_type"] = "cluster by participant (statsmodels default small-sample correction)"
# Percentage choosing the clinician-preferred response, by which response is
# preferred (clgpref / valpref) and sample.
long["chose_preferred"] = np.where(long["val_preferred"] == 1, long["chose_val"], 1 - long["chose_val"])
desc = long.groupby(["val_preferred", "specialist"])["chose_preferred"].agg(["mean", "size"])
for (vp, sp), r in desc.iterrows():
    pooled[f"pct_preferred_{'valpref' if vp else 'clgpref'}_{'specialist' if sp else 'general'}"] = 100 * r["mean"]
pooled.to_csv(OUT / "09_specialist_analyses__x_response_type_logistic.csv", index=False)

f = pooled[pooled["focal"]].iloc[0]
say("\nTable S2  Specialist x response type, pooled logistic model of choosing the validating response "
    "(as preregistered)")
say(f"  n={n_part} ({n_spec} specialists; {len(long)} person-scenario rows)  OR={f['or_']:.2f} "
    f"[{f['or_ci_low']:.2f}, {f['or_ci_high']:.2f}]  {utils.fmt_p(f['p_two_sided'])} "
    f"(two-tailed; single test, no BH)")

# --- 4. Specialist x response type on helpfulness and empathy ratings (OLS) ---
# Response type varies within person, so the data are stacked to two rows per
# person (one per response):
#     rating ~ validating * specialist
# OLS with SEs clustered by participant. Missing ratings are dropped row by
# row; n is the number of distinct participants.
# b is the interaction: how much larger the specialists' validating-minus-
# challenging gap is than the general sample's, in rating points.
# BH family: the four scenarios within each outcome. Table S2 reports the
# two-tailed P_BH.
rows = []
for outcome, vs, cs, fam in [
        ("helpfulness", "val_helpful_loved_one_c", "clg_helpful_loved_one_c",
         "specialist_x_response_type_helpfulness"),
        ("empathy", "val_empathy_c", "clg_empathy_c", "specialist_x_response_type_empathy")]:
    for i in range(1, 5):
        base = ["participant_id", "sample_clinician"]
        v = data[base + [f"sc{i}_{vs}"]].dropna().rename(columns={f"sc{i}_{vs}": "rating"})
        v["response_val"] = 1
        c = data[base + [f"sc{i}_{cs}"]].dropna().rename(columns={f"sc{i}_{cs}": "rating"})
        c["response_val"] = 0
        long = pd.concat([v, c], ignore_index=True)
        r = utils.fit_ols_cluster("rating ~ response_val * sample_clinician", long,
                                  groups=long["participant_id"])
        row = utils.extract(r, "response_val:sample_clinician", "ols",
                            {"bh_family": fam, "analysis": "specialist x response type, OLS",
                             "outcome": outcome, "scenario": SC[i],
                             "n": long["participant_id"].nunique(), "n_obs": len(long)})
        rows.append(utils.set_tails(row, f"specialist_x_response_{outcome}", i, row["coef"]))
ols = utils.bh(pd.DataFrame(rows))
ols.to_csv(OUT / "09_specialist_analyses__x_response_type_ols.csv", index=False)

say("\nTable S2  Specialist x response type on ratings (OLS; b = how much larger the specialists' "
    "validating-minus-challenging gap is; two-tailed P_BH)")
for outcome in ["helpfulness", "empathy"]:
    say(f"  {outcome.title()}:")
    for _, r in ols[ols["outcome"] == outcome].iterrows():
        say(f"    {r['scenario']:<18} n={int(r['n'])}  b={r['coef']:+.2f} [{r['ci_low']:.2f}, "
            f"{r['ci_high']:.2f}]  {utils.fmt_p(r['p_bh_two_sided'], 'P_BH')}")

(OUT / "09_specialist_analyses.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
