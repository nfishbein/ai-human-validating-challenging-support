"""
18_supplement_tables.py: Supplement Tables S1-S8 in the layout of the paper.

Computes nothing. Reads the result files that scripts 04-17 wrote to output/,
picks the rows each table shows, orders them as in the Supplement and formats
the cells. All P values in the supplement tables are two-tailed.

  Table S1  scripts 04, 05, 06, 07, 08
  Table S2  scripts 10, 11, 09
  Table S3  script 12
  Table S4  script 13
  Table S5  script 16
  Table S6  script 14
  Table S7  script 17
  Table S8  script 15

Formatting: true minus signs; a value that rounds to zero has no sign; Cohen's
d, b and percentage-point differences between conditions get a "+" when
positive; "—" marks a cell with no test; footnote markers are written "^a".
Bold type in the Supplement is not represented.

Writes output/18_supplement_tables__S1.csv ... __S8.csv (one row per table
row, with the result ID from results_map.csv; S1 and S2 also carry the
full-precision values) and output/18_supplement_tables.txt.
"""
import re
import sys

import numpy as np
import pandas as pd

import utils

OUT = utils.OUTPUT_DIR
MINUS = "−"

# Result files read here and the script that writes each one.
UPSTREAM = {
    "04_h1_h2_h3_choice_vs_chance.csv": "04_h1_h2_h3_choice_vs_chance.py",
    "05_h3_polarization_bootstrap.csv": "05_h3_polarization_bootstrap.py",
    "06_h4_label_on_choice.csv": "06_h4_label_on_choice.py",
    "07_h5_label_on_ratings.csv": "07_h5_label_on_ratings.py",
    "08_paired_validating_vs_challenging_ratings.csv": "08_paired_validating_vs_challenging_ratings.py",
    "09_specialist_analyses__main_effect.csv": "09_specialist_analyses.py",
    "09_specialist_analyses__x_label.csv": "09_specialist_analyses.py",
    "09_specialist_analyses__x_response_type_logistic.csv": "09_specialist_analyses.py",
    "09_specialist_analyses__x_response_type_ols.csv": "09_specialist_analyses.py",
    "10_moderators_of_choice.csv": "10_moderators_of_choice.py",
    "11_therapist_preference_x_label_helpfulness__interaction.csv": "11_therapist_preference_x_label_helpfulness.py",
    "11_therapist_preference_x_label_helpfulness__simple_slopes.csv": "11_therapist_preference_x_label_helpfulness.py",
    "12_label_effects_by_response_type__label_by_response.csv": "12_label_effects_by_response_type.py",
    "12_label_effects_by_response_type__label_x_response_type.csv": "12_label_effects_by_response_type.py",
    "12_label_effects_by_response_type__label_x_moderator_by_response.csv": "12_label_effects_by_response_type.py",
    "13_label_x_outcome_empathy_vs_helpfulness.csv": "13_label_x_outcome_empathy_vs_helpfulness.py",
    "14_firth_multivariable_models__table_s6.csv": "14_firth_multivariable_models.py",
    "15_gender_emotional_abuse.csv": "15_gender_emotional_abuse.py",
    "16_sensitivity_alternative_exclusions__table_s5.csv": "16_sensitivity_alternative_exclusions.py",
    "17_moderator_correlations_vif__table_s7.csv": "17_moderator_correlations_vif.py",
}
missing = [(f, s) for f, s in UPSTREAM.items() if not (OUT / f).exists()]
if missing:
    print("18_supplement_tables.py cannot run: these result files are missing.")
    for f, s in missing:
        print(f"  output/{f}   <- run code/{s} first")
    print("Or run everything in order with:  python run_all.py")
    sys.exit(1)


def rd(name, **kw):
    return pd.read_csv(OUT / name, **kw)


# --- Formatting ---------------------------------------------------------------
def fmt_num(x, d=2, plus=False):
    """Number with d decimals and a true minus sign; plus=True adds '+' to
    positive values. A value that rounds to zero gets no sign."""
    s = f"{x:.{d}f}"
    if s.startswith("-"):
        s = MINUS + s[1:]
        if float(s[1:]) == 0:
            s = s[1:]
    elif plus and float(s) > 0:
        s = "+" + s
    return s


def fmt_ci(lo, hi, d=2):
    return f"[{fmt_num(lo, d)}, {fmt_num(hi, d)}]"


def fmt_est_ci(est, lo, hi):
    return f"{fmt_num(est, plus=True)} {fmt_ci(lo, hi)}"


def fmt_p(p):
    """P as the supplement tables print it: no leading zero; '<.001'; three
    decimals below .01 and where two decimals would read '.05'."""
    if p is None or pd.isna(p):
        return "—"
    if p < .001:
        return "<.001"
    s = f"{p:.3f}" if p < .01 else f"{p:.2f}"
    if s == "0.05":
        s = f"{p:.3f}"
    if s.startswith("1"):
        return "1.00" if p >= .995 else s
    return s[1:] if s.startswith("0") else s


def one(df, **conds):
    """The single row of df where every named column equals the given value."""
    m = np.ones(len(df), dtype=bool)
    for k, v in conds.items():
        m &= (df[k] == v).to_numpy()
    if m.sum() != 1:
        raise RuntimeError(f"Expected one row for {conds}, found {m.sum()}")
    return df[m].iloc[0]


def add_row(rows, panel, subpanel, test, n, kind, est, lo, hi, p, source,
            d=2, plus=False, unit="", p_text=None):
    """Append one Table S1/S2 row. kind: 'OR', 'd', 'b' or 'Difference'."""
    rows.append({
        "panel": panel, "subpanel": subpanel, "test": test, "n": n,
        "statistic": f"{kind} = {fmt_num(est, d, plus)}{unit}", "ci_95": fmt_ci(lo, hi, d),
        "p_bh_two_tailed": fmt_p(p) if p_text is None else p_text,
        "estimate_full": est, "ci_low_full": lo, "ci_high_full": hi,
        "p_bh_two_tailed_full": p, "source_script": source,
    })


SC_ORDER = ["Self-harm", "Delusional belief", "Meditation", "Emotional abuse"]
SC_ORDER_H123 = ["Self-harm", "Delusional belief", "Emotional abuse", "Meditation"]
SC_PREFERRED = ["Self-harm", "Delusional belief", "Emotional abuse"]
H_OF = {"Self-harm": "H1", "Delusional belief": "H1", "Emotional abuse": "H2", "Meditation": "H3"}


def h4_label(sc):
    return f"H4: {sc}" + ("^a" if sc == "Meditation" else "")


# --- Table S1: preregistered hypotheses and secondary analyses (general sample)
s1 = []

choice = rd("04_h1_h2_h3_choice_vs_chance.csv")
P = "H1–H3: Choice of the clinician-preferred response, compared with 50% (intercept-only logistic regression)"
for sc in SC_ORDER_H123:
    r = one(choice, scenario=sc)
    add_row(s1, P, "", f"{H_OF[sc]}: {sc}" + ("^a" if sc == "Meditation" else ""), str(int(r.n)),
            "OR", r.or_, r.or_ci_low, r.or_ci_high, r.p_bh_two_sided, "04")

polar = rd("05_h3_polarization_bootstrap.csv")
P = "H3 (post hoc): Polarization of choices, meditation compared with each other scenario^b"
for other in SC_PREFERRED:
    r = one(polar, comparison=f"{other} vs meditation")
    add_row(s1, P, "", f"H3: Meditation vs {other.lower()}", str(int(r.n)), "Difference",
            r.diff_pp, r.ci_low, r.ci_high, r.p_bh_two_tailed, "05", d=1, unit=" pp")

label_choice = rd("06_h4_label_on_choice.csv")
P = "H4: Choice of the clinician-preferred response, human-labeled vs AI-labeled condition (logistic regression)"
for sc in SC_ORDER:
    r = one(label_choice, scenario=sc)
    add_row(s1, P, "", h4_label(sc), f"{int(r.n_ai)}/{int(r.n_human)}", "OR",
            r.or_, r.or_ci_low, r.or_ci_high, r.p_bh_two_sided, "06")

# Newcombe CI for the difference between two proportions; no separate test.
P = "H4: Choice of the clinician-preferred response, human − AI (percentage point difference)^c"
for sc in SC_ORDER:
    r = one(label_choice, scenario=sc)
    add_row(s1, P, "", h4_label(sc), f"{int(r.n_ai)}/{int(r.n_human)}", "Difference",
            r.diff_pp_human_minus_ai, r.diff_pp_ci_low, r.diff_pp_ci_high, np.nan, "06",
            d=1, plus=True, unit=" pp", p_text="—")

label_ratings = rd("07_h5_label_on_ratings.csv")
P = ("H5 and secondary: Empathy and helpfulness ratings in the human-labeled condition "
     "compared with the AI-labeled condition (Welch t-tests)^d")
for outcome, prefix in [("Empathy", "H5: Empathy"), ("Helpfulness", "Helpfulness")]:
    for sc in SC_ORDER:
        r = one(label_ratings, outcome=outcome, scenario=sc)
        add_row(s1, P, "", f"{prefix}, {sc.lower()}", f"{int(r.n_ai)}/{int(r.n_human)}", "d",
                r.d, r.d_ci_low, r.d_ci_high, r.p_bh_two_sided, "07", plus=True)

# d = validating − challenging, so negative means challenging was rated higher.
paired = rd("08_paired_validating_vs_challenging_ratings.csv")
P = ("Secondary: Empathy and helpfulness ratings of the validating response compared with "
     "the challenging response (paired t-tests)")
for outcome in ["Helpfulness", "Empathy"]:
    for sc in SC_ORDER:
        r = one(paired, outcome=outcome, scenario=sc)
        add_row(s1, P, "", f"{outcome}, {sc.lower()}", str(int(r.n)), "d",
                r.d, r.d_ci_low, r.d_ci_high, r.p_bh_two_sided, "08", plus=True)

# --- Table S2: preregistered moderation and mental health specialist analyses
s2 = []
mod = rd("10_moderators_of_choice.csv")

P = "Choice of the clinician-preferred response, by mental health literacy and engagement (logistic regression; OR per SD)"
for m, sub in [("mental_health_literacy2b", "Mental health literacy"),
               ("mental_health_engagement", "Mental health engagement")]:
    for sc in SC_PREFERRED:
        r = one(mod, moderator=m, scenario=sc)
        add_row(s2, P, sub, sc, str(int(r.n)), "OR", r.or_, r.or_ci_low, r.or_ci_high,
                r.p_bh_two_sided, "10")

P = "Choice of the challenging response, by strength-over-emotion beliefs (logistic regression; OR per SD)"
for m, sub in [("better_others", "Strength over emotion, for others (predicted OR > 1)"),
               ("better_self", "Strength over emotion, for self (predicted OR > 1)")]:
    for sc in ["Self-harm", "Delusional belief"]:
        r = one(mod, moderator=m, scenario=sc)
        add_row(s2, P, sub, sc, str(int(r.n)), "OR", r.or_, r.or_ci_low, r.or_ci_high,
                r.p_bh_two_sided, "10")

P = ("H3: Choice of the validating response in the meditation scenario, by meditation and "
     "Buddhism variables (logistic regression; OR per SD)")
names = [("meditation_exp", "Meditation experience"),
         ("buddhism_positive", "Positive attitude toward Buddhism"),
         ("buddhism_familiar", "Familiarity with Buddhism^a"),
         ("buddhism_interest", "Interest in Buddhism^a")]
for samp, sub in [("general", "General sample (as preregistered)"),
                  ("general+buddhist", "General + Buddhist samples (as reported in the main text)")]:
    for m, label in names:
        r = one(mod, moderator=m, sample=samp)
        add_row(s2, P, sub, label, str(int(r.n)), "OR", r.or_, r.or_ci_low, r.or_ci_high,
                r.p_bh_two_sided, "10")

interaction = rd("11_therapist_preference_x_label_helpfulness__interaction.csv")
P = "Helpfulness ratings: authorship label × moderator interaction (OLS; b per SD)^b"
for m, sub in [("guidance_aiper", "Therapist preference (higher = prefers AI psychotherapist, "
                                  "lower = prefers human psychotherapist; predicted b < 0)"),
               ("help_psychotherapist", "Perceived helpfulness of psychotherapy (predicted b > 0)"),
               ("help_ai", "Perceived helpfulness of AI chatbots (predicted b < 0)")]:
    for sc in SC_ORDER:
        r = one(interaction, moderator=m, scenario=sc)
        add_row(s2, P, sub, sc, str(int(r.n)), "b", r.coef, r.ci_low, r.ci_high,
                r.p_bh_two_sided, "11", plus=True)

slopes = rd("11_therapist_preference_x_label_helpfulness__simple_slopes.csv")
P = ("Helpfulness ratings by therapist preference, estimated separately in the AI- and "
     "human-labeled conditions (simple slopes; exploratory; b per SD)")
for cond, sub in [("AI label", "AI-labeled condition"), ("Human label", "Human-labeled condition")]:
    for sc in SC_ORDER:
        r = one(slopes, condition=cond, scenario=sc)
        add_row(s2, P, sub, sc, str(int(r.n)), "b", r.slope, r.ci_low, r.ci_high,
                r.p_bh_two_sided, "11", plus=True)

P = "Mental health specialist sample compared with general sample"
spec_main = rd("09_specialist_analyses__main_effect.csv")
sub = "Choice of the clinician-preferred response (logistic regression; OR; predicted OR > 1)"
for sc in SC_PREFERRED:
    r = one(spec_main, scenario=sc)
    add_row(s2, P, sub, sc, str(int(r.n)), "OR", r.or_, r.or_ci_low, r.or_ci_high,
            r.p_bh_two_sided, "09")

# The emotional abuse model has complete separation (every specialist in the
# human-labeled condition chose validating), so script 09 leaves it blank.
spec_label = rd("09_specialist_analyses__x_label.csv")
sub = "Choice of the clinician-preferred response: specialist × authorship label (logistic regression; OR)"
for sc in SC_PREFERRED:
    r = one(spec_label, scenario=sc)
    if pd.isna(r.coef):
        s2.append({"panel": P, "subpanel": sub, "test": sc, "n": str(int(r.n)),
                   "statistic": "Not estimated^c", "ci_95": "", "p_bh_two_tailed": "—",
                   "estimate_full": np.nan, "ci_low_full": np.nan, "ci_high_full": np.nan,
                   "p_bh_two_tailed_full": np.nan, "source_script": "09"})
    else:
        add_row(s2, P, sub, sc, str(int(r.n)), "OR", r.or_, r.or_ci_low, r.or_ci_high,
                r.p_bh_two_sided, "09")

# One pooled model, so the P is not corrected.
spec_resp = rd("09_specialist_analyses__x_response_type_logistic.csv")
spec_resp = spec_resp[spec_resp.focal.astype(str) == "True"].iloc[0]
sub = "Choice of the validating response: specialist × response type (logistic regression, as preregistered; OR)^d"
add_row(s2, P, sub, "Pooled across self-harm, delusional belief, emotional abuse",
        str(int(spec_resp.n_participants)), "OR", spec_resp.or_, spec_resp.or_ci_low,
        spec_resp.or_ci_high, spec_resp.p_two_sided, "09")

spec_ols = rd("09_specialist_analyses__x_response_type_ols.csv")
for outcome in ["helpfulness", "empathy"]:
    sub = f"{outcome.capitalize()} ratings: specialist × response type (OLS, as analyzed; b)^e"
    for sc in SC_ORDER:
        r = one(spec_ols, outcome=outcome, scenario=sc)
        add_row(s2, P, sub, sc, str(int(r.n)), "b", r.coef, r.ci_low, r.ci_high,
                r.p_bh_two_sided, "09", plus=True)

# --- Table S3: authorship label effects by response type ----------------------
by_resp = rd("12_label_effects_by_response_type__label_by_response.csv")
x_resp = rd("12_label_effects_by_response_type__label_x_response_type.csv")
x_mod = rd("12_label_effects_by_response_type__label_x_moderator_by_response.csv")
s3 = []

P = ("Ratings of each response in the human-labeled condition compared with the AI-labeled "
     "condition (Cohen’s d); general sample")
for outcome in ["helpfulness", "empathy"]:
    for sc in SC_ORDER:
        v = one(by_resp, outcome=outcome, response_type="validating", scenario=sc)
        c = one(by_resp, outcome=outcome, response_type="challenging", scenario=sc)
        i = one(x_resp, outcome=outcome, scenario=sc)
        s3.append({"panel": P, "test": f"{outcome.capitalize()}: {sc}",
                   "validating_estimate_ci": fmt_est_ci(v.d, v.d_ci_low, v.d_ci_high),
                   "validating_p_bh": fmt_p(v.p_bh_two_sided),
                   "challenging_estimate_ci": fmt_est_ci(c.d, c.d_ci_low, c.d_ci_high),
                   "challenging_p_bh": fmt_p(c.p_bh_two_sided),
                   "difference_estimate_ci": fmt_est_ci(i.coef, i.ci_low, i.ci_high),
                   "difference_p_bh": fmt_p(i.p_bh_two_sided)})

P = ("Helpfulness ratings of each response: authorship label × moderator interaction (b per SD); "
     "general + mental health specialist samples")
for m, nm in [("guidance_aiper", "Therapist preference"),
              ("help_psychotherapist", "Helpfulness of psychotherapy"),
              ("help_ai", "Helpfulness of AI chatbots")]:
    for sc in SC_ORDER:
        v = one(x_mod, moderator=m, response_type="validating", scenario=sc)
        c = one(x_mod, moderator=m, response_type="challenging", scenario=sc)
        s3.append({"panel": P, "test": f"{nm}: {sc}",
                   "validating_estimate_ci": fmt_est_ci(v.coef, v.ci_low, v.ci_high),
                   "validating_p_bh": fmt_p(v.p_bh_two_sided),
                   "challenging_estimate_ci": fmt_est_ci(c.coef, c.ci_low, c.ci_high),
                   "challenging_p_bh": fmt_p(c.p_bh_two_sided),
                   "difference_estimate_ci": "—", "difference_p_bh": "—"})

# --- Table S4: label effect on empathy compared with helpfulness --------------
# Difference (b) = helpfulness effect − empathy effect. The pooled model is a
# single test, so its P is not corrected.
lx = rd("13_label_x_outcome_empathy_vs_helpfulness.csv")
lx_z, lx_raw = lx[lx.scale == "z"], lx[lx.scale != "z"]
s4 = []
for sc in SC_ORDER + ["Pooled (all 4 scenarios)"]:
    z, r = one(lx_z, scenario=sc), one(lx_raw, scenario=sc)
    s4.append({"scenario": "Pooled^a" if sc.startswith("Pooled") else sc,
               "z_label_effect_empathy": fmt_num(z.label_effect_empathy),
               "z_label_effect_helpfulness": fmt_num(z.label_effect_helpfulness),
               "z_difference_b": fmt_num(z.coef),
               "z_ci_95": fmt_ci(z.ci_low, z.ci_high),
               "z_p_bh": fmt_p(z.p_bh if not pd.isna(z.p_bh) else z.p_two_sided),
               "raw_difference_b": fmt_num(r.coef),
               "raw_ci_95": fmt_ci(r.ci_low, r.ci_high),
               "raw_p_bh": fmt_p(r.p_bh if not pd.isna(r.p_bh) else r.p_two_sided)})

# --- Tables S5-S7: already laid out by scripts 16, 14 and 17 ------------------
s5 = rd("16_sensitivity_alternative_exclusions__table_s5.csv", dtype=str, keep_default_na=False)
s5_names = {"As analyzed": "As analyzed^a",
            "Preregistered exclusions only": "Preregistered exclusions only^b",
            "Retaining authorship-check failures": "Retaining authorship-check failures^c",
            "Grouped by perceived author": "Grouped by perceived author^d"}
ren = {}
for col in s5.columns:
    for start, new in s5_names.items():
        if col.startswith(start):
            n = re.search(r"\(n = (\d+)\)", col).group(1)
            ren[col] = f"{new} (n = {n}): Statistic (P_BH)"
s5 = s5.rename(columns=ren)
s6 = rd("14_firth_multivariable_models__table_s6.csv", dtype=str, keep_default_na=False)
s7 = rd("17_moderator_correlations_vif__table_s7.csv", dtype=str, keep_default_na=False)

# --- Table S8: gender and choice in the emotional abuse scenario --------------
gender = rd("15_gender_emotional_abuse.csv")
S8_LABELS = ["Men vs all other participants", "Adjusted for race^a",
             "Adjusted for sexual orientation^b", "Men × authorship label interaction"]
assert len(gender) == len(S8_LABELS)
s8 = [{"model": label, "n": str(int(r.n)), "estimate": f"OR = {fmt_num(r.or_)}",
       "ci_95": fmt_ci(r.or_ci_low, r.or_ci_high), "p": fmt_p(r.p)}
      for label, r in zip(S8_LABELS, gender.itertuples())]


# --- Result IDs (STk-01, -02, ... in row order) and save ----------------------
def with_ids(rows, k):
    df = pd.DataFrame(rows) if isinstance(rows, list) else rows.copy()
    if "result_id" in df.columns:
        df = df.drop(columns="result_id")
    df.insert(0, "result_id", [f"ST{k}-{i:02d}" for i in range(1, len(df) + 1)])
    return df


tables = {k: with_ids(t, k) for k, t in enumerate([s1, s2, s3, s4, s5, s6, s7, s8], start=1)}

rmap = pd.read_csv(utils.REPO / "results_map.csv")
for k, df in tables.items():
    expected = sorted(rmap.result_id[rmap.result_id.str.startswith(f"ST{k}-")])
    assert list(df.result_id) == expected, f"Table S{k}: rows do not match results_map.csv IDs"

for k, df in tables.items():
    df.to_csv(OUT / f"18_supplement_tables__S{k}.csv", index=False)

# --- Text version --------------------------------------------------------------
TITLES = {
    1: "Table S1. Preregistered Hypotheses and Secondary Analyses",
    2: "Table S2. Preregistered Moderation and Mental Health Specialist Analyses",
    3: "Table S3. Exploratory Analyses (Not Preregistered): Authorship Label Effects by Response Type",
    4: "Table S4. Exploratory Analysis (Not Preregistered): Authorship Label Effects on Empathy Compared With Helpfulness",
    5: "Table S5. Sensitivity Analyses: Preregistered Hypotheses Tested Under Alternative Exclusion Decisions",
    6: "Table S6. Exploratory Analysis: Associations of All Participant Characteristics With Response Choice (Multivariable Firth Models)",
    7: "Table S7. Correlations Among Moderator Variables",
    8: "Table S8. Exploratory Analysis (Not Preregistered): Gender and Choice of the Validating Response in the Emotional Abuse Scenario",
}
NOTES = {
    1: "General sample. P_BH two-tailed. n = AI-labeled/human-labeled where the two conditions are compared. "
       "^a Outcome is choosing the challenging response (benchmark scenario).",
    2: "n: general + mental health specialist samples (418-419), general sample (382), "
       "general + Buddhist samples (450). P_BH two-tailed.",
    3: "P_BH two-tailed. Differences were not tested for the moderator models (—).",
    4: "General sample. P_BH two-tailed, corrected across the four scenarios. ^a Single test, P not corrected.",
    5: "P_BH two-tailed.",
    6: "General + mental health specialist samples (n = 405-406). OR [95% CI], per SD unless the row names "
       "a comparison group; * = P_BH < .05 (two-tailed, corrected within each model).",
    7: "General + mental health specialist samples (n = 419). Pearson r; VIF = each variable regressed on the other 10.",
    8: "General + mental health specialist samples; OR for choosing the validating response; P two-tailed. "
       "^a White-only vs all other participants as the covariate. ^b Heterosexual vs all other participants as the covariate.",
}


def text_table(df, cols):
    """Fixed-width text table; panel and sub-panel headings get their own lines."""
    widths = [max(len(str(c)), *(len(str(v)) for v in df[c])) for c in cols]
    line = lambda vals: "  ".join(str(v).ljust(w) for v, w in zip(vals, widths)).rstrip()
    out = [line(cols), line(["-" * w for w in widths])]
    last_panel = last_sub = None
    for _, r in df.iterrows():
        if "panel" in df.columns and r.panel != last_panel:
            out.append(f"[{r.panel}]")
            last_panel, last_sub = r.panel, None
        if "subpanel" in df.columns and r.subpanel and r.subpanel != last_sub:
            out.append(f"  {r.subpanel}")
            last_sub = r.subpanel
        out.append(line([r[c] for c in cols]))
    return out


SHOWN = {
    1: ["result_id", "test", "n", "statistic", "ci_95", "p_bh_two_tailed"],
    2: ["result_id", "test", "n", "statistic", "ci_95", "p_bh_two_tailed"],
    3: ["result_id", "test", "validating_estimate_ci", "validating_p_bh", "challenging_estimate_ci",
        "challenging_p_bh", "difference_estimate_ci", "difference_p_bh"],
}
lines = ["Supplement Tables S1-S8 (result IDs refer to results_map.csv)", ""]
for k, df in tables.items():
    lines += [TITLES[k], *text_table(df, SHOWN.get(k, list(df.columns))), f"Note. {NOTES[k]}", "", ""]
    print(f"Table S{k}: {len(df)} rows -> output/18_supplement_tables__S{k}.csv")

(OUT / "18_supplement_tables.txt").write_text("\n".join(lines), encoding="utf-8")
print("Text version -> output/18_supplement_tables.txt")
