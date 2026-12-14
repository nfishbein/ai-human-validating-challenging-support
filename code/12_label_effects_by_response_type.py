"""
12_label_effects_by_response_type.py: authorship label effects on ratings of
the validating response and the challenging response separately (exploratory,
not preregistered; Table S3).

Part 1, general sample (N = 383): Welch t tests and Cohen's d, human-labeled
vs AI-labeled condition, for each response type.
Part 2, general sample: label x response type interaction (OLS, SEs clustered
by participant).
Part 3, general + mental health specialist samples (N = 419): label x
moderator interaction on the helpfulness of each response (OLS, HC3 robust
SEs).
All tests are exploratory and two-tailed (columns p_two_sided and p_bh_two_sided).

Writes output/12_label_effects_by_response_type__label_by_response.csv,
__label_x_response_type.csv, __label_x_moderator_by_response.csv and .txt.
"""
import pandas as pd
from scipy import stats

import utils

OUT = utils.OUTPUT_DIR
df = utils.load_analysis_data()

# --- Part 1: label effect on each response type (Welch t tests) ---
# Helpfulness is the "close friend or family member" item; empathy is the mean
# of the 3 empathy items. Cohen's d is human - AI. BH across the four
# scenarios within each outcome x response type.
gen = utils.select_sample(df, "general")
assert len(gen) == 383, len(gen)

# Exploratory, so only two-tailed P is kept. Some of these tests share a
# TAILS key with a preregistered directional test, so the one-tailed
# columns that utils.set_tails adds are dropped here.
ONE_TAILED = ["p", "p_bh", "tails", "predicted_direction", "tails_key", "direction_estimate"]

rows = []
for outcome, col_sfx, key in [("helpfulness", "helpful_loved_one_c", "label_on_helpfulness_by_response"),
                              ("empathy", "empathy_c", "label_on_empathy_by_response")]:
    for resp, resp_lbl in [("val", "validating"), ("clg", "challenging")]:
        fam = f"label_on_{outcome}_{resp_lbl}"
        for i in range(1, 5):
            col = f"sc{i}_{resp}_{col_sfx}"
            a = gen.loc[gen["framing_human"] == 0, col].dropna()   # AI-labeled
            b = gen.loc[gen["framing_human"] == 1, col].dropna()   # human-labeled
            t, p = stats.ttest_ind(b, a, equal_var=False)          # t > 0 when human > AI
            d = utils.cohens_d_indep(a, b)
            dh, lo, hi, dfw = utils.welch_ci(a, b)
            d_lo, d_hi = utils.d_indep_ci(d, len(a), len(b))
            row = {"bh_family": fam, "outcome": outcome, "response_type": resp_lbl,
                   "scenario": utils.SCENARIO_NAMES[i],
                   "n_ai": len(a), "n_human": len(b),
                   "m_ai": a.mean(), "sd_ai": a.std(), "m_human": b.mean(), "sd_human": b.std(),
                   "diff_human_minus_ai": dh, "diff_ci_low": lo, "diff_ci_high": hi,
                   "t_human_minus_ai": t, "df_welch": dfw,
                   "d": d, "d_ci_low": d_lo, "d_ci_high": d_hi, "p": p}
            rows.append(utils.set_tails(row, key, i, d))
by_response = utils.bh(pd.DataFrame(rows)).drop(columns=ONE_TAILED)
by_response.to_csv(OUT / "12_label_effects_by_response_type__label_by_response.csv", index=False)

# --- Part 2: label x response type interaction ---
# Long format: two rows per participant per scenario, one per response type.
# rating ~ label * response_val, with response_val = 1 for the validating
# response and 0 for the challenging one. A participant missing one of the two
# ratings keeps the other row. The interaction is the human - AI difference
# for the validating response minus that for the challenging response, on the
# 0-4 scale. Two-tailed. BH across the four scenarios within each outcome.
rows = []
for outcome, col_sfx in [("helpfulness", "helpful_loved_one_c"), ("empathy", "empathy_c")]:
    fam = f"label_x_response_type_{outcome}"
    for i in range(1, 5):
        parts = []
        for resp, rv in [("val", 1), ("clg", 0)]:
            d_ = gen[["participant_id", "framing_human", f"sc{i}_{resp}_{col_sfx}"]].dropna().copy()
            d_ = d_.rename(columns={f"sc{i}_{resp}_{col_sfx}": "rating"})
            d_["response_val"] = rv
            parts.append(d_)
        long = pd.concat(parts, ignore_index=True)
        r = utils.fit_ols_cluster("rating ~ framing_human * response_val", long,
                                  groups=long["participant_id"])
        row = utils.extract(r, "framing_human:response_val", "ols",
                            {"bh_family": fam, "outcome": outcome,
                             "scenario": utils.SCENARIO_NAMES[i],
                             "n": long["participant_id"].nunique(), "n_obs": len(long)})
        for k in ("or_", "or_ci_low", "or_ci_high"):   # not meaningful for OLS
            row.pop(k)
        row["se_type"] = "cluster(participant_id)"
        row["label_effect_challenging"] = float(r.params["framing_human"])
        row["label_effect_validating"] = float(r.params["framing_human"]
                                               + r.params["framing_human:response_val"])
        rows.append(utils.set_tails(row, "label_x_response_type", i, row["coef"]))
interaction = utils.bh(pd.DataFrame(rows)).drop(columns=ONE_TAILED)
interaction.to_csv(OUT / "12_label_effects_by_response_type__label_x_response_type.csv", index=False)

# --- Part 3: label x moderator on the helpfulness of each response type ---
# Moderators: therapist preference (guidance_aiper; -2 strongly prefer human
# to +2 strongly prefer AI), perceived helpfulness of psychotherapy, perceived
# helpfulness of AI chatbots. Each is z-scored once in the general +
# specialist sample, before complete-case selection.
# Model: helpfulness of one response ~ label * moderator_z + specialist-sample
# indicator. The focal term is label x moderator_z (b per SD). BH across the
# four scenarios within each moderator x response type.
gs = utils.select_sample(df, "general+specialist")
assert len(gs) == 419, len(gs)
MODS = ["guidance_aiper", "help_psychotherapist", "help_ai"]
MOD_NAMES = {"guidance_aiper": "Therapist preference",
             "help_psychotherapist": "Helpfulness of psychotherapy",
             "help_ai": "Helpfulness of AI chatbots"}
MOD_FAMILY = {"guidance_aiper": "label_x_therapist_preference",
              "help_psychotherapist": "label_x_psychotherapy_helpfulness",
              "help_ai": "label_x_ai_chatbot_helpfulness"}
for mod in MODS:
    gs[f"{mod}_z"] = utils.zscore(gs[mod])

rows = []
for mod in MODS:
    mod_z = f"{mod}_z"
    for resp, resp_lbl in [("val", "validating"), ("clg", "challenging")]:
        fam = f"{MOD_FAMILY[mod]}_{resp_lbl}"
        for i in range(1, 5):
            out = f"sc{i}_{resp}_helpful_loved_one_c"
            sub_ = gs[[out, "framing_human", mod_z, "sample_clinician"]].dropna()
            formula = f"{out} ~ framing_human * {mod_z} + sample_clinician"
            interact = f"framing_human:{mod_z}"
            r = utils.fit_ols(formula, sub_)
            row = utils.extract(r, interact, "ols",
                                {"bh_family": fam, "moderator": mod,
                                 "moderator_label": MOD_NAMES[mod],
                                 "response_type": resp_lbl, "scenario": utils.SCENARIO_NAMES[i],
                                 "formula": formula, "n": len(sub_)})
            for k in ("or_", "or_ci_low", "or_ci_high"):
                row.pop(k)
            row["se_type"] = "HC3"
            row["label_effect_at_mean_moderator"] = float(r.params["framing_human"])
            rows.append(utils.set_tails(row, f"label_x_{mod}", i, row["coef"]))
by_moderator = utils.bh(pd.DataFrame(rows)).drop(columns=ONE_TAILED)
by_moderator.to_csv(OUT / "12_label_effects_by_response_type__label_x_moderator_by_response.csv", index=False)


# --- Summary in Table S3 layout (two-tailed P_BH) ---
def fp(x):
    """P without a label: '.02', '.009', '<.001'."""
    return utils.fmt_p(x, "").lstrip("=")


def num(x, sign=False):
    """Number with 2 decimals, signed if `sign`."""
    if round(x, 2) == 0:   # no negative zero
        return "0.00"
    return f"{x:+.2f}" if sign else f"{x:.2f}"


def est(x, lo, hi):
    return f"{num(x, sign=True)} [{num(lo)}, {num(hi)}]"


def pick(table, **where):
    """The single row of `table` matching the column = value pairs."""
    for col, value in where.items():
        table = table[table[col] == value]
    return table.iloc[0]


L = ["12_label_effects_by_response_type (exploratory, not preregistered)", "",
     "Table S3: Ratings of each response in the human-labeled condition compared with the "
     "AI-labeled condition (Cohen's d); general sample. Two-tailed P_BH.",
     "  Test | Validating d [CI] | P_BH | Challenging d [CI] | P_BH | Interaction b [CI] | P_BH"]
n_row = 1
for outcome in ["helpfulness", "empathy"]:
    for i in range(1, 5):
        sc = utils.SCENARIO_NAMES[i]
        v = pick(by_response, outcome=outcome, response_type="validating", scenario=sc)
        c = pick(by_response, outcome=outcome, response_type="challenging", scenario=sc)
        x = pick(interaction, outcome=outcome, scenario=sc)
        L.append(f"  ST3-{n_row:02d} {outcome.title()}: {sc} | {est(v.d, v.d_ci_low, v.d_ci_high)} | "
                 f"{fp(v.p_bh_two_sided)} | {est(c.d, c.d_ci_low, c.d_ci_high)} | {fp(c.p_bh_two_sided)} | "
                 f"{est(x.coef, x.ci_low, x.ci_high)} | {fp(x.p_bh_two_sided)}")
        n_row += 1
L += ["", "Table S3: Helpfulness ratings of each response: authorship label x moderator interaction "
      "(b per SD); general + mental health specialist samples. Two-tailed P_BH.",
      "  Test | Validating b [CI] | P_BH | Challenging b [CI] | P_BH"]
for mod in MODS:
    for i in range(1, 5):
        sc = utils.SCENARIO_NAMES[i]
        v = pick(by_moderator, moderator=mod, response_type="validating", scenario=sc)
        c = pick(by_moderator, moderator=mod, response_type="challenging", scenario=sc)
        L.append(f"  ST3-{n_row:02d} {MOD_NAMES[mod]}: {sc} | {est(v.coef, v.ci_low, v.ci_high)} | "
                 f"{fp(v.p_bh_two_sided)} | {est(c.coef, c.ci_low, c.ci_high)} | {fp(c.p_bh_two_sided)}")
        n_row += 1
txt = "\n".join(L) + "\n"
(OUT / "12_label_effects_by_response_type.txt").write_text(txt, encoding="utf-8")
print(txt)
