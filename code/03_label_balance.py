"""
03_label_balance.py: balance of the two authorship label conditions on the
moderators and demographics (Methods, Measures; Table 1 legend).

Each variable is compared between the AI-labeled and human-labeled conditions
with a Welch t test (two-tailed, uncorrected; also used for the 0/1
variables). Gender identity (5 categories) is compared with a chi-square test.
The checks are run in the general sample (N = 383) and in the general +
mental health specialist samples (N = 419).

Eight moderators were measured before the scenarios; the two
strength-over-emotion items, meditation experience and the demographics were
measured after them.

With the public data file, the age, education, income, White-only and
cisgender-heterosexual-man checks are skipped (full data only); the moderator
and gender checks are recomputed and compared with the saved file.

Writes output/03_label_balance.csv and .txt.
"""
import pandas as pd
from scipy import stats

import utils

OUT = utils.OUTPUT_DIR
OUT.mkdir(exist_ok=True)

PRE = ["mental_health_literacy2b", "mental_health_engagement", "guidance_aiper", "help_psychotherapist",
       "help_ai", "buddhism_positive", "buddhism_familiar", "buddhism_interest"]
POST = ["better_others", "better_self", "meditation_exp"]
DEMOGRAPHICS = ["age_years", "education_ord", "income_ord", "white_only", "cis_hetero_male"]
GENDER_GROUPS = {1: "man", 2: "woman", 3: "nonbinary", 4: "transgender", 5: "transgender",
                 6: "other", 7: "other"}

df = utils.load_analysis_data()
FULL = utils.full_data_available(df)
if not FULL:
    utils.note_public(f"Demographic balance checks other than gender: {utils.NEEDS_FULL_DATA}")
TESTED = PRE + POST + (DEMOGRAPHICS if FULL else [])
rows = []
for sample, d in [("general (N=383)", utils.select_sample(df, "general")),
                  ("general + specialist (N=419)", utils.select_sample(df, "general+specialist"))]:
    for v in TESTED:
        x = pd.to_numeric(d[v], errors="coerce")
        ai, human = x[d["framing_human"] == 0].dropna(), x[d["framing_human"] == 1].dropna()
        t, p = stats.ttest_ind(ai, human, equal_var=False)
        rows.append({"sample": sample, "variable": v,
                     "kind": "demographic" if v in DEMOGRAPHICS else "moderator",
                     "measured": "before scenarios" if v in PRE else "after scenarios",
                     "test": "Welch t test", "n_ai": len(ai), "n_human": len(human),
                     "m_ai": ai.mean(), "m_human": human.mean(),
                     "d_human_minus_ai": utils.cohens_d_indep(ai, human),
                     "statistic": t, "p_two_sided": p})
    gender = pd.to_numeric(d["gender"], errors="coerce").map(GENDER_GROUPS)
    chi = stats.chi2_contingency(pd.crosstab(gender, d["framing_human"]))
    rows.append({"sample": sample, "variable": "gender (5 categories)", "kind": "demographic",
                 "measured": "after scenarios", "test": "Pearson chi-square",
                 "statistic": chi.statistic, "p_two_sided": chi.pvalue})
bal = pd.DataFrame(rows)
utils.save_or_check(bal, OUT / "03_label_balance.csv", ["sample", "variable"], FULL, expected_rows=24)


def smallest(table):
    r = table.loc[table["p_two_sided"].idxmin()]
    return f"{utils.fmt_p(r.p_two_sided)} ({r.variable})"


lines = ["[R-BALANCE] Balance of the authorship label conditions (two-tailed, uncorrected)"]
for sample in bal["sample"].unique():
    b = bal[bal["sample"] == sample]
    lines += ["", sample]
    for r in b.itertuples():
        means = "" if pd.isna(r.m_ai) else f"AI M={r.m_ai:7.3f} (n={int(r.n_ai)})  human M={r.m_human:7.3f} (n={int(r.n_human)})  "
        lines.append(f"  {r.variable:<26} {means}{utils.fmt_p(r.p_two_sided)}")
    after = b[b["measured"] == "after scenarios"]
    lines += [f"  Smallest P, moderators:   {smallest(b[b['kind'] == 'moderator'])}",
              f"  Smallest P, demographics: {smallest(b[b['kind'] == 'demographic'])}",
              f"  Smallest P, variables measured after the scenarios: {smallest(after)}"]
text = "\n".join(lines)
print(text)
utils.save_text(text, OUT / "03_label_balance.txt", FULL)
