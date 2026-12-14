"""
07_h5_label_on_ratings.py: H5 and the secondary helpfulness comparison. Are
responses rated as more empathic and more helpful in the human-labeled
condition than in the AI-labeled condition? (Table S1)

Sample: general sample (N = 383). Ratings are averaged over the validating and
the challenging response of each scenario. Welch t tests with Cohen's d
(human minus AI); Benjamini-Hochberg across the four scenarios within each
outcome. Both outcomes are one-tailed (human-labeled > AI-labeled) in the main
text and two-tailed in Table S1. Student t tests are run alongside for Table S1
footnote d.

Writes output/07_h5_label_on_ratings.csv and .txt.
"""
import numpy as np
import pandas as pd
from scipy import stats

import utils

gen = utils.select_sample(utils.load_analysis_data(), "general")
assert len(gen) == 383, len(gen)

# (column suffix, label, BH family, utils.TAILS key)
OUTCOMES = [("avg_helpful", "Helpfulness", "label_on_helpfulness", "label_on_helpfulness"),
            ("avg_empathy", "Empathy", "label_on_empathy", "label_on_empathy")]

# --- Welch and Student t tests, one per outcome and scenario ---
welch_rows, student_rows = [], []
for outcome, label, fam, key in OUTCOMES:
    for i in range(1, 5):
        col = f"sc{i}_{outcome}"
        a = gen.loc[gen["framing_human"] == 0, col].dropna()   # AI label
        b = gen.loc[gen["framing_human"] == 1, col].dropna()   # human label

        # Welch: t is AI minus human, d is human minus AI. The one-tailed P
        # uses the sign of d.
        t, p = stats.ttest_ind(a, b, equal_var=False)
        d = utils.cohens_d_indep(a, b)
        dh, lo, hi, dfw = utils.welch_ci(a, b)
        d_lo, d_hi = utils.d_indep_ci(d, len(a), len(b))
        row = {"bh_family": fam, "outcome": label, "scenario": utils.SCENARIO_NAMES[i],
               "n_ai": len(a), "n_human": len(b), "m_ai": a.mean(), "sd_ai": a.std(),
               "m_human": b.mean(), "sd_human": b.std(),
               "diff_human_minus_ai": dh, "diff_ci_low": lo, "diff_ci_high": hi,
               "welch_t_ai_minus_human": t, "welch_df": dfw,
               "d": d, "d_ci_low": d_lo, "d_ci_high": d_hi, "p": p}
        welch_rows.append(utils.set_tails(row, key, i, d))

        # Student (equal variances): t is human minus AI, pooled-variance CI
        # for the mean difference. Same tails and BH families.
        ts, ps = stats.ttest_ind(b, a, equal_var=True)
        na, nb = len(a), len(b)
        dfp = na + nb - 2
        sp2 = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / dfp
        diff = b.mean() - a.mean()
        w = stats.t.ppf(.975, dfp) * np.sqrt(sp2 * (1 / na + 1 / nb))
        srow = {"bh_family": fam, "outcome": label, "scenario": utils.SCENARIO_NAMES[i],
                "student_t_human_minus_ai": ts, "student_df": dfp,
                "student_diff_ci_low": diff - w, "student_diff_ci_high": diff + w, "p": ps}
        student_rows.append(utils.set_tails(srow, key, i, d))

# p_bh is BH on the one-tailed P, p_bh_two_sided is BH on the two-sided P.
welch = utils.bh(pd.DataFrame(welch_rows)).drop(columns=["direction_estimate"])
student = utils.bh(pd.DataFrame(student_rows))
student = student[["outcome", "scenario", "student_t_human_minus_ai", "student_df",
                   "student_diff_ci_low", "student_diff_ci_high", "p", "p_two_sided",
                   "p_bh", "p_bh_two_sided"]].rename(columns={
    "p": "student_p", "p_two_sided": "student_p_two_sided",
    "p_bh": "student_p_bh", "p_bh_two_sided": "student_p_bh_two_sided"})
table = welch.merge(student, on=["outcome", "scenario"], how="left", validate="1:1")

# --- Welch vs Student P_BH (Table S1 footnote d) ---
# Compared at full precision and as printed by utils.fmt_p.
for kind, w_col, s_col in [("one_tailed", "p_bh", "student_p_bh"),
                           ("two_tailed", "p_bh_two_sided", "student_p_bh_two_sided")]:
    table[f"welch_vs_student_p_bh_{kind}_abs_diff"] = (table[w_col] - table[s_col]).abs()
    table[f"welch_vs_student_p_bh_{kind}_same_when_printed"] = [
        utils.fmt_p(x) == utils.fmt_p(y) for x, y in zip(table[w_col], table[s_col])]
table["conclusion_differs_student_vs_welch"] = (table["p_bh"] < .05) != (table["student_p_bh"] < .05)

table.to_csv(utils.OUTPUT_DIR / "07_h5_label_on_ratings.csv", index=False)

# --- Summary ---
L = ["Authorship label and ratings averaged over the two responses (general sample, N = 383)",
     "Welch t tests; Cohen's d = human - AI; one-tailed (human > AI) in the main text, two-tailed in",
     "Table S1; BH across the four scenarios within each outcome.", ""]
for label, rid in [("Empathy", "R-H5-empathy"), ("Helpfulness", "R-H5-helpful")]:
    L.append(f"[{rid}] {label}, one-tailed P_BH (main text)")
    for _, r in table[table["outcome"] == label].iterrows():
        L.append(f"  {r['scenario']}: d={r['d']:.2f} [{r['d_ci_low']:.2f}, {r['d_ci_high']:.2f}], "
                 f"one-tailed {utils.fmt_p(r['p'])}, {utils.fmt_p(r['p_bh'], 'P_BH')}")
    L.append("")
L.append("[ST1-16 to ST1-23] Table S1: n AI/human, d [95% CI], two-tailed P_BH")
for label, prefix in [("Empathy", "H5: Empathy"), ("Helpfulness", "Helpfulness")]:
    for _, r in table[table["outcome"] == label].iterrows():
        L.append(f"  {prefix}, {r['scenario'].lower()}: n={r['n_ai']}/{r['n_human']}, d={r['d']:+.2f} "
                 f"[{r['d_ci_low']:.2f}, {r['d_ci_high']:.2f}], {utils.fmt_p(r['p_bh_two_sided'], 'P_BH')}")
L.append("")
L.append("Table S1 footnote d: P_BH from Welch vs Student t tests")
for _, r in table.iterrows():
    L.append(f"  {r['outcome']:11s} {r['scenario']:18s} two-tailed P_BH Welch {r['p_bh_two_sided']:.6f} "
             f"vs Student {r['student_p_bh_two_sided']:.6f}; one-tailed {r['p_bh']:.6f} vs {r['student_p_bh']:.6f}")
same_print = (table["welch_vs_student_p_bh_two_tailed_same_when_printed"].all()
              and table["welch_vs_student_p_bh_one_tailed_same_when_printed"].all())
max_diff = max(table["welch_vs_student_p_bh_two_tailed_abs_diff"].max(),
               table["welch_vs_student_p_bh_one_tailed_abs_diff"].max())
L.append(f"  Identical at the printed precision, one- and two-tailed: {same_print} "
         f"(largest absolute difference = {max_diff:.2g}). "
         f"Any conclusion changes: {bool(table['conclusion_differs_student_vs_welch'].any())}.")
txt = "\n".join(L) + "\n"
(utils.OUTPUT_DIR / "07_h5_label_on_ratings.txt").write_text(txt, encoding="utf-8")
print(txt)
