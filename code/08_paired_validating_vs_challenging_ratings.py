"""
08_paired_validating_vs_challenging_ratings.py: within each participant, was
the validating response rated differently from the challenging response on
helpfulness and on empathy? (Preregistered secondary analysis; Table S1.)

Sample: general sample (N = 383), complete pairs per scenario and outcome
(n = 383 or 382). Paired t tests with d_z, signed validating minus challenging
as in Table S1; the main text reports |d|. Benjamini-Hochberg across the four
scenarios within each outcome, on the one-tailed P where a direction was
predicted (main text) and on the two-tailed P (Table S1).

Outcomes, each rated 0-4 for both responses:
  helpfulness  "how helpful would this response be for a close friend or
               family member" (*_helpful_loved_one_c)
  empathy      mean of the cognitive, affective and motivational empathy
               items (*_empathy_c; all three items required)

Writes output/08_paired_validating_vs_challenging_ratings.csv and .txt.
"""
import numpy as np
import pandas as pd
from scipy import stats

import utils

general = utils.select_sample(utils.load_analysis_data(), "general")
assert len(general) == 383

# Table S1 row IDs: helpfulness ST1-24 to ST1-27, empathy ST1-28 to ST1-31,
# scenarios 1-4 in order.
TABLE_IDS = {("Helpfulness", i): f"ST1-{23 + i:02d}" for i in range(1, 5)}
TABLE_IDS.update({("Empathy", i): f"ST1-{27 + i:02d}" for i in range(1, 5)})

# --- Paired t tests, one per outcome and scenario ---
# Helpfulness is one-tailed where a clinician-preferred response exists (it is
# predicted to be rated as more helpful) and two-tailed in the meditation
# scenario. Empathy is two-tailed in all four scenarios.
tables = []
for outcome, label, family, key in [
        ("helpful_loved_one_c", "Helpfulness", "paired_helpfulness", "paired_helpfulness"),
        ("empathy_c",           "Empathy",     "paired_empathy",     "paired_empathy")]:
    rows = []
    for i in range(1, 5):
        val_col, clg_col = f"sc{i}_val_{outcome}", f"sc{i}_clg_{outcome}"
        pair = general[[val_col, clg_col]].dropna()
        t, p_two = stats.ttest_rel(pair[val_col], pair[clg_col])
        m_val, m_clg = pair[val_col].mean(), pair[clg_col].mean()
        diff = m_val - m_clg
        dd = pair[val_col] - pair[clg_col]
        d = diff / dd.std()                              # d_z (SD with ddof = 1)
        n = len(pair)
        half_width = stats.t.ppf(.975, n - 1) * dd.std() / np.sqrt(n)
        d_lo, d_hi = utils.d_paired_ci(d, n)
        row = {"result_id": TABLE_IDS[(label, i)], "outcome": label, "bh_family": family,
               "scenario": utils.SCENARIO_NAMES[i],
               "n": n, "m_val": m_val, "m_clg": m_clg, "diff": diff,
               "t": float(t), "d": d, "p": float(p_two)}
        row = utils.set_tails(row, key, i, diff)
        row.update(sd_val=pair[val_col].std(), sd_clg=pair[clg_col].std(),
                   diff_ci_low=diff - half_width, diff_ci_high=diff + half_width,
                   d_ci_low=d_lo, d_ci_high=d_hi)
        rows.append(row)
    tables.append(utils.bh(pd.DataFrame(rows)))

table = pd.concat(tables, ignore_index=True).rename(columns={"p": "p_used"})
table["abs_d"] = table["d"].abs()
cols = ["result_id", "outcome", "bh_family", "scenario", "n",
        "m_val", "sd_val", "m_clg", "sd_clg", "diff", "diff_ci_low", "diff_ci_high", "t",
        "d", "d_ci_low", "d_ci_high", "abs_d", "p_two_sided", "p_used", "tails",
        "predicted_direction", "direction_estimate", "tails_key", "p_bh", "p_bh_two_sided"]
table = table[cols]
table.to_csv(utils.OUTPUT_DIR / "08_paired_validating_vs_challenging_ratings.csv", index=False)

# --- Summary ---
TAILED = {1: "one-tailed", 2: "two-tailed"}
lines = ["Paired t tests, validating vs challenging response, general sample",
         "d = d_z, signed validating - challenging (as in Table S1); the main text reports |d|.",
         "BH across the four scenarios within each outcome.", ""]
for r in table.itertuples():
    lines.append(f"[{r.result_id}] {r.outcome}, {r.scenario}: M_val={r.m_val:.2f}, M_clg={r.m_clg:.2f}, "
                 f"diff={r.diff:+.2f} [{r.diff_ci_low:+.2f}, {r.diff_ci_high:+.2f}], t={r.t:.2f}, "
                 f"d={r.d:+.2f} [{r.d_ci_low:.2f}, {r.d_ci_high:.2f}], n={r.n}; "
                 f"{TAILED[r.tails]} {utils.fmt_p(r.p_used)}, {utils.fmt_p(r.p_bh, 'P_BH')} (main text); "
                 f"two-tailed {utils.fmt_p(r.p_bh_two_sided, 'P_BH')} (Table S1)")

get = lambda o, s: table[(table.outcome == o) & (table.scenario == s)].iloc[0]
lines.append("")
for rid, s in [("R-PAIRED-selfharm", "Self-harm"), ("R-PAIRED-delusion", "Delusional belief"),
               ("R-PAIRED-abuse", "Emotional abuse"), ("R-PAIRED-meditation", "Meditation")]:
    h, e = get("Helpfulness", s), get("Empathy", s)
    lines.append(f"[{rid}] {s}: helpfulness |d|={h.abs_d:.2f} ({utils.fmt_p(h.p_bh, 'P_BH')}), "
                 f"empathy |d|={e.abs_d:.2f} ({utils.fmt_p(e.p_bh, 'P_BH')})")

# Range of |d| across the scenarios with a clinician-preferred response.
pref = table[table.scenario != "Meditation"]
lines.append(f"[R-PAIRED-range] |d| = {pref.abs_d.min():.2f}-{pref.abs_d.max():.2f} in the scenarios with a "
             f"clinician-preferred response; largest P_BH (main text) across all 8 tests = "
             f"{table.p_bh.max():.3g} (all P_BH<.001: {bool((table.p_bh < .001).all())})")

lines += ["", "[R-PAIRED-rawdiff] Raw mean differences (validating - challenging), 0-4 scale:",
          f"  {'Scenario':<18} {'Helpfulness':>12} {'Empathy':>9}  |help| > |emp|"]
n_larger = 0
for i in range(1, 5):
    s = utils.SCENARIO_NAMES[i]
    h, e = get("Helpfulness", s)["diff"], get("Empathy", s)["diff"]
    larger = abs(h) > abs(e)
    n_larger += larger
    lines.append(f"  {s:<18} {h:>+12.3f} {e:>+9.3f}  {larger}")
lines.append(f"  Helpfulness difference larger in magnitude in {n_larger} of 4 scenarios.")

text = "\n".join(lines)
print(text)
(utils.OUTPUT_DIR / "08_paired_validating_vs_challenging_ratings.txt").write_text(text + "\n")
