"""
06_h4_label_on_choice.py: H4, effect of the authorship label (human vs AI
psychotherapist) on which response people choose (main text; Table S1).

Sample: general sample (N = 383), complete cases per scenario. One logistic
regression per scenario with HC0 robust SEs: outcome = chose the counted
response, predictor = human label. The OR CI is exp(b +/- 1.96 x SE). The
difference in percentage points (human minus AI) has a Newcombe 95% CI and
no test. Tests are two-tailed: both responses in a pair carry the same label,
so the preregistration implies no direction. Benjamini-Hochberg correction
across the four scenarios.

Writes output/06_h4_label_on_choice.csv (one row per scenario) and .txt.
"""
import numpy as np
import pandas as pd

import utils

df = utils.load_analysis_data()
gen = utils.select_sample(df, "general")
assert len(gen) == 383, len(gen)

# Counted response per scenario: 0 = challenging, 1 = validating. It is the
# clinician-preferred response. Meditation is the benchmark scenario and has
# none; the challenging response is counted there.
COUNTED = {1: 0, 2: 0, 3: 0, 4: 1}


def newcombe_diff(k1, n1, k2, n2, level=0.95):
    """Difference of two proportions p1 - p2 with the Newcombe (1998) hybrid
    score interval (his "method 10"), built from the two Wilson intervals."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = utils.wilson_ci(k1, n1, level)
    l2, u2 = utils.wilson_ci(k2, n2, level)
    d = p1 - p2
    return d, d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


rows = []
for i in range(1, 5):
    # Complete cases: a forced choice can be missing (survey display error).
    sub = gen[[f"sc{i}_is_val", "framing_human"]].dropna().copy()
    sub["dv"] = (sub[f"sc{i}_is_val"] == COUNTED[i]).astype(int)

    # Logistic regression: exp(b) is the odds ratio, human vs AI label.
    m = utils.fit_logistic("dv ~ framing_human", sub)
    b, se = float(m.params["framing_human"]), float(m.bse["framing_human"])
    p = float(m.pvalues["framing_human"])
    grp = sub.groupby("framing_human")["dv"]
    k_ai, n_ai = int(grp.sum().get(0, 0)), int(grp.size().get(0, 0))
    k_h, n_h = int(grp.sum().get(1, 0)), int(grp.size().get(1, 0))

    row = {"bh_family": "label_on_choice", "scenario": utils.SCENARIO_NAMES[i],
           "counted_response": "challenging" if COUNTED[i] == 0 else "validating",
           "n": len(sub), "n_ai": n_ai, "n_human": n_h, "k_ai": k_ai, "k_human": k_h,
           "pct_ai": 100 * k_ai / n_ai, "pct_human": 100 * k_h / n_h,
           "coef": b, "se_hc0": se, "or_": float(np.exp(b)),
           "or_ci_low": float(np.exp(b - 1.96 * se)), "or_ci_high": float(np.exp(b + 1.96 * se)),
           "p": p}
    row = utils.set_tails(row, "label_on_choice", i, b)

    # Percentage-point difference, human minus AI, with the Newcombe CI.
    d, lo, hi = newcombe_diff(k_h, n_h, k_ai, n_ai)
    row.update(diff_pp_human_minus_ai=100 * d, diff_pp_ci_low=100 * lo, diff_pp_ci_high=100 * hi,
               diff_ci_method="Newcombe hybrid score (method 10)")
    rows.append(row)

# --- Benjamini-Hochberg across the four scenarios ---
table = utils.bh(pd.DataFrame(rows))
table = table.drop(columns=["direction_estimate"])
out_csv = utils.OUTPUT_DIR / "06_h4_label_on_choice.csv"
table.to_csv(out_csv, index=False)

# --- Text summary ---
lines = ["06_h4_label_on_choice: H4, authorship label -> choice (general sample, N = 383)",
         "Logistic regression with HC0 robust SEs; two-tailed;",
         "BH across the four scenarios (family label_on_choice).", ""]
lines.append("R-H4-pcts (main text): % choosing the clinician-preferred response, AI vs human label")
for _, r in table.iterrows():
    tag = " [challenging]" if r["scenario"] == "Meditation" else ""
    lines.append(f"  {r['scenario']}{tag}: {r['pct_ai']:.1f}% vs {r['pct_human']:.1f}%")
lines.append("")
lines.append("R-H4-or (main text) and Table S1 rows ST1-08..11 (n AI/human | OR | 95% CI | P_BH):")
for _, r in table.iterrows():
    lines.append(f"  H4: {r['scenario']} & {r['n_ai']}/{r['n_human']} & OR = {r['or_']:.2f} & "
                 f"[{r['or_ci_low']:.2f}, {r['or_ci_high']:.2f}] & "
                 f"{utils.fmt_p(r['p_bh'], 'P_BH')}   (P = {utils.fmt_p(r['p_two_sided'])[2:]})")
lines.append(f"  -> ORs {table['or_'].min():.2f}-{table['or_'].max():.2f}; P_BH "
             f"{', '.join(utils.fmt_p(x, '')[1:] for x in table['p_bh'])}")
lines.append("")
lines.append("Table S1 rows ST1-12..15 (human - AI, percentage points, Newcombe 95% CI):")
for _, r in table.iterrows():
    lines.append(f"  H4: {r['scenario']} & {r['n_ai']}/{r['n_human']} & Difference = "
                 f"{r['diff_pp_human_minus_ai']:+.1f} pp & [{r['diff_pp_ci_low']:.1f}, {r['diff_pp_ci_high']:.1f}]")
txt = "\n".join(lines) + "\n"
(utils.OUTPUT_DIR / "06_h4_label_on_choice.txt").write_text(txt, encoding="utf-8")
print(txt)
