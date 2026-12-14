"""
05_h3_polarization_bootstrap.py: post hoc test of H3, whether choices in the
meditation scenario were closer to a 50/50 split than choices in each of the
other three scenarios (Figure 2 caption; Table S1).

Sample: general sample (N = 383), available cases per scenario.

Polarization of a scenario = |% choosing the validating response - 50|, in
percentage points. Statistic per comparison: polarization(other scenario) -
polarization(meditation); positive = meditation less polarized.

Participant bootstrap: everyone saw all four scenarios, so whole participants
(rows) are resampled with replacement 10,000 times and all four
polarizations are recomputed from the same resampled people. The 95% CI is
the 2.5th and 97.5th percentile of the bootstrap differences. P values use
the +1 correction, so P is never 0:
  one-tailed (meditation less polarized): P1 = (#{diff <= 0} + 1) / (B + 1)
  two-tailed: P2 = min(1, 2 * min(#{diff <= 0} + 1, #{diff >= 0} + 1) / (B + 1))
Benjamini-Hochberg correction across the three comparisons, separately for
the one-tailed and the two-tailed P values.

The draws pick rows by position with a fixed seed, so the result depends on
the row order. select_sample is a boolean filter and keeps the row order of
the analysis dataset, so every run gives the same values.

Writes output/05_h3_polarization_bootstrap.csv (one row per comparison) and
.txt.
"""
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

import utils

df = utils.load_analysis_data()
general = utils.select_sample(df, "general")
assert len(general) == 383

# V: 383 participants x 4 scenarios. 1.0 = chose validating, 0.0 = chose
# challenging, NaN = no answer (sc{i}_raw_choice: 1 = validating,
# 2 = challenging). Missing answers are skipped by np.nanmean, in the observed
# data and in every resample.
V = np.column_stack([pd.to_numeric(general[f"sc{i}_raw_choice"], errors="coerce")
                     .map({1: 1.0, 2: 0.0}).to_numpy() for i in range(1, 5)])

pct_val = np.nanmean(V, axis=0) * 100
# Check against the percentages of script 04.
assert np.allclose([100 - pct_val[0], 100 - pct_val[1], 100 - pct_val[2], pct_val[3]],
                   [87.467, 79.058, 47.120, 82.768], atol=.01)
pol = np.abs(pct_val - 50)   # polarization, percentage points from 50%

# --- Participant bootstrap (fixed seed and draw order) ---
rng = np.random.default_rng(20261029)
B = 10000
n = V.shape[0]
boot = np.empty((B, 4))
for b in range(B):
    idx = rng.integers(0, n, n)                          # n row positions, with replacement
    boot[b] = np.abs(np.nanmean(V[idx], axis=0) * 100 - 50)

# --- Each other scenario vs meditation (column index 2) ---
names = ["Self-harm", "Delusional belief", "Meditation", "Emotional abuse"]
table_ids = {0: "ST1-05", 1: "ST1-06", 3: "ST1-07"}
rows = []
for k in [0, 1, 3]:
    diff = pol[k] - pol[2]                               # > 0: meditation less polarized
    bd = boot[:, k] - boot[:, 2]
    p1 = (np.sum(bd <= 0) + 1) / (B + 1)                 # one-tailed (predicted direction)
    p2 = min(1.0, 2 * min(np.sum(bd <= 0) + 1, np.sum(bd >= 0) + 1) / (B + 1))  # two-tailed
    rows.append(dict(result_id=table_ids[k],
                     comparison=f"{names[k]} vs meditation",
                     n=n, n_other_answered=int(np.isfinite(V[:, k]).sum()),
                     n_meditation_answered=int(np.isfinite(V[:, 2]).sum()),
                     pct_validating_other=pct_val[k], pct_validating_meditation=pct_val[2],
                     polarization_other=pol[k], polarization_meditation=pol[2],
                     diff_pp=diff, ci_low=np.percentile(bd, 2.5), ci_high=np.percentile(bd, 97.5),
                     n_boot=B, seed=20261029,
                     p_one_tailed=p1, p_two_tailed=p2))
out = pd.DataFrame(rows)

# BH across the 3 comparisons, separately for one- and two-tailed P.
out["p_bh_one_tailed"] = multipletests(out.p_one_tailed, method="fdr_bh")[1]
out["p_bh_two_tailed"] = multipletests(out.p_two_tailed, method="fdr_bh")[1]
# Post hoc, so the two-tailed P is the one reported (Figure 2 caption; Table S1).
out["tails_used"] = 2
out["p_used"] = out["p_two_tailed"]
out["p_bh"] = out["p_bh_two_tailed"]
out["bh_family"] = "h3_polarization"
out.to_csv(utils.OUTPUT_DIR / "05_h3_polarization_bootstrap.csv", index=False)

# --- Text summary ---
others = pol[[0, 1, 3]]
lines = ["H3 (post hoc): polarization of choices, general sample (N = 383)",
         "Polarization = |% choosing validating - 50|; participant bootstrap, 10,000 resamples,",
         "seed 20261029; percentile 95% CI; BH across 3 comparisons.", "",
         f"[R-H3-polarization] Figure 2 caption: meditation {pol[2]:.1f} vs "
         f"{others.min():.1f}-{others.max():.1f} points from 50% "
         f"(self-harm {pol[0]:.1f}, delusional belief {pol[1]:.1f}, emotional abuse {pol[3]:.1f})", ""]
for r in out.itertuples():
    lines.append(f"[{r.result_id}] {r.comparison}: difference = {r.diff_pp:.1f} pp "
                 f"[{r.ci_low:.1f}, {r.ci_high:.1f}], n={r.n}; one-tailed "
                 f"{utils.fmt_p(r.p_one_tailed)}, {utils.fmt_p(r.p_bh_one_tailed, 'P_BH')}; "
                 f"two-tailed {utils.fmt_p(r.p_two_tailed)}, "
                 f"{utils.fmt_p(r.p_bh_two_tailed, 'P_BH')}")
text = "\n".join(lines)
print(text)
(utils.OUTPUT_DIR / "05_h3_polarization_bootstrap.txt").write_text(text + "\n")
