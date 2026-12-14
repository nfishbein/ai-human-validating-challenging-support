"""
17_moderator_correlations_vif.py: correlations among the 11 moderators and
each moderator's variance inflation factor (Table S7).

Sample: general + mental health specialist samples (n = 419). Raw moderator
scores (Pearson r and the VIF do not depend on z-scoring). Correlations use
pairwise deletion. The VIF uses complete cases on all 11 moderators: each
moderator is regressed on the other 10 with an intercept, VIF = 1 / (1 - R^2).

Writes output/17_moderator_correlations_vif.csv (full precision),
__table_s7.csv (Table S7 layout) and .txt.
"""
import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

import utils

df = utils.load_analysis_data()
inc = df[df["included"]]
# General sample first, then the specialist sample.
gs = pd.concat([inc[inc["sample"] == "representative"], inc[inc["sample"] == "clinicians"]])
assert len(gs) == 419

# The 11 moderators and their row labels, in Table S7 order.
MOD11 = ["mental_health_literacy2b", "mental_health_engagement", "better_others", "better_self",
         "meditation_exp", "buddhism_positive", "buddhism_familiar", "buddhism_interest",
         "guidance_aiper", "help_psychotherapist", "help_ai"]
LABELS = ["Mental health literacy", "Mental health engagement", "Strength over emotion, for others",
          "Strength over emotion, for self", "Meditation experience", "Positive attitude toward Buddhism",
          "Familiarity with Buddhism", "Interest in Buddhism", "Therapist preference (human → AI)",
          "Perceived helpfulness of psychotherapy", "Perceived helpfulness of AI chatbots"]

X = gs[MOD11].apply(pd.to_numeric, errors="coerce")

# --- Pearson correlations, pairwise deletion ---
corr = X.corr()
# Number of participants behind each pairwise correlation.
notna = X.notna().astype(int)
n_pair = notna.T @ notna

# --- VIF: complete cases, design matrix with a constant in the first column ---
Xc = X.dropna()
Xv = np.column_stack([np.ones(len(Xc)), Xc.to_numpy()])
vif = pd.Series([variance_inflation_factor(Xv, k + 1) for k in range(len(MOD11))], index=MOD11)

# --- Table S7 layout ---
MINUS = "−"


def fr(r):
    """Correlation with 2 decimals, no leading zero, typographic minus."""
    if not np.isfinite(r):
        return "—"
    if round(r, 2) == 0:   # no negative zero
        return ".00"
    return f"{r:.2f}".replace("0.", ".", 1).replace("-", MINUS)


rows = []
for i, v in enumerate(MOD11):
    row = {"result_id": f"ST7-{i + 1:02d}", "variable": f"{i + 1}. {LABELS[i]}"}
    for j in range(len(MOD11)):
        row[str(j + 1)] = fr(corr.iloc[i, j]) if j < i else ("—" if j == i else "")
    row["VIF"] = f"{vif[v]:.2f}"
    rows.append(row)
table_s7 = pd.DataFrame(rows)

# Full-precision output: one row per moderator.
full = corr.copy()
full.columns = [f"r_{c}" for c in full.columns]
full.insert(0, "label", LABELS)
full.insert(0, "result_id", [f"ST7-{i + 1:02d}" for i in range(len(MOD11))])
full["vif"] = vif
full["n_nonmissing"] = X.notna().sum()
full["n_min_pairwise"] = n_pair.min(axis=1)
full["n_complete_cases_vif"] = len(Xc)
full.index.name = "variable"

# --- Save ---
stem = "17_moderator_correlations_vif"
utils.OUTPUT_DIR.mkdir(exist_ok=True)
full.to_csv(utils.OUTPUT_DIR / f"{stem}.csv")
table_s7.to_csv(utils.OUTPUT_DIR / f"{stem}__table_s7.csv", index=False)

L = [f"Table S7: correlations among the 11 moderators (general + specialist samples, n = {len(gs)})",
     "Pearson r with pairwise deletion (pairwise n = "
     f"{int(n_pair.to_numpy().min())}-{int(n_pair.to_numpy().max())}); "
     f"VIF from regressing each moderator on the other 10 with an intercept, complete cases (n = {len(Xc)}).",
     "",
     table_s7.to_string(index=False),
     "",
     "The Table S7 note also cites the largest r (.72) and VIF (2.35) among predictors of the "
     "multivariable models: see output/14_firth_multivariable_models.txt."]
txt = "\n".join(L)
(utils.OUTPUT_DIR / f"{stem}.txt").write_text(txt + "\n")
print(txt)
