"""
15_gender_emotional_abuse.py: gender and choice of the validating response in
the emotional abuse scenario (exploratory, not preregistered; Table S8).

Sample: general + mental health specialist samples (N = 419). Logistic
regressions with HC0 robust SEs, each adjusted for specialist-sample
membership. P values are two-tailed and uncorrected.

With the public data file (gender is the only demographic), the two models
adjusted for race and for sexual orientation are skipped; the other two are
recomputed and compared with the saved file.

Writes output/15_gender_emotional_abuse.csv and .txt.
"""
import numpy as np
import pandas as pd

import utils

OUT = utils.OUTPUT_DIR
OUT.mkdir(exist_ok=True)

df = utils.select_sample(utils.load_analysis_data(), "general+specialist")
assert len(df) == 419
FULL = utils.full_data_available(df)

# Gender codes: 1 man, 2 woman, 3 nonbinary, 4 transgender man, 5 transgender
# woman, 6 another identity, 7 unsure. Men = codes 1 and 4.
gender = pd.to_numeric(df["gender"], errors="coerce")
df["man"] = gender.isin([1, 4]).astype(float)
df.loc[gender.isna(), "man"] = np.nan
# Heterosexual = sexual orientation code 1; every other answer counts as 0.
if FULL:
    orientation = pd.to_numeric(df["sexual_orientation"], errors="coerce")
    df["heterosexual"] = (orientation == 1).astype(float)
    df.loc[orientation.isna(), "heterosexual"] = np.nan

# Outcome: sc4_is_val = 1 if the validating (clinician-preferred) response was
# chosen. white_only is missing for the two participants who did not report
# race, so the race-adjusted model has n = 417.
MODELS = [
    ("Men vs all other participants", "sc4_is_val ~ man + sample_clinician", "man"),
    ("Adjusted for race (White only vs all others)",
     "sc4_is_val ~ man + white_only + sample_clinician", "man"),
    ("Adjusted for sexual orientation (heterosexual vs all others)",
     "sc4_is_val ~ man + heterosexual + sample_clinician", "man"),
    ("Men x authorship label interaction",
     "sc4_is_val ~ man * framing_human + sample_clinician", "man:framing_human"),
]
rows = []
for label, formula, term in MODELS:
    if not FULL and ("white_only" in formula or "heterosexual" in formula):
        utils.note_public(f"Table S8, {label}: {utils.NEEDS_FULL_DATA}")
        continue
    fit = utils.fit_logistic(formula, df)
    rows.append(utils.extract(fit, term, "logistic",
                              {"model": label, "formula": formula, "n": int(fit.nobs)}))
res = pd.DataFrame(rows)
utils.save_or_check(res, OUT / "15_gender_emotional_abuse.csv", ["model", "term"], FULL, expected_rows=2)

# Percentage choosing each response, men vs all other participants.
men, others = df.loc[df["man"] == 1, "sc4_is_val"], df.loc[df["man"] == 0, "sc4_is_val"]
lines = [
    "Gender and choice of the validating response, emotional abuse scenario "
    f"(exploratory; general + specialist samples, N = {len(df)})",
    f"Men: n = {len(men)} (including {int((gender == 4).sum())} transgender man); "
    f"all other participants: n = {len(others)}",
    "",
    f"[R-MEN-main] Chose validating: men {int(men.sum())}/{len(men)} ({100 * men.mean():.1f}%) vs "
    f"all others {int(others.sum())}/{len(others)} ({100 * others.mean():.1f}%)",
    f"[R-DISC-men-twice] Chose challenging: men {100 - 100 * men.mean():.1f}% vs all others {100 - 100 * others.mean():.1f}%",
    "",
    "Table S8 (OR for choosing the validating response; 95% CI; two-tailed P)",
]
S8_IDS = {"Men vs all other participants": "ST8-01; R-MEN-main",
          "Adjusted for race (White only vs all others)": "ST8-02; R-MEN-adjusted",
          "Adjusted for sexual orientation (heterosexual vs all others)": "ST8-03; R-MEN-adjusted",
          "Men x authorship label interaction": "ST8-04; R-MEN-adjusted"}
for r in res.itertuples():
    lines.append(f"  [{S8_IDS[r.model]}] {r.model}: n = {r.n}, OR = {r.or_:.2f} [{r.or_ci_low:.2f}, {r.or_ci_high:.2f}], "
                 f"{utils.fmt_p(r.p)}")
print("\n".join(lines))
utils.save_text("\n".join(lines), OUT / "15_gender_emotional_abuse.txt", FULL)
