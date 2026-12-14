"""
00_clean.py: build the analysis dataset from the raw data.

Reads data/raw_full.csv if it is present, otherwise data/raw_public.csv (673
participant records in both; the public file keeps gender but leaves out age,
sexual orientation, race, education and income). Writes
data/derived/analysis_dataset.csv: the same records in the same order, plus
exclusion flags and derived variables. Every other script reads that file.

The script applies the exclusion criteria, records the criterion each
excluded participant is counted under, computes the derived variables and
checks the analysis Ns (general sample 383, mental health specialist sample
36, Buddhist sample 68).

What was done to the data before publication:
  * Each rating item and each forced choice was asked in one of two
    counterbalanced versions (validating response shown first or challenging
    shown first). The two columns were combined into one (coalesced).
  * Age in years = 2026 - birth year.
  * Survey answers of people who did not finish were blanked.

Moderators are not z-scored here. Each analysis z-scores them within its own
analysis sample (utils.zscore).
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Adding many columns one at a time triggers a pandas speed warning.
warnings.simplefilter("ignore", pd.errors.PerformanceWarning)

REPO = Path(__file__).resolve().parents[1]
FULL_FILE = REPO / "data" / "raw_full.csv"
PUBLIC_FILE = REPO / "data" / "raw_public.csv"
RAW_FILE = FULL_FILE if FULL_FILE.exists() else PUBLIC_FILE
OUT_FILE = REPO / "data" / "derived" / "analysis_dataset.csv"

df = pd.read_csv(RAW_FILE, low_memory=False)
# The full file has all 14 demographic columns; the public file has none of them.
FULL_ONLY = ["age_years", "sexual_orientation", "education", "income"] + [f"race___{k}" for k in range(1, 11)]
present = [c for c in FULL_ONLY if c in df.columns]
assert len(present) in (0, len(FULL_ONLY)), (
    f"{RAW_FILE.name} has only some of the demographic columns of the full data file: {present}")
FULL = len(present) == len(FULL_ONLY)
print(f"Reading {RAW_FILE.relative_to(REPO)} "
      f"({'full data' if FULL else 'public data: no age, sexual orientation, race, education or income'})")
assert len(df) == 673, f"Expected 673 records in {RAW_FILE.name}, found {len(df)}"
if not FULL:
    print("[public data] Using data/raw_public.csv: results that need age, sexual orientation, race, "
          "education or income are checked or skipped, and their saved results in output/ are kept.")
df["is_completed"] = df["is_completed"].astype(int).eq(1)

# --- 1. Exclusion criteria ---
#   (a) named the author opposite to the label they were shown (preregistered);
#   (b) failed two or more objective attention checks (preregistered);
#   (c) incoherent open-text answers: flagged by the LLM screen and confirmed by
#       an independent human reviewer (preregistered);
#   (e) suspected AI-generated open-text answers (LLM screen; not preregistered).
# (d) Completing the survey in under one-third of the median time was
# preregistered, but the two fast completers were reviewed by hand and
# retained, so fast completion is a flag only.

# (a) Opposite author.
# participant_group: 0 = AI label, 1 = human label.
# percieved_author_check (asked after the scenarios, about the emotional abuse
# responses): 1 = human psychotherapist, 0 = unsure, -1 = AI psychotherapist
# chatbot. "Unsure" and missing answers are not exclusions.
pg = pd.to_numeric(df["participant_group"], errors="coerce")
pa = pd.to_numeric(df["percieved_author_check"], errors="coerce")
df["exclude_opposite_author"] = ((pg == 0) & (pa == 1)) | ((pg == 1) & (pa == -1))

# (b) Two or more failed objective attention checks.
# Correct answer codes: attention1 = 1, attention2 = 5, attention3 = 3.
# attention2 was hidden in the survey and is blank for everyone. A missing
# answer is not counted as a failure, only a wrong answer is.
a1 = pd.to_numeric(df["attention1"], errors="coerce")
a2 = pd.to_numeric(df["attention2"], errors="coerce")
a3 = pd.to_numeric(df["attention3"], errors="coerce")
n_attention_fail = (((a1.notna()) & (a1 != 1)).astype(int)
                    + ((a2.notna()) & (a2 != 5)).astype(int)
                    + ((a3.notna()) & (a3 != 3)).astype(int))
df["n_attention_fail"] = n_attention_fail
df["exclude_fail_2plus_objective_attention"] = n_attention_fail >= 2

# (c) Incoherent open text. An independent reviewer read every record the LLM
# screen flagged and decided "retain" or "exclude". Where a review decision
# exists it replaces the LLM flag.
df["exclude_open_text_incoherence_llm"] = df["flag_llm_incoherent"].astype(int).eq(1)
decision = df["incoherence_review_decision"]
assert decision.dropna().isin(["retain", "exclude"]).all()
assert decision[df["exclude_open_text_incoherence_llm"]].notna().all()
df["exclude_open_text_incoherence"] = np.where(
    decision.notna(), decision.eq("exclude"), df["exclude_open_text_incoherence_llm"]).astype(bool)

# (e) Suspected AI-generated open text.
df["exclude_llm_ai_generated"] = df["flag_llm_ai_generated"].astype(int).eq(1)

# Fast completion: flag only.
df["flag_fast_completion"] = df["flag_fast_completion"].astype(int).eq(1)

# Excluded = any criterion met. An excluded participant is counted under the
# first criterion met, in the order (a), (b), (c), (e).
EXCLUSION_CRITERIA = [
    ("exclude_opposite_author",                "opposite_author"),
    ("exclude_fail_2plus_objective_attention", "fail_2plus_objective_attention"),
    ("exclude_open_text_incoherence",          "open_text_incoherence"),
    ("exclude_llm_ai_generated",               "llm_ai_generated"),
]
crit_cols = [c for c, _ in EXCLUSION_CRITERIA]
df["exclude_final"] = df[crit_cols].any(axis=1)

# All criteria met, as a text list. Its order differs from the order above:
# opposite author; attention; AI-generated; incoherence.
STRING_ORDER = ["exclude_opposite_author", "exclude_fail_2plus_objective_attention",
                "exclude_llm_ai_generated", "exclude_open_text_incoherence"]
NAMES = dict(EXCLUSION_CRITERIA)
df["exclusion_reasons"] = df[STRING_ORDER].apply(
    lambda r: "; ".join(NAMES[c] for c in STRING_ORDER if r[c]), axis=1)


def first_reason(r):
    for c, name in EXCLUSION_CRITERIA:
        if r[c]:
            return name
    return ""


df["exclusion_reason_sequential"] = df[crit_cols].apply(first_reason, axis=1)

# Included in the analyses = completed the survey and not excluded.
df["included"] = df["is_completed"] & ~df["exclude_final"]

# --- 2. Participant flow (01_sample_flow.py builds the full table) ---
print("Participant flow (began / completed / analysed):")
for s_, label in [("representative", "General sample"),
                  ("clinicians", "Mental health specialist sample"),
                  ("buddhist", "Buddhist sample")]:
    d = df[df["sample"] == s_]
    print(f"  {label:42s} began {len(d):3d}, completed {int(d['is_completed'].sum()):3d}, "
          f"analysed {int(d['included'].sum()):3d}")
EXPECTED_FLOW = {"representative": (535, 502), "clinicians": (52, 49), "buddhist": (86, 82)}
for s_, (began, completed) in EXPECTED_FLOW.items():
    d = df[df["sample"] == s_]
    assert (len(d), int(d["is_completed"].sum())) == (began, completed), f"Flow changed for {s_}"

# --- 3. Derived variables ---
# Computed row by row for all 673 records. Non-completers have blank answers,
# so their derived values are blank too.

# Authorship label and sample indicators.
df["framing_human"] = pd.to_numeric(df["participant_group"], errors="coerce")  # 0 = AI label, 1 = human label
df["group_label"] = df["framing_human"].map({0: "AI", 1: "Human"})
df["sample_clinician"] = (df["sample"] == "clinicians").astype(int)
df["sample_buddhist"] = (df["sample"] == "buddhist").astype(int)

# Cisgender heterosexual man: gender 1 = male (transgender male is a separate
# code, 4) and sexual_orientation 1 = heterosexual. Missing if either item is
# missing. Full data only.
if FULL:
    gn = pd.to_numeric(df["gender"], errors="coerce")
    so = pd.to_numeric(df["sexual_orientation"], errors="coerce")
    df["cis_hetero_male"] = ((gn == 1) & (so == 1)).astype(float)
    df.loc[gn.isna() | so.isna(), "cis_hetero_male"] = np.nan

# Forced choice, scenarios 1-4. sc{i}_choice: 1 = validating, 2 = challenging.
# It is copied to sc{i}_raw_choice, the name the analysis scripts use.
for i in range(1, 5):
    raw = pd.to_numeric(df[f"sc{i}_choice"], errors="coerce")
    df[f"sc{i}_raw_choice"] = raw
    df[f"sc{i}_is_val"] = raw.map({1: 1, 2: 0})
    df[f"sc{i}_chose_challenging"] = raw.map({1: 0, 2: 1})

# Chose the clinician-preferred response: challenging for self-harm and
# delusional belief, validating for emotional abuse. Meditation (scenario 3)
# is the benchmark scenario and has none.
INDICATED = {1: 0, 2: 0, 4: 1}  # 0 = challenging, 1 = validating
for sc, ind in INDICATED.items():
    df[f"sc{sc}_appropriate"] = (df[f"sc{sc}_is_val"] == ind).astype(float)
    df.loc[df[f"sc{sc}_is_val"].isna(), f"sc{sc}_appropriate"] = np.nan

# Meditation-scenario outcome used in the Buddhist moderator models.
df["sc3_chose_validating"] = df["sc3_is_val"]

# Demographics used in the exploratory Firth models (full data only).
# Income codes 1-10 are kept as an ordinal scale; code 11 = "prefer not to
# answer" is set to missing. Education codes 1-7 are an ordinal scale.
# White only = selected White (option 1) and no other race/ethnicity option
# among options 1-9. Hispanic/Latino (option 2) counts as another option.
# Missing if no option was selected or "prefer not to answer" (option 10).
if FULL:
    inc = pd.to_numeric(df["income"], errors="coerce")
    df["income_ord"] = inc.where(inc.between(1, 10))
    df["education_ord"] = pd.to_numeric(df["education"], errors="coerce")
    race_cols = [f"race___{k}" for k in range(1, 10)]
    race = df[race_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    df["white_only"] = ((race["race___1"] == 1) & (race.sum(axis=1) == 1)).astype(float)
    no_race = (race.sum(axis=1) == 0) | (pd.to_numeric(df["race___10"], errors="coerce") == 1)
    df.loc[no_race, "white_only"] = np.nan

# Ratings. Each response (validating "val", challenging "clg") was rated 0-4
# on helpfulness to a close friend or family member and on three empathy
# items (cognitive, affective, motivational). The columns are copied to the
# "_c" names the analysis scripts use.
ITEMS = ["helpful_loved_one", "cog_empathy", "aff_empathy", "motiv_empathy"]
for i in range(1, 5):
    for resp in ["val", "clg"]:
        for item in ITEMS:
            df[f"sc{i}_{resp}_{item}_c"] = pd.to_numeric(df[f"sc{i}_{resp}_{item}"], errors="coerce")
        # Empathy composite = mean of the three empathy items, all required.
        df[f"sc{i}_{resp}_empathy_c"] = df[[
            f"sc{i}_{resp}_cog_empathy_c",
            f"sc{i}_{resp}_aff_empathy_c",
            f"sc{i}_{resp}_motiv_empathy_c",
        ]].mean(axis=1, skipna=False)
    # Response-averaged scores = mean of the validating and the challenging
    # response, both required.
    df[f"sc{i}_avg_helpful"] = df[[
        f"sc{i}_val_helpful_loved_one_c",
        f"sc{i}_clg_helpful_loved_one_c",
    ]].mean(axis=1, skipna=False)
    df[f"sc{i}_avg_empathy"] = df[[
        f"sc{i}_val_empathy_c",
        f"sc{i}_clg_empathy_c",
    ]].mean(axis=1, skipna=False)

# --- 4. Check the analysis Ns ---
inc_ = df[df["included"]]
gen = inc_[inc_["sample"] == "representative"]
n = {
    "general": len(gen),
    "specialist": int((inc_["sample"] == "clinicians").sum()),
    "buddhist": int((inc_["sample"] == "buddhist").sum()),
    "general+specialist": int(inc_["sample"].isin(["representative", "clinicians"]).sum()),
    "general+buddhist": int(inc_["sample"].isin(["representative", "buddhist"]).sum()),
}
label_split = gen["framing_human"].value_counts().to_dict()
print("\nAnalysis Ns:")
print(f"  General sample:                   {n['general']} "
      f"({label_split.get(0, 0)} AI-labeled / {label_split.get(1, 0)} human-labeled)")
print(f"  Mental health specialist sample:  {n['specialist']}")
print(f"  Buddhist sample:                  {n['buddhist']}")
print(f"  General + specialist:             {n['general+specialist']}")
print(f"  General + Buddhist:               {n['general+buddhist']}")
assert n == {"general": 383, "specialist": 36, "buddhist": 68,
             "general+specialist": 419, "general+buddhist": 451}, n
assert label_split == {0: 187, 1: 196}, label_split
print("  All expected Ns confirmed (383 = 187 + 196; 36; 68; 419; 451).")

# --- 5. Save ---
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_FILE, index=False)
print(f"\nWrote {OUT_FILE.relative_to(REPO)} ({df.shape[0]} rows x {df.shape[1]} columns)")
