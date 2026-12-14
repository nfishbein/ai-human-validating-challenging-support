"""
10_moderators_of_choice.py: participant characteristics as moderators of
which response was chosen (preregistered moderators; Table S2).

  1. Mental health literacy and engagement -> choosing the clinician-preferred
     response (general + mental health specialist samples, N = 419).
  2. Strength-over-emotion beliefs -> choosing the challenging response in
     the self-harm and delusional belief scenarios (same sample).
  3. Meditation experience and attitudes toward Buddhism -> choosing the
     validating response in the meditation scenario (general + Buddhist
     samples, N = 451).
  4. The same models as 3 in the general sample (N = 383), as preregistered.

One logistic regression per moderator and scenario (HC0 robust SEs), OR per
SD of the moderator. Only the strength-over-emotion tests are one-tailed
(predicted OR > 1). The main text reports the P_BH in column p_bh (one-tailed
where directional); Table S2 reports the two-tailed P_BH (p_bh_two_sided).

Writes output/10_moderators_of_choice.csv (one row per test) and .txt.
"""
import pandas as pd

import utils

OUT = utils.OUTPUT_DIR
OUT.mkdir(exist_ok=True)
SC = utils.SCENARIO_NAMES
LAB = utils.MODERATOR_LABELS
TAILED = {1: "one-tailed", 2: "two-tailed"}
LINES = []


def say(s=""):
    print(s)
    LINES.append(s)


def run_logistic_family(data, outcome_by_sc, mods, covariate, tails_key, bh_family, analysis,
                        sample_label):
    """One model per moderator and scenario: outcome ~ moderator_z (+ covariate).
    Each moderator is z-scored within `data`. bh_family maps a moderator to
    its BH family. Returns the BH-adjusted table."""
    cov = f" + {covariate}" if covariate else ""
    rows = []
    for mod in mods:
        data[f"{mod}_z"] = utils.zscore(data[mod])
        for i, out in outcome_by_sc.items():
            cols = [out, f"{mod}_z"] + ([covariate] if covariate else [])
            sub = data[cols].dropna()
            r = utils.fit_logistic(f"{out} ~ {mod}_z{cov}", sub)
            row = utils.extract(r, f"{mod}_z", "logistic", {
                "analysis": analysis, "sample": sample_label,
                "bh_family": bh_family(mod), "moderator": mod, "moderator_label": LAB[mod],
                "scenario": SC[i], "scenario_number": i,
                "outcome": out, "covariate": covariate or "none", "n": len(sub)})
            rows.append(utils.set_tails(row, tails_key, i, row["coef"]))
    return utils.bh(pd.DataFrame(rows))


def show(table, title):
    say(f"\n{title}")
    for _, r in table.iterrows():
        line = (f"  {r['moderator_label']:<32} {r['scenario']:<18} n={int(r['n'])}  OR {r['or_']:.2f} "
                f"[{r['or_ci_low']:.2f}, {r['or_ci_high']:.2f}]  ")
        if r["tails"] == 1:
            line += (f"one-tailed {utils.fmt_p(r['p_bh'], 'P_BH')} (main text); "
                     f"two-tailed {utils.fmt_p(r['p_bh_two_sided'], 'P_BH')} (Table S2)")
        else:
            line += f"two-tailed {utils.fmt_p(r['p_bh_two_sided'], 'P_BH')}"
        say(line)


df = utils.load_analysis_data()
say("Moderators of choice (logistic regression, HC0 robust SEs; OR per SD of the moderator)")

# --- 1. Mental health literacy and engagement ---
#     chose_preferred ~ moderator_z + specialist_sample
# for self-harm, delusional belief and emotional abuse. Two-tailed (no
# predicted direction). BH family: the three scenarios within each moderator.
gs = utils.select_sample(df, "general+specialist")
assert len(gs) == 419
t1 = run_logistic_family(
    gs, {i: f"sc{i}_appropriate" for i in [1, 2, 4]},
    ["mental_health_literacy2b", "mental_health_engagement"], "sample_clinician", "literacy_engagement",
    lambda m: "literacy" if "literacy" in m else "engagement",
    "literacy/engagement -> clinician-preferred choice", "general+specialist")
show(t1, "[R-MOD-lit-eng] Mental health literacy / engagement -> choosing the clinician-preferred "
         "response (general + specialist samples)")
say(f"  Main text: all P_BH >= {t1['p_bh'].min():.2f}".replace("0.", ".", 1))

# --- 2. Strength-over-emotion beliefs ---
#     chose_challenging ~ moderator_z + specialist_sample
# for self-harm and delusional belief only (meditation is the benchmark
# scenario; in emotional abuse the validating response is clinician-preferred).
# One-tailed: predicted OR > 1. BH family: the two scenarios within each
# moderator.
t2 = run_logistic_family(
    gs, {i: f"sc{i}_chose_challenging" for i in [1, 2]}, ["better_others", "better_self"],
    "sample_clinician", "strength_over_emotion",
    lambda m: "strength_over_emotion_" + ("others" if m == "better_others" else "self"),
    "strength over emotion -> challenging choice", "general+specialist")
show(t2, "[R-MOD-strength] Strength over emotion (others / self) -> choosing the challenging response "
         "(general + specialist samples; predicted OR > 1)")
say(f"  Main text: all P_BH >= {t2['p_bh'].min():.2f} (one-tailed)".replace("0.", ".", 1))

# --- 3. Meditation and Buddhism variables, general + Buddhist samples ---
#     chose_validating ~ moderator_z + buddhist_sample   (meditation scenario)
# One participant has no choice in the meditation scenario, so n = 450.
# Meditation experience and positive attitude toward Buddhism were
# preregistered (H3). Familiarity and interest are exploratory and share one
# BH family with them (four tests). Two-tailed.
gb = utils.select_sample(df, "general+buddhist")
assert len(gb) == 451
mods3 = ["meditation_exp", "buddhism_positive", "buddhism_familiar", "buddhism_interest"]
t3 = run_logistic_family(
    gb, {3: "sc3_chose_validating"}, mods3, "sample_buddhist", "meditation_buddhism",
    lambda m: "meditation_buddhism",
    "meditation/Buddhism -> validating choice in the meditation scenario", "general+buddhist")
show(t3, "[R-H3-med-exp; R-H3-bud-pos; R-EXP-bud-fam; R-EXP-bud-int] Meditation / Buddhism variables -> "
         "choosing the validating response in the meditation scenario\n"
         f"Table S2: General + Buddhist samples (as reported in the main text), N={len(gb)}")

# --- 4. The same models in the general sample (as preregistered) ---
# No sample covariate. Moderators z-scored within the general sample.
# BH family: the four moderators.
gen = utils.select_sample(df, "general")
t4 = run_logistic_family(
    gen, {3: "sc3_chose_validating"}, mods3, None, "meditation_buddhism",
    lambda m: "meditation_buddhism_general_sample",
    "meditation/Buddhism -> validating choice in the meditation scenario, general sample", "general")
t4["preregistered"] = t4["moderator"].isin(["meditation_exp", "buddhism_positive"])
show(t4, f"Table S2: General sample (as preregistered), N={len(gen)}")

pd.concat([t1, t2, t3, t4], ignore_index=True).to_csv(OUT / "10_moderators_of_choice.csv", index=False)
(OUT / "10_moderators_of_choice.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
