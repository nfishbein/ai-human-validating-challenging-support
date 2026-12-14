"""
01_sample_flow.py: participant flow and exclusion counts (Methods,
Participants; Results, Preprocessing; footnotes of Table S5).

For each of the three samples: how many people began, completed and were
retained, and how many completers each exclusion criterion removed. Also the
authorship check by label condition in the general sample (Pearson chi-square
test), the attention checks, fast completers, the pooled sample Ns and
missing data.

Writes output/01_sample_flow.csv (one row per reported number, next to the
value in the paper), 01_sample_flow__exclusion_flow.csv (one row per sample),
01_sample_flow__criterion_a_by_label.csv and 01_sample_flow.txt.
"""
import pandas as pd
from scipy import stats

import utils

OUT = utils.OUTPUT_DIR
OUT.mkdir(exist_ok=True)
lines = []      # text summary
records = []    # one row per reported number


def say(text=""):
    print(text)
    lines.append(text)


def record(result_id, quantity, value, paper=None, note=""):
    records.append({"result_id": result_id, "quantity": quantity, "value": value,
                    "manuscript_value": paper, "note": note})


def pct(k, n):
    return 100 * k / n


# All 673 records: everyone who began the survey, including non-completers
# and excluded people.
df = utils.load_analysis_data()
FULL = utils.full_data_available(df)

SAMPLE_NAMES = {"representative": "General sample",
                "clinicians": "Mental health specialist sample",
                "buddhist": "Buddhist sample"}

# Exclusion criteria:
#   (a) named the author opposite to the assigned label   (preregistered)
#   (b) failed 2+ objective attention checks              (preregistered)
#   (c) incoherent open text: LLM flag confirmed by an
#       independent researcher                            (preregistered)
#   (e) open text judged likely AI-generated               (not preregistered)
# A completer who meets several criteria is counted under the first one in
# this order, so the sequential counts add up to the total excluded. "Flagged"
# counts ignore the order and can overlap.
CRITERIA = [("exclude_opposite_author", "(a) opposite author"),
            ("exclude_fail_2plus_objective_attention", "(b) 2+ attention checks failed"),
            ("exclude_open_text_incoherence", "(c) incoherent open text (after review)"),
            ("exclude_llm_ai_generated", "(e) suspected AI-generated text")]
crit_cols = [c for c, _ in CRITERIA]

# --- Exclusion flow by sample ---
flow_rows = []
for s in ["representative", "clinicians", "buddhist"]:
    d = df[df["sample"] == s]
    comp = d[d["is_completed"]]
    row = {"sample": s, "active_records": len(d),
           "not_completed": int((~d["is_completed"]).sum()),
           "completed": len(comp)}
    remaining = comp.copy()
    for c, _ in CRITERIA:
        row[f"flagged_{c}"] = int(comp[c].sum())
        row[f"excluded_sequential_{c}"] = int(remaining[c].sum())
        remaining = remaining[~remaining[c]]
    n_flags = comp[crit_cols].sum(axis=1)
    row["flagged_2plus_criteria"] = int((n_flags >= 2).sum())
    row["excluded_total"] = int(comp["exclude_final"].sum())
    row["analytic_n"] = int((~comp["exclude_final"]).sum())
    assert row["analytic_n"] == len(remaining)
    assert sum(row[f"excluded_sequential_{c}"] for c in crit_cols) == row["excluded_total"]
    flow_rows.append(row)
flow = pd.DataFrame(flow_rows)
flow.to_csv(OUT / "01_sample_flow__exclusion_flow.csv", index=False)
F = flow.set_index("sample")

say("Participant flow and exclusions (01_sample_flow.py)")
say("=" * 70)
say("Exclusions among completers are attributed to the first criterion met, in the order")
say("(a) opposite author -> (b) attention -> (c) incoherence -> (e) AI-generated text.")
say("")
for s in ["representative", "clinicians", "buddhist"]:
    r = F.loc[s]
    say(f"{SAMPLE_NAMES[s]}: {r.active_records} began, {r.completed} completed, "
        f"{r.analytic_n} retained ({pct(r.analytic_n, r.completed):.1f}% of completers)")
    for c, lab in CRITERIA:
        say(f"    {lab:<42} excluded (sequential) = {r[f'excluded_sequential_{c}']:>3}"
            f"   flagged (any order) = {r[f'flagged_{c}']:>3}")
    say(f"    completers meeting 2+ criteria = {r.flagged_2plus_criteria}; total excluded = {r.excluded_total}")
say("")

g, sp, bu = F.loc["representative"], F.loc["clinicians"], F.loc["buddhist"]
seq = lambda r, c: int(r[f"excluded_sequential_{c}"])  # noqa: E731

say(f"[R-FLOW-general]    Of {g.active_records} who initiated the survey, {g.completed} completed it, "
    f"and {g.analytic_n} remained.")
say(f"[R-FLOW-specialist] {sp.active_records} began, {sp.completed} finished, {sp.analytic_n} retained.")
say(f"[R-FLOW-buddhist]   {bu.active_records} began, {bu.completed} finished, {bu.analytic_n} retained.")
record("R-FLOW-general", "general: initiated", int(g.active_records), 535)
record("R-FLOW-general", "general: completed", int(g.completed), 502)
record("R-FLOW-general", "general: retained", int(g.analytic_n), 383)
record("R-FLOW-specialist", "specialist: began", int(sp.active_records), 52)
record("R-FLOW-specialist", "specialist: finished", int(sp.completed), 49)
record("R-FLOW-specialist", "specialist: retained", int(sp.analytic_n), 36)
record("R-FLOW-buddhist", "Buddhist: began", int(bu.active_records), 86)
record("R-FLOW-buddhist", "Buddhist: finished", int(bu.completed), 82)
record("R-FLOW-buddhist", "Buddhist: retained", int(bu.analytic_n), 68)

gen = utils.select_sample(df, "general")
split = gen["framing_human"].value_counts().to_dict()
say(f"[R-N-general]       General sample N = {len(gen)} ({split.get(0, 0)} AI-labeled, "
    f"{split.get(1, 0)} human-labeled).")
record("R-N-general", "general analytic N", len(gen), 383)
record("R-N-general", "general: AI-labeled n", int(split.get(0, 0)), 187)
record("R-N-general", "general: human-labeled n", int(split.get(1, 0)), 196)

# Criterion (a), general sample.
k_a = seq(g, "exclude_opposite_author")
say(f"[R-EXC-a]           Criterion (a): {pct(k_a, g.completed):.1f}% (N={k_a}) of {g.completed} completers.")
record("R-EXC-a", "general: excluded under (a), n", k_a, 98)
record("R-EXC-a", "general: excluded under (a), % of completers", pct(k_a, g.completed), 19.5)

# Criterion (c), general sample. LLM flags are counted among all records.
gd = df[df["sample"] == "representative"]
n_llm_flag_all = int(gd["exclude_open_text_incoherence_llm"].sum())
n_llm_flag_comp = int((gd["exclude_open_text_incoherence_llm"] & gd["is_completed"]).sum())
n_confirmed = int((gd["incoherence_review_decision"] == "exclude").sum())
k_c = seq(g, "exclude_open_text_incoherence")
say(f"[R-EXC-c]           Criterion (c): {pct(k_c, g.completed):.1f}% (N={k_c}). The incoherence screen "
    f"flagged {n_llm_flag_all} participants; an independent researcher confirmed {n_confirmed}.")
record("R-EXC-c", "general: excluded under (c), n", k_c, 1)
record("R-EXC-c", "general: excluded under (c), % of completers", pct(k_c, g.completed), 0.2)
record("R-EXC-c", "general: records flagged by LLM incoherence screen (all records)", n_llm_flag_all, 2)
record("R-EXC-c", "general: flagged records confirmed by independent reviewer", n_confirmed, 1)
record("R-EXC-c", "general: flagged records who completed the survey", n_llm_flag_comp, None)

# Criterion (e). Check: every (e)-flagged completer not counted under (e) had
# been flagged under (a).
k_e = seq(g, "exclude_llm_ai_generated")
_comp = df[(df["sample"] == "representative") & df["is_completed"]]
assert (int(g["flagged_exclude_llm_ai_generated"]) - k_e
        == int((_comp["exclude_llm_ai_generated"] & _comp["exclude_opposite_author"]).sum()))
say(f"[R-EXC-e]           Criterion (e): {k_e} removed in the general sample "
    f"({int(g['flagged_exclude_llm_ai_generated'])} completers flagged; the other "
    f"{int(g['flagged_exclude_llm_ai_generated']) - k_e} had already been excluded under an earlier criterion, "
    f"all under (a)).")
record("R-EXC-e", "general: excluded under (e), n (sequential)", k_e, 20)
record("R-EXC-e", "general: completers flagged under (e), any order", int(g["flagged_exclude_llm_ai_generated"]),
       None)
say(f"[R-EXC-specialist]  Specialist sample: {seq(sp, 'exclude_opposite_author')} under (a), "
    f"{seq(sp, 'exclude_llm_ai_generated')} under (e), leaving {sp.analytic_n}.")
record("R-EXC-specialist", "specialist: excluded under (a)", seq(sp, "exclude_opposite_author"), 12)
record("R-EXC-specialist", "specialist: excluded under (e)", seq(sp, "exclude_llm_ai_generated"), 1)
record("R-EXC-specialist", "specialist: retained", int(sp.analytic_n), 36)
bud_ret = pct(bu.analytic_n, bu.completed)
say(f"[R-EXC-buddhist]    Buddhist sample: {seq(bu, 'exclude_opposite_author')} under (a), "
    f"{seq(bu, 'exclude_llm_ai_generated')} under (e), leaving {bu.analytic_n} ({bud_ret:.1f}% of "
    f"{bu.completed} completers).")
record("R-EXC-buddhist", "Buddhist: excluded under (a)", seq(bu, "exclude_opposite_author"), 13)
record("R-EXC-buddhist", "Buddhist: excluded under (e)", seq(bu, "exclude_llm_ai_generated"), 1)
record("R-EXC-buddhist", "Buddhist: retained", int(bu.analytic_n), 68)
record("R-EXC-buddhist", "Buddhist: retained, % of completers", bud_ret, 82.9)
say("")

# --- Attention checks ---
# attention2 was hidden in the survey and is blank for everyone, so two checks
# were administered. Criterion (b) needs 2+ failures, i.e. failing both.
SHORT_NAMES = {"representative": "general", "clinicians": "specialist", "buddhist": "Buddhist"}
say("Attention checks")
for s in ["representative", "clinicians", "buddhist"]:
    comp = df[(df["sample"] == s) & df["is_completed"]]
    n_both = int((comp["n_attention_fail"] >= 2).sum())
    say(f"  {SAMPLE_NAMES[s]}: completers failing both checks = {n_both}")
    record("R-EXC-attention", f"{SHORT_NAMES[s]}: completers failing both attention checks", n_both, 0)
all_comp = df[df["is_completed"]]
say(f"[R-EXC-attention]   Completers (all three samples) failing both checks: "
    f"{int((all_comp['n_attention_fail'] >= 2).sum())}.")
say("")

# --- Fast completers ---
# Completion in under one-third of the median time (cutoff 14.54 min) is
# published as a 0/1 flag because durations are not public. Speed was not used
# as an exclusion criterion.
fast = df[df["flag_fast_completion"]]
n_fast = len(fast)
n_fast_comp = int(fast["is_completed"].sum())
n_fast_included = int(fast["included"].sum())
n_fast_excl_a = int(fast["exclude_opposite_author"].sum())
say(f"[R-EXC-fast]        Fast completers (< 1/3 of median time): {n_fast} (completers: {n_fast_comp}), "
    f"none excluded for speed.")
record("R-EXC-fast", "fast completers flagged and retained (not excluded for speed)", n_fast, 2)
record("R-EXC-fast", "fast completers excluded under criterion (a) anyway", n_fast_excl_a, None)
record("R-EXC-fast", "fast completers in the analytic sample", n_fast_included, None)
say("")

# --- Criterion (a) by label condition ---
# General-sample completers: label condition x failed the authorship check
# (named the opposite author; "unsure" is not a failure). Pearson chi-square
# test without continuity correction; every expected count is >= 5.
comp_g = df[(df["sample"] == "representative") & df["is_completed"]].copy()
assert len(comp_g) == 502
ct = pd.crosstab(comp_g["framing_human"], comp_g["exclude_opposite_author"]).reindex(
    index=[0, 1], columns=[False, True], fill_value=0)
expected = stats.contingency.expected_freq(ct.values)
assert expected.min() >= 5
chi2, p_chi, dof, _ = stats.chi2_contingency(ct.values, correction=False)

bycond = []
for lab, name in [(0, "AI label"), (1, "Human label")]:
    n_ = int(ct.loc[lab].sum())
    k = int(ct.loc[lab, True])
    lo, hi = utils.wilson_ci(k, n_)
    bycond.append(dict(label_condition=name, completers=n_, failed_authorship_check=k,
                       passed_or_unsure=n_ - k, pct_failed=pct(k, n_),
                       pct_wilson_lo=100 * lo, pct_wilson_hi=100 * hi))
bycond = pd.DataFrame(bycond)
bycond["test_used"] = "Pearson chi2 (no continuity correction)"
bycond["min_expected_count"] = expected.min()
bycond["chi2_df1"], bycond["p_chi2"] = chi2, p_chi
bycond["diff_pct_points_human_minus_ai"] = bycond.pct_failed.iloc[1] - bycond.pct_failed.iloc[0]
bycond.to_csv(OUT / "01_sample_flow__criterion_a_by_label.csv", index=False)
ai, hu = bycond.iloc[0], bycond.iloc[1]
say(f"[R-EXC-a-bycond]    Criterion (a) by label: AI-labeled condition, {ai.failed_authorship_check}/"
    f"{ai.completers}, {ai.pct_failed:.1f}%; human-labeled condition, {hu.failed_authorship_check}/"
    f"{hu.completers}, {hu.pct_failed:.1f}%; chi2(1)={chi2:.2f}, {utils.fmt_p(p_chi)}")
say(f"                    (Pearson, no continuity correction; smallest expected count {expected.min():.1f}.)")
record("R-EXC-a-bycond", "AI label: failed / completers", f"{ai.failed_authorship_check}/{ai.completers}", "40/237")
record("R-EXC-a-bycond", "AI label: % failed", ai.pct_failed, 16.9)
record("R-EXC-a-bycond", "human label: failed / completers", f"{hu.failed_authorship_check}/{hu.completers}",
       "58/265")
record("R-EXC-a-bycond", "human label: % failed", hu.pct_failed, 21.9)
record("R-EXC-a-bycond", "Pearson chi2 (df=1), no continuity correction", chi2, 2.00)
record("R-EXC-a-bycond", "P (Pearson chi2, two-sided)", p_chi, .16)
say("")

# --- Pooled sample Ns ---
# Model n of the meditation/Buddhism moderator models = complete cases on
# their variables in the general + Buddhist sample.
gs = utils.select_sample(df, "general+specialist")
gb = utils.select_sample(df, "general+buddhist")
meditation_model_vars = ["sc3_chose_validating", "meditation_exp", "buddhism_positive", "buddhism_familiar",
                         "buddhism_interest", "sample_buddhist"]
n_meditation_model = int(gb[meditation_model_vars].notna().all(axis=1).sum())
say(f"[R-POOLED-N]        General + specialist N = {len(gs)}; general + Buddhist N = {len(gb)} "
    f"(meditation-scenario model n = {n_meditation_model}).")
assert len(gen) == 383 and len(gs) == 419 and len(gb) == 451
record("R-POOLED-N", "general + specialist N", len(gs), 419)
record("R-POOLED-N", "general + Buddhist N", len(gb), 451)
record("R-POOLED-N", "general + Buddhist: meditation/Buddhism model n (complete cases)", n_meditation_model, 450)
say("")

# --- Missing data ---
# Forced choices: a survey display error left some participants without the
# forced choice and the ratings for one vignette.
# Household income: "prefer not to answer" (code 11) is treated as missing.
fc_cases = []
for i in range(1, 5):
    miss = gen[gen[f"sc{i}_is_val"].isna()]
    for _, r in miss.iterrows():
        fc_cases.append({"participant_id": r["participant_id"], "scenario": utils.SCENARIO_NAMES[i],
                         "authorship_label": r["group_label"],
                         "ratings_present": bool(r[[f"sc{i}_val_helpful_loved_one_c",
                                                    f"sc{i}_clg_helpful_loved_one_c"]].notna().any())})
fc_cases = pd.DataFrame(fc_cases)
n_people_missing_choice = fc_cases["participant_id"].nunique()
max_per_person = int(fc_cases.groupby("participant_id").size().max())
say("[R-MISSING]         Missing forced choices, general sample:")
say(fc_cases.to_string(index=False))
say(f"                    -> {n_people_missing_choice} participants, at most {max_per_person} vignette each.")
if FULL:
    n_income_missing_gen = int(gen["income_ord"].isna().sum())
    say(f"[R-MISSING]         Did not report household income: general sample {n_income_missing_gen}.")
else:
    utils.note_public(f"Household income count (R-MISSING): {utils.NEEDS_FULL_DATA}")
record("R-MISSING", "general: participants missing a forced choice", n_people_missing_choice, 2)
record("R-MISSING", "general: max vignettes missing per participant", max_per_person, 1)
if FULL:
    record("R-MISSING", "general: did not report household income", n_income_missing_gen, 13)
say("")

# --- Counts behind the footnotes of Table S5 (sensitivity analyses) ---
# "Preregistered exclusions only" puts back the general-sample completers
# excluded only under criterion (e). "Retaining authorship-check failures"
# ignores criterion (a) but still applies (b), (c) and (e).
OTHER_THAN_A = ["exclude_fail_2plus_objective_attention", "exclude_open_text_incoherence",
                "exclude_llm_ai_generated"]
OTHER_THAN_E = ["exclude_opposite_author", "exclude_fail_2plus_objective_attention",
                "exclude_open_text_incoherence"]
n_a_any = int(comp_g["exclude_opposite_author"].sum())
n_a_also_other = int((comp_g["exclude_opposite_author"] & comp_g[OTHER_THAN_A].any(axis=1)).sum())
n_retained_a_only = int((comp_g["exclude_opposite_author"] & ~comp_g[OTHER_THAN_A].any(axis=1)).sum())
n_e_only = int((comp_g["exclude_llm_ai_generated"] & ~comp_g[OTHER_THAN_E].any(axis=1)).sum())
n_403 = int((~comp_g[OTHER_THAN_E].any(axis=1)).sum())
n_471 = int((~comp_g[OTHER_THAN_A].any(axis=1)).sum())
say("Table S5 footnote counts (general sample)")
say(f"  Excluded only for AI-generated text (put back in the n = {n_403} column): {n_e_only}")
say(f"  Named the opposite author: {n_a_any}; of these also met another criterion: {n_a_also_other}; "
    f"put back in the n = {n_471} column: {n_retained_a_only}")
record("R-EXC-e", "Table S5 note b: excluded only for AI-generated text (retained in n=403)", n_e_only, 20)
record("R-EXC-e", "Table S5: n with preregistered exclusions only", n_403, 403)
record("R-EXC-a", "Table S5 note c: opposite-author participants retained in n=471", n_retained_a_only, 88,
       "98 excluded under (a) minus 10 also flagged under (e)")
record("R-EXC-a", "Table S5: opposite-author participants also meeting another criterion", n_a_also_other, 10)
record("R-EXC-a", "Table S5: n retaining authorship-check failures", n_471, 471)

# --- Save ---
utils.save_or_check(pd.DataFrame(records), OUT / "01_sample_flow.csv", ["result_id", "quantity"], FULL,
                    expected_rows=50)
utils.save_text("\n".join(lines), OUT / "01_sample_flow.txt", FULL)
print(f"\nWrote {OUT / '01_sample_flow.csv'}, 01_sample_flow__exclusion_flow.csv, "
      f"01_sample_flow__criterion_a_by_label.csv, 01_sample_flow.txt")
