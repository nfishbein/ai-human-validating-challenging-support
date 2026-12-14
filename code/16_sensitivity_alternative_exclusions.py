"""
16_sensitivity_alternative_exclusions.py: the preregistered tests (H1-H5 and
the secondary helpfulness test) re-run in the general sample under four
exclusion decisions (Table S5).

Samples, in Table S5's column order:
  A1  As analyzed (n = 383): the exclusions used in the main text.
  A4  Preregistered exclusions only (n = 403): without criterion (e),
      suspected AI-generated open text, which was not preregistered.
  A2  Retaining authorship-check failures (n = 471): without criterion (a),
      naming the opposite author in the authorship check. These participants
      stay in the condition they were randomized to.
  A3  Grouped by perceived author (n = 397): without criterion (a), and
      grouped by the author the participant named instead of the assigned
      label. Participants who answered "Unsure" are dropped. Not randomized.

Tests: H1-H3, percentage choosing the clinician-preferred response vs 50%
(meditation: percentage choosing the challenging response, as preregistered);
H4, OR for choosing that response, human-labeled vs AI-labeled condition;
H5, Cohen's d for empathy; secondary, Cohen's d for helpfulness. BH across the
four scenarios within each test and sample. Table S5 reports the two-tailed
P_BH (column p_bh_two_sided).

Writes output/16_sensitivity_alternative_exclusions.csv (one row per test x
scenario x sample), __composition.csv, __table_s5.csv and .txt.
"""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

import utils

# "ignore" = the exclusion criterion switched off in that sample.
# "perceived" = regroup participants by their authorship-check answer.
SAMPLES = {
    "A1": dict(label="As analyzed", ignore=None, perceived=False),
    "A4": dict(label="Preregistered exclusions only (no AI-generated-text exclusion)",
               ignore="exclude_llm_ai_generated", perceived=False),
    "A2": dict(label="Retaining authorship-check failures", ignore="exclude_opposite_author",
               perceived=False),
    "A3": dict(label="Grouped by perceived author (not randomized)", ignore="exclude_opposite_author",
               perceived=True),
}

# The exclusion criteria applied in the paper. Criterion (c) is incoherence
# after the independent reviewer's decision. Criterion (d), fast completion,
# excluded nobody and has no flag.
EXCLUSION_CRITERIA = ["exclude_opposite_author", "exclude_fail_2plus_objective_attention",
                      "exclude_open_text_incoherence", "exclude_llm_ai_generated"]

# Authorship-check answer (column percieved_author_check, spelled as in the
# survey): 1 = human psychotherapist, 0 = unsure, -1 = AI psychotherapist
# chatbot. Mapped to the label coding (0 = AI, 1 = human); unsure is missing.
PERCEIVED_TO_LABEL = {-1: 0, 1: 1}

HYP = {("choice_vs_chance", 1): "H1", ("choice_vs_chance", 2): "H1", ("choice_vs_chance", 3): "H3",
       ("choice_vs_chance", 4): "H2", "label_on_choice": "H4",
       "label_on_helpfulness": "label→helpfulness (not a numbered hypothesis)", "label_on_empathy": "H5"}
OUTCOME = {"choice_vs_chance": "choice of clinician-preferred response (meditation: challenging response) vs 50%",
           "label_on_choice": "choice of clinician-preferred response (meditation: challenging response)",
           "label_on_helpfulness": "helpfulness (response-averaged)", "label_on_empathy": "empathy (response-averaged)"}

# Response counted in each scenario (0 = challenging, 1 = validating): the
# clinician-preferred response, and the challenging response for meditation.
COUNTED = {1: 0, 2: 0, 3: 0, 4: 1}

df_all = utils.load_analysis_data()


def build_sample(key):
    """Rebuild the general-sample analysis set for sample `key` from the
    exclusion flags. A completer is excluded if any criterion other than the
    ignored one is met. For the perceived-author sample, the label is replaced
    by the authorship-check answer and anyone who answered "Unsure" (or did
    not answer) is excluded.
    Returns (analysis sample, all general-sample completers)."""
    spec = SAMPLES[key]
    d = df_all[df_all["sample"] == "representative"].copy()
    crit = [c for c in EXCLUSION_CRITERIA if c != spec["ignore"]]
    d["assigned_group"] = d["framing_human"]
    d["perceived_author_answer"] = pd.to_numeric(d["percieved_author_check"], errors="coerce")
    excl = d[crit].any(axis=1)
    d["dropped_unsure_or_missing"] = False
    if spec["perceived"]:
        d["framing_human"] = d["perceived_author_answer"].map(PERCEIVED_TO_LABEL)
        d["dropped_unsure_or_missing"] = (~excl) & d["framing_human"].isna()
        excl = excl | d["framing_human"].isna()
    d["exclude_this_sample"] = excl
    completers = d[d["is_completed"]]
    gen = completers[~completers["exclude_this_sample"]].copy()
    return gen, completers


# --- The preregistered tests ---
def choice_vs_chance(gen):
    """H1-H3: is the counted response chosen by more than 50%? Intercept-only
    logistic regression (Wald test of log-odds = 0, model-based SE). One-tailed
    for self-harm, delusional belief and emotional abuse; two-tailed for
    meditation. BH across the 4 scenarios."""
    rows = []
    for i in range(1, 5):
        choice = gen[f"sc{i}_is_val"].dropna()
        y = (choice == COUNTED[i]).astype(int).values
        n, k = len(y), int(y.sum())
        prop = k / n
        mdl = sm.Logit(y, np.ones((n, 1))).fit(disp=0)
        p = float(mdl.pvalues[0])
        b0, se0 = float(mdl.params[0]), float(mdl.bse[0])
        lo_p, hi_p = utils.wilson_ci(k, n)
        row = {"bh_family": "choice_vs_chance", "scenario_i": i, "n": n, "k": k, "prop": prop,
               "or_": float(np.exp(b0)), "p": p}
        row = utils.set_tails(row, "choice_vs_chance", i, b0)
        row.update(log_odds=b0, se=se0, or_ci_low=np.exp(b0 - 1.96 * se0), or_ci_high=np.exp(b0 + 1.96 * se0),
                   prop_ci_low=lo_p, prop_ci_high=hi_p)
        rows.append(row)
    return utils.bh(pd.DataFrame(rows))


def label_on_choice(gen):
    """H4: does the authorship label change the odds of choosing the counted
    response? Logistic regression dv ~ label with HC0 robust SEs. Two-tailed.
    BH across the 4 scenarios."""
    rows = []
    for i in range(1, 5):
        sub = gen[[f"sc{i}_is_val", "framing_human"]].dropna().copy()
        sub["dv"] = (sub[f"sc{i}_is_val"] == COUNTED[i]).astype(int)
        m = utils.fit_logistic("dv ~ framing_human", sub)
        b, se = float(m.params["framing_human"]), float(m.bse["framing_human"])
        p = float(m.pvalues["framing_human"])
        grp = sub.groupby("framing_human")["dv"].mean()
        row = {"bh_family": "label_on_choice", "scenario_i": i, "n": len(sub), "or_": float(np.exp(b)), "p": p}
        row = utils.set_tails(row, "label_on_choice", i, b)
        row.update(coef=b, se=se, or_ci_low=np.exp(b - 1.96 * se), or_ci_high=np.exp(b + 1.96 * se),
                   n_ai=int((sub["framing_human"] == 0).sum()), n_human=int((sub["framing_human"] == 1).sum()),
                   pct_ai=grp.get(0, np.nan) * 100, pct_human=grp.get(1, np.nan) * 100,
                   diff_pp=(grp.get(1, np.nan) - grp.get(0, np.nan)) * 100)
        rows.append(row)
    return utils.bh(pd.DataFrame(rows))


def label_on_ratings(gen):
    """H5 (empathy) and the secondary helpfulness test: Welch t test of the
    response-averaged rating, human-labeled vs AI-labeled condition, with
    Cohen's d (human - AI). One-tailed (predicted human > AI). BH across the
    4 scenarios within each outcome."""
    out = {}
    for outcome, key in [("avg_helpful", "label_on_helpfulness"), ("avg_empathy", "label_on_empathy")]:
        rows = []
        for i in range(1, 5):
            col = f"sc{i}_{outcome}"
            a = gen.loc[gen["framing_human"] == 0, col].dropna()
            b = gen.loc[gen["framing_human"] == 1, col].dropna()
            t, p = stats.ttest_ind(a, b, equal_var=False)   # t > 0 when AI > human
            d = utils.cohens_d_indep(a, b)
            dh, lo, hi, dfw = utils.welch_ci(a, b)
            d_lo, d_hi = utils.d_indep_ci(d, len(a), len(b))
            row = {"bh_family": key, "scenario_i": i, "n_ai": len(a), "n_human": len(b),
                   "m_ai": a.mean(), "m_human": b.mean(), "t": t, "d": d, "p": p}
            row = utils.set_tails(row, key, i, d)
            row.update(sd_ai=a.std(), sd_human=b.std(), diff_human_minus_ai=dh,
                       diff_ci_low=lo, diff_ci_high=hi, df_welch=dfw, d_ci_low=d_lo, d_ci_high=d_hi)
            rows.append(row)
        out[key] = utils.bh(pd.DataFrame(rows))
    return out


def harmonize(tables, key):
    """One row per test x scenario, in a common layout."""
    out = []
    common = ["bh_family", "tails", "predicted_direction", "p", "p_two_sided", "p_bh", "p_bh_two_sided"]
    for test, t in tables.items():
        for _, r in t.iterrows():
            i = int(r["scenario_i"])
            row = {"sample": key, "sample_label": SAMPLES[key]["label"], "test": test,
                   "hypothesis": HYP.get((test, i), HYP.get(test)), "outcome": OUTCOME[test],
                   "scenario": utils.SCENARIO_NAMES[i],
                   **{c: r[c] for c in common}}
            if test == "choice_vs_chance":
                counted = "validating" if COUNTED[i] == 1 else "challenging"
                row.update(n=r["n"], n_ai=np.nan, n_human=np.nan, k=r["k"],
                           estimate_type=f"% choosing {counted}", estimate=100 * r["prop"],
                           ci_low=100 * r["prop_ci_low"], ci_high=100 * r["prop_ci_high"],
                           ci_method="Wilson", or_=r["or_"], or_ci_low=r["or_ci_low"], or_ci_high=r["or_ci_high"])
            elif test == "label_on_choice":
                row.update(n=r["n"], n_ai=r["n_ai"], n_human=r["n_human"],
                           estimate_type="OR, human vs AI label", estimate=r["or_"],
                           ci_low=r["or_ci_low"], ci_high=r["or_ci_high"], ci_method="Wald (HC0)",
                           or_=r["or_"], or_ci_low=r["or_ci_low"], or_ci_high=r["or_ci_high"],
                           pct_ai=r["pct_ai"], pct_human=r["pct_human"], diff_pp=r["diff_pp"])
            else:
                row.update(n=r["n_ai"] + r["n_human"], n_ai=r["n_ai"], n_human=r["n_human"],
                           estimate_type="Cohen's d, human − AI label", estimate=r["d"],
                           ci_low=r["d_ci_low"], ci_high=r["d_ci_high"],
                           ci_method="normal approx. (Hedges & Olkin)",
                           m_ai=r["m_ai"], m_human=r["m_human"],
                           diff_human_minus_ai=r["diff_human_minus_ai"],
                           diff_ci_low=r["diff_ci_low"], diff_ci_high=r["diff_ci_high"],
                           welch_t_human_minus_ai=-r["t"], df_welch=r["df_welch"])
            out.append(row)
    return out


# --- Run the tests in each sample ---
rows, flow = [], []
for key, spec in SAMPLES.items():
    gen, comp = build_sample(key)
    ratings = label_on_ratings(gen)
    tables = {"choice_vs_chance": choice_vs_chance(gen), "label_on_choice": label_on_choice(gen),
              "label_on_helpfulness": ratings["label_on_helpfulness"],
              "label_on_empathy": ratings["label_on_empathy"]}
    rows += harmonize(tables, key)
    # How the sample is composed: which completers are excluded, and for what.
    excl = comp[comp["exclude_this_sample"]]
    f = {"sample": key, "sample_label": spec["label"],
         "rep_completers": len(comp), "rep_analytic_n": len(gen),
         "n_ai_label": int((gen["framing_human"] == 0).sum()),
         "n_human_label": int((gen["framing_human"] == 1).sum()),
         "n_excluded": len(excl),
         **{f"excluded_meeting_{c}": int(excl[c].sum()) for c in EXCLUSION_CRITERIA},
         "rep_dropped_unsure_or_missing_authorship_answer": int(comp["dropped_unsure_or_missing"].sum()),
         "rep_dropped_unsure": int((comp["dropped_unsure_or_missing"] & (comp["perceived_author_answer"] == 0)).sum()),
         "rep_dropped_missing_answer": int((comp["dropped_unsure_or_missing"]
                                            & comp["perceived_author_answer"].isna()).sum())}
    if spec["perceived"]:
        # Assigned label by named author, within the analysed sample.
        for a_, a_lbl in [(0, "ai"), (1, "human")]:
            for p_, p_lbl in [(-1, "ai"), (1, "human")]:
                f[f"assigned_{a_lbl}_answered_{p_lbl}"] = int(((gen["assigned_group"] == a_)
                                                              & (gen["perceived_author_answer"] == p_)).sum())
    flow.append(f)

res = pd.DataFrame(rows)
base = res[res["sample"] == "A1"].set_index(["test", "scenario"])["p_bh"]
res["sig_bh"] = res["p_bh"] < .05
res["sig_bh_A1"] = [base.loc[(t, s)] < .05 for t, s in zip(res["test"], res["scenario"])]
res["conclusion_differs_from_A1"] = res["sig_bh"] != res["sig_bh_A1"]
comp_tbl = pd.DataFrame(flow)

# Sample sizes in the Table S5 column headings.
expected_n = {"A1": 383, "A4": 403, "A2": 471, "A3": 397}
for k_, n_ in expected_n.items():
    got = int(comp_tbl.loc[comp_tbl["sample"] == k_, "rep_analytic_n"].iloc[0])
    assert got == n_, f"{k_}: n = {got}, expected {n_}"

# --- Table S5 layout: statistic (two-tailed P_BH) ---
ROW_DEFS = [("choice_vs_chance", 1, "H1: Self-harm"), ("choice_vs_chance", 2, "H1: Delusional belief"),
            ("choice_vs_chance", 4, "H2: Emotional abuse"), ("choice_vs_chance", 3, "H3: Meditation"),
            ("label_on_choice", 1, "H4: Self-harm"), ("label_on_choice", 2, "H4: Delusional belief"),
            ("label_on_choice", 3, "H4: Meditation"), ("label_on_choice", 4, "H4: Emotional abuse"),
            ("label_on_empathy", 1, "H5: Self-harm"), ("label_on_empathy", 2, "H5: Delusional belief"),
            ("label_on_empathy", 3, "H5: Meditation"), ("label_on_empathy", 4, "H5: Emotional abuse"),
            ("label_on_helpfulness", 1, "Helpfulness: Self-harm"), ("label_on_helpfulness", 2, "Helpfulness: Delusional belief"),
            ("label_on_helpfulness", 3, "Helpfulness: Meditation"), ("label_on_helpfulness", 4, "Helpfulness: Emotional abuse")]


def fp(p):
    """P without the 'P=' prefix."""
    return utils.fmt_p(p, "P").replace("P=", "").replace("P", "")


s5 = []
for j, (test, i, lab) in enumerate(ROW_DEFS, start=1):
    row = {"result_id": f"ST5-{j:02d}", "test": lab}
    for key in SAMPLES:
        r = res[(res["sample"] == key) & (res["test"] == test) & (res["scenario"] == utils.SCENARIO_NAMES[i])].iloc[0]
        est = f"{r['estimate']:.1f}%" if test == "choice_vs_chance" else f"{r['estimate']:.2f}"
        if est == "-0.00":   # no negative zero
            est = "0.00"
        row[f"{SAMPLES[key]['label']} (n = {expected_n[key]})"] = f"{est} ({fp(r['p_bh_two_sided'])})"
    s5.append(row)
table_s5 = pd.DataFrame(s5)

# --- Save ---
stem = "16_sensitivity_alternative_exclusions"
utils.OUTPUT_DIR.mkdir(exist_ok=True)
res.to_csv(utils.OUTPUT_DIR / f"{stem}.csv", index=False)
comp_tbl.to_csv(utils.OUTPUT_DIR / f"{stem}__composition.csv", index=False)
table_s5.to_csv(utils.OUTPUT_DIR / f"{stem}__table_s5.csv", index=False)

# --- Summary, including how each sample is composed ---
L = []
completers = df_all[(df_all["sample"] == "representative") & df_all["is_completed"]]
a_flag = completers["exclude_opposite_author"]
e_flag = completers["exclude_llm_ai_generated"]
a_only = a_flag & ~completers[["exclude_fail_2plus_objective_attention", "exclude_open_text_incoherence",
                               "exclude_llm_ai_generated"]].any(axis=1)
L.append(f"General sample: {len(completers)} completers.")
L.append(f"  Named the opposite author, criterion (a): {int(a_flag.sum())}. Of these, {int(a_only.sum())} "
         f"met no other criterion and {int((a_flag & e_flag).sum())} also had suspected AI-generated text.")
L.append(f"  Suspected AI-generated text, criterion (e): {int(e_flag.sum())}. Of these, "
         f"{int((e_flag & ~a_flag).sum())} did not name the opposite author.")
L.append("")
for _, f in comp_tbl.iterrows():
    L.append(f"[{f['sample']}] {f['sample_label']}: n = {f['rep_analytic_n']} "
             f"(AI {f['n_ai_label']} / human {f['n_human_label']}); {f['n_excluded']} of {f['rep_completers']} "
             f"completers excluded")
    if f["sample"] == "A3":
        L.append(f"     {f['rep_dropped_unsure']} answered 'Unsure' to the authorship check and were dropped; "
                 f"{int(f['rep_dropped_missing_answer'])} had no answer.")
        L.append(f"     Assigned AI label: answered AI {int(f['assigned_ai_answered_ai'])}, answered human "
                 f"{int(f['assigned_ai_answered_human'])}; assigned human label: answered AI "
                 f"{int(f['assigned_human_answered_ai'])}, answered human {int(f['assigned_human_answered_human'])}.")
L.append("")
L.append("Table S5 (statistic, two-tailed P_BH; BH within each test family within each sample):")
L.append(table_s5.to_string(index=False))
L.append("")
changed = res[res["conclusion_differs_from_A1"]]
L.append("Tests whose significance (P_BH < .05, one-tailed where preregistered) differs from 'as analyzed':")
L.append(changed[["sample", "test", "scenario", "estimate", "p_bh", "p_bh_two_sided"]].to_string(index=False)
         if len(changed) else "  none")
txt = "\n".join(L)
(utils.OUTPUT_DIR / f"{stem}.txt").write_text(txt + "\n")
print(txt)
