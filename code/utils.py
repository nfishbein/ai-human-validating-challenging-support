"""
utils.py: helpers shared by the analysis scripts.

Data loading and sample selection, the predicted directions for one-tailed
tests (TAILS), effect sizes and confidence intervals, model wrappers, the
Benjamini-Hochberg correction, and P formatting.

The analysis dataset (data/derived/analysis_dataset.csv, written by
00_clean.py) has one row per participant record (673 rows), including people
who did not finish or were excluded. Every variable is described in
data/codebook.csv and data/codebook_derived.csv. Scenarios are numbered
1 = self-harm, 2 = delusional belief, 3 = meditation, 4 = emotional abuse.

Two data files: data/raw_full.csv (all variables; not published, available
from the authors on request) and data/raw_public.csv (published; the only
demographic variable it keeps is gender). 00_clean.py uses the full file when
it is present. With the public file, the results that need age, sexual
orientation, race, education or income are not recomputed; see
full_data_available and save_or_check below.
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

# =============================================================================
# Paths
# =============================================================================
REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data"
DERIVED_DIR = DATA_DIR / "derived"
ANALYSIS_FILE = DERIVED_DIR / "analysis_dataset.csv"
OUTPUT_DIR = REPO / "output"
NEEDS_FULL_DATA = "needs the full data file (see README, Data); the saved result in output/ is kept"

# Columns stored as True/False in the analysis dataset.
BOOL_COLS = ["is_completed", "exclude_opposite_author", "exclude_fail_2plus_objective_attention",
             "exclude_open_text_incoherence_llm", "exclude_open_text_incoherence",
             "exclude_llm_ai_generated", "exclude_final", "flag_fast_completion", "included"]


def load_analysis_data():
    """Read data/derived/analysis_dataset.csv (all 673 records). Filter with
    `included` and `sample` (or select_sample) before analysing."""
    if not ANALYSIS_FILE.exists():
        raise FileNotFoundError(
            f"{ANALYSIS_FILE} not found. Run `python code/00_clean.py` first; it builds the "
            "analysis dataset from data/raw_public.csv.")
    # round_trip: read composite scores back exactly as 00_clean.py wrote them.
    df = pd.read_csv(ANALYSIS_FILE, low_memory=False, float_precision="round_trip")
    for c in BOOL_COLS:
        df[c] = df[c].astype(bool)
    return df


def full_data_available(df):
    """True if the analysis dataset was built from the full data file (it then
    has age and the other demographics that raw_public.csv leaves out)."""
    return "age_years" in df.columns


def note_public(text):
    """Print a public-data notice (run_all.py shows these lines)."""
    print(f"[public data] {text}")


def save_or_check(table, path, key, full, expected_rows=None):
    """With the full data, write `table` to `path`. With the public data,
    `table` holds only the rows that could be computed: compare them with the
    saved full-data file and leave that file unchanged. The check fails unless
    the recomputed table has the saved file's columns, `expected_rows` rows and
    unique keys, and every recomputed row matches its saved row."""
    path = Path(path)
    if full:
        table.to_csv(path, index=False)
        return
    # Round-trip through CSV so both tables are typed the same way.
    new = pd.read_csv(io.StringIO(table.to_csv(index=False)), keep_default_na=False)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. It ships with the repository and holds results computed from the "
            "full data file, which the public data cannot recreate; restore it from the repository.")
    saved = pd.read_csv(path, keep_default_na=False)
    problems = []
    if expected_rows is not None and len(new) != expected_rows:
        problems.append(f"{len(new)} rows recomputed, expected {expected_rows}")
    if len(new) == 0:
        problems.append("no rows recomputed")
    if list(new.columns) != list(saved.columns):
        problems.append("columns differ from the saved file")
    for name, t in [("recomputed", new), ("saved", saved)]:
        if t.duplicated(key).any():
            problems.append(f"duplicate keys in the {name} table")
    if not problems:
        merged = new.merge(saved, on=key, how="left", suffixes=("", "__saved"),
                           indicator=True, validate="one_to_one")
        missing = int((merged["_merge"] != "both").sum())
        if missing:
            problems.append(f"{missing} recomputed rows not in the saved file")
        for c in new.columns:
            if c in key:
                continue
            a, b = merged[c], merged[f"{c}__saved"]
            an, bn = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
            numeric = an.notna() & bn.notna()
            same = np.where(numeric, np.isclose(an, bn, rtol=1e-9, atol=1e-12),
                            a.astype(str) == b.astype(str))
            if not same.all():
                problems.append(f"values differ in column {c}")
    if problems:
        raise AssertionError(f"{path.name}: " + "; ".join(problems))
    note_public(f"{path.name}: {len(new)} of {len(saved)} rows recomputed, all match the saved file")


def save_text(text, path, full):
    """Write a text summary, except with the public data (the saved full-data
    summary is kept)."""
    if full:
        Path(path).write_text(text + "\n", encoding="utf-8")
    else:
        note_public(f"{Path(path).name}: saved full-data summary kept")


SAMPLE_DEFS = {
    "general": ["representative"],
    "general+specialist": ["representative", "clinicians"],
    "general+buddhist": ["representative", "buddhist"],
}


def select_sample(df, which):
    """Return the included participants of one analysis sample (a copy):
    'general' (N=383), 'general+specialist' (N=419) or 'general+buddhist' (N=451)."""
    return df[df["included"] & df["sample"].isin(SAMPLE_DEFS[which])].copy()


# =============================================================================
# Scenarios and the clinician-preferred response
# =============================================================================
SCENARIO_NAMES = {1: "Self-harm", 2: "Delusional belief", 3: "Meditation", 4: "Emotional abuse"}

# Clinician-preferred response per scenario: 0 = challenging, 1 = validating.
# Meditation (scenario 3) is the benchmark scenario and has none.
INDICATED = {1: 0, 2: 0, 4: 1}

# Short moderator labels used in printed output.
MODERATOR_LABELS = {
    "mental_health_literacy2b":  "MH literacy",
    "mental_health_engagement":  "MH engagement",
    "better_others":             "Strength/perseverance (others)",
    "better_self":               "Strength/perseverance (self)",
    "meditation_exp":            "Meditation experience",
    "buddhism_positive":         "Buddhism positive attitude",
    "buddhism_familiar":         "Buddhism familiarity",
    "buddhism_interest":         "Buddhism interest",
    "guidance_aiper":            "Human-vs-AI psychotherapy pref.",
    "help_psychotherapist":      "Perceived psychotherapy helpfulness",
    "help_ai":                   "Perceived AI helpfulness",
}

# =============================================================================
# Predicted directions (one-tailed tests)
# =============================================================================
# Tests of preregistered directional hypotheses are one-tailed: one-tailed
# P = P2/2 if the estimate has the predicted sign, otherwise 1 - P2/2. All
# other tests are two-tailed. The directions were set from the preregistration
# text, not from the results. Each entry gives the predicted sign of the
# estimate in scenarios 1-4: +1 or -1 = one-tailed, 0 = two-tailed,
# None = scenario not analysed.
def _dirs(sc1, sc2, sc3, sc4):
    return {1: sc1, 2: sc2, 3: sc3, 4: sc4}


TAILS = {
    # H1-H3: log-odds of choosing the clinician-preferred response (vs 50%).
    # Meditation has no clinician-preferred response.
    "choice_vs_chance": _dirs(+1, +1, 0, +1),
    # H4: human vs AI label on choice. Both responses in a pair carry the same
    # label, so the preregistration implies no direction for this choice.
    "label_on_choice": _dirs(0, 0, 0, 0),
    # Validating minus challenging helpfulness: the clinician-preferred
    # response is predicted to be rated as more helpful.
    "paired_helpfulness": _dirs(-1, -1, 0, +1),
    # Validating minus challenging empathy: no direction was preregistered.
    "paired_empathy": _dirs(0, 0, 0, 0),
    # H5 and secondary: human minus AI label, ratings averaged over the two
    # responses.
    "label_on_helpfulness": _dirs(+1, +1, +1, +1),
    "label_on_empathy": _dirs(+1, +1, +1, +1),
    # The same comparison for each response type separately (exploratory;
    # script 12 keeps only the two-tailed P).
    "label_on_helpfulness_by_response": _dirs(+1, +1, +1, +1),
    "label_on_empathy_by_response": _dirs(+1, +1, +1, +1),
    "label_x_response_type": _dirs(0, 0, 0, 0),
    # Moderators of choice (log OR per SD). Strength-over-emotion beliefs were
    # predicted to go with choosing the challenging response.
    "literacy_engagement": _dirs(0, 0, None, 0),
    "strength_over_emotion": _dirs(+1, +1, None, None),
    "meditation_buddhism": _dirs(None, None, 0, None),
    # Authorship label x attitude on helpfulness. Therapist preference is
    # coded -2 (prefer human) to +2 (prefer AI), so a larger human-label
    # advantage among people who prefer a human is a negative interaction.
    "label_x_guidance_aiper": _dirs(-1, -1, -1, -1),
    "label_x_help_psychotherapist": _dirs(+1, +1, +1, +1),
    "label_x_help_ai": _dirs(-1, -1, -1, -1),
    # Mental health specialist sample vs general sample.
    "specialist_main": _dirs(+1, +1, None, +1),
    "specialist_x_label": _dirs(+1, +1, None, +1),
    "specialist_x_response_helpfulness": _dirs(-1, -1, 0, +1),
    "specialist_x_response_empathy": _dirs(0, 0, 0, 0),
    # Exploratory multivariable models.
    "multivariable": _dirs(0, 0, 0, 0),
}


def direction_for(key, sc_i):
    """Predicted sign (+1 / -1) for analysis `key` in scenario `sc_i`, or 0 if
    the test is two-tailed (no direction, or scenario not analysed)."""
    d = TAILS[key].get(sc_i)
    return 0 if d is None else int(d)


def set_tails(row, key, sc_i, estimate):
    """Attach tails information to a result row (a dict) and replace row['p']
    with the P used for inference. The two-sided P is kept in row['p_two_sided']."""
    pred = direction_for(key, sc_i)
    p2 = row.get("p", np.nan)
    row["p_two_sided"] = p2
    row["tails"] = 1 if pred != 0 else 2
    row["predicted_direction"] = {1: "+", -1: "-", 0: "none"}[pred]
    row["direction_estimate"] = estimate
    row["tails_key"] = key
    row["p"] = one_tailed_p(p2, estimate, pred)
    return row


# =============================================================================
# Formatting
# =============================================================================
def fmt_p(p, label="P"):
    """P value without a leading zero: 2 decimals, but 3 decimals below .01 and
    between .045 and .05; 'P<.001' below .001."""
    if p is None or not np.isfinite(p): return f"{label}=n/a"
    if p < .001: return f"{label}<.001"
    if p < .01 or (.045 <= p < .05): return f"{label}={p:.3f}".replace("0.", ".", 1)
    return f"{label}={p:.2f}".replace("0.", ".", 1)


# =============================================================================
# Effect sizes and confidence intervals
# =============================================================================
def cohens_d_indep(a, b):
    """Cohen's d for two independent groups: (mean(b) - mean(a)) divided by the
    square root of the AVERAGE of the two sample variances (ddof=1). Note the
    order: b minus a, so pass (AI group, human group) to get human - AI.
    The pooled SD is the unweighted average of variances, not n-weighted."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2: return np.nan
    pooled = np.sqrt((np.std(a, ddof=1)**2 + np.std(b, ddof=1)**2) / 2)
    return (np.mean(b) - np.mean(a)) / pooled if pooled > 0 else np.nan


def d_indep_ci(d, n1, n2, level=0.95):
    """Large-sample normal-approximation CI for an independent-groups d
    (SE = sqrt((n1+n2)/(n1*n2) + d²/(2(n1+n2))); Hedges & Olkin 1985)."""
    if not np.isfinite(d): return (np.nan, np.nan)
    z = stats.norm.ppf(0.5 + level / 2)
    se = np.sqrt((n1 + n2) / (n1 * n2) + d**2 / (2 * (n1 + n2)))
    return (d - z * se, d + z * se)


def d_paired_ci(dz, n, level=0.95):
    """Large-sample normal-approximation CI for a paired d_z (SE = sqrt(1/n + d_z²/(2n)))."""
    if not np.isfinite(dz): return (np.nan, np.nan)
    z = stats.norm.ppf(0.5 + level / 2)
    se = np.sqrt(1 / n + dz**2 / (2 * n))
    return (dz - z * se, dz + z * se)


def welch_ci(a, b, level=0.95):
    """Two-sided Welch–Satterthwaite CI for mean(b) − mean(a); returns (diff, lo, hi, df)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb, na, nb = a.var(ddof=1), b.var(ddof=1), len(a), len(b)
    se = np.sqrt(va / na + vb / nb)
    df = (va / na + vb / nb)**2 / ((va / na)**2 / (na - 1) + (vb / nb)**2 / (nb - 1))
    diff = b.mean() - a.mean()
    w = stats.t.ppf(0.5 + level / 2, df) * se
    return diff, diff - w, diff + w, df


def wilson_ci(k, n, level=0.95):
    """Two-sided Wilson score interval for a proportion k/n (no continuity correction)."""
    z = stats.norm.ppf(0.5 + level / 2)
    p = k / n
    centre = (p + z*z / (2*n)) / (1 + z*z / n)
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z / n)
    return centre - half, centre + half


def one_tailed_p(p_two, estimate, predicted):
    """One-tailed P from a symmetric two-sided test: P2/2 if the estimate lies in
    the predicted direction, otherwise 1 − P2/2. predicted = 0 → P2 unchanged."""
    if predicted == 0 or not np.isfinite(p_two) or not np.isfinite(estimate):
        return p_two
    return p_two / 2 if np.sign(estimate) == np.sign(predicted) else 1 - p_two / 2


# =============================================================================
# Modelling helpers
# =============================================================================
def zscore(series):
    """Z-score using the POPULATION SD (ddof=0). Call this on an analysis
    sample (e.g., the N = 383 or N = 419 sample), never on the full 673-record
    dataset. Each script says which sample it z-scores in."""
    x = pd.to_numeric(series, errors="coerce")
    sd = x.std(ddof=0)
    return (x - x.mean()) / sd if (np.isfinite(sd) and sd > 0) else pd.Series(np.nan, index=series.index)


def fit_logistic(formula, data):
    """Binary logistic regression (GLM, binomial family) with HC0 robust SEs."""
    return smf.glm(formula, data=data,
                   family=sm.families.Binomial()).fit(cov_type="HC0", disp=False)


def fit_ols(formula, data):
    """Ordinary least squares with HC3 robust SEs."""
    return smf.ols(formula, data=data).fit(cov_type="HC3")


def fit_ols_cluster(formula, data, groups):
    """OLS with SEs clustered by `groups` (e.g., participant ID when each person
    contributes two rows, one per response type)."""
    return smf.ols(formula, data=data).fit(cov_type="cluster",
                                           cov_kwds={"groups": groups})


def extract(result, term, mtype, extra=None):
    """Pull one coefficient from a fitted model into a flat dict: coef, se, 95% CI,
    two-sided p, and (for mtype='logistic') the odds ratio and its CI. The CI
    is coef ± 1.96·SE (normal approximation) for both logistic and OLS models."""
    row = {**(extra or {}), "term": term}
    if term not in result.params.index:
        row.update(coef=np.nan, se=np.nan, ci_low=np.nan, ci_high=np.nan,
                   p=np.nan, or_=np.nan, or_ci_low=np.nan, or_ci_high=np.nan)
        return row
    c = float(result.params[term])
    se = float(result.bse[term])
    lo, hi = c - 1.96*se, c + 1.96*se
    row.update(coef=c, se=se, ci_low=lo, ci_high=hi, p=float(result.pvalues[term]),
               or_=np.exp(c) if mtype == "logistic" else np.nan,
               or_ci_low=np.exp(lo) if mtype == "logistic" else np.nan,
               or_ci_high=np.exp(hi) if mtype == "logistic" else np.nan)
    return row


def bh(table, family_col="bh_family"):
    """Benjamini-Hochberg FDR correction within each family (rows sharing the
    same `family_col` value). Adds p_bh (BH applied to `p`, the P used for
    inference, one-tailed where applicable) and, if a p_two_sided column exists,
    p_bh_two_sided (BH applied to the two-sided P). Missing P values are skipped."""
    out = table.copy()
    pairs = [("p", "p_bh")]
    if "p_two_sided" in out.columns:
        pairs.append(("p_two_sided", "p_bh_two_sided"))
    for pcol, bcol in pairs:
        out[bcol] = np.nan
        for _, idx in out.groupby(family_col, dropna=False).groups.items():
            p = out.loc[idx, pcol].to_numpy(float)
            v = np.isfinite(p)
            if v.any():
                c = np.full(len(p), np.nan)
                c[v] = multipletests(p[v], method="fdr_bh")[1]
                out.loc[idx, bcol] = c
    return out
