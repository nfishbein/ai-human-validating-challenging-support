"""
14_firth_multivariable_models.py: exploratory multivariable models of response
choice, with all participant characteristics entered together (not
preregistered; Table S6 and the Firth results in the main text).

Sample: general + mental health specialist samples (N = 419), complete cases.
Three logistic models per scenario: both label conditions pooled (with the
authorship label as a predictor), the AI-labeled condition only and the
human-labeled condition only. A feasibility rule decides between ordinary
maximum likelihood and Firth penalized logistic regression. P values are
two-tailed, with BH across the terms of each model. Table S6 shows the pooled
models. The largest pairwise correlation and the largest VIF among the
predictors are taken over all 12 models.

Writes output/14_firth_multivariable_models.csv (one row per term per model),
__feasibility.csv (one row per model), __missingness.csv, __table_s6.csv and
.txt.
"""
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats

import utils

data = utils.select_sample(utils.load_analysis_data(), "general+specialist")
assert len(data) == 419
if not utils.full_data_available(data):
    # Every model includes age, education, income and the race and orientation indicators.
    utils.note_public(f"Table S6 (multivariable Firth models): {utils.NEEDS_FULL_DATA}")
    sys.exit(0)

# --- Variables ---
# Gender and sexual orientation enter only through one indicator, cisgender
# heterosexual man vs everyone else (151 of 171 men are cisgender
# heterosexual, so separate indicators would be nearly collinear with it).
DEMOGRAPHICS = ["age_years", "education_ord", "income_ord", "white_only", "cis_hetero_male"]
# The 11 moderators of Table S7.
MODERATORS = ["mental_health_literacy2b", "mental_health_engagement", "better_others",
              "better_self", "meditation_exp", "buddhism_positive", "buddhism_familiar",
              "buddhism_interest", "guidance_aiper", "help_psychotherapist", "help_ai"]
# Continuous variables are z-scored, so their ORs are per SD. The two binary
# demographics, specialist-sample membership and the authorship label are 0/1.
CONTINUOUS = ["age_years", "education_ord", "income_ord"] + MODERATORS

# Row labels of Table S6, in the table's order.
TABLE_S6_LABELS = {
    "age_years": "Age",
    "education_ord": "Education",
    "income_ord": "Household income",
    "white_only": "White only (vs other)",
    "cis_hetero_male": "Cisgender heterosexual man (vs other)",
    "mental_health_literacy2b": "Mental health literacy",
    "mental_health_engagement": "Mental health engagement",
    "better_others": "Strength over emotion, for others",
    "better_self": "Strength over emotion, for self",
    "meditation_exp": "Meditation experience",
    "buddhism_positive": "Positive attitude toward Buddhism",
    "buddhism_familiar": "Familiarity with Buddhism",
    "buddhism_interest": "Interest in Buddhism",
    "guidance_aiper": "Therapist preference (higher = prefer AI)",
    "help_psychotherapist": "Perceived helpfulness of psychotherapy",
    "help_ai": "Perceived helpfulness of AI chatbots",
    "sample_clinician": "Mental health specialist sample (vs general)",
    "framing_human": "Human-labeled condition (vs AI-labeled)",
}
ST6_IDS = {v: f"ST6-{i:02d}" for i, v in enumerate(TABLE_S6_LABELS, start=1)}

# Feasibility rule: use ordinary maximum-likelihood logistic regression, and
# switch to Firth penalized logistic regression only if the model is badly
# overfit or shows separation.
MIN_EPV = 5            # events per variable below this = badly overfit
MIN_SHRINKAGE = 0.85   # van Houwelingen heuristic shrinkage below this = badly overfit
MAX_ABS_COEF = 10      # |b| above this in the ML fit = (quasi-)separation


# --- Firth penalized logistic regression ---
# Firth's method adds a penalty (half the log-determinant of the Fisher
# information, the Jeffreys prior) to the log-likelihood. It removes most of
# the small-sample bias of logistic regression and gives finite estimates even
# under separation. The algorithm and defaults follow R's logistf package:
# confidence intervals are profile penalized-likelihood intervals and P values
# are penalized likelihood-ratio tests, so the CIs are not symmetric around
# the estimate and the P values are not Wald P values.

def firth_penalized_loglik(X, y, beta):
    """Log-likelihood plus Jeffreys-prior penalty 0.5*log|X'WX| (Firth 1993)."""
    eta = X @ beta
    ll = np.sum(y * eta - np.logaddexp(0, eta))
    pi = 1 / (1 + np.exp(-eta))
    sign, logdet = np.linalg.slogdet(X.T @ (X * (pi * (1 - pi))[:, None]))
    return ll + 0.5 * logdet if sign > 0 else -np.inf


def firth_fit(X, y, fixed=None, beta0=None, max_iter=500, tol=1e-9, max_step=5.0):
    """
    Firth-penalized logistic regression: modified-score Newton-Raphson with
    step-halving. `fixed` maps column -> value for coefficients held constant
    (penalized LR tests, profile CIs); the penalty always uses the full design
    matrix. Starts from zeros unless beta0 is given. No coefficient moves by
    more than max_step per iteration; a step that lowers the penalized
    log-likelihood is halved (up to 30 times). Converged when the largest step
    is < tol and the largest free score component is < 1e-6.
    """
    k = X.shape[1]
    fixed = fixed or {}
    free = np.array([j not in fixed for j in range(k)])
    beta = np.zeros(k) if beta0 is None else np.array(beta0, float).copy()
    for j, v in fixed.items():
        beta[j] = v
    ll = firth_penalized_loglik(X, y, beta)
    for it in range(1, max_iter + 1):
        pi = 1 / (1 + np.exp(-(X @ beta)))
        w = pi * (1 - pi)
        info = X.T @ (X * w[:, None])
        # h = diagonal of the hat matrix W^(1/2) X (X'WX)^-1 X' W^(1/2)
        h = np.einsum("ij,jk,ik->i", X, np.linalg.inv(info), X) * w
        # Firth's modified score
        score = X.T @ (y - pi + h * (0.5 - pi))
        step = np.zeros(k)
        step[free] = np.linalg.solve(info[np.ix_(free, free)], score[free])
        mx = np.max(np.abs(step))
        if mx > max_step:
            step *= max_step / mx
        new_ll = firth_penalized_loglik(X, y, beta + step)
        halvings = 0
        while (not np.isfinite(new_ll) or new_ll < ll - 1e-12) and halvings < 30:
            step /= 2
            new_ll = firth_penalized_loglik(X, y, beta + step)
            halvings += 1
        beta, ll = beta + step, new_ll
        if np.max(np.abs(step)) < tol and np.max(np.abs(score[free])) < 1e-6:
            return beta, ll, True
    return beta, ll, False


def firth_logistic(X, y, names, level=0.95):
    """Firth fit with profile penalized-likelihood CIs and penalized LR-test P
    values. SEs are model-based (inverse information); they are not used for
    the CIs or P values."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    beta, ll, conv = firth_fit(X, y)
    pi = 1 / (1 + np.exp(-(X @ beta)))
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ (X * (pi * (1 - pi))[:, None]))))
    crit = stats.chi2.ppf(level, 1)
    out = []
    for j, name in enumerate(names):
        # Penalized likelihood-ratio test: refit with coefficient j fixed at 0.
        start = beta.copy(); start[j] = 0.0
        _, ll0, conv0 = firth_fit(X, y, fixed={j: 0.0}, beta0=start)
        lr = max(2 * (ll - ll0), 0.0)
        profile_conv = []

        # Profile CI: the values v of coefficient j at which the penalized LR
        # statistic for H0: beta_j = v equals the chi-square(1) critical value.
        def excess(v, j=j):
            st = beta.copy(); st[j] = v
            _, llv, conv_v = firth_fit(X, y, fixed={j: v}, beta0=st)
            profile_conv.append(conv_v)
            return 2 * (ll - llv) - crit

        bounds = []
        for direction in (-1, 1):
            # Bracket the root by doubling the search width (up to 12 times),
            # then find it with Brent's method.
            width = max(4 * se[j], 0.5)
            edge = beta[j] + direction * width
            tries = 0
            while excess(edge) < 0 and tries < 12:
                width *= 2; edge = beta[j] + direction * width; tries += 1
            if excess(edge) < 0:
                bounds.append(np.nan)
            else:
                lo_, hi_ = sorted([beta[j], edge])
                bounds.append(optimize.brentq(excess, lo_, hi_, xtol=1e-8))
        out.append(dict(term=name, coef=beta[j], se=se[j], ci_low=bounds[0], ci_high=bounds[1],
                        p=stats.chi2.sf(lr, 1), lr_chi2=lr, converged=conv and conv0 and all(profile_conv)))
    return out, conv


# --- Model set-up ---
# Continuous variables are z-scored once in the full N = 419 sample, before
# incomplete cases are dropped and before splitting by label condition, so the
# z scores are on the same scale in all 12 models.
for v in CONTINUOUS:
    data[f"{v}_z"] = utils.zscore(data[v])

# Outcomes. Self-harm, delusional belief, emotional abuse: chose the
# clinician-preferred response (1) vs not (0). Meditation is the benchmark
# scenario and has no clinician-preferred response; its outcome is chose the
# validating response (1) vs the challenging one (0).
data["sc3_outcome"] = data["sc3_is_val"]
OUTCOMES = {1: ("sc1_appropriate", "chose clinician-preferred (challenging)"),
            2: ("sc2_appropriate", "chose clinician-preferred (challenging)"),
            3: ("sc3_outcome", "chose validating"),
            4: ("sc4_appropriate", "chose clinician-preferred (validating)")}

# The 17 predictors in every model (16 participant characteristics plus
# specialist-sample membership); the pooled model adds the authorship label.
base_terms = ([f"{v}_z" if v in CONTINUOUS else v for v in DEMOGRAPHICS]
              + [f"{v}_z" for v in MODERATORS] + ["sample_clinician"])
raw_of = {t: t[:-2] if t.endswith("_z") else t for t in base_terms + ["framing_human"]}

# --- Fit the 12 models: 4 scenarios x (pooled, AI-labeled, human-labeled) ---
feas_rows, coef_rows, miss_rows = [], [], []
for sc_i, (out, out_lbl) in OUTCOMES.items():
    for cond, cond_mask in [("pooled", data["framing_human"].notna()),
                            ("AI label", data["framing_human"] == 0),
                            ("human label", data["framing_human"] == 1)]:
        terms = base_terms + (["framing_human"] if cond == "pooled" else [])
        dsub = data[cond_mask]
        cols = [out] + terms
        # Complete cases on the outcome and all predictors.
        cc = dsub[cols].dropna()
        for v in cols:
            miss_rows.append({"scenario": utils.SCENARIO_NAMES[sc_i], "condition": cond,
                              "variable": raw_of.get(v, v), "n_missing": int(dsub[v].isna().sum()),
                              "n_sample": len(dsub)})
        y = cc[out].to_numpy(float)
        n1, n0 = int(y.sum()), int(len(y) - y.sum())
        # Events per variable: the number of participants choosing the
        # less-chosen response, divided by the number of predictors.
        events, k = min(n1, n0), len(terms)
        epv = events / k
        # Zero cells: a binary predictor with an empty cell in its 2x2 table
        # with the outcome (or with no variation) indicates separation.
        binaries = [t for t in terms if set(cc[t].unique()) <= {0, 1}]
        zero_cells = [t for t in binaries if (pd.crosstab(cc[t], cc[out]).values == 0).any()
                      or cc[t].nunique() < 2]

        # Collinearity: Pearson correlations among all predictors that vary in
        # this model's complete cases. The VIF of each predictor is the
        # diagonal element of the inverse correlation matrix, which equals
        # 1/(1 - R^2) from regressing it on all the others.
        Z = cc[[t for t in terms if cc[t].nunique() > 1]]
        corr = Z.corr().to_numpy()
        iu = np.triu_indices_from(corr, 1)
        max_r_idx = np.argmax(np.abs(corr[iu]))
        max_r = corr[iu][max_r_idx]
        max_r_pair = f"{raw_of[Z.columns[iu[0][max_r_idx]]]} × {raw_of[Z.columns[iu[1][max_r_idx]]]}"
        try:
            vif = np.diag(np.linalg.inv(corr))
            max_vif, max_vif_term = float(vif.max()), raw_of[Z.columns[int(vif.argmax())]]
        except np.linalg.LinAlgError:
            max_vif, max_vif_term = np.inf, "singular"

        # Ordinary maximum-likelihood fit (HC0 robust SEs), needed for the
        # feasibility rule.
        formula = f"{out} ~ " + " + ".join(terms)
        ml, ml_ok, ml_msg, shrink, ml_max = None, False, "", np.nan, np.nan
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ml = utils.fit_logistic(formula, cc)
            ml_max = float(ml.params.drop("Intercept").abs().max())
            # Heuristic shrinkage (van Houwelingen & le Cessie): (LR chi2 - df) / LR chi2.
            lr = 2 * (ml.llf - ml.llnull)
            shrink = (lr - k) / lr if lr > 0 else -np.inf
            ml_ok = bool(ml.converged) and np.isfinite(ml.bse).all()
            if not ml_ok:
                ml_msg = "ML did not converge"
        except Exception as e:  # noqa: BLE001
            ml_msg = f"ML failed: {e}"
        reasons = []
        if not ml_ok:                        reasons.append(ml_msg or "ML not estimable")
        if zero_cells:                       reasons.append("zero cell: " + ", ".join(raw_of[t] for t in zero_cells))
        if np.isfinite(ml_max) and ml_max > MAX_ABS_COEF: reasons.append(f"|b|max={ml_max:.1f}")
        if epv < MIN_EPV:                    reasons.append(f"EPV={epv:.1f}<{MIN_EPV}")
        if np.isfinite(shrink) and shrink < MIN_SHRINKAGE: reasons.append(f"shrinkage={shrink:.2f}<{MIN_SHRINKAGE}")
        if not np.isfinite(shrink) and ml_ok: reasons.append("shrinkage ≤ 0 (LR χ² ≤ df)")
        method = "Firth" if reasons else "ML (HC0)"
        # BH family = all terms of one model (the intercept is not tested).
        fam = f"multivariable_sc{sc_i}_{cond.replace(' ', '_')}"
        feas_rows.append({"scenario": utils.SCENARIO_NAMES[sc_i],
                          "condition": cond, "outcome": out_lbl,
                          "n_sample": len(dsub), "n_complete": len(cc), "n_incomplete": len(dsub) - len(cc),
                          "n_outcome_1": n1, "n_outcome_0": n0, "events_less_chosen": events,
                          "k_predictors": k, "epv": epv, "zero_cell_predictors": "; ".join(raw_of[t] for t in zero_cells),
                          "max_abs_r": abs(max_r), "max_r_pair": max_r_pair, "max_vif": max_vif,
                          "max_vif_term": max_vif_term, "ml_converged": ml_ok, "ml_max_abs_coef": ml_max,
                          "heuristic_shrinkage": shrink, "method": method,
                          "reason": "; ".join(reasons) if reasons else "feasible for ML", "bh_family": fam})

        if method == "Firth":
            X = np.column_stack([np.ones(len(cc))] + [cc[t].to_numpy(float) for t in terms])
            res, conv = firth_logistic(X, y, ["Intercept"] + terms)
            res = [r_ for r_ in res if r_["term"] != "Intercept"]
            feas_rows[-1]["firth_converged"] = conv
        else:
            res = [utils.extract(ml, t, "logistic") for t in terms]
        for r_ in res:
            t = r_["term"]
            row = {"bh_family": fam, "scenario": utils.SCENARIO_NAMES[sc_i],
                   "condition": cond, "outcome": out_lbl, "method": method, "n": len(cc),
                   "term": t, "variable": raw_of[t], "label": TABLE_S6_LABELS[raw_of[t]],
                   "coef": r_["coef"], "se": r_["se"], "ci_low": r_["ci_low"], "ci_high": r_["ci_high"],
                   "p": r_["p"], "lr_chi2": r_.get("lr_chi2", np.nan),
                   # Firth: the full fit, the fit with this term fixed at 0, and every profile fit.
                   "converged": bool(r_.get("converged", True))}
            row["or_"], row["or_ci_low"], row["or_ci_high"] = (np.exp(row["coef"]), np.exp(row["ci_low"]),
                                                               np.exp(row["ci_high"]))
            # Not preregistered, so every test is two-tailed.
            coef_rows.append(utils.set_tails(row, "multivariable", sc_i, row["coef"]))

feas = pd.DataFrame(feas_rows)
table = utils.bh(pd.DataFrame(coef_rows))
miss = pd.DataFrame(miss_rows).query("n_missing > 0")


# --- Table S6 (pooled models only) ---
def f2(x):
    return f"{x:.2f}"

pooled = table[table["condition"] == "pooled"]
s6_rows = []
for var, lab in TABLE_S6_LABELS.items():
    row = {"result_id": ST6_IDS[var], "variable": lab}
    for sc_i in [1, 2, 3, 4]:
        r = pooled[(pooled["variable"] == var) & (pooled["scenario"] == utils.SCENARIO_NAMES[sc_i])].iloc[0]
        star = "*" if r["p_bh"] < .05 else ""
        row[utils.SCENARIO_NAMES[sc_i]] = f"{f2(r['or_'])} [{f2(r['or_ci_low'])}, {f2(r['or_ci_high'])}]{star}"
    s6_rows.append(row)
table_s6 = pd.DataFrame(s6_rows)

# --- Save ---
out_dir = utils.OUTPUT_DIR
out_dir.mkdir(exist_ok=True)
stem = "14_firth_multivariable_models"
table.to_csv(out_dir / f"{stem}.csv", index=False)
feas.to_csv(out_dir / f"{stem}__feasibility.csv", index=False)
miss.to_csv(out_dir / f"{stem}__missingness.csv", index=False)
table_s6.to_csv(out_dir / f"{stem}__table_s6.csv", index=False)

# --- Summary ---
lines = []
P = lambda p: utils.fmt_p(p, "P_BH")
lines.append("Exploratory multivariable Firth logistic models (general + mental health specialist samples, N = 419)")
lines.append(f"{int((feas['method'] == 'Firth').sum())} of {len(feas)} models met the rule for switching "
             "from maximum-likelihood to Firth estimation.")
not_conv = table[~table["converged"]]
if len(not_conv):
    msg = (f"WARNING: {len(not_conv)} coefficient(s) came from a fit that did not converge "
           "(see the converged column of the CSV).")
    print(msg, file=sys.stderr)
    lines.append(msg)
else:
    lines.append("All fits converged (full models, each term's null fit, and every profile-CI fit).")
lines.append("")
lines.append("Meditation scenario, pooled model (outcome: chose validating response):")
med = pooled[pooled["scenario"] == "Meditation"].set_index("variable")
for rid, var in [("R-EXP-firth-fam", "buddhism_familiar"), ("R-EXP-firth-int", "buddhism_interest"),
                 ("R-EXP-firth-spec", "sample_clinician")]:
    r = med.loc[var]
    lines.append(f"  [{rid}] {TABLE_S6_LABELS[var]}: OR {f2(r['or_'])}, 95% CI {f2(r['or_ci_low'])}-"
                 f"{f2(r['or_ci_high'])}; {P(r['p_bh'])}  (n = {r['n']})")
lines.append("")
i_r, i_v = feas["max_abs_r"].idxmax(), feas["max_vif"].idxmax()
lines.append("[R-VIF] Collinearity across all 12 models (pooled, AI-labeled, human-labeled):")
lines.append(f"  largest |r| = {feas.loc[i_r, 'max_abs_r']:.2f} ({feas.loc[i_r, 'max_r_pair']}; "
             f"{feas.loc[i_r, 'scenario']}, {feas.loc[i_r, 'condition']})")
lines.append(f"  largest VIF = {feas.loc[i_v, 'max_vif']:.2f} ({feas.loc[i_v, 'max_vif_term']}; "
             f"{feas.loc[i_v, 'scenario']}, {feas.loc[i_v, 'condition']})")
lines.append("")
lines.append("Feasibility (one row per model):")
lines.append(feas[["scenario", "condition", "n_complete", "events_less_chosen", "k_predictors", "epv",
                   "heuristic_shrinkage", "max_abs_r", "max_vif", "method", "reason"]]
             .round(2).to_string(index=False))
lines.append("")
lines.append(f"Table S6 (pooled models; n = {pooled['n'].min()}-{pooled['n'].max()}); "
             "OR [95% CI], * = P_BH < .05 within model, two-tailed:")
lines.append(table_s6.to_string(index=False))
txt = "\n".join(lines)
(out_dir / f"{stem}.txt").write_text(txt + "\n")
print(txt)
