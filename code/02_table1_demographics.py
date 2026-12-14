"""
02_table1_demographics.py: Table 1 (participant demographics by sample and
authorship label condition) and the demographics reported in Methods.

Included participants only. Five columns: general sample total (n = 383),
AI-labeled condition (n = 187), human-labeled condition (n = 196), mental
health specialist sample (n = 36) and Buddhist sample (n = 68). Descriptive
only; the comparison between label conditions is in 03_label_balance.py.

Survey answer codes and row definitions:
  * Age = 2026 - birth year; mean, SD (n - 1 denominator) and range.
  * Gender identity: Woman = 2; Man = 1; Nonbinary = 3; "Transgender man or
    transgender woman" = 4 or 5; "Another identity or unsure" = 6 or 7.
  * Sexual orientation: Heterosexual = 1; Gay or lesbian = 2; Bisexual = 3;
    "Pansexual, asexual, or another orientation" = 4, 5 or 6; "Unsure or
    prefer not to answer" = 7 or 8.
  * Race and ethnicity is select-all-that-apply (race___1 to race___10).
    Each row counts everyone who ticked that option, so a person can appear
    in several rows. Hispanic or Latino (option 2) counts as an option.
    "Selected more than one option" = ticked 2 or more of options 1-9.
    "Prefer not to answer" = option 10.
  * Education: one row per code 1-7.
  * Household income: codes 5 and 6 are merged into "$100,000 to <$150,000";
    codes 8, 9 and 10 into "$200,000 or more"; code 11 (prefer not to answer)
    and a blank answer form "Prefer not to answer or not reported".
  * Percentages use each column's full n as the denominator.

With the public data file (gender is the only demographic) only the gender
rows are recomputed, and they are checked against the saved full-data table.

Writes output/02_table1_demographics.csv (laid out like Table 1),
02_table1_demographics__long.csv (one row per cell),
02_table1_demographics__text.csv (the Methods numbers) and
02_table1_demographics.txt.
"""
import pandas as pd

import utils

OUT = utils.OUTPUT_DIR
OUT.mkdir(exist_ok=True)

# --- The five columns of Table 1 ---
df = utils.load_analysis_data()
FULL = utils.full_data_available(df)
gen = utils.select_sample(df, "general")
spec = df[df["included"] & (df["sample"] == "clinicians")].copy()
bud = df[df["included"] & (df["sample"] == "buddhist")].copy()
assert len(gen) == 383 and len(spec) == 36 and len(bud) == 68
COLS = [("General sample, total", gen),
        ("Labeled AI psychotherapist", gen[gen["framing_human"] == 0]),
        ("Labeled human psychotherapist", gen[gen["framing_human"] == 1]),
        ("Mental health specialist sample", spec),
        ("Buddhist sample", bud)]
assert [len(f) for _, f in COLS] == [383, 187, 196, 36, 68]
COL_HEAD = [f"{name} (n={len(f)})" for name, f in COLS]


def num_of(f, var):
    return pd.to_numeric(f[var], errors="coerce")


def code_in(var, codes):
    return lambda f: num_of(f, var).isin(codes)


def is_missing(var):
    return lambda f: num_of(f, var).isna()


def race_sel(k):
    return lambda f: num_of(f, f"race___{k}") == 1


def race_count(f):
    """Number of race/ethnicity options 1-9 ticked (Hispanic or Latino included)."""
    return sum((num_of(f, f"race___{k}") == 1).astype(int) for k in range(1, 10))


wide_rows = []   # Table 1 layout
long_rows = []   # one row per cell
row_no = [0]     # running T1-xx number (data rows only)


def header(label):
    wide_rows.append(["", label] + [""] * len(COLS))


def cat_row(label, fn, skip_if_zero=False):
    """One categorical row: count and % of the column n, formatted 'n (%.1f)'."""
    ks = [int(fn(f).sum()) for _, f in COLS]
    if skip_if_zero and not any(ks):
        return
    row_no[0] += 1
    rid = f"T1-{row_no[0]:02d}"
    wide_rows.append([rid, label] + [f"{k} ({100 * k / len(f):.1f})" for k, (_, f) in zip(ks, COLS)])
    for k, (name, f) in zip(ks, COLS):
        long_rows.append({"result_id": rid, "row": label, "column": name, "n_column": len(f),
                          "n": k, "pct": 100 * k / len(f)})


# --- Age (T1-01; full data only) ---
row_no[0] += 1
if FULL:
    cells = []
    for name, f in COLS:
        a = f["age_years"]
        assert a.notna().all()
        cells.append(f"{a.mean():.1f} ({a.std(ddof=1):.1f}) [{int(a.min())}–{int(a.max())}]")
        long_rows.append({"result_id": "T1-01", "row": "Age, mean (SD) [range]", "column": name,
                          "n_column": len(f), "mean": a.mean(), "sd": a.std(ddof=1),
                          "min": a.min(), "max": a.max()})
    wide_rows.append(["T1-01", "Age, mean (SD) [range]"] + cells)

# --- Gender identity (T1-02..T1-06) ---
# A "Not reported" row is added only if someone left the item blank.
header("Gender identity, n (%)")
for lab, codes in [("Woman", [2]), ("Man", [1]), ("Nonbinary", [3]),
                   ("Transgender man or transgender woman", [4, 5]),
                   ("Another identity or unsure", [6, 7])]:
    cat_row(lab, code_in("gender", codes), skip_if_zero=True)
cat_row("Not reported", is_missing("gender"), skip_if_zero=True)

# The remaining rows need the full data file.
if FULL:
    header("Sexual orientation, n (%)")
    for lab, codes in [("Heterosexual or straight", [1]), ("Gay or lesbian", [2]), ("Bisexual", [3]),
                       ("Pansexual, asexual, or another orientation", [4, 5, 6]),
                       ("Unsure or prefer not to answer", [7, 8])]:
        cat_row(lab, code_in("sexual_orientation", codes), skip_if_zero=True)
    cat_row("Not reported", is_missing("sexual_orientation"), skip_if_zero=True)

    # --- Race and ethnicity (T1-12..T1-21) ---
    # Rows are not mutually exclusive. All-zero rows are kept in this section.
    header("Race and ethnicity, n (%)")
    for k, lab in [(1, "White"), (3, "Black or African American"), (2, "Hispanic or Latino"),
                   (4, "East Asian or Pacific Islander"), (5, "South or Southeast Asian"),
                   (6, "American Indian or Alaska Native"), (7, "Middle Eastern or North African"),
                   (8, "Caribbean")]:
        cat_row(lab, race_sel(k))
    # Hispanic or Latino counts as an option.
    cat_row("Selected more than one option", lambda f: race_count(f) >= 2)
    cat_row("Prefer not to answer", race_sel(10))
    # Nobody chose "Other race" (option 9), so it has no row. Nobody skipped the item.
    assert all(int(race_sel(9)(f).sum()) == 0 for _, f in COLS)
    assert all(int(((race_count(f) == 0) & (num_of(f, "race___10") != 1)).sum()) == 0 for _, f in COLS)

    # --- Education (T1-22..T1-28) ---
    header("Highest education completed, n (%)")
    for code, lab in [(1, "Less than high school"), (2, "High school diploma or GED"),
                      (3, "Some college, no degree"), (4, "Associate degree"), (5, "Bachelor's degree"),
                      (6, "Master's degree"), (7, "Doctorate (eg, PhD, PsyD, MD, JD)")]:
        cat_row(lab, code_in("education", [code]), skip_if_zero=True)
    cat_row("Not reported", is_missing("education"), skip_if_zero=True)

    # --- Household income (T1-29..T1-36) ---
    header("Household income before taxes, past 12 months, n (%)")
    for lab, codes in [("Less than $25,000", [1]), ("$25,000 to <$50,000", [2]), ("$50,000 to <$75,000", [3]),
                       ("$75,000 to <$100,000", [4]), ("$100,000 to <$150,000", [5, 6]),
                       ("$150,000 to <$200,000", [7]), ("$200,000 or more", [8, 9, 10]),
                       ("Prefer not to answer or not reported", [11])]:
        if codes == [11]:
            fn = lambda f: code_in("income", [11])(f) | is_missing("income")(f)  # noqa: E731
        else:
            fn = code_in("income", codes)
        cat_row(lab, fn, skip_if_zero=True)

    assert row_no[0] == 36, f"expected 36 data rows, got {row_no[0]}"

# --- Save the table ---
wide = pd.DataFrame(wide_rows, columns=["result_id", "Characteristic"] + COL_HEAD)
utils.save_or_check(wide, OUT / "02_table1_demographics.csv", ["result_id", "Characteristic"], FULL,
                    expected_rows=6)
# Fixed column order, so the public-data run (gender rows only) has the same columns.
long = pd.DataFrame(long_rows).reindex(columns=["result_id", "row", "column", "n_column", "mean", "sd",
                                                "min", "max", "n", "pct"])
utils.save_or_check(long, OUT / "02_table1_demographics__long.csv", ["result_id", "column"], FULL,
                    expected_rows=25)
if not FULL:
    utils.note_public(f"Table 1 rows other than gender, and the Methods demographics: {utils.NEEDS_FULL_DATA}")
    raise SystemExit(0)

# --- Demographics reported in Methods (general sample) ---
age = gen["age_years"]
pct_women = 100 * code_in("gender", [2])(gen).mean()
pct_white = 100 * race_sel(1)(gen).mean()     # White selected, alone or with other options
demo = (f"[R-DEMO-text] Among the general sample, the mean age was {age.mean():.1f} "
        f"(SD={age.std(ddof=1):.1f}; range {int(age.min())}-{int(age.max())}), {pct_women:.1f}% were women, "
        f"and {pct_white:.1f}% were White.")
pd.DataFrame([{"result_id": "R-DEMO-text", "quantity": q, "value": v} for q, v in
              [("age mean", age.mean()), ("age SD", age.std(ddof=1)), ("age min", age.min()),
               ("age max", age.max()), ("% women", pct_women), ("% White (any selection)", pct_white)]]
             ).to_csv(OUT / "02_table1_demographics__text.csv", index=False)

txt = ["Table 1. Participant demographics by sample and authorship label condition (02_table1_demographics.py)",
       "", wide.to_string(index=False), "",
       "Values are n (%) of each column's n unless noted. Race and ethnicity rows are not mutually exclusive.",
       "", demo]
(OUT / "02_table1_demographics.txt").write_text("\n".join(txt) + "\n")
print("\n".join(txt))
print(f"\nWrote {OUT / '02_table1_demographics.csv'} (+ __long.csv, __text.csv, .txt)")
