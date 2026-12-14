# How People Evaluate Validating versus Challenging Support Labeled as AI or Human

Use this repository of de-identified participant data and code to reproduce our work in

> *How People Evaluate Validating versus Challenging Support Labeled as AI or Human*

This study was preregistered here: [aspredicted.org/wk33iy.pdf](https://aspredicted.org/wk33iy.pdf).

The repo is organized by results as they appear in the manuscript.

## How to run it

Requires Python 3.13.

To set up the virtual env, run:

```bash
python3.13 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs every numbered script in `code/` in order (`00_clean.py` first, then `01` to `22`) and stops with the error message if one fails.

You can also run each script on its own once `00_clean.py` has been run. The exception is `18_supplement_tables.py`, which assembles the supplement tables from the outputs of scripts 04–17, so run those first.

Outputs:

- `data/derived/analysis_dataset.csv`: the analysis dataset written by `00_clean.py`.
- `output/NN_*.csv`: full results, one row per test.
- `output/NN_*.txt`: short summaries formatted the way the manuscript reports them, with result IDs (from `results_map.csv`) on the reported lines. The supplement-table IDs (`ST…`) are in the `18_supplement_tables` files.
- `output/figures/`: Figures 2–5 (PNG and PDF). Figure 1 is a diagram of the study design and is not made from data.

## Data (`data/`)

- **`raw_public.csv`**: This is the raw public dataset. We have removed variables that may have allowed participants to be reidentified (e.g., survey-platform IDs, timestamps, IP addresses, open-text responses). Variables used for screening (e.g., AI-generated text screen results based on open-text responses) are reported with 0/1 flags. Each row reflects one participant who began the survey (general sample n = 535, mental health specialist enriched sample n = 52, Buddhist enriched sample n = 86). We have retained both non-completers and excluded participants in this dataset to reproduce exclusion counts and sensitivity analyses. In an effort to maintain participant privacy, the only demographic variable included in this file is gender (see below).

- **`codebook.csv`**: provides a description, values, and the original survey question for each variable in `raw_public.csv`, plus the demographic variables that are only in the full data file (marked as such).

- **`codebook_derived.csv`**: every variable that `00_clean.py` adds (exclusion flags, outcome codings, composites), with how it is computed.

- **`derived/analysis_dataset.csv`** (not included; created when you run `00_clean.py`): dataset used for all analyses. It is the result of running `00_clean.py` on `raw_public.csv` (exclusion criteria applied, derived variables added). It keeps all 673 records, including non-completers and excluded participants; the column `included` marks the analytic sample, and each script selects the participants it needs. All other scripts read this file. It can be loaded with `utils.load_analysis_data()`.

### Public and full data

To lower the risk of identifying participants, `raw_public.csv` keeps gender but leaves out age, sexual orientation, race and ethnicity, education, and income. These variables are available in the full data file, which can be provided on request from the corresponding authors (Nathan S. Fishbein and Daniel M. Low). With the public file, `run_all.py` reproduces every result except:

- Table 1, apart from the gender rows, and the demographics reported in Methods (script 02)
- the demographic balance checks other than gender, reported in the Table 1 legend (script 03)
- the number of participants who did not report household income (script 01)
- the multivariable Firth models: Table S6, and the largest correlation and VIF cited in the Table S7 note (script 14)
- the two adjusted rows of Table S8, for race and for sexual orientation (script 15)

Two further values are not in either data file (see `results_map.csv` below).

The saved results for these in `output/` come from the full data. With the public file, the scripts recompute what they can, check it against those saved results, and leave the saved files unchanged; `run_all.py` prints a `[public data]` note for each. Because of this, don't delete `output/` before running: everything else in it is regenerated, but these full-data results cannot be recreated from the public file. To run with the full file, save it as `data/raw_full.csv`, and `00_clean.py` will use it automatically.

## Scripts and where their results appear

Scripts are numbered in manuscript order. Each script writes its results to `output/` under its own number. `code/utils.py` (shared statistics helpers) and `code/figure_style.py` (shared figure style) are imported by the scripts and are not run on their own. `results_map.csv` lists every reported number and the script that reproduces it.

| Script | Reproduces |
|---|---|
| `00_clean.py` | Analysis dataset: exclusion criteria and derived variables (Methods, Participants) |
| `01_sample_flow.py` | Participant flow, exclusion counts, authorship check by label condition, missing data (Methods; Results, Preprocessing; Table S5 notes) |
| `02_table1_demographics.py` | Table 1 |
| `03_label_balance.py` | Balance across authorship label conditions (Methods, Measures; Table 1 legend) |
| `04_h1_h2_h3_choice_vs_chance.py` | H1–H3: choice of the clinician-preferred response vs 50% (Results; Table 3; Table S1) |
| `05_h3_polarization_bootstrap.py` | H3: meditation choices less polarized (Figure 2 caption; Table S1) |
| `06_h4_label_on_choice.py` | H4: authorship label effect on choice (Results; Table S1) |
| `07_h5_label_on_ratings.py` | H5: authorship label effect on empathy and helpfulness (Results; Table S1) |
| `08_paired_validating_vs_challenging_ratings.py` | Validating vs challenging response ratings (Results; Table S1) |
| `09_specialist_analyses.py` | Specialist sample vs general sample (Results; Table S2) |
| `10_moderators_of_choice.py` | Literacy, engagement, strength-over-emotion beliefs, meditation and Buddhism as predictors of choice (Results; Table S2) |
| `11_therapist_preference_x_label_helpfulness.py` | Authorship label × attitudes toward therapy and AI on helpfulness, simple slopes (Results; Table S2) |
| `12_label_effects_by_response_type.py` | Authorship label effects by response type (Table S3) |
| `13_label_x_outcome_empathy_vs_helpfulness.py` | Authorship label effect on empathy vs helpfulness (Exploratory Analyses; Discussion; Table S4) |
| `14_firth_multivariable_models.py` | Multivariable Firth models, largest correlation and VIF (Exploratory Analyses; Supplement, Additional Statistical Details; Table S6) |
| `15_gender_emotional_abuse.py` | Gender and choice in the emotional abuse scenario (Exploratory Analyses; Discussion; Table S8) |
| `16_sensitivity_alternative_exclusions.py` | Preregistered tests under alternative exclusions (Table S5) |
| `17_moderator_correlations_vif.py` | Moderator correlations and VIFs (Table S7) |
| `18_supplement_tables.py` | Tables S1–S8 in manuscript layout, assembled from the outputs of 04–17 |
| `19_figure2_response_preferences.py` | Figure 2 |
| `20_figure3_authorship_label_ratings.py` | Figure 3 |
| `21_figure4_response_type_ratings.py` | Figure 4 |
| `22_figure5_therapist_preference_helpfulness.py` | Figure 5 |

## A few notes

**Variable names.** In the data and code, the general sample is `sample == "representative"`, the mental health specialist enriched sample is `"clinicians"`, and the Buddhist enriched sample is `"buddhist"`. The variable for authorship label is `framing_human` (0 = AI psychotherapist label, 1 = human psychotherapist label). Columns ending in `_appropriate` mark whether the participant chose the clinician-preferred response.

**One-tailed and two-tailed P.** Where a test has a predicted direction, the output CSVs give both a one-tailed p_bh (most often used in the main text) and a two-tailed p_bh_two_sided (most often used in the supplement tables).

**Standard errors.** Logistic regressions use HC0 robust SEs and OLS regressions use HC3. Models with several rows per participant cluster SEs by participant. Intercept-only models for H1–H3 use model-based SEs, and the multivariable models (script 14) use Firth logistic regression.

**Row order.** Script 05's H3 polarization bootstrap and the jittered points in Figure 5 (script 22) draw rows by position, so keep the rows of `raw_public.csv` in their original order to reproduce them exactly.

**Figure fonts.** The figures use Arial. Where Arial is not installed (most Linux systems), the scripts fall back to another sans-serif font and the text spacing will differ slightly from the published figures.

## `results_map.csv`

This .csv reports each result and provides a description, its location in the manuscript, which data file it needs (`data_needed`), and points to the script that reproduces it. Two values are not in either data file because the variables behind them were removed: the average completion time and the number of specialists with a mental health-related graduate degree.

## Software

Python 3.13.11, with the versions pinned in `requirements.txt`:

| Package | Version |
|---|---|
| numpy | 2.4.4 |
| pandas | 3.0.2 |
| scipy | 1.17.1 |
| statsmodels | 0.14.6 |
| patsy | 1.0.2 |
| matplotlib | 3.10.8 |

## Use of AI

Claude (Anthropic) was used to assist with writing this code and repository. The authors reviewed the code and take full responsibility for it.

## Manuscript Citation

Fishbein, N. S., Klein, A., Boccagno, C., Kass, M., Jones, G., Nock, M. K., & Low, D. M. (2026). *How people evaluate validating versus challenging support labeled as AI or human*. Manuscript in preparation.

## License

The code is released under the MIT License (see `LICENSE`). The public data (`data/raw_public.csv`) and codebooks are released under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). The full data file is not covered by this license and is shared on request.
