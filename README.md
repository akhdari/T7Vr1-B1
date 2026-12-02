# T7Vr1-B1 - Group 1, Theme 7: Road Accident Regression

This project uses the Addis Ababa City Road Traffic Accident Severity Dataset to
predict the number of casualties per accident using ElasticNet and a mean
`DummyRegressor` baseline.

## Phase 1: Steps 0-3

Run `python phase1_steps0_3.py` from any working directory. It uses the local
CSV when available and downloads the specified Figshare file if needed. The
script profiles data quality and reporting limitations, cleans the target and
duplicates, excludes casualty/outcome leakage fields from model inputs and the
export, prepares both One-Hot and Ordinal ElasticNet pipelines, and saves
`dataset_clean.csv` with a `split_ref` column. The reference labels mark the
first fold of the repeated 5-fold split; use all 15 folds for reference
evaluation.

## Modeling and Phase 3

Run `notebooks/T7Vr1-B1_phase2.ipynb` from top to bottom. It contains the
completed Phase 2 analysis and Phase 3 evaluation, including the assigned
RepeatedKFold reference protocol, repeated 80/20 hold-outs (seeds 42–51), the
single 10%/90% split (seed 42), the day/night alternative split, and the
weather/light ablation. Preprocessing remains inside each model pipeline.
Notebook execution updates `results.csv` while retaining earlier rows, and
writes the report-ready summary, comparison table, residual subgroup analysis,
and figures beneath `outputs/`.

Phase 3 uses nested evaluation: model choices are selected with inner 5-fold CV
using only each outer training set, then scored on the required outer folds or
hold-outs. StandardScaler is fixed on for the primary ElasticNet. The Phase 2
`alpha=0.01`, `l1_ratio=0.8` configuration is retained as the initial candidate;
Phase 3 records the selected parameters per outer fold/seed rather than reusing
a configuration tuned on observations that later appear in an outer test set.

## Project layout

- `data/accident_data.csv` - unchanged source dataset
- `dataset_clean.csv` - cleaned modeling table with first-fold `split_ref` labels
- `phase1_steps0_3.py` - executable Steps 0-3 implementation
- `notebooks/T7Vr1-B1.ipynb` - Phase 1 Steps 0-3 entry point
- `notebooks/T7Vr1-B1_phase2.ipynb` - executable Phase 2 and Phase 3 notebook
- `outputs/figures/` - EDA, tuning, residual, split-comparison, and ablation figures
- `outputs/phase3_summary.md` - concise results and remaining report/group tasks
- `outputs/phase3_comparison.csv` - reference, alternative-split, and ablation table
- `results.csv` - experiment-level results with the required schema

## Setup and run

From the project directory, install the packages listed in `requirements.txt`,
then open and run `notebooks/T7Vr1-B1_phase2.ipynb` from top to bottom. Generated
plots are written to `outputs/figures/`.

Dataset source: [Addis Ababa City Road Traffic Accident Severity Dataset](https://doi.org/10.6084/m9.figshare.28122899.v1),
licensed under CC BY 4.0.
