# Random Forest Regression — Diabetes Progression

A single-file example that trains a random forest regressor to predict diabetes disease progression, using scikit-learn's built-in diabetes dataset. No data download required.

## What it does

Given 10 baseline measurements for a patient (age, sex, BMI, blood pressure, and six blood serum readings), the model predicts a **disease progression score** — a single number measuring how much the diabetes advanced one year after those measurements were taken.

Note: the target is an integer roughly in the range 25–346. Higher means more progression, lower means less. The dataset does not document the exact clinical quantity or units behind this score — it's a research dataset built to demonstrate regression, so the number is meaningful for comparing patients and judging model accuracy, but has no familiar real-world unit attached.

## Requirements

- Python 3.8+
- scikit-learn
- numpy

Install dependencies:

    pip install scikit-learn numpy

## Usage

    python random_forest_regression.py

## What the script does, step by step

1. **Loads** the diabetes dataset (ships with scikit-learn).
2. **Splits** it into 80% training / 20% test.
3. **Trains** a random forest of 300 trees on the training set.
4. **Predicts** progression scores for the held-out test set.
5. **Evaluates** accuracy with three metrics (below).
6. **Cross-validates** with 5-fold CV for a more robust accuracy estimate.
7. **Ranks feature importance** — which measurements the model relied on most.

## Output

The script prints test-set performance, a cross-validated score, and a ranked list of feature importances. Example run:

    === Test set performance ===
    MAE  : 43.391
    RMSE : 53.709
    R^2  : 0.456

    5-fold CV R^2: 0.444 +/- 0.050

    === Feature importance ===
    bmi          0.241
    s5           0.201
    bp           0.122
    ...

### Reading the metrics

- **MAE** — mean absolute error; average size of the prediction miss, in progression-score units.
- **RMSE** — root mean squared error; like MAE but penalizes large misses more.
- **R²** — proportion of variance explained; 1.0 is perfect, 0 means no better than predicting the average.

An R² around 0.45 is expected here — this dataset is genuinely hard to predict, and no model does dramatically better. The value of the example is the workflow, not the score.

## Reproducibility

`random_state=42` is fixed in both the train/test split and the model, so the output is identical on every run within the same environment. Remove those seeds and the numbers will vary slightly run to run, since random forests are inherently randomized.

## Tuning

The hyperparameters worth adjusting live in the `RandomForestRegressor(...)` constructor:

- `n_estimators` — number of trees (more = better and slower, with diminishing returns).
- `max_depth` — cap on tree depth to limit overfitting (`None` grows trees fully).
- `max_features` — features considered per split; drives how decorrelated the trees are.
- `min_samples_leaf` — minimum samples per leaf; larger values smooth predictions and reduce overfitting.

## Using your own data

Replace the `load_diabetes()` block with your own `X` (features) and `y` (target) arrays. Everything downstream — split, train, evaluate, importances — stays exactly the same.