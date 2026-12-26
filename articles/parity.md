# Parity with scikit-learn

This page sets out what matches scikit-learn, what does not, and how it
is tested.

## How it is tested

`data-raw/sklearn_reference.py` runs scikit-learn on R’s `iris` and
`mtcars` data and saves the results. The test suite fits the same models
in R and compares them with the saved values, so the tests need no
Python. The saved results come from scikit-learn 1.9.1.

## Identical

[`train_test_split()`](https://rprodigest.github.io/sklearnR/reference/train_test_split.md),
`KFold` and `StratifiedKFold` return the same rows as Python for the
same `random_state`. R and NumPy both use the Mersenne Twister, and
sklearnR seeds it the way NumPy’s `RandomState` does. Row numbers start
at 1 in R and at 0 in Python.

``` r

# Python: train_test_split(range(10), test_size=3, random_state=42)[1]
# gives [8, 1, 5]
train_test_split(matrix(0:9), 0:9, test_size = 3, random_state = 42)$y_test
#> [1] 8 1 5
```

## Equal to within rounding

- `StandardScaler` uses the population standard deviation and leaves
  constant columns unscaled.
- `PCA` makes the largest loading of each component positive.
- `LinearRegression` returns the minimum-norm solution when columns are
  collinear or outnumber the rows.
- The metrics.

## Same model, different solver

`LogisticRegression` minimises the same penalised loss as scikit-learn.
It uses Newton’s method and stops at a tighter tolerance than
scikit-learn’s default solver, so a default Python fit typically differs
by about 1e-4 in the predicted probabilities. With a small `tol` in
Python the two agree closely.

Three or more classes give one multinomial model, with one row of
`coef_` per class.

## Similar on average

Random forests use scikit-learn’s defaults, but the trees come from the
‘randomForest’ package. Bootstrap samples, tie-breaking and candidate
features differ, so the same `random_state` gives a different forest in
each language. Compare average scores rather than individual
predictions.

`predict_proba()` reports the share of trees voting for each class.
scikit-learn averages the class proportions in the leaves, which is the
same thing when every leaf is pure.

## Differences in the interface

- Objects are constructed with `$new()`, and `$` replaces the dot.
- `max_features = 1` means every feature, because R does not distinguish
  `1` from `1.0`. Write `1L` for a single feature.
- Factor targets keep their level order in `classes_`. Predictions are
  returned as character labels.
- `Pipeline` must end with a model.

## Not available

Grid search, categorical encoders, imputation, sample and class weights,
stratified
[`train_test_split()`](https://rprodigest.github.io/sklearnR/reference/train_test_split.md),
sparse input, and every estimator not listed in the reference.
