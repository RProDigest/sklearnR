# Histogram-based gradient boosting

Gradient-boosted trees grown on binned features, following
`sklearn.ensemble.HistGradientBoostingRegressor` and
`HistGradientBoostingClassifier`. Each feature is cut into at most
`max_bins` bins at scikit-learn's quantile thresholds (midpoints between
the distinct values when there are few of them), plus one bin for
missing values; trees grow best first, splitting the leaf with the
largest gain, and each split learns which side missing values go to.
Leaf values are Newton steps \\-G / (H + \lambda)\\ computed from the
same single-precision gradients and hessians scikit-learn uses, so with
early stopping off and `max_features = 1` the fit is deterministic and
the predictions agree with scikit-learn's.

## Details

Missing values (`NA`) are allowed in `X`. Categorical features are split
by scikit-learn's sorted-category rule; a factor column of a data frame
is categorical with `categorical_features = "from_dtype"` (the default),
and numeric columns can be marked too. Categories are coded in sorted
order and categories not seen in training are treated as missing.

With early stopping on (`"auto"` turns it on above 10,000 rows) a
validation set is held out exactly as scikit-learn holds it out for the
same integer `random_state` (stratified for the classifier), and fitting
stops when the score has not improved by more than `tol` for
`n_iter_no_change` iterations.

Differences from scikit-learn: `sample_weight`, `class_weight` and
`warm_start` are not supported; `scoring` is `"loss"` or `NULL` (the
estimator's own score); with `max_features < 1`, and for the quantile
thresholds of more than 200,000 rows, rows and features are drawn with
R's random numbers, so those fits agree with scikit-learn only
statistically. Interaction constraints always refer to the columns of
`X` as given, whereas scikit-learn applies them after moving categorical
columns to the front, so the two differ when a categorical column is not
already first. `verbose` is accepted and ignored.

## Construction

`HistGradientBoostingRegressor$new(loss = "squared_error", quantile = NULL, learning_rate = 0.1, max_iter = 100, max_leaf_nodes = 31, max_depth = NULL, min_samples_leaf = 20, l2_regularization = 0, max_features = 1, max_bins = 255, categorical_features = "from_dtype", monotonic_cst = NULL, interaction_cst = NULL, warm_start = FALSE, early_stopping = "auto", scoring = "loss", validation_fraction = 0.1, n_iter_no_change = 10, tol = 1e-7, verbose = 0, random_state = NULL)`

`HistGradientBoostingClassifier$new(loss = "log_loss", ..., class_weight = NULL)`
with the same remaining arguments (no `quantile`).

- `loss`: `"squared_error"`, `"absolute_error"`, `"gamma"`, `"poisson"`
  or `"quantile"` (with `quantile` in (0, 1)) for the regressor; the
  classifier uses binary or multinomial log loss. Gamma and Poisson
  losses use a log link. For the absolute error and quantile losses the
  leaf values are replaced by the median or quantile of the residuals,
  as in scikit-learn.

- `max_leaf_nodes`, `max_depth`, `min_samples_leaf`,
  `l2_regularization`: tree size and leaf regularisation.

- `max_features`: fraction of the features examined at each split.

- `categorical_features`: `NULL`, `"from_dtype"` (factor columns), a
  logical vector, column names or column positions (from 1).

- `monotonic_cst`: one of -1, 0, 1 per feature (or a named vector), for
  a decreasing, free or increasing effect; not for multiclass problems
  or categorical features.

- `interaction_cst`: `"pairwise"`, `"no_interactions"` or a list of
  groups of feature positions (from 1) or names that may interact.

- `early_stopping`: `"auto"`, `TRUE` or `FALSE`.

- `validation_fraction`: share (or number) of rows held out for early
  stopping; `NULL` scores the training data instead.

## Methods

`$fit(X, y)`, `$predict(X)`, `$staged_predict(X)` (a list with the
predictions after each iteration), `$score(X, y)`, `$set_params(...)`,
`$clone()`; the classifier also has `$predict_proba(X)`,
`$decision_function(X)`, `$staged_predict_proba(X)` and
`$staged_decision_function(X)`.

## Fitted attributes

`n_iter_`, `n_trees_per_iteration_`, `train_score_` and
`validation_score_` (scores, higher is better, before the first and
after every iteration, when early stopping is on; empty otherwise),
`do_early_stopping_`, `is_categorical_` (`NULL` when no feature is
categorical), `n_features_in_`, `feature_names_in_`, for the classifier
`classes_`, and, specific to this package, `baseline_prediction_`,
`bin_thresholds_` and `predictors_` (the trees, one list per iteration).

## Examples

``` r
m <- HistGradientBoostingRegressor$new(max_iter = 20, min_samples_leaf = 5)
m$fit(mtcars[-1], mtcars$mpg)$score(mtcars[-1], mtcars$mpg)
#> [1] 0.9354268
clf <- HistGradientBoostingClassifier$new(max_iter = 10)
clf$fit(iris[1:4], iris$Species)$predict_proba(iris[c(1, 51, 101), 1:4])
#>          setosa versicolor virginica
#> [1,] 0.89767129 0.05117120 0.0511575
#> [2,] 0.06432518 0.83521403 0.1004608
#> [3,] 0.04848784 0.05071043 0.9008017
```
