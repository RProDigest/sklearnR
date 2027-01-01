# Cross-validate with several metrics and timings

Like
[`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md),
but can score several metrics on the same fits, reports times, and can
carry on when a fit fails. Follows
`sklearn.model_selection.cross_validate()`.

## Usage

``` r
cross_validate(
  estimator,
  X,
  y,
  groups = NULL,
  scoring = NULL,
  cv = 5,
  n_jobs = NULL,
  return_train_score = FALSE,
  return_estimator = FALSE,
  return_indices = FALSE,
  error_score = NA
)
```

## Arguments

- estimator:

  A classifier, regressor or
  [Pipeline](https://rprodigest.github.io/sklearnR/reference/Pipeline.md).
  It is not modified.

- X:

  Matrix or data frame of features. Missing values and text columns are
  allowed as long as the estimator, or the first steps of a pipeline,
  handle them.

- y:

  Target vector with one value per row.

- groups:

  Optional group of each row, for `cv = GroupKFold$new()`.

- scoring:

  As in
  [`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md),
  which gives one column `test_score`; or several of those names, or a
  named list of names and functions, which gives one column
  `test_<name>` each.

- cv:

  Number of folds, or a splitter such as
  `KFold$new(5, shuffle = TRUE, random_state = 42)`.

- n_jobs:

  Number of processes for the fold fits, as in
  [GridSearchCV](https://rprodigest.github.io/sklearnR/reference/GridSearchCV.md):
  `NULL` or 1 fits here, `-1` uses every core.

- return_train_score:

  Whether to add the scores on the training folds, in `train_` columns.

- return_estimator:

  Whether to add the fitted models, in a list column `estimator`.

- return_indices:

  Whether to add the row numbers of each fold, in list columns
  `train_indices` and `test_indices`.

- error_score:

  Score given, with a warning, when fitting or scoring fails. Use
  `"raise"` to stop instead. If every fit fails, that is always an
  error.

## Value

A data frame with one row per fold: `fit_time` and `score_time` in
seconds, and the scores.

## Examples

``` r
cross_validate(LogisticRegression$new(), iris[1:4], iris$Species,
               scoring = c("accuracy", "roc_auc_ovr"))
#>   fit_time score_time test_accuracy test_roc_auc_ovr
#> 1    0.005      0.001     0.9666667        0.9933333
#> 2    0.005      0.002     1.0000000        1.0000000
#> 3    0.005      0.001     0.9333333        0.9966667
#> 4    0.005      0.001     0.9666667        0.9933333
#> 5    0.005      0.001     1.0000000        1.0000000

rmse <- function(model, X, y) sqrt(mean_squared_error(y, model$predict(X)))
cross_validate(LinearRegression$new(), mtcars[c("wt", "hp")], mtcars$mpg,
               scoring = list(r2 = "r2", rmse = rmse),
               return_train_score = TRUE)
#>   fit_time score_time   test_r2 test_rmse  train_r2 train_rmse
#> 1    0.000      0.000 0.3156583  2.178591 0.8440210   2.590367
#> 2    0.001      0.000 0.8275795  1.305269 0.8248203   2.707953
#> 3    0.000      0.001 0.7761562  4.896799 0.8330038   1.710346
#> 4    0.000      0.000 0.6137460  2.933700 0.8487717   2.384304
#> 5    0.000      0.000 0.7577934  2.675811 0.8161023   2.573463
```
