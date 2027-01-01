# Score a model by cross-validation

Fits a fresh clone of the estimator on each training fold and scores it
on the matching held-out fold, as
`sklearn.model_selection.cross_val_score()` does.

## Usage

``` r
cross_val_score(
  estimator,
  X,
  y,
  cv = 5,
  scoring = NULL,
  n_jobs = NULL,
  groups = NULL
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

- cv:

  Number of folds, or a splitter such as
  `KFold$new(5, shuffle = TRUE, random_state = 42)`.

- scoring:

  How to score. `NULL` uses the estimator's own `$score()`: accuracy for
  classifiers, R squared for regressors. Otherwise one of `"accuracy"`,
  `"balanced_accuracy"`, `"f1_macro"`, `"roc_auc"`, `"roc_auc_ovr"`,
  `"roc_auc_ovr_weighted"`, `"roc_auc_ovo"`, `"roc_auc_ovo_weighted"`,
  `"r2"`, `"neg_mean_squared_error"` and
  `"neg_root_mean_squared_error"`, or a function of `(estimator, X, y)`
  that returns one number, where larger is better. `"roc_auc"` is for
  two classes; the others are averages over more (see
  [`roc_auc_score()`](https://rprodigest.github.io/sklearnR/reference/roc_auc_score.md)).

- n_jobs:

  Number of processes for the fold fits, as in
  [GridSearchCV](https://rprodigest.github.io/sklearnR/reference/GridSearchCV.md):
  `NULL` or 1 fits here, `-1` uses every core.

- groups:

  Optional group of each row, for `cv = GroupKFold$new()`.

## Value

A numeric vector with one score per fold.

## Details

A whole-number `cv` uses unshuffled
[StratifiedKFold](https://rprodigest.github.io/sklearnR/reference/splitters.md)
for classifiers and unshuffled
[KFold](https://rprodigest.github.io/sklearnR/reference/splitters.md)
for regressors. If your rows are sorted, pass a splitter with
`shuffle = TRUE` instead.

## Examples

``` r
cross_val_score(LogisticRegression$new(), iris[, 1:4], iris$Species)
#> [1] 0.9666667 1.0000000 0.9333333 0.9666667 1.0000000

cv <- KFold$new(4, shuffle = TRUE, random_state = 7)
cross_val_score(LinearRegression$new(), mtcars[c("wt", "hp")], mtcars$mpg,
                cv = cv)
#> [1] 0.1471895 0.7708885 0.7289526 0.8457141
```
