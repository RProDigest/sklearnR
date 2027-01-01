# Tune parameters by cross-validated grid search

Scores every combination in a parameter grid on the same folds, then
refits the best one on all the data, following
`sklearn.model_selection.GridSearchCV`.

## Construction

`GridSearchCV$new(estimator, param_grid, scoring = NULL, refit = TRUE, cv = 5, error_score = NA, return_train_score = FALSE, n_jobs = NULL)`

- `estimator`: a classifier, regressor or
  [Pipeline](https://rprodigest.github.io/sklearnR/reference/Pipeline.md).
  It is not modified.

- `param_grid`: a named list of candidate values, for example
  `list(C = c(0.1, 1, 10))`. For a pipeline, join the step and the
  parameter with two underscores: `list(pca__n_components = 1:3)`. Use a
  list for candidates that are not single values, such as
  `list(NULL, 0.95)`. A step name on its own swaps whole steps. An
  unnamed list of grids searches each in turn.

- `scoring`: as in
  [`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md).

- `refit`: whether to refit the best candidate. Prediction needs it.

- `cv`: number of folds, or a splitter such as
  [KFold](https://rprodigest.github.io/sklearnR/reference/splitters.md).

- `error_score`: score given, with a warning, to a fold where fitting
  fails. Use `"raise"` to stop instead.

- `return_train_score`: whether to record scores on the training folds
  too.

- `n_jobs`: number of processes for the candidate and fold fits; `NULL`
  or 1 fits in this process and `-1` uses every core. Processes are
  forked with
  [`parallel::mclapply()`](https://rdrr.io/r/parallel/mclapply.html), so
  on Windows the fits stay in one process. Seeded estimators give the
  same results whatever `n_jobs` is.

## Methods

`$fit(X, y, groups = NULL)` (`groups` is for a
[GroupKFold](https://rprodigest.github.io/sklearnR/reference/splitters.md)
`cv`), then `$predict(X)`, `$score(X, y)` and, when the model has them,
`$predict_proba(X)`, `$predict_log_proba(X)`, `$decision_function(X)`,
`$score_samples(X)`, `$transform(X)` and `$inverse_transform(X)` with
the refitted model, and `$clone()`. A grid search can itself be passed
to
[`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md)
for nested cross-validation.

## Fitted attributes

- `best_params_`, `best_score_`, `best_estimator_`;

- `best_index_`: row of the winner in `cv_results_`, counted from 1. The
  first candidate wins ties;

- `cv_results_`: a data frame with one row per candidate and
  scikit-learn's column names. Folds are numbered from `split0`, and
  `std_test_score` is the population standard deviation. Timings are not
  recorded;

- `n_splits_` and, for classifiers, `classes_`.

## Examples

``` r
model <- Pipeline$new(list(
  scale = StandardScaler$new(),
  classify = LogisticRegression$new()
))
search <- GridSearchCV$new(model, list(classify__C = c(0.01, 1, 100)))
search$fit(iris[, 1:4], iris$Species)
search$best_params_
#> $classify__C
#> [1] 100
#> 
search$cv_results_[c("param_classify__C", "mean_test_score",
                     "rank_test_score")]
#>   param_classify__C mean_test_score rank_test_score
#> 1             1e-02       0.8600000               3
#> 2             1e+00       0.9600000               2
#> 3             1e+02       0.9733333               1
```
