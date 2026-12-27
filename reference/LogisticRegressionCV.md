# Logistic regression with built-in cross-validation

Chooses the penalty of
[LogisticRegression](https://rprodigest.github.io/sklearnR/reference/LogisticRegression.md)
by stratified cross-validation, following
`sklearn.linear_model.LogisticRegressionCV` (scikit-learn 1.10, where
the penalty is set by `alphas`, with `alpha = 1 / C`). Each alpha is
fitted on every training fold and scored on the held-out fold; the alpha
with the best total score over the folds (the first, on ties) is
refitted on all the rows. With `refit = FALSE` the coefficients are
instead the average of each fold's best model, and `alpha_` the average
of their alphas.

## Details

The penalty is L2 only; `l1_ratios` other than 0 (L1 and elastic net)
raise an error. Models are fitted by the package's Newton solver to the
gradient tolerance `tol`, so they match scikit-learn's at the optimum;
compare with a small `tol` in Python too. Class and sample weights are
not supported.

## Construction

`LogisticRegressionCV$new(alphas = 10, Cs = NULL, l1_ratios = 0, fit_intercept = TRUE, cv = NULL, scoring = NULL, tol = 1e-8, max_iter = 100, refit = TRUE)`

- `alphas`: a whole number for that many values from \\10^4\\ down to
  \\10^{-4}\\ on a log scale (scikit-learn's grid), or the penalties to
  try, in that order.

- `Cs`: scikit-learn's older, deprecated way to give the grid, as
  inverse penalties: a whole number for that many values from
  \\10^{-4}\\ up to \\10^4\\, or the values. Set either `alphas` or
  `Cs`, not both.

- `cv`: `NULL` for five unshuffled stratified folds
  ([StratifiedKFold](https://rprodigest.github.io/sklearnR/reference/splitters.md)),
  a number of folds or a splitter.

- `scoring`: `NULL` or `"accuracy"` for accuracy (scikit-learn 1.10's
  default), `"neg_log_loss"`, or any scoring that
  [`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md)
  accepts.

## Methods

`$fit(X, y)`, `$predict(X)`, `$predict_proba(X)`,
`$decision_function(X)`, `$score(X, y)` (accuracy), `$set_params(...)`
and `$clone()`.

## Fitted attributes

`alpha_`, `C_` (its inverse), `alphas_`, `Cs_`, `l1_ratio_`,
`l1_ratios_`, `scores_` (folds by alphas), `coefs_paths_` (an array of
folds by alphas by coefficient rows by coefficients, the intercept
last), `n_iter_` (Newton steps, folds by alphas), `coef_`, `intercept_`,
`classes_`, `n_features_in_` and `feature_names_in_`.

## Examples

``` r
m <- LogisticRegressionCV$new(alphas = 5, cv = 3)$fit(iris[51:150, 1:4],
                                                      iris$Species[51:150])
m$alpha_
#> [1] 1
m$scores_
#>           [,1]      [,2]      [,3]      [,4]      [,5]
#> [1,] 0.8823529 0.8823529 0.9705882 1.0000000 1.0000000
#> [2,] 0.4848485 0.8484848 0.9090909 0.8787879 0.8787879
#> [3,] 0.4848485 0.8484848 0.9696970 0.9696970 0.9393939
```
