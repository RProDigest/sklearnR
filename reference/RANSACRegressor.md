# RANSAC regression

Random sample consensus, following
`sklearn.linear_model.RANSACRegressor`: fit the base estimator to random
minimal subsets, count the rows whose loss is within
`residual_threshold`, keep the subset with most inliers (ties broken by
the score on the inliers), and refit on its inliers. Subsets are drawn
with R's generator, so they differ from scikit-learn's draws; on data
with a clear consensus both find the same inliers.

## Construction

`RANSACRegressor$new(estimator = NULL, min_samples = NULL, residual_threshold = NULL, is_data_valid = NULL, is_model_valid = NULL, max_trials = 100, max_skips = Inf, stop_n_inliers = Inf, stop_score = Inf, stop_probability = 0.99, loss = "absolute_error", random_state = NULL)`

- `estimator`: an unfitted regressor; `NULL` means
  [LinearRegression](https://rprodigest.github.io/sklearnR/reference/LinearRegression.md).

- `min_samples`: rows per subset. `NULL` means one more than the number
  of features (only for `LinearRegression`); a value in (0, 1) is a
  share of the rows.

- `residual_threshold`: `NULL` uses the median absolute deviation of
  `y`.

- `is_data_valid`, `is_model_valid`: optional functions of `(X, y)` and
  `(model, X, y)` returning `TRUE` or `FALSE`.

- `loss`: `"absolute_error"`, `"squared_error"` or a function of
  `(y_true, y_pred)` returning one loss per row.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`estimator_` (the model refitted on the inliers), `inlier_mask_`,
`n_trials_`, `n_skips_no_inliers_`, `n_skips_invalid_data_`,
`n_skips_invalid_model_`, `n_features_in_` and `feature_names_in_`.

## Examples

``` r
y <- mtcars$mpg
y[1:3] <- 60
m <- RANSACRegressor$new(residual_threshold = 8, random_state = 1)
m$fit(mtcars["wt"], y)
which(!m$inlier_mask_)
#> [1] 1 2 3
```
