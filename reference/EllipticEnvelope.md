# Outlier detection with a robust covariance

`sklearn.covariance.EllipticEnvelope`: fits a
[MinCovDet](https://rprodigest.github.io/sklearnR/reference/covariance.md)
estimate and flags the rows whose squared Mahalanobis distance is in the
largest `contamination` share of the training rows. `$predict()` gives 1
for inliers and -1 for outliers. With a whole-number `random_state` the
FastMCD subsets come from NumPy's `RandomState(random_state)` stream, as
in scikit-learn.

## Construction

`EllipticEnvelope$new(store_precision = TRUE, assume_centered = FALSE, support_fraction = NULL, contamination = 0.1, random_state = NULL)`

- `contamination`: expected share of outliers, in (0, 0.5\].

## Methods

`$fit(X)`, `$predict(X)`, `$fit_predict(X)`, `$decision_function(X)`
(negative squared Mahalanobis distance minus `offset_`, so outliers are
negative), `$score_samples(X)` (negative squared Mahalanobis distance),
`$score(X, y)` (accuracy of `$predict(X)` against labels 1 and -1),
`$mahalanobis(X)`, `$error_norm(...)`, `$get_precision()`,
`$set_params(...)` and `$clone()`.

## Fitted attributes

As for
[MinCovDet](https://rprodigest.github.io/sklearnR/reference/covariance.md),
plus `offset_`.

## Examples

``` r
X <- as.matrix(mtcars[c("mpg", "wt")])
env <- EllipticEnvelope$new(contamination = 0.1, random_state = 0)$fit(X)
rownames(X)[env$predict(X) == -1]
#> [1] "Lincoln Continental" "Chrysler Imperial"   "Fiat 128"           
#> [4] "Toyota Corolla"     
```
