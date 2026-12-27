# Automatic relevance determination regression

Bayesian linear regression with one prior precision per coefficient,
following `sklearn.linear_model.ARDRegression` update for update.
Coefficients whose precision exceeds `threshold_lambda` are pruned to
zero.

## Construction

`ARDRegression$new(max_iter = 300, tol = 1e-3, alpha_1 = 1e-6, alpha_2 = 1e-6, lambda_1 = 1e-6, lambda_2 = 1e-6, compute_score = FALSE, threshold_lambda = 1e4, fit_intercept = TRUE)`

## Methods

`$fit(X, y)`, `$predict(X)`, `$predict_std(X)` (the standard deviation
of the predictive distribution, scikit-learn's `return_std = True`),
`$score(X, y)`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`coef_`, `intercept_`, `alpha_` (noise precision), `lambda_` (weight
precisions), `sigma_` (posterior covariance of the kept coefficients),
`scores_` (log marginal likelihood per iteration, when
`compute_score = TRUE`), `n_iter_`, `X_offset_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
m <- ARDRegression$new()$fit(mtcars[-1], mtcars$mpg)
m$coef_
#>           cyl          disp            hp          drat            wt 
#> -0.9448433524  0.0000000000 -0.0156443688  0.0013910084 -3.1886507183 
#>          qsec            vs            am          gear          carb 
#>  0.0022312710  0.0006966261  0.0550917108  0.0004296390 -0.0036096686 
```
