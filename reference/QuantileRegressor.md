# Quantile regression

Linear regression of a conditional quantile with an L1 penalty,
following `sklearn.linear_model.QuantileRegressor`. It minimises
\$\$\frac{1}{n}\sum_i \rho_q(y_i - x_i w - c) + \alpha\|\|w\|\|\_1,\$\$
where \\\rho_q\\ is the pinball loss, by solving scikit-learn's linear
programme exactly with a dense revised simplex method written in R.
Where the optimum is unique this is the solution scikit-learn's HiGHS
solver finds; where several coefficient vectors share the optimal loss
the two solvers may return different ones.

## Construction

`QuantileRegressor$new(quantile = 0.5, alpha = 1, fit_intercept = TRUE, solver = "highs", solver_options = NULL)`

- `solver`: `"highs"`, `"highs-ds"` or `"highs-ipm"` are accepted for
  compatibility; all three use the simplex method here.

- `solver_options`: a list that may hold `maxiter`, the pivot limit.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`coef_`, `intercept_`, `n_iter_` (simplex pivots, which differ from
HiGHS's iteration count), `n_features_in_` and `feature_names_in_`.

## Examples

``` r
m <- QuantileRegressor$new(quantile = 0.9, alpha = 0)
m$fit(mtcars["wt"], mtcars$mpg)$coef_
#>        wt 
#> -6.266786 
```
