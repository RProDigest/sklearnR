# Huber regression

Linear regression that is robust to outliers, following
`sklearn.linear_model.HuberRegressor`. It minimises \$\$\sum_i
\left(\sigma + H\_\epsilon\left(\frac{y_i - x_i w - c}{\sigma}
\right)\sigma\right) + \alpha \|\|w\|\|^2\$\$ over the coefficients,
intercept and scale \\\sigma\\ with L-BFGS-B.

## Construction

`HuberRegressor$new(epsilon = 1.35, alpha = 1e-4, max_iter = 100, fit_intercept = TRUE, tol = 1e-5)`

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`coef_`, `intercept_`, `scale_`, `outliers_`, `n_iter_`,
`n_features_in_` and `feature_names_in_`.

## Examples

``` r
HuberRegressor$new()$fit(mtcars["wt"], mtcars$mpg)$coef_
#>        wt 
#> -5.190229 
```
