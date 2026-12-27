# Lasso and elastic net

Linear regression with L1, or mixed L1 and L2, penalties fitted by
cyclic coordinate descent, following `sklearn.linear_model.Lasso` and
`ElasticNet`. The objective is \$\$\frac{1}{2n}\|\|y - Xw\|\|^2 +
\alpha\rho\|\|w\|\|\_1 + \frac{\alpha(1-\rho)}{2}\|\|w\|\|^2\$\$ with
\\\rho\\ = `l1_ratio`. Fitting stops when the duality gap falls below
`tol` times \\\|\|y\|\|^2 / n\\, as in scikit-learn.

## Construction

`Lasso$new(alpha = 1, fit_intercept = TRUE, max_iter = 1000, tol = 1e-4)`

`ElasticNet$new(alpha = 1, l1_ratio = 0.5, fit_intercept = TRUE, max_iter = 1000, tol = 1e-4)`

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`coef_`, `intercept_`, `n_iter_`, `dual_gap_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
Lasso$new(alpha = 0.5)$fit(mtcars[-1], mtcars$mpg)$coef_
#>         cyl        disp          hp        drat          wt        qsec 
#> -0.13288153 -0.02288816 -0.01944714  0.00000000 -0.99522285  0.00000000 
#>          vs          am        gear        carb 
#>  0.00000000  0.00000000  0.00000000 -0.20999741 
```
