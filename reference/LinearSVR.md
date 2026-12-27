# Linear support vector regression

`LinearSVR` follows `sklearn.svm.LinearSVR`, which is solved by
'liblinear'. It minimises \$\$\frac{1}{2}\|\|w\|\|^2 + C \sum_i L(y_i -
x_i w - b)\$\$ where \\L\\ is the epsilon-insensitive loss \\\max(0,
\|r\| - \epsilon)\\ or its square. As in 'liblinear', the intercept is
treated as the weight of an extra feature of value `intercept_scaling`,
so it is penalised too.

## Details

The optimum is unique, so it is found here directly: dual coordinate
descent identifies the free and bounded dual variables, and the free
ones are then solved exactly. `coef_` and `intercept_` agree with
scikit-learn's when both are solved to a tight tolerance; `n_iter_`
counts this solver's passes, not 'liblinear”s. `dual` is checked as
scikit-learn checks it (the epsilon-insensitive loss needs the dual) but
does not change the answer. `random_state` is accepted for
compatibility; this solver does not draw random numbers.

## Construction

`LinearSVR$new(epsilon = 0, tol = 1e-4, C = 1, loss = "epsilon_insensitive", fit_intercept = TRUE, intercept_scaling = 1, dual = "auto", random_state = NULL, max_iter = 1000)`

`loss` is `"epsilon_insensitive"` or `"squared_epsilon_insensitive"`.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`coef_`, `intercept_`, `n_iter_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
m <- LinearSVR$new(C = 0.5, epsilon = 0.5)$fit(scale(mtcars[-1]), mtcars$mpg)
m$coef_
#>         cyl        disp          hp        drat          wt        qsec 
#> -0.40611599 -0.77901444 -0.34033542  0.49886431 -0.83133584 -0.02939159 
#>          vs          am        gear        carb 
#>  0.34735064  0.32578809  0.37287746 -0.29419941 
```
