# Orthogonal matching pursuit

Greedy sparse regression, following
`sklearn.linear_model.OrthogonalMatchingPursuit`. At each step the
feature most correlated with the residual joins the model and the
coefficients are refitted by least squares.

## Construction

`OrthogonalMatchingPursuit$new(n_nonzero_coefs = NULL, tol = NULL, fit_intercept = TRUE)`

With neither set, 10% of the features (at least one) are kept. `tol`
stops once the residual sum of squares is below it.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`coef_`, `intercept_`, `n_iter_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
OrthogonalMatchingPursuit$new(n_nonzero_coefs = 2)$fit(mtcars[-1], mtcars$mpg)$coef_
#>         cyl        disp          hp        drat          wt        qsec 
#>  0.00000000 -0.03034628 -0.02484008  0.00000000  0.00000000  0.00000000 
#>          vs          am        gear        carb 
#>  0.00000000  0.00000000  0.00000000  0.00000000 
```
