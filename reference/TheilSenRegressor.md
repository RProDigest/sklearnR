# Theil-Sen regression

Robust linear regression by the spatial median of least-squares fits to
subsets of `n_subsamples` rows, following
`sklearn.linear_model.TheilSenRegressor`. When the number of subsets,
`choose(n, n_subsamples)`, is at most `max_subpopulation`, every subset
is used and the result is deterministic and the same as scikit-learn's.
Otherwise `max_subpopulation` random subsets are drawn with R's
generator under `random_state`.

## Construction

`TheilSenRegressor$new(fit_intercept = TRUE, max_subpopulation = 1e4, n_subsamples = NULL, max_iter = 300, tol = 1e-3, random_state = NULL)`

- `n_subsamples`: rows per subset; `NULL` means the number of features
  (plus one with an intercept), the most robust choice.

- `max_iter`, `tol`: limits for the spatial median (Weiszfeld)
  iterations.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`coef_`, `intercept_`, `breakdown_` (the share of outliers the fit can
tolerate), `n_iter_`, `n_subpopulation_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
m <- TheilSenRegressor$new()$fit(mtcars["wt"], mtcars$mpg)
c(m$intercept_, m$coef_, m$breakdown_)
#>                    wt            
#> 37.8428841 -5.6978722  0.2837403 
```
