# Standardise features

Centres each column and divides by its population standard deviation
(the divisor is `n`, not `n - 1`), as
`sklearn.preprocessing.StandardScaler` does. Constant columns are
centred and left unscaled.

## Construction

`StandardScaler$new()`

## Methods

`$fit(X)`, `$transform(X)`, `$fit_transform(X)`, `$inverse_transform(X)`
(back to the original units), `$partial_fit(X)` (add a batch of rows to
what was learnt so far), `$get_feature_names_out()`, `$set_params(...)`
and `$clone()`, which returns an unfitted copy.

## Fitted attributes

`mean_`, `var_`, `scale_`, `n_samples_seen_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
scaler <- StandardScaler$new()
z <- scaler$fit_transform(iris[, 1:4])
colMeans(z)
#>  Sepal.Length   Sepal.Width  Petal.Length   Petal.Width 
#> -4.283148e-16  2.152907e-16 -2.331468e-17 -1.792548e-17 
scaler$scale_
#> Sepal.Length  Sepal.Width Petal.Length  Petal.Width 
#>    0.8253013    0.4344110    1.7594041    0.7596926 
```
