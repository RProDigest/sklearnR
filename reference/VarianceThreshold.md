# Remove low-variance features

Drops every feature whose variance is not above `threshold`, following
`sklearn.feature_selection.VarianceThreshold`. It looks only at the
features, never at the target, so it suits unsupervised work too.
Missing values (`NA` or `NaN`) are allowed and left out of each
variance.

## Details

Variances are population variances (divisor `n`). With the default
`threshold = 0`, a feature's variance is replaced by its range when that
is smaller, so that constant features are removed even when rounding
leaves a tiny positive variance, as in scikit-learn.

## Construction

`VarianceThreshold$new(threshold = 0)`

- `threshold`: features with a variance at or below this are removed.
  Fitting stops with an error when no feature is above it.

## Methods

`$fit(X)`, `$transform(X)`, `$fit_transform(X)`,
`$get_support(indices = FALSE)`, `$get_feature_names_out()`,
`$inverse_transform(X)`, `$set_params(...)` and `$clone()`.

`$transform()` returns the kept columns of `X` as a matrix with their
names. `$get_support()` returns a logical vector named by feature, or
with `indices = TRUE` the positions of the kept features counted from 1.
A feature matrix without column names gets scikit-learn's names `x0`,
`x1`, ... in `$get_feature_names_out()`. `$inverse_transform()` puts the
kept columns back in place and fills the removed ones with 0.

## Fitted attributes

`variances_`, `support_` (the logical mask behind `$get_support()`),
`n_features_in_` and `feature_names_in_`.

## Examples

``` r
X <- cbind(mtcars[c("mpg", "wt")], constant = 1)
selector <- VarianceThreshold$new()
head(selector$fit_transform(X), 3)
#>                mpg    wt
#> Mazda RX4     21.0 2.620
#> Mazda RX4 Wag 21.0 2.875
#> Datsun 710    22.8 2.320
selector$variances_
#>        mpg         wt   constant 
#> 23.5000000  0.9274609  0.0000000 

# missing values are left out of each variance
selector <- VarianceThreshold$new(threshold = 100)
selector$fit(airquality)$get_feature_names_out()
#> [1] "Ozone"   "Solar.R"
```
