# Mutual information between features and a target

Estimates how much knowing each feature tells about the target, in nats,
as `sklearn.feature_selection.mutual_info_classif()` and
`mutual_info_regression()` do. Zero means independence; unlike an F
test, the estimate also picks up non-linear dependence.

## Usage

``` r
mutual_info_regression(
  X,
  y,
  discrete_features = "auto",
  n_neighbors = 3,
  random_state = NULL
)

mutual_info_classif(
  X,
  y,
  discrete_features = "auto",
  n_neighbors = 3,
  random_state = NULL
)
```

## Arguments

- X:

  Numeric matrix or data frame of features.

- y:

  Target: classes for `mutual_info_classif()`, numbers for
  `mutual_info_regression()`.

- discrete_features:

  Which features are discrete: `"auto"` or `FALSE` (none), `TRUE` (all),
  a logical vector with one value per feature, the positions of the
  discrete features counted from 1, or their names.

- n_neighbors:

  Neighbours used by the continuous estimators. More neighbours lower
  the variance and raise the bias.

- random_state:

  Optional seed from 0 to 2^32 - 1 for the noise.

## Value

A vector of estimates named by feature.

## Details

Continuous variables use the k-nearest-neighbour estimators of Kraskov,
Stoegbauer and Grassberger (2004) and, between a continuous and a
discrete variable, of Ross (2014), on features scaled to unit variance.
Two discrete variables use the counts in their contingency table, as
`sklearn.metrics.mutual_info_score()` does. Negative estimates are set
to 0.

As in scikit-learn, a tiny amount of noise (about \\10^{-10}\\ of each
feature's scale) is added to continuous features, and to a continuous
target, to break ties between equal values, so results depend slightly
on `random_state`. A whole-number `random_state` draws the same noise as
NumPy's `RandomState` with that seed, so the estimates are those of
scikit-learn with the same `random_state`. With `NULL`, R's own random
stream is used, so [`set.seed()`](https://rdrr.io/r/base/Random.html)
applies.

The neighbour searches compare every pair of rows, so the time grows
with the square of the number of rows.

To use these as the `score_func` of a selector with other settings, wrap
them: `function(X, y) mutual_info_classif(X, y, random_state = 0)`.

## References

Kraskov, A., Stoegbauer, H. and Grassberger, P. (2004). Estimating
mutual information. *Physical Review E*, 69, 066138.

Ross, B. C. (2014). Mutual information between discrete and continuous
data sets. *PLoS ONE*, 9(2), e87357.

## Examples

``` r
mutual_info_classif(iris[1:4], iris$Species, random_state = 0)
#> Sepal.Length  Sepal.Width Petal.Length  Petal.Width 
#>    0.4738732    0.2860723    0.9895852    0.9749380 
mutual_info_regression(mtcars[c("wt", "hp", "cyl")], mtcars$mpg,
                       discrete_features = "cyl", random_state = 0)
#>        wt        hp       cyl 
#> 0.7928195 0.8025994 0.7732743 
```
