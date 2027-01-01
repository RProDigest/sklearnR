# Principal component analysis

Exact PCA by singular value decomposition, following
`sklearn.decomposition.PCA`. Each component is signed so that its
loading of largest absolute value is positive, which is scikit-learn's
convention.

## Construction

`PCA$new(n_components = NULL)`

`n_components` is one of

- `NULL`: keep every component;

- a whole number: keep that many;

- a number strictly between 0 and 1: keep the fewest components whose
  cumulative explained variance ratio exceeds it.

## Methods

`$fit(X)`, `$transform(X)`, `$fit_transform(X)`, `$inverse_transform(X)`
(from components back to the features), `$get_feature_names_out()`,
`$set_params(...)` and `$clone()`. As a probabilistic model it also has
`$score_samples(X)` (the log-likelihood of each row), `$score(X)` (their
mean), `$get_covariance()` and `$get_precision()`.

## Fitted attributes

`components_` (one row per component), `explained_variance_`,
`explained_variance_ratio_`, `singular_values_`, `mean_`,
`n_components_`, `noise_variance_`, `n_samples_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
pca <- PCA$new(n_components = 0.95)$fit(iris[, 1:4])
pca$n_components_
#> [1] 2
pca$explained_variance_ratio_
#> [1] 0.92461872 0.05306648
head(pca$transform(iris[, 1:4]))
#>            PC1        PC2
#> [1,] -2.684126  0.3193972
#> [2,] -2.714142 -0.1770012
#> [3,] -2.888991 -0.1449494
#> [4,] -2.745343 -0.3182990
#> [5,] -2.728717  0.3267545
#> [6,] -2.280860  0.7413304
```
