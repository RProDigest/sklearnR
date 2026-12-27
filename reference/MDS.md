# Multidimensional scaling by SMACOF

Metric and non-metric multidimensional scaling, following
`sklearn.manifold.MDS`: the stress between embedded distances and the
dissimilarities (metric) or their best increasing transformation
(non-metric, by isotonic regression) is minimised by the SMACOF
majorisation algorithm. The default start is
[ClassicalMDS](https://rprodigest.github.io/sklearnR/reference/ClassicalMDS.md),
which makes the result deterministic.

## Construction

`MDS$new(n_components = 2, metric_mds = TRUE, n_init = 1, init = "classical_mds", max_iter = 300, eps = 1e-6, random_state = NULL, metric = "euclidean", normalized_stress = "auto")`

- `metric_mds`: `TRUE` for metric scaling, `FALSE` for non-metric.

- `init`: `"classical_mds"` or `"random"` (uniform starting points; the
  best of `n_init` runs is kept). A start matrix can also be given to
  `$fit(X, init = )`, which then runs once.

- `random_state`: a whole number draws the same random starts as
  scikit-learn's NumPy generator; `NULL` uses R's generator, so
  [`set.seed()`](https://rdrr.io/r/base/Random.html) applies.

- `eps`: the run stops when the stress falls by less than `eps` times
  half the sum of squared embedded distances.

- `metric`: `"euclidean"`, `"manhattan"`, `"chebyshev"`, `"cosine"`,
  `"sqeuclidean"`, `"minkowski"` (power 2) or `"precomputed"` (X is a
  symmetric dissimilarity matrix).

- `normalized_stress`: `TRUE` reports Kruskal's stress-1, `FALSE` the
  raw stress; `"auto"` means `TRUE` for non-metric scaling only.

## Methods

`$fit(X, init = NULL)`, `$fit_transform(X, init = NULL)`,
`$set_params(...)` and `$clone()`.

## Fitted attributes

`embedding_`, `stress_`, `n_iter_` (iterations of the best run),
`dissimilarity_matrix_`, `n_features_in_` and `feature_names_in_`.

## Examples

``` r
mds <- MDS$new()$fit(scale(mtcars))
mds$stress_
#> [1] 95.349
nonmetric <- MDS$new(metric_mds = FALSE)$fit(scale(mtcars))
nonmetric$stress_
#> [1] 0.04233826
```
