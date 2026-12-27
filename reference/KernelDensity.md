# Kernel density estimation

`sklearn.neighbors.KernelDensity`: the density at a point is the mean of
a kernel of width `bandwidth` centred on each training row. Densities
are computed exactly (scikit-learn's result with `atol = rtol = 0`) by
brute force, and returned as logs.

## Details

`bandwidth = "scott"` and `"silverman"` use scikit-learn's rules,
`n^(-1 / (d + 4))` and `(n * (d + 2) / 4)^(-1 / (d + 4))`, which do not
scale by the spread of the data. `$sample()` draws from the fitted
density for the `"gaussian"` and `"tophat"` kernels; with a whole-number
`random_state` it draws from NumPy's `RandomState(random_state)` stream
and returns scikit-learn's sample. Sample weights are not provided.

The `"cosine"` kernel's normalising constant follows scikit-learn's
series, which is not positive in every dimension: with 4 features
scikit-learn 1.10.0 returns `NaN` log densities, and so does this
version.

## Construction

`KernelDensity$new(bandwidth = 1, algorithm = "auto", kernel = "gaussian", metric = "euclidean", atol = 0, rtol = 0, breadth_first = TRUE, leaf_size = 40, metric_params = NULL)`

- `kernel`: `"gaussian"`, `"tophat"`, `"epanechnikov"`, `"exponential"`,
  `"linear"` or `"cosine"`.

- `metric`: `"euclidean"`, `"manhattan"` or `"chebyshev"` (the kernel's
  normalisation is the Euclidean one, as in scikit-learn).

- `atol` and `rtol` are accepted; the exact density meets any tolerance.
  `algorithm`, `breadth_first` and `leaf_size` do not change the result.

## Methods

`$fit(X)`, `$score_samples(X)` (log density of each row), `$score(X)`
(their sum), `$sample(n_samples = 1, random_state = NULL)`,
`$set_params(...)` and `$clone()`.

## Fitted attributes

`bandwidth_`, `fit_X_` (the training rows), `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
kde <- KernelDensity$new(bandwidth = 0.5)$fit(iris[1:4])
kde$score_samples(iris[c(1, 51, 101), 1:4])
#> [1] -2.494244 -3.507361 -3.751728
kde$sample(3, random_state = 0)
#>      Sepal.Length Sepal.Width Petal.Length Petal.Width
#> [1,]     4.665836    3.366773     3.478638    2.184962
#> [2,]     7.933059    2.647062     7.572600    2.340406
#> [3,]     5.742156    2.889570     4.309209    1.905102
```
