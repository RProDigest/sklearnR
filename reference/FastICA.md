# Independent component analysis

FastICA, following `sklearn.decomposition.FastICA`: the data are centred
and whitened, then the unmixing matrix is found by the parallel
(symmetric) or the deflation fixed-point algorithm with the `"logcosh"`,
`"exp"` or `"cube"` contrast function.

## Details

Given `w_init` the fit is deterministic and matches scikit-learn.
Without it the starting matrix is drawn from R's generator, so the
components agree with scikit-learn's only up to the usual sign and order
ambiguity of ICA.

## Construction

`FastICA$new(n_components = NULL, algorithm = "parallel", whiten = "unit-variance", fun = "logcosh", fun_args = NULL, max_iter = 200, tol = 1e-4, w_init = NULL, whiten_solver = "svd", random_state = NULL)`

- `whiten`: `"unit-variance"` (sources scaled to unit variance),
  `"arbitrary-variance"` or `FALSE` (data already white; `n_components`
  is then ignored).

- `fun`: `"logcosh"`, `"exp"`, `"cube"` or a function `f(x, ...)` of a
  matrix with one row per component, returning a list of the contrast's
  derivative (same shape) and the row means of its second derivative;
  `fun_args` is a list of further arguments (`alpha` for `"logcosh"`,
  from 1 to 2).

- `w_init`: starting unmixing matrix, `n_components` square.

- `whiten_solver`: `"svd"` or `"eigh"`.

## Methods

`$fit(X)`, `$transform(X)` (the sources), `$fit_transform(X)`,
`$inverse_transform(X)`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`components_` (unmixing matrix), `mixing_`, `mean_` and `whitening_`
(when whitening), `n_iter_`, `n_features_in_` and `feature_names_in_`.

## Examples

``` r
time <- seq(0, 8, length.out = 400)
S <- cbind(sin(2 * time), sign(sin(3 * time)))
X <- S %*% matrix(c(1, 0.5, 1, 2), 2)
ica <- FastICA$new(n_components = 2, random_state = 0)
cor(ica$fit_transform(X), S)
#>            [,1]        [,2]
#> IC1  0.99835367  0.03102122
#> IC2 -0.05735801 -0.99951873
```
