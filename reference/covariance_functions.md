# Covariance of the columns of a matrix

Maximum likelihood covariance estimates and their shrunk versions, as
the functions of `sklearn.covariance` compute them.

## Usage

``` r
empirical_covariance(X, assume_centered = FALSE)

shrunk_covariance(emp_cov, shrinkage = 0.1)

ledoit_wolf(X, assume_centered = FALSE, block_size = 1000)

oas(X, assume_centered = FALSE)
```

## Arguments

- X:

  Numeric features, one row per observation.

- assume_centered:

  If `TRUE`, the data are not centred first.

- emp_cov:

  A covariance matrix.

- shrinkage:

  Coefficient in \[0, 1\].

- block_size:

  Accepted for compatibility; the estimate is computed in one block.

## Value

`empirical_covariance()` and `shrunk_covariance()` return a matrix;
`ledoit_wolf()` and `oas()` return a list of `shrunk_cov` and
`shrinkage`, the two values scikit-learn returns.

## Details

- `empirical_covariance()` divides by the number of rows, not by one
  less.

- `shrunk_covariance()` moves a covariance matrix towards a multiple of
  the identity: `(1 - shrinkage) * cov + shrinkage * mu * I`, where `mu`
  is the mean of its diagonal.

- `ledoit_wolf()` and `oas()` choose that shrinkage from the data, by
  the Ledoit-Wolf formula and the oracle approximating shrinkage
  formula.

## See also

[covariance](https://rprodigest.github.io/sklearnR/reference/covariance.md)
for the estimator versions.

## Examples

``` r
empirical_covariance(iris[1:4])
#>              Sepal.Length Sepal.Width Petal.Length Petal.Width
#> Sepal.Length   0.68112222 -0.04215111    1.2658200   0.5128289
#> Sepal.Width   -0.04215111  0.18871289   -0.3274587  -0.1208284
#> Petal.Length   1.26582000 -0.32745867    3.0955027   1.2869720
#> Petal.Width    0.51282889 -0.12082844    1.2869720   0.5771329
shrunk_covariance(empirical_covariance(iris[1:4]), 0.2)
#>              Sepal.Length Sepal.Width Petal.Length Petal.Width
#> Sepal.Length   0.77202131 -0.03372089    1.0126560  0.41026311
#> Sepal.Width   -0.03372089  0.37809384   -0.2619669 -0.09666276
#> Petal.Length   1.01265600 -0.26196693    2.7035257  1.02957760
#> Petal.Width    0.41026311 -0.09666276    1.0295776  0.68882984
ledoit_wolf(iris[1:4])$shrinkage
#> [1] 0.007578801
oas(iris[1:4])$shrinkage
#> [1] 0.02023665
```
