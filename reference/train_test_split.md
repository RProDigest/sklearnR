# Split data into training and test sets

Shuffles the rows and holds some out. With the same `random_state` and
`test_size`, the rows and their order are identical to
`sklearn.model_selection.train_test_split()` in Python.

## Usage

``` r
train_test_split(X, y, test_size = 0.25, random_state = NULL)
```

## Arguments

- X:

  Matrix or data frame of features. Missing values and text columns are
  allowed as long as the estimator, or the first steps of a pipeline,
  handle them.

- y:

  Target vector with one value per row.

- test_size:

  A fraction between 0 and 1, rounded up to whole rows, or a whole
  number of rows from 1 up.

- random_state:

  Optional seed from 0 to 2^32 - 1. When `NULL`, R's own random stream
  is used, so [`set.seed()`](https://rdrr.io/r/base/Random.html)
  applies.

## Value

A list with `X_train`, `X_test`, `y_train` and `y_test`. Data frames
stay data frames.

## Examples

``` r
d <- train_test_split(iris[, 1:4], iris$Species, test_size = 0.2,
                      random_state = 42)
dim(d$X_test)
#> [1] 30  4
```
