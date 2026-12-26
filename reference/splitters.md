# Cross-validation splitters

`KFold` cuts the rows into consecutive folds. `StratifiedKFold` also
keeps the class proportions of `y` in every fold. Folds are identical to
those of the same classes in `sklearn.model_selection`, including
shuffled folds for a given `random_state`.

## Construction

`KFold$new(n_splits = 5, shuffle = FALSE, random_state = NULL)`

`StratifiedKFold$new(n_splits = 5, shuffle = FALSE, random_state = NULL)`

- `n_splits`: number of folds, at least 2.

- `shuffle`: whether to shuffle before splitting. Shuffle when rows are
  sorted; do not when they are ordered in time.

- `random_state`: optional seed, only allowed with `shuffle = TRUE`.

## Methods

`$split(X, y)` returns a list with one element per fold, each a list of
`train` and `test` row numbers. `KFold` ignores `y`.

## Examples

``` r
folds <- KFold$new(n_splits = 3)$split(mtcars)
folds[[1]]$test
#>  [1]  1  2  3  4  5  6  7  8  9 10 11

cv <- StratifiedKFold$new(5, shuffle = TRUE, random_state = 42)
cross_val_score(LogisticRegression$new(), iris[, 1:4], iris$Species, cv = cv)
#> [1] 1.0000000 0.9666667 0.9333333 1.0000000 0.9333333
```
