# Cross-validation splitters

`KFold` cuts the rows into consecutive folds. `StratifiedKFold` also
keeps the class proportions of `y` in every fold. `GroupKFold` keeps
rows of the same group, such as a site or a patient, in the same fold,
with folds of similar size. `TimeSeriesSplit` always trains on earlier
rows than it tests on. Folds are identical to those of the same classes
in `sklearn.model_selection`, including shuffled folds for a given
`random_state`.

## Construction

`KFold$new(n_splits = 5, shuffle = FALSE, random_state = NULL)`

`StratifiedKFold$new(n_splits = 5, shuffle = FALSE, random_state = NULL)`

`GroupKFold$new(n_splits = 5, shuffle = FALSE, random_state = NULL)`

`TimeSeriesSplit$new(n_splits = 5, max_train_size = NULL, test_size = NULL, gap = 0)`

- `n_splits`: number of folds, at least 2.

- `shuffle`: whether to shuffle before splitting. Shuffle when rows are
  sorted; do not when they are ordered in time.

- `random_state`: optional seed, only allowed with `shuffle = TRUE`.

- `max_train_size`: most rows in a training set; the latest are kept.

- `test_size`: rows in each test set. The default is
  `n %/% (n_splits + 1)`.

- `gap`: rows left out between a training set and its test set.

## Methods

`$split(X, y = NULL, groups = NULL)` returns a list with one element per
fold, each a list of `train` and `test` row numbers. `groups` gives the
group of each row; only `GroupKFold` uses it. Rows must be in time order
for `TimeSeriesSplit`.

## Examples

``` r
folds <- KFold$new(n_splits = 3)$split(mtcars)
folds[[1]]$test
#>  [1]  1  2  3  4  5  6  7  8  9 10 11

cv <- StratifiedKFold$new(5, shuffle = TRUE, random_state = 42)
cross_val_score(LogisticRegression$new(), iris[, 1:4], iris$Species, cv = cv)
#> [1] 1.0000000 0.9666667 0.9333333 1.0000000 0.9333333

# whole plants are held out, not single measurements of a plant
cross_val_score(LinearRegression$new(), CO2["conc"], CO2$uptake,
                cv = GroupKFold$new(4), groups = CO2$Plant)
#> [1] 0.1907484 0.1277468 0.1668479 0.2094398

TimeSeriesSplit$new(3)$split(matrix(1:8))[[1]]
#> $train
#> [1] 1 2
#> 
#> $test
#> [1] 3 4
#> 
```
