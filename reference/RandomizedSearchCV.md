# Tune parameters on random candidates

Draws `n_iter` candidates from a parameter space, scores them on the
same folds and refits the best one on all the data, following
`sklearn.model_selection.RandomizedSearchCV`. With several parameters it
covers a space with far fewer fits than
[GridSearchCV](https://rprodigest.github.io/sklearnR/reference/GridSearchCV.md).

## Construction

`RandomizedSearchCV$new(estimator, param_distributions, n_iter = 10, scoring = NULL, refit = TRUE, cv = 5, random_state = NULL, error_score = NA, return_train_score = FALSE, n_jobs = NULL)`

- `param_distributions`: a named list with, for each parameter, the
  candidate values or a distribution:
  [`loguniform()`](https://rprodigest.github.io/sklearnR/reference/loguniform.md),
  [`uniform()`](https://rprodigest.github.io/sklearnR/reference/loguniform.md)
  or
  [`randint()`](https://rprodigest.github.io/sklearnR/reference/loguniform.md).
  If every parameter has a list of values, no candidate is drawn twice.
  An unnamed list of such lists is allowed: one of them is picked for
  each candidate.

- `n_iter`: number of candidates.

- `random_state`: optional whole number that fixes the candidates. The
  same number draws the same candidates as scikit-learn.

- the rest: as in
  [GridSearchCV](https://rprodigest.github.io/sklearnR/reference/GridSearchCV.md).

## Methods and fitted attributes

As in
[GridSearchCV](https://rprodigest.github.io/sklearnR/reference/GridSearchCV.md).

## Examples

``` r
search <- RandomizedSearchCV$new(
  DecisionTreeClassifier$new(random_state = 0),
  list(max_depth = randint(1, 8), min_samples_leaf = c(1, 5, 10)),
  n_iter = 8, random_state = 0
)
search$fit(iris[, 1:4], iris$Species)
search$best_params_
#> $max_depth
#> [1] 7
#> 
#> $min_samples_leaf
#> [1] 1
#> 
```
