# Tune parameters by successive halving

Scores every combination in a parameter grid on a few rows, keeps the
best third, gives those more rows, and so on, then refits the winner on
all the data. It follows `sklearn.model_selection.HalvingGridSearchCV`
and is meant for large grids and slow models: most candidates are
dropped while they are still cheap.

## Details

When candidates tie for the last place in the next round, the later ones
in the grid go on. In scikit-learn that depends on how NumPy sorts on
the computer at hand, so after a tie the two can follow different
candidates.

## Construction

`HalvingGridSearchCV$new(estimator, param_grid, factor = 3, resource = "n_samples", max_resources = "auto", min_resources = "exhaust", aggressive_elimination = FALSE, cv = 5, scoring = NULL, refit = TRUE, error_score = NA, return_train_score = TRUE, random_state = NULL, n_jobs = NULL)`

- `factor`: one candidate in `factor` goes on to the next round, with
  `factor` times the resources.

- `resource`: what grows from round to round: `"n_samples"`, or a
  parameter of the model with positive whole numbers, such as
  `"n_estimators"`.

- `max_resources`: the most that any candidate may use. `"auto"` is the
  number of rows, and is allowed only for `"n_samples"`.

- `min_resources`: what the first round uses: a number, `"smallest"`, or
  `"exhaust"`, which starts so that the last round uses as much as
  possible.

- `aggressive_elimination`: whether to repeat the first round until few
  enough candidates are left, when there are not enough resources for
  all rounds.

- `random_state`: optional whole number that fixes the rows used in each
  round.

- `cv`: as in
  [GridSearchCV](https://rprodigest.github.io/sklearnR/reference/GridSearchCV.md),
  but a splitter must give the same folds every time, so set its
  `random_state` if it shuffles.

- the rest: as in
  [GridSearchCV](https://rprodigest.github.io/sklearnR/reference/GridSearchCV.md).

## Methods

As in
[GridSearchCV](https://rprodigest.github.io/sklearnR/reference/GridSearchCV.md).

## Fitted attributes

As in
[GridSearchCV](https://rprodigest.github.io/sklearnR/reference/GridSearchCV.md),
where `cv_results_` and `best_index_` are about the last round, and:

- `all_cv_results_`: the results of every round, with the columns
  `iter`, counted from 0, and `n_resources`;

- `n_resources_`, `n_candidates_`: one value per round;

- `n_iterations_`, `n_required_iterations_`, `n_possible_iterations_`;

- `n_remaining_candidates_`, `min_resources_`, `max_resources_`.

## Examples

``` r
search <- HalvingGridSearchCV$new(
  DecisionTreeClassifier$new(random_state = 0),
  list(max_depth = 1:4, min_samples_leaf = c(1, 2, 5, 10)),
  random_state = 0
)
search$fit(iris[, 1:4], iris$Species)
search$n_candidates_
#> [1] 16  6
search$n_resources_
#> [1] 30 90
search$best_params_
#> $max_depth
#> [1] 2
#> 
#> $min_samples_leaf
#> [1] 1
#> 
```
