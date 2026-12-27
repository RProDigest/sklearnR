# Recursive feature elimination

`RFE` fits a model on all features, drops the least important ones, and
repeats on the rest until `n_features_to_select` remain, following
`sklearn.feature_selection.RFE`. Importances are the squared
coefficients of a linear model (summed over classes or outputs) or a
tree model's `feature_importances_`; see
[SelectFromModel](https://rprodigest.github.io/sklearnR/reference/SelectFromModel.md)
for random forests. Ties are broken as in scikit-learn: of equally
important features, the first goes first.

## Details

`RFECV` runs the elimination on each cross-validation training fold,
scores every subset size on the held-out fold, and then eliminates on
all the data down to the size with the best mean score, as
`sklearn.feature_selection.RFECV` does. The smaller size wins a tie.

Both also act as the model fitted on the kept features: when `estimator`
predicts, so do they, and either can end a
[Pipeline](https://rprodigest.github.io/sklearnR/reference/Pipeline.md).

## Construction

`RFE$new(estimator, n_features_to_select = NULL, step = 1, verbose = 0, importance_getter = "auto")`

`RFECV$new(estimator, step = 1, min_features_to_select = 1, cv = NULL, scoring = NULL, verbose = 0, importance_getter = "auto")`

- `estimator`: a model with coefficients or feature importances. It is
  not modified.

- `n_features_to_select`: how many to keep: a whole number, a fraction
  of the features strictly between 0 and 1, or `NULL` for half (rounded
  down). A whole number 1 means one feature; there is no fraction 1.0 as
  in scikit-learn.

- `step`: features removed at each round: a whole number, or a fraction
  strictly between 0 and 1 of the original number of features (rounded
  down, at least 1).

- `min_features_to_select`: the smallest subset `RFECV` considers.

- `cv`: number of folds (5 when `NULL`; stratified for classifiers), or
  a splitter such as
  [KFold](https://rprodigest.github.io/sklearnR/reference/splitters.md).

- `scoring`: as in
  [`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md):
  `NULL` for accuracy or R squared.

- `verbose`: print a line at each fit when above 0.

- `importance_getter`: as in
  [SelectFromModel](https://rprodigest.github.io/sklearnR/reference/SelectFromModel.md).

## Methods

`$fit(X, y)`, `$transform(X)`, `$fit_transform(X, y)`,
`$get_support(indices = FALSE)`, `$get_feature_names_out()`,
`$inverse_transform(X)`, `$set_params(...)` and `$clone()`, as for
[VarianceThreshold](https://rprodigest.github.io/sklearnR/reference/VarianceThreshold.md);
and `$predict(X)`, `$score(X, y)`, `$predict_proba(X)` and
`$decision_function(X)` with `estimator_`, where `estimator` has them.
`RFECV`'s `$score()` uses `scoring`.

## Fitted attributes

- `estimator_`: the model refitted on the kept features;

- `n_features_`, `support_` and `ranking_` (1 for kept features, 2 for
  the last removed, and so on);

- for `RFECV`, `cv_results_`: a list with scikit-learn's keys:
  `mean_test_score`, `std_test_score` (population standard deviation),
  `split0_test_score`, ... with one value per subset size, `n_features`
  (the sizes, smallest first), and `split0_ranking`, ...,
  `split0_support`, ... as matrices with one row per size and one column
  per feature;

- `n_features_in_`, `feature_names_in_` and, for classifiers,
  `classes_`.

## Examples

``` r
X <- scale(mtcars[-1])
rfe <- RFE$new(LinearRegression$new(), n_features_to_select = 3)
rfe$fit(X, mtcars$mpg)
rfe$ranking_
#>  cyl disp   hp drat   wt qsec   vs   am gear carb 
#>    7    3    2    5    1    1    8    1    4    6 
rfe$score(X, mtcars$mpg)
#> [1] 0.8496636

rfecv <- RFECV$new(LogisticRegression$new(), cv = 3)
rfecv$fit(iris[1:4], iris$Species)
rfecv$n_features_
#> [1] 4
rfecv$cv_results_$mean_test_score
#> [1] 0.9533333 0.9600000 0.9600000 0.9733333
```
