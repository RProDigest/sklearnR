# Select features by a model's importances

Fits a model and keeps the features whose importance reaches a
threshold, following `sklearn.feature_selection.SelectFromModel`.
Importances are the absolute coefficients of a linear model (for one row
of coefficients per class, the norm of each column with order
`norm_order`) or a tree model's `feature_importances_`.

## Details

This package's
[RandomForestClassifier](https://rprodigest.github.io/sklearnR/reference/random_forest.md)
and
[RandomForestRegressor](https://rprodigest.github.io/sklearnR/reference/random_forest.md)
have no `feature_importances_`; for them `importance_getter = "auto"`
uses the forest's total decrease in node impurity, scaled to sum to 1.
It ranks features like scikit-learn's mean decrease in impurity, but its
values come from the 'randomForest' package and are not scikit-learn's.

## Construction

`SelectFromModel$new(estimator, threshold = NULL, prefit = FALSE, norm_order = 1, max_features = NULL, importance_getter = "auto")`

- `estimator`: the model whose importances are used. It is cloned and
  fitted by `$fit()` unless `prefit = TRUE`.

- `threshold`: features with an importance below this are removed. A
  number, `"mean"`, `"median"` or a multiple such as `"1.25*mean"` or
  `"0.5*median"` of the importances. `NULL` means `1e-5` for
  L1-penalised models (the `Lasso` family, and `ElasticNet` with
  `l1_ratio = 1`) and `"mean"` otherwise.

- `prefit`: whether `estimator` is already fitted. `$fit(X)` then only
  records the selection, and `$transform()` works without it. The fitted
  model is used as it is, not copied: refitting it afterwards does not
  change a selection already made.

- `norm_order`: order of the norm across classes or outputs, a whole
  number other than 0, `Inf` or `-Inf`.

- `max_features`: keep at most this many of the most important features
  that reach the threshold. A whole number from 0, a function of `X`
  returning one, or `NULL` for no limit. Use `threshold = -Inf` to
  select by `max_features` alone.

- `importance_getter`: `"auto"`, the name of a fitted attribute (a path
  joined by dots, such as `"steps_.classify.coef_"` for a
  [Pipeline](https://rprodigest.github.io/sklearnR/reference/Pipeline.md)),
  or a function of the fitted estimator.

## Methods

`$fit(X, y)`, `$transform(X)`, `$fit_transform(X, y)`,
`$get_support(indices = FALSE)`, `$get_feature_names_out()`,
`$inverse_transform(X)`, `$set_params(...)` and `$clone()`, as for
[VarianceThreshold](https://rprodigest.github.io/sklearnR/reference/VarianceThreshold.md).
A new setting takes effect at the next fit. `$transform()` returns the
kept columns of `X`; a data frame stays a data frame.

## Fitted attributes

`estimator_`, `threshold_`, `max_features_` (when `max_features` is
set), `support_`, `n_features_in_` and `feature_names_in_`.

## Examples

``` r
X <- scale(mtcars[-1])
selector <- SelectFromModel$new(Lasso$new(alpha = 0.5))
selector$fit(X, mtcars$mpg)$get_feature_names_out()
#> [1] "cyl"  "hp"   "drat" "wt"   "am"   "carb"

tree <- DecisionTreeClassifier$new(random_state = 0)
SelectFromModel$new(tree, threshold = "median")$fit(iris[1:4], iris$Species)$
  get_support()
#> Sepal.Length  Sepal.Width Petal.Length  Petal.Width 
#>        FALSE        FALSE         TRUE         TRUE 
```
