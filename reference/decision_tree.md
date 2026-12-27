# Decision trees

Classification and regression trees grown as `sklearn.tree` grows them:
binary splits at midpoints between neighbouring values, rows with \\x
\le\\ threshold going left, impurity measured by Gini index, entropy or
squared error, and the same stopping rules. Features are examined in a
random order, so when two splits are exactly as good the one kept can
differ from scikit-learn's; otherwise the trees are the same.

## Details

`ExtraTreeClassifier` and `ExtraTreeRegressor` draw one random threshold
per feature instead of searching for the best, as in scikit-learn's
extremely randomised trees.

## Construction

`DecisionTreeClassifier$new(criterion = "gini", max_depth = NULL, min_samples_split = 2, min_samples_leaf = 1, max_features = NULL, random_state = NULL, min_impurity_decrease = 0)`

`DecisionTreeRegressor$new(criterion = "squared_error", ...)` with the
same remaining arguments. The extra trees take the same arguments, with
`max_features = "sqrt"` for the classifier and `1` for the regressor.

- `criterion`: `"gini"`, `"entropy"` or `"log_loss"` for classification;
  `"squared_error"` or `"friedman_mse"` for regression.

- `max_features`: features examined at each split; `NULL` for all, or as
  in
  [RandomForestClassifier](https://rprodigest.github.io/sklearnR/reference/random_forest.md).

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$apply(X)` (the leaf of
each row), `$get_depth()`, `$get_n_leaves()`, `$set_params(...)`,
`$clone()` and, for classifiers, `$predict_proba(X)`.

## Fitted attributes

`tree_` (the node table), `feature_importances_`, `n_leaves_`,
`max_depth_`, `n_features_in_`, `feature_names_in_` and, for
classifiers, `classes_`.

## Examples

``` r
tree <- DecisionTreeClassifier$new(max_depth = 2)$fit(iris[1:4], iris$Species)
tree$feature_importances_
#> Sepal.Length  Sepal.Width Petal.Length  Petal.Width 
#>     0.000000     0.000000     0.561991     0.438009 
tree$predict(iris[c(1, 51, 101), 1:4])
#> [1] "setosa"     "versicolor" "virginica" 
```
