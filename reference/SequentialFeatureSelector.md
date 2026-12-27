# Sequential feature selection

Greedy forward or backward selection by cross-validated score, following
`sklearn.feature_selection.SequentialFeatureSelector`. Forward selection
starts with no features and at each round adds the one whose addition
scores best; backward selection starts with all features and removes the
one whose removal scores best. Unlike
[RFE](https://rprodigest.github.io/sklearnR/reference/rfe.md), it needs
no coefficients or importances, only a model that can be scored, so it
is slower: each round fits one model per remaining feature and fold.

## Details

The same folds are used for every candidate. Of candidates with equal
mean scores, the first feature wins, as in scikit-learn.

## Construction

`SequentialFeatureSelector$new(estimator, n_features_to_select = "auto", tol = NULL, direction = "forward", scoring = NULL, cv = 5)`

- `estimator`: a classifier, regressor or
  [Pipeline](https://rprodigest.github.io/sklearnR/reference/Pipeline.md).
  It is not modified.

- `n_features_to_select`: `"auto"`, a whole number smaller than the
  number of features, or a fraction strictly between 0 and 1 of them
  (rounded down). `"auto"` selects half the features (rounded down) when
  `tol` is `NULL`; with `tol`, it goes on while the score improves by at
  least `tol`. A whole number 1 means one feature.

- `tol`: with `n_features_to_select = "auto"`, the smallest improvement
  of the mean score that is worth another feature. It must be positive
  for forward selection; in backward selection it may be negative, to
  remove features at a small cost in score.

- `direction`: `"forward"` or `"backward"`.

- `scoring`: as in
  [`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md).

- `cv`: number of folds (stratified for classifiers), or a splitter such
  as
  [KFold](https://rprodigest.github.io/sklearnR/reference/splitters.md).

## Methods

`$fit(X, y)`, `$transform(X)`, `$fit_transform(X, y)`,
`$get_support(indices = FALSE)`, `$get_feature_names_out()`,
`$inverse_transform(X)`, `$set_params(...)` and `$clone()`, as for
[VarianceThreshold](https://rprodigest.github.io/sklearnR/reference/VarianceThreshold.md).

## Fitted attributes

`n_features_to_select_`, `support_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
sfs <- SequentialFeatureSelector$new(LinearRegression$new(),
                                     n_features_to_select = 2, cv = 4)
sfs$fit(mtcars[-1], mtcars$mpg)$get_feature_names_out()
#> [1] "cyl" "wt" 
```
