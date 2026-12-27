# Semi-supervised classification

Learn from partly labelled data, following `sklearn.semi_supervised`.
Mark unlabelled rows with `NA` (or, as in scikit-learn, -1 in a numeric
target).

## Details

- `LabelPropagation` spreads labels over an RBF or k-nearest-neighbour
  graph, clamping the known labels.

- `LabelSpreading` uses the normalised graph Laplacian and lets known
  labels change by `alpha`.

- `SelfTrainingClassifier` repeatedly fits a classifier and adopts its
  confident predictions (probability at least `threshold`) as labels.

## Construction

`LabelPropagation$new(kernel = "rbf", gamma = 20, n_neighbors = 7, max_iter = 1000, tol = 1e-3)`

`LabelSpreading$new(kernel = "rbf", gamma = 20, n_neighbors = 7, alpha = 0.2, max_iter = 30, tol = 1e-3)`

`SelfTrainingClassifier$new(estimator, threshold = 0.75, max_iter = 10)`

## Methods

`$fit(X, y)`, `$predict(X)`, `$predict_proba(X)`, `$score(X, y)`,
`$set_params(...)` and `$clone()`.

## Fitted attributes

`transduction_` (labels for the training rows), `label_distributions_`
(graph models), `n_iter_`, `estimator_` and `labeled_iter_`
(self-training), `classes_`, `n_features_in_` and `feature_names_in_`.

## Examples

``` r
y <- as.character(iris$Species)
y[-c(1, 51, 101)] <- NA
lp <- LabelSpreading$new()$fit(iris[1:4], y)
mean(lp$transduction_ == iris$Species)
#> [1] 0.8866667
```
