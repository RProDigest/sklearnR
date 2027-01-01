# Methods beyond fit, predict and transform

Estimators have the same methods as in scikit-learn. These go beyond the
ones on each estimator's own page. Call them with `$`, and use
`is.function(model$method)` to ask whether a model has one.

## Probabilities and scores

- `$predict_log_proba(X)`: logarithms of `$predict_proba(X)`, for most
  classifiers. Discriminant analysis, naive Bayes and `NearestCentroid`
  work them out directly, so very unlikely classes do not become `-Inf`.

- `$predict_joint_log_proba(X)`: log of prior times likelihood, for
  naive Bayes.

- `$staged_predict(X)`, `$staged_predict_proba(X)`,
  `$staged_decision_function(X)` (gradient boosting and AdaBoost) and
  `$staged_score(X, y)` (AdaBoost): results after each boosting stage.
  The first three return lists.

- `$sample_y(X, n_samples = 1, random_state = 0)`: draws from a
  [GaussianProcessRegressor](https://rprodigest.github.io/sklearnR/reference/GaussianProcessRegressor.md),
  one column each; from the prior before fitting.

## Learning in batches

`$partial_fit()` adds rows to what a model has learnt, for
[StandardScaler](https://rprodigest.github.io/sklearnR/reference/StandardScaler.md),
`MiniBatchKMeans`, `Perceptron`, naive Bayes, the SGD models, neural
networks and others. Classifiers need all the `classes` on the first
call: `$partial_fit(X, y, classes = NULL)`. Sample weights are not
provided.

## Output columns

- `$get_feature_names_out(input_features = NULL)`: names of the columns
  that `$transform()` gives, for every transformer. Where `$transform()`
  names its columns in R's way, these are the same names: `PC1`, `PC2`
  and so on for
  [PCA](https://rprodigest.github.io/sklearnR/reference/PCA.md), where
  scikit-learn has `pca0` and `pca1`. Otherwise they are scikit-learn's.
  In a
  [Pipeline](https://rprodigest.github.io/sklearnR/reference/Pipeline.md)
  names are followed through all the steps.

- `$inverse_transform(X)`: back to the original features, for
  [PCA](https://rprodigest.github.io/sklearnR/reference/PCA.md),
  [StandardScaler](https://rprodigest.github.io/sklearnR/reference/StandardScaler.md),
  [OneHotEncoder](https://rprodigest.github.io/sklearnR/reference/OneHotEncoder.md),
  [SimpleImputer](https://rprodigest.github.io/sklearnR/reference/SimpleImputer.md)
  (with `add_indicator = TRUE`), `FeatureAgglomeration`,
  [PLSRegression](https://rprodigest.github.io/sklearnR/reference/PLSRegression.md)
  and others.

## Trees

Node numbers count from 1 and differ from scikit-learn's.

- `$apply(X)`: the leaf each row reaches, for trees, forests and
  gradient boosting.

- `$decision_path(X)`: a sparse matrix (`dgCMatrix`, from 'Matrix') of
  rows by nodes, 1 where the row passes through. Forests return a list
  with this `indicator` for all trees side by side and `n_nodes_ptr`,
  where tree `b` has columns `n_nodes_ptr[b] + 1` to
  `n_nodes_ptr[b + 1]`.

- `$cost_complexity_pruning_path(X, y, sample_weight = NULL)`:
  `ccp_alphas` and `impurities` of a tree pruned step by step.

## Neighbour graphs

`$kneighbors_graph(X = NULL, n_neighbors = NULL, mode = "connectivity")`
and
`$radius_neighbors_graph(X = NULL, radius = NULL, mode = "connectivity")`
give a `dgCMatrix` of rows by training rows, holding 1 or, with
`mode = "distance"`, the distance. Without `X` the training rows are
used and a row is not its own neighbour.

## Elastic net paths

`$path(X, y, l1_ratio = 0.5, eps = 1e-3, n_alphas = 100, alphas = NULL, max_iter = 1000, tol = 1e-4)`
of the lasso and elastic net models returns `alphas`, `coefs` and
`dual_gaps`. `LassoCV` and `MultiTaskLassoCV` have no `l1_ratio`. The
data are used as they are, without an intercept, so centre them first.

## Robust covariance

`$correct_covariance(data)` and `$reweight_covariance(data)` of
`MinCovDet` and
[EllipticEnvelope](https://rprodigest.github.io/sklearnR/reference/EllipticEnvelope.md)
run the last two steps of fitting again. As in scikit-learn they change
the model.

## Examples

``` r
model <- GaussianNB$new()
model$partial_fit(iris[1:75, 1:4], iris$Species[1:75],
                  classes = levels(iris$Species))
model$partial_fit(iris[76:150, 1:4], iris$Species[76:150])
model$score(iris[1:4], iris$Species)
#> [1] 0.96

pipe <- Pipeline$new(list(StandardScaler$new(), PCA$new(2)))$fit(iris[1:4])
pipe$get_feature_names_out()
#> [1] "PC1" "PC2"
head(pipe$inverse_transform(pipe$transform(iris[1:4])), 3)
#>      Sepal.Length Sepal.Width Petal.Length Petal.Width
#> [1,]     5.018949    3.514854     1.466013   0.2519220
#> [2,]     4.738463    3.030433     1.603913   0.2720735
#> [3,]     4.720130    3.196830     1.328961   0.1674138
```
