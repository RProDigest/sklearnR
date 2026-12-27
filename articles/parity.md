# Parity with scikit-learn

This page sets out what matches scikit-learn, what does not, and how it
is tested.

## How it is tested

`data-raw/sklearn_reference.py` runs scikit-learn on R’s `iris`,
`mtcars` and `airquality` data and saves the results;
`data-raw/sklearn_reference_models.py` does the same for the models
added in sklearnR 0.4.0. The test suite fits the same models in R and
compares them with the saved values, so the tests need no Python. The
saved results come from scikit-learn 1.9.1 and, for the newer models,
1.10.0.

## Identical

[`train_test_split()`](https://rprodigest.github.io/sklearnR/reference/train_test_split.md),
`KFold` and `StratifiedKFold` return the same rows as Python for the
same `random_state`. R and NumPy both use the Mersenne Twister, and
sklearnR seeds it the way NumPy’s `RandomState` does. Row numbers start
at 1 in R and at 0 in Python.

``` r

# Python: train_test_split(range(10), test_size=3, random_state=42)[1]
# gives [8, 1, 5]
train_test_split(matrix(0:9), 0:9, test_size = 3, random_state = 42)$y_test
#> [1] 8 1 5
```

## Equal to within rounding

- `StandardScaler` uses the population standard deviation and leaves
  constant columns unscaled.
- `PCA` makes the largest loading of each component positive.
- `LinearRegression` returns the minimum-norm solution when columns are
  collinear or outnumber the rows.
- `SimpleImputer`, including features that are never observed.
- `OneHotEncoder`, including its category order and column names.
- The metrics.
- `Ridge`, `RidgeClassifier`, `RidgeCV`, `BayesianRidge`,
  `OrthogonalMatchingPursuit`, `KernelRidge`, `PLSRegression`,
  `IsotonicRegression` and the naive Bayes models.
- `LinearDiscriminantAnalysis` and `QuadraticDiscriminantAnalysis`,
  which use maximum-likelihood covariances as scikit-learn 1.10 does.
- The nearest-neighbour models, `LabelPropagation` and `LabelSpreading`.
- `Perceptron` with `shuffle = FALSE`, update for update.
- `KMeans` from given starting centres, `DBSCAN`, `MeanShift` and
  `AffinityPropagation`, labels included.
- `AgglomerativeClustering`, `FeatureAgglomeration` and
  `SpectralClustering` give the same clusters; the numbers given to them
  can differ.
- Voting, stacking, one-versus-rest, one-versus-one and multi-output
  wrappers, and `CalibratedClassifierCV`, whenever their member models
  agree.

## Same model, same solver library

`SVC`, `NuSVC`, `SVR`, `NuSVR` and `OneClassSVM` call ‘libsvm’, the
library scikit-learn uses, through the ‘e1071’ package. Decision values
agree to about 1e-6. With `probability = TRUE`, ‘libsvm’’s internal
cross-validation draws random folds, so probabilities agree only
statistically.

## Same trees

`DecisionTreeClassifier`, `DecisionTreeRegressor`, the gradient boosting
models and `AdaBoostClassifier` grow the same trees as scikit-learn: the
same midpoint thresholds, impurity measures, stopping rules and Newton
leaf values. Both libraries examine features in a random order, so when
two splits are exactly as good the one kept can differ.

## Grid search

`GridSearchCV` tries candidates in scikit-learn’s order, on the same
folds, and gives ties to the first candidate. The tests compare fold
scores, means, ranks and the winner.

One caveat applies to continuous scores such as mean squared error. If
two settings give the same model in theory, rounding at about the 15th
digit decides their order, and it can differ between any two computers.
The scores still agree.

Fold scores, `best_index_` and `cv_results_` follow scikit-learn’s
names, except that `best_index_` counts from 1, timings are not
recorded, and there is no `params` column.

## Same model, different solver

`Lasso`, `ElasticNet`, the Poisson, gamma and Tweedie models,
`HuberRegressor`, `LinearSVC` and `GaussianProcessRegressor` reach the
same optimum as scikit-learn by their own solvers; tests use a tight
tolerance on both sides.

`LogisticRegression` minimises the same penalised loss as scikit-learn.
It uses Newton’s method and stops at a tighter tolerance than
scikit-learn’s default solver, so a default Python fit typically differs
by about 1e-4 in the predicted probabilities. With a small `tol` in
Python the two agree closely.

Three or more classes give one multinomial model, with one row of
`coef_` per class.

## Similar on average

Random forests use scikit-learn’s defaults, but the trees come from the
‘randomForest’ package. Bootstrap samples, tie-breaking and candidate
features differ, so the same `random_state` gives a different forest in
each language. Compare average scores rather than individual
predictions.

The same holds for every model that draws random numbers:
`ExtraTreesClassifier` and `ExtraTreesRegressor`, the bagging models,
`MLPClassifier` and `MLPRegressor`, `MiniBatchKMeans`,
`BisectingKMeans`, and `KMeans` with k-means++ or random starts. A fixed
`random_state` makes them reproducible in R.

`predict_proba()` reports the share of trees voting for each class.
scikit-learn averages the class proportions in the leaves, which is the
same thing when every leaf is pure.

## Differences in the interface

- Objects are constructed with `$new()`, and `$` replaces the dot.
- `max_features = 1` means every feature, because R does not distinguish
  `1` from `1.0`. Write `1L` for a single feature.
- Factor targets keep their level order in `classes_`. Predictions are
  returned as character labels.
- `Pipeline` must end with a model.
- Cluster labels count from 0, as in scikit-learn, but row numbers such
  as `support_` or `core_sample_indices_` count from 1.
- Semi-supervised models take `NA` (or -1 in a numeric target) for
  unlabelled rows.

## Not available

`ColumnTransformer`, parallel fitting, sample and class weights,
stratified
[`train_test_split()`](https://rprodigest.github.io/sklearnR/reference/train_test_split.md),
sparse input, the `min_frequency` and `max_categories` options of
`OneHotEncoder`, and every estimator not listed in the reference.
`NEWS.md` names the scikit-learn models of the supervised learning and
clustering guides that are not included yet. The neural networks are a
first version without early stopping or `partial_fit()`.
