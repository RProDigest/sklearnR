# sklearnR

sklearnR brings the estimator workflow of Python’s
[scikit-learn](https://scikit-learn.org) to native R. No Python
installation is needed, and results are tested against scikit-learn
itself.

It is not designed to replace [tidymodels](https://www.tidymodels.org/)
or [mlr3](https://mlr3.mlr-org.com/), R’s established machine learning
frameworks, but serves a different workflow. See [how they compare and
when to use each](#how-sklearnr-relates-to-tidymodels-and-mlr3).

It provides:

- **Transformers**: `StandardScaler`, `PCA`, `SimpleImputer`,
  `OneHotEncoder` and the feature selectors (`SelectKBest`, `RFE`,
  `RFECV`, `SelectFromModel`, `SequentialFeatureSelector`, …).
- **Supervised models** from sections 1.1 to 1.17 of scikit-learn’s user
  guide: linear and penalised regression (`Ridge`, `Lasso`,
  `ElasticNet`, their cross-validated and multi-task versions, `Lars`,
  `LassoLars`, `BayesianRidge`, `ARDRegression`, `HuberRegressor`,
  `QuantileRegressor`, `RANSACRegressor`, `TheilSenRegressor`, Poisson,
  gamma and Tweedie models), `LogisticRegression` and
  `LogisticRegressionCV`, `SGDClassifier` and `SGDRegressor`,
  `LinearDiscriminantAnalysis`, `KernelRidge`, support vector machines
  (`SVC`, `SVR`, `LinearSVR`, …), nearest neighbours, Gaussian process
  regression and classification, `PLSRegression`, `PLSCanonical`, `CCA`,
  naive Bayes, decision trees, random and extra forests, gradient and
  histogram gradient boosting, AdaBoost, bagging, voting and stacking,
  one-versus-rest, output-code, multi-output and chain wrappers, label
  propagation, `IsotonicRegression`, `CalibratedClassifierCV` and neural
  networks (`MLPClassifier`, `MLPRegressor`, with early stopping and
  `partial_fit()`).
- **Unsupervised models** from sections 2.1 to 2.9: `GaussianMixture`
  and `BayesianGaussianMixture`; manifold learning (`Isomap`,
  `LocallyLinearEmbedding`, `SpectralEmbedding`, `MDS`, `TSNE`, …);
  clustering (`KMeans`, `MiniBatchKMeans`, `BisectingKMeans`,
  `AffinityPropagation`, `MeanShift`, `SpectralClustering`,
  `AgglomerativeClustering`, `FeatureAgglomeration`, `DBSCAN`, `OPTICS`,
  `HDBSCAN`, `Birch`); biclustering; decomposition (`IncrementalPCA`,
  `KernelPCA`, `TruncatedSVD`, `FactorAnalysis`, `FastICA`, `NMF`,
  `LatentDirichletAllocation`, dictionary learning, …); covariance
  estimation (`LedoitWolf`, `GraphicalLasso`, `MinCovDet`, …); outlier
  detection (`IsolationForest`, `LocalOutlierFactor`,
  `EllipticEnvelope`); `KernelDensity` and `BernoulliRBM`.
- **Pipelines and model selection**: `Pipeline`,
  [`train_test_split()`](https://rprodigest.github.io/sklearnR/reference/train_test_split.md),
  [`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md),
  [`cross_validate()`](https://rprodigest.github.io/sklearnR/reference/cross_validate.md),
  `GridSearchCV`, `RandomizedSearchCV`, `HalvingGridSearchCV`, `KFold`,
  `StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit`,
  [`all_estimators()`](https://rprodigest.github.io/sklearnR/reference/all_estimators.md).
- **Baselines**: `DummyClassifier`, `DummyRegressor`.
- **Methods** as in scikit-learn beyond the basics: `$partial_fit()`,
  `$inverse_transform()`, `$get_feature_names_out()`,
  `$staged_predict()`, `$decision_path()` and more; see
  [`?estimator_methods`](https://rprodigest.github.io/sklearnR/reference/estimator_methods.md).
- **Metrics**:
  [`accuracy_score()`](https://rprodigest.github.io/sklearnR/reference/classification_metrics.md),
  [`balanced_accuracy_score()`](https://rprodigest.github.io/sklearnR/reference/classification_metrics.md),
  [`roc_auc_score()`](https://rprodigest.github.io/sklearnR/reference/roc_auc_score.md),
  [`confusion_matrix()`](https://rprodigest.github.io/sklearnR/reference/classification_metrics.md),
  [`classification_report()`](https://rprodigest.github.io/sklearnR/reference/classification_metrics.md),
  [`mean_squared_error()`](https://rprodigest.github.io/sklearnR/reference/regression_metrics.md),
  [`r2_score()`](https://rprodigest.github.io/sklearnR/reference/regression_metrics.md).

## Installation

``` r

# install.packages("remotes")
remotes::install_github("RProDigest/sklearnR")
```

## Quick start

``` r

library(sklearnR)

d <- train_test_split(iris[, 1:4], iris$Species,
                      test_size = 0.2, random_state = 42)

model <- Pipeline$new(list(
  scale    = StandardScaler$new(),
  pca      = PCA$new(n_components = 0.95),
  classify = LogisticRegression$new(C = 1)
))

cross_val_score(model, d$X_train, d$y_train, cv = 5)

model$fit(d$X_train, d$y_train)
model$score(d$X_test, d$y_test)
confusion_matrix(d$y_test, model$predict(d$X_test))
```

Tune a pipeline by naming the step and the parameter:

``` r

search <- GridSearchCV$new(model, list(
  pca__n_components = 1:3,
  classify__C       = c(0.01, 0.1, 1, 10)
), cv = 5)

search$fit(d$X_train, d$y_train)
search$best_params_
search$score(d$X_test, d$y_test)
```

The same code in Python differs mainly in punctuation: `$new()`
constructs an object, and `$` replaces the dot.

## How close is it to scikit-learn?

The test suite compares sklearnR with saved scikit-learn results (1.9.1
for the components of 0.3.0, 1.10.0 for the models added since 0.4.0).

| Component | Agreement |
|----|----|
| [`train_test_split()`](https://rprodigest.github.io/sklearnR/reference/train_test_split.md), `KFold`, `StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit` | Identical rows for the same `random_state` |
| `StandardScaler`, `PCA`, `SimpleImputer`, `OneHotEncoder`, `LinearRegression`, metrics | Equal to within rounding, including PCA signs and collinear data |
| `LogisticRegression` | Same optimum; about 1e-4 from a default Python fit, whose solver stops earlier |
| `GridSearchCV` | Same candidates, fold scores, ranks and winner on the tested grids |
| Linear, discriminant, naive Bayes, kernel, neighbour, Gaussian process, PLS, isotonic and semi-supervised models | Equal to within rounding |
| Support vector machines | Same ‘libsvm’ solutions, to about 1e-6 |
| Decision trees, gradient boosting, AdaBoost | Same trees when no two splits tie exactly |
| Voting, stacking, one-versus-rest, calibration | Equal when their members are |
| `KMeans` (given starting centres), `DBSCAN`, `MeanShift`, `AffinityPropagation` | Same clusters and labels |
| Hierarchical and spectral clustering | Same clusters, possibly numbered differently |
| Models added in 0.5.0 (LARS, SGD, histogram boosting, feature selection, mixtures, manifold learning, decomposition, covariance, outlier detection) | Equal to within rounding when deterministic or given a fixed start; see the parity article |
| `ColumnTransformer`, neighbour graph transformers, weighted linear models and trees (0.6.0) | Equal to within rounding, with the same output feature names |
| `NeighborhoodComponentsAnalysis` | Same map from the same starting matrix, to about 1e-5 |
| Neural networks, SGD models and several other random models with a whole-number `random_state` | Same NumPy random draws, so the same fit |
| Random forests, extra trees, random trees embedding, bagging, k-means++ seeding, `IsolationForest`, t-SNE | Similar on average; R’s random numbers differ |

`NEWS.md` lists what is new and what is not included.
`ColumnTransformer` prepares mixed numeric and text data frames, and
fitted models also answer R’s
[`predict()`](https://rdrr.io/r/stats/predict.html), `tidy()`,
`glance()` and `autoplot()`. Decision and extra trees are grown in
compiled code. See
[`vignette("parity", package = "sklearnR")`](https://rprodigest.github.io/sklearnR/articles/parity.md)
for the details.

## How `sklearnR` relates to `tidymodels` and `mlr3`

R already has two mature, widely adopted machine learning frameworks:
[tidymodels](https://www.tidymodels.org/) and
[mlr3](https://mlr3.mlr-org.com/). `sklearnR` is not designed to replace
either of them. Instead, it serves a different workflow: bringing the
`scikit-learn` estimator and pipeline API to native R, with numerical
results tested against `scikit-learn` itself and no Python or
`reticulate` dependency.

### At a glance

| Feature | `sklearnR` | `tidymodels` | `mlr3` |
|:---|:---|:---|:---|
| **Design style** | Port of Python’s `scikit-learn` API | Functional, pipe-friendly, tidyverse-native | Modular, industrial-grade OOP |
| **Object model** | Environment-based objects (in-place `$fit()`; use `$clone()` for an unfitted copy) | S3 (immutable; returns new objects) | R6 (in-place `$train()`; built on `data.table`) |
| **Data interface** | Separate `X` (matrix or data frame) and `y` | Formulas (`y ~ .`) and tibbles via `recipes` | Encapsulated `Task` objects |
| **Package footprint** | Single package that imports `randomForest` (optional `e1071` for SVMs) | Meta-package (`parsnip`, `recipes`, `tune`, etc.) | Modular suite (`mlr3`, `mlr3learners`, `mlr3pipelines`, etc.) |
| **Supervised models** | `scikit-learn` User Guide sections 1.1 to 1.17 | Broad via `parsnip` and engine extensions | Broad via `mlr3learners` and `mlr3extralearners` |
| **Unsupervised models** | Broad unified suite (`scikit-learn` sections 2.1 to 2.9: clustering, mixtures, manifold learning, decomposition, outlier detection) | Focused on clustering (`tidyclust`); other methods live outside the core | Clustering via `mlr3cluster`; other methods via `PipeOp` wrappers |
| **Mixed-type preprocessing** | `ColumnTransformer` and [`make_column_selector()`](https://rprodigest.github.io/sklearnR/reference/make_column_selector.md) inside a `Pipeline`, as in `scikit-learn` | Extensive via `recipes` (`all_nominal_predictors()`, roles, custom steps) | Extensive via `mlr3pipelines` DAG graphs |
| **Cross-language parity** | Unit-tested against `scikit-learn` (splits, solvers, and selected RNG draws) | R-native implementations and defaults | R-native implementations and defaults |

### Choosing the right tool

- **Use `tidymodels`** if you work primarily in the tidyverse, rely on
  rich tabular preprocessing for mixed data types (`recipes`), prefer
  immutable pipe-based code, or want tight integration with packages
  such as `ggplot2`, `broom`, and `vetiver`.
- **Use `mlr3`** if you run large-scale multi-task benchmarks, need
  nested resampling or complex branching preprocessing graphs
  (`mlr3pipelines`), or work with large `data.table` datasets and
  high-performance computing backends.
- **Use `sklearnR`** if you:
  - **Collaborate across Python and R teams** and want to port, verify,
    or reproduce `scikit-learn` pipelines in pure R without managing
    Conda environments or `reticulate`.
  - **Come from Python** and want a familiar `$fit()` / `$predict()` /
    `Pipeline` / `GridSearchCV` mental model while working inside R and
    Quarto.
  - **Need a single-API unsupervised toolkit** covering clustering
    (KMeans, DBSCAN, OPTICS, HDBSCAN), Gaussian mixtures, manifold
    learning, matrix decomposition, covariance estimation, and outlier
    detection without juggling incompatible package interfaces.
  - **Teach or learn machine learning** in bilingual R/Python courses
    where keeping concepts and syntax aligned reduces friction.

### Trade-offs to keep in mind

`sklearnR` follows `scikit-learn` conventions closely, which means a few
patterns differ from idiomatic R:

- **In-place mutation:** Calling `model$fit(X, y)` modifies `model` in
  place, similar to `mlr3` and Python. Call `model$clone()` if you need
  an unfitted copy.
- **Numeric matrices and column order:** Estimators expect numeric,
  complete features with identical column ordering at prediction time.
  Use `SimpleImputer` and `OneHotEncoder` early in your pipeline, or
  prepare mixed-type data frames beforehand (see
  [`vignette("tuning", package = "sklearnR")`](https://rprodigest.github.io/sklearnR/articles/tuning.md)).

## Good to know

- Support vector machines need the ‘e1071’ package:
  `install.packages("e1071")`.
- Models need numeric, complete features. Put `SimpleImputer` or
  `OneHotEncoder` first in the pipeline if yours are not.
- Columns must be the same, and in the same order, at prediction time.
- `$fit()` changes the object it is called on. Use `$clone()` for a
  fresh, unfitted copy.
- A whole-number `cv` does not shuffle. For sorted rows, pass
  `KFold$new(5, shuffle = TRUE, random_state = 42)`.
- For time-ordered or repeated-site data, such as telecoms measurements,
  hold out later periods or whole sites so that related rows do not leak
  into training: see `TimeSeriesSplit` and `GroupKFold`.

## Reporting problems

Please open an [issue](https://github.com/RProDigest/sklearnR/issues)
with a small reproducible example and, for a parity problem, the Python
code and its output.

## Licence

GPL-3. sklearnR is an independent project and is not affiliated with or
endorsed by the scikit-learn developers.
