# Changelog

## sklearnR (development version)

### More ways to tune

- `RandomizedSearchCV` draws candidates from lists of values or from the
  new distributions
  [`loguniform()`](https://rprodigest.github.io/sklearnR/reference/loguniform.md),
  [`uniform()`](https://rprodigest.github.io/sklearnR/reference/loguniform.md)
  and
  [`randint()`](https://rprodigest.github.io/sklearnR/reference/loguniform.md).
  The same `random_state` draws the same candidates as scikit-learn
  1.10.0.
- `HalvingGridSearchCV` scores every candidate on a few rows, or with a
  small value of a parameter such as `n_estimators`, and gives only the
  best ones more. Rounds, rows, scores and winner agree with
  scikit-learn 1.10.0.

### Every scikit-learn method

Each estimator now has all the public methods that scikit-learn 1.10.0
gives it. See
[`?estimator_methods`](https://rprodigest.github.io/sklearnR/reference/estimator_methods.md).
New are:

- `$get_feature_names_out()` for every transformer and for `Pipeline`,
  which follows names through its steps; `$inverse_transform()` for
  `PCA`, `StandardScaler`, `OneHotEncoder`, `SimpleImputer`,
  `FeatureAgglomeration`, `PLSRegression` and pipelines of them.
- `$partial_fit()` for `StandardScaler`, naive Bayes, `Perceptron` and
  `MiniBatchKMeans`.
- `$predict_log_proba()` for 19 more classifiers and wrappers,
  `$predict_joint_log_proba()` for naive Bayes, and
  `$decision_function()` for `StackingClassifier` and
  `SelfTrainingClassifier`.
- `$staged_predict()` and its relatives for gradient boosting and
  AdaBoost.
- `$apply()`, `$decision_path()` and `$cost_complexity_pruning_path()`
  for trees and forests.
- `$score()`, `$score_samples()`, `$get_covariance()` and
  `$get_precision()` for `PCA`; `$kneighbors_graph()` and
  `$radius_neighbors_graph()`; `$path()` for the lasso and elastic net;
  `$sample_y()` for `GaussianProcessRegressor`; `$correct_covariance()`
  and `$reweight_covariance()` for `MinCovDet` and `EllipticEnvelope`.
- `Pipeline` and `GridSearchCV` pass on `$predict_log_proba()`,
  `$score_samples()`, `$transform()` and `$inverse_transform()`, and
  `Pipeline` also `$fit_predict()`, when their steps have them.

Changes and fixes:

- Column names stay as they were: `$get_feature_names_out()` gives the
  names that `$transform()` uses, such as `PC1` for `PCA` and `stack1`
  for stacking, where scikit-learn has `pca0` and
  `stackingclassifier_...`.
- `Pipeline$get_feature_names_out()` is an error when a step has no
  output names; it used to return `NULL`.
- `LinearDiscriminantAnalysis` computes its coefficients from
  `scalings_`, as scikit-learn’s default solver does. Predictions are
  the same.
- Stacking with `passthrough = TRUE` works when the features have no
  names.

### Comparing many models

- [`all_estimators()`](https://rprodigest.github.io/sklearnR/reference/all_estimators.md)
  lists the package’s estimators by type, for trying many in one loop.
- `DummyClassifier` and `DummyRegressor` are baselines that ignore the
  features. They take several outputs, sample weights and a single
  class.
- [`cross_validate()`](https://rprodigest.github.io/sklearnR/reference/cross_validate.md)
  scores several metrics on the same fits, with timings, and can carry
  on when a fit fails.
- `GroupKFold` keeps the rows of a group in one fold and
  `TimeSeriesSplit` tests on later rows than it trains on. Folds are
  identical to scikit-learn’s.
  [`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md)
  and the `$fit()` of `GridSearchCV` take `groups`.
- [`balanced_accuracy_score()`](https://rprodigest.github.io/sklearnR/reference/classification_metrics.md)
  and
  [`roc_auc_score()`](https://rprodigest.github.io/sklearnR/reference/roc_auc_score.md),
  also as `scoring` names (`"balanced_accuracy"`, `"roc_auc"`,
  `"roc_auc_ovr"`, `"roc_auc_ovo"` and the two `_weighted` versions).
  Both take `sample_weight`, and
  [`roc_auc_score()`](https://rprodigest.github.io/sklearnR/reference/roc_auc_score.md)
  has `max_fpr`, all of scikit-learn’s averages and targets with several
  labels.

### Predictors that also transform

- `LinearDiscriminantAnalysis`, `IsotonicRegression`, `VotingClassifier`
  and `VotingRegressor` have `$transform()` and `$fit_transform()`, as
  in scikit-learn. `LinearDiscriminantAnalysis` has `n_components`,
  `tol`, `scalings_` and `explained_variance_ratio_`, and
  `VotingClassifier` has `flatten_transform`.
- `StackingClassifier` and `StackingRegressor` have `$fit_transform()`,
  so they work as a step before another model in a `Pipeline`, which
  used to fail.
- `PLSRegression` has `$fit_transform()` and `y_rotations_`, and its
  `$transform()` takes `Y`.

### Scoring methods

- `Pipeline` and `GridSearchCV` now offer `$decision_function()` when
  their model has it, as in scikit-learn.
- `LogisticRegression` has `$decision_function()`, tested against
  scikit-learn.
- `NearestCentroid` has `$decision_function()` and `$predict_proba()`
  with the Euclidean metric, and `within_class_std_dev_`, tested against
  scikit-learn.
- `BaggingClassifier` has `$decision_function()` when its base model
  does.
- `Pipeline` and `GridSearchCV` no longer offer a `$predict_proba()`
  that fails with “attempt to apply non-function” when their model has
  none (`LinearSVC`, `Perceptron`, `RidgeClassifier`,
  `RidgeClassifierCV`). `predict(type = "prob")` says which method is
  missing, and `CalibratedClassifierCV` and `StackingClassifier` accept
  such pipelines.
- One-versus-rest and similar wrappers around a pipeline now combine its
  `$decision_function()` values when it has them, as they already did
  for a model on its own.

## sklearnR 0.6.0

This release makes sklearnR work on everyday R data frames and with R’s
own tools, and fills the gaps 0.5.0 listed. New results are tested
against scikit-learn 1.10.0 output written by
`data-raw/sklearn_reference_compose.py`.

### Mixed data frames

- `ColumnTransformer`,
  [`make_column_transformer()`](https://rprodigest.github.io/sklearnR/reference/ColumnTransformer.md)
  and
  [`make_column_selector()`](https://rprodigest.github.io/sklearnR/reference/make_column_selector.md)
  follow `sklearn.compose`: transformers apply to columns chosen by
  name, position (from 1), logical vector, name pattern or type, with
  `remainder` (`"drop"`, `"passthrough"` or a transformer),
  `"passthrough"` and `"drop"` steps, `transformer_weights`,
  `verbose_feature_names_out`, `sparse_threshold`,
  `get_feature_names_out()`, `transformers_`, `named_transformers_` and
  `output_indices_`. Columns are found by name at transform time, so
  their order may change. They work as a `Pipeline` step and in
  `GridSearchCV` (`prep__cat__onehotencoder__drop`).
- A `Pipeline` of transformers only is now itself a transformer, with
  `$transform()` and `$fit_transform()`, for example an imputer followed
  by an encoder inside a `ColumnTransformer`.

### R generics

- [`predict()`](https://rdrr.io/r/stats/predict.html) methods for
  estimators, pipelines and grid searches (`type = "response"`, `"prob"`
  or `"decision"`) call the `$` methods.
- [`as.data.frame()`](https://rdrr.io/r/base/as.data.frame.html) gives a
  grid search’s `cv_results_`.
- `tidy()` and `glance()` (from ‘generics’, used by ‘broom’) for grid
  searches, classification reports and fitted estimators (coefficients
  or feature importances).
- `autoplot()` (from ‘ggplot2’) for grid searches, classification
  reports and estimators’ coefficients or importances.
- [`classification_report()`](https://rprodigest.github.io/sklearnR/reference/classification_metrics.md)
  now returns a data frame of class `sklearnR_classification_report`,
  with the accuracy as an attribute; it prints and subsets as before.

### Sparse input, sample weights and n_jobs

- Sparse matrices from the ‘Matrix’ package (`dgCMatrix` and the rest)
  are accepted wherever a numeric matrix is, and give the same results.
  They are converted to dense matrices inside, so memory use is that of
  the dense data.
- `sample_weight` in `$fit()` for `LinearRegression`, `Ridge`, the
  decision and extra trees, `ExtraTreesClassifier`,
  `ExtraTreesRegressor` and `RandomTreesEmbedding`, and in `$score()`
  for every classifier and regressor. Estimators that do not take
  weights say so.
- `n_jobs` in `GridSearchCV` and
  [`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md)
  fits candidates and folds in forked processes
  ([`parallel::mclapply()`](https://rdrr.io/r/parallel/mclapply.html);
  one process on Windows). Seeded estimators give the same results for
  any `n_jobs`.

### New models

- `KNeighborsTransformer` and `RadiusNeighborsTransformer` return sparse
  neighbour graphs (`dgCMatrix`) with distances or connectivity,
  matching scikit-learn.
- `NeighborhoodComponentsAnalysis`, fitted with the L-BFGS-B port,
  matches scikit-learn from the same starting map.
- `RandomTreesEmbedding` codes rows by the leaves of completely random
  trees, sparse or dense; it agrees with scikit-learn statistically.

### Dependencies

- ‘methods’ and ‘parallel’ (both part of R) join Imports; ‘generics’,
  ‘ggplot2’, ‘Matrix’ and ‘tibble’ join Suggests.

## sklearnR 0.5.1

### Faster trees

- Decision trees, extra trees and the trees inside
  `ExtraTreesClassifier`, `ExtraTreesRegressor`,
  `GradientBoostingClassifier`, `GradientBoostingRegressor` and
  `AdaBoostClassifier` are now grown and applied in compiled code (C++
  through ‘Rcpp’, which joins Imports and LinkingTo). The split search
  keeps the old arithmetic and the same random stream, so fitted trees
  and predictions are identical to 0.5.0 (checked on 320 seeded fits)
  and the scikit-learn comparison tests are unchanged.
  `RandomForestClassifier` and `RandomForestRegressor` still use
  ‘randomForest’ and are not affected.

- Time in seconds on one core, before (0.5.0) and after, for fitting on
  Gaussian data (50 trees for the ensembles, 20 at 10,000 rows):

  | Model                  | Rows x features | Fit 0.5.0 | Fit 0.5.1 | Speed-up |
  |------------------------|-----------------|-----------|-----------|----------|
  | DecisionTreeClassifier | 500 x 10        | 0.059     | 0.003     | 20x      |
  | DecisionTreeRegressor  | 500 x 10        | 0.265     | 0.003     | 88x      |
  | ExtraTreesClassifier   | 500 x 10        | 1.63      | 0.022     | 74x      |
  | ExtraTreesRegressor    | 500 x 10        | 6.20      | 0.066     | 94x      |
  | DecisionTreeClassifier | 2,000 x 20      | 0.288     | 0.019     | 15x      |
  | DecisionTreeRegressor  | 2,000 x 20      | 2.05      | 0.021     | 98x      |
  | ExtraTreesClassifier   | 2,000 x 20      | 9.01      | 0.126     | 72x      |
  | ExtraTreesRegressor    | 2,000 x 20      | 52.2      | 0.566     | 92x      |
  | DecisionTreeClassifier | 10,000 x 20     | 1.61      | 0.153     | 10x      |
  | DecisionTreeRegressor  | 10,000 x 20     | 11.9      | 0.149     | 80x      |
  | ExtraTreesClassifier   | 10,000 x 20     | 14.9      | 0.297     | 50x      |
  | ExtraTreesRegressor    | 10,000 x 20     | 108       | 1.40      | 77x      |

  Prediction is 3 to 10 times faster for the ensembles (for example
  0.204 s to 0.036 s for `ExtraTreesRegressor` on 10,000 rows).

## sklearnR 0.5.0

This release completes the supervised models that 0.4.0 left out and
adds the rest of the unsupervised learning guide (sections 2.1 to 2.9).
New fits are tested against scikit-learn 1.10.0 results written by the
`data-raw/sklearn_reference_*.py` scripts.

### Neural networks

- `MLPClassifier` and `MLPRegressor` gain early stopping
  (`early_stopping`, `validation_fraction`, `validation_scores_`,
  `best_validation_score_`, `best_loss_`, scikit-learn’s no-improvement
  rules), `$partial_fit()` for the `"sgd"` and `"adam"` solvers,
  `warm_start`, the `"invscaling"` and `"adaptive"` learning rates,
  Nesterov momentum, `max_fun`, `t_`, `n_outputs_` and, for the
  regressor, `loss = "poisson"`.
- The `"lbfgs"` solver is now a port of SciPy’s L-BFGS-B, and the
  losses, log-loss clipping and momentum updates follow scikit-learn’s
  source.
- A whole-number `random_state` draws from NumPy’s stream, so initial
  weights, shuffles and validation splits are scikit-learn’s own and
  seeded fits match it weight for weight.

### New supervised models

- Least angle regression: `Lars`, `LassoLars`, `LarsCV`, `LassoLarsCV`,
  `LassoLarsIC` and
  [`lars_path()`](https://rprodigest.github.io/sklearnR/reference/lars_path.md),
  ported step for step.
- `ARDRegression`; `QuantileRegressor`, solved exactly by a pure-R
  simplex method; `RANSACRegressor` and `TheilSenRegressor`.
- Cross-validated models: `LassoCV`, `ElasticNetCV`,
  `RidgeClassifierCV`, `LogisticRegressionCV` (scikit-learn 1.10’s
  `alphas` grid, with the older `Cs` also accepted; L2 penalty) and
  `OrthogonalMatchingPursuitCV`.
- Multi-task models: `MultiTaskLasso`, `MultiTaskElasticNet`,
  `MultiTaskLassoCV` and `MultiTaskElasticNetCV`.
- `SGDClassifier`, `SGDRegressor` and `SGDOneClassSVM`, following
  scikit-learn’s SGD loop step for step: every loss and penalty, the
  learning rate schedules, averaging, class weights, early stopping,
  `warm_start` and `$partial_fit()`. Passive-aggressive learning is
  `learning_rate = "pa1"` or `"pa2"`, as in scikit-learn 1.10, which
  removed `PassiveAggressiveClassifier` and
  `PassiveAggressiveRegressor`.
- `LinearSVR`, solved to its unique optimum.
- `HistGradientBoostingRegressor` and `HistGradientBoostingClassifier`,
  with scikit-learn’s binning, a bin for missing values, best-first
  trees, all its losses, categorical features, monotonic and interaction
  constraints, `staged_predict()` and early stopping.
- `AdaBoostRegressor` (AdaBoost.R2).
- `GaussianProcessClassifier` (Laplace approximation, one-vs-rest or
  one-vs-one).
- Cross decomposition: `PLSCanonical`, `CCA` and `PLSSVD`.
- `OutputCodeClassifier`, `ClassifierChain` and `RegressorChain`.

### Feature selection

- `VarianceThreshold`, `SelectKBest`, `SelectPercentile`, `SelectFpr`,
  `SelectFdr`, `SelectFwe`, `GenericUnivariateSelect`,
  `SelectFromModel`, `RFE`, `RFECV` and `SequentialFeatureSelector`.
  They keep the names of the kept features, work inside `Pipeline` and
  `GridSearchCV`, and offer `get_support()`, `get_feature_names_out()`
  and `inverse_transform()`.
- Score functions
  [`f_classif()`](https://rprodigest.github.io/sklearnR/reference/univariate_scores.md),
  [`f_oneway()`](https://rprodigest.github.io/sklearnR/reference/univariate_scores.md),
  [`f_regression()`](https://rprodigest.github.io/sklearnR/reference/univariate_scores.md),
  [`r_regression()`](https://rprodigest.github.io/sklearnR/reference/univariate_scores.md),
  [`chi2()`](https://rprodigest.github.io/sklearnR/reference/univariate_scores.md),
  [`mutual_info_classif()`](https://rprodigest.github.io/sklearnR/reference/mutual_info.md)
  and
  [`mutual_info_regression()`](https://rprodigest.github.io/sklearnR/reference/mutual_info.md).

### New unsupervised models

- Gaussian mixtures (2.1): `GaussianMixture` and
  `BayesianGaussianMixture`, all four covariance types.
- Manifold learning (2.2): `Isomap`, `LocallyLinearEmbedding` (standard,
  Hessian, modified and LTSA), `SpectralEmbedding`, `ClassicalMDS`,
  `MDS` (metric and non-metric SMACOF), `TSNE` and
  [`trustworthiness()`](https://rprodigest.github.io/sklearnR/reference/trustworthiness.md).
- Clustering (2.3): `OPTICS`, `HDBSCAN` and `Birch` (with
  `$partial_fit()`).
- Biclustering (2.4): `SpectralCoclustering` and `SpectralBiclustering`.
- Decomposition (2.5): `IncrementalPCA`, `KernelPCA`, `TruncatedSVD`,
  `FactorAnalysis`, `FastICA`, `SparsePCA`, `MiniBatchSparsePCA`,
  `DictionaryLearning`, `MiniBatchDictionaryLearning`, `SparseCoder`,
  `NMF`, `MiniBatchNMF` and `LatentDirichletAllocation`. The incremental
  and mini-batch models offer `$partial_fit()`.
- Covariance estimation (2.6): `EmpiricalCovariance`,
  `ShrunkCovariance`, `LedoitWolf`, `OAS`, `GraphicalLasso`,
  `GraphicalLassoCV` and `MinCovDet`, and the functions
  [`empirical_covariance()`](https://rprodigest.github.io/sklearnR/reference/covariance_functions.md),
  [`shrunk_covariance()`](https://rprodigest.github.io/sklearnR/reference/covariance_functions.md),
  [`ledoit_wolf()`](https://rprodigest.github.io/sklearnR/reference/covariance_functions.md)
  and
  [`oas()`](https://rprodigest.github.io/sklearnR/reference/covariance_functions.md).
- Novelty and outlier detection (2.7): `EllipticEnvelope`,
  `IsolationForest` and `LocalOutlierFactor` (1 for inliers, -1 for
  outliers), alongside `OneClassSVM` and `SGDOneClassSVM`.
- Density estimation (2.8): `KernelDensity` with six kernels.
- `BernoulliRBM` (2.9), with `$partial_fit()`.

### Parity

- Deterministic models, and random ones given a fixed start, match
  scikit-learn to within rounding.
- With a whole-number `random_state`, many random models now draw from
  NumPy’s `RandomState` stream and reproduce scikit-learn’s fits: the
  neural networks, the SGD models, `MDS`, `MinCovDet`,
  `EllipticEnvelope`, `BernoulliRBM`, `KernelDensity$sample()`,
  `OutputCodeClassifier`, mutual information,
  `GaussianProcessClassifier` restarts and the early-stopping splits of
  histogram gradient boosting. `random_state = NULL` still uses R’s
  generator, so [`set.seed()`](https://rdrr.io/r/base/Random.html)
  applies.
- `IsolationForest`, `AdaBoostRegressor`, the mini-batch decomposition
  models, `LatentDirichletAllocation`, the biclustering models, random
  starts of the mixtures and the t-SNE optimisation are tested
  statistically.
- Row and feature numbers count from 1 (`ordering_` and `predecessor_`
  of `OPTICS`, `active_` of the LARS models,
  `get_support(indices = TRUE)`, `get_indices()` of the biclustering
  models); cluster and component labels count from 0, as before.

### Changed behaviour

- Seeded `MLPClassifier` and `MLPRegressor` fits differ from 0.4.0,
  because a whole-number `random_state` now follows NumPy’s stream, and
  momentum SGD now uses Nesterov’s update by default, as in
  scikit-learn.
- `MLPRegressor$new()` takes `loss` as its first argument, in
  scikit-learn’s order. Name `hidden_layer_sizes` when you pass it.

### Not included

Sparse input, sample weights, `n_jobs`, `RandomTreesEmbedding`,
`NeighborhoodComponentsAnalysis` and the neighbour transformers. Each
help page lists the scikit-learn options it does not support.

## sklearnR 0.4.0

### New supervised models

From sections 1.1 to 1.17 of the scikit-learn user guide:

- Linear models: `Ridge`, `RidgeClassifier`, `RidgeCV`, `Lasso`,
  `ElasticNet`, `BayesianRidge`, `HuberRegressor`, `PoissonRegressor`,
  `GammaRegressor`, `TweedieRegressor`, `OrthogonalMatchingPursuit`,
  `Perceptron`.
- `LinearDiscriminantAnalysis` and `QuadraticDiscriminantAnalysis`.
- `KernelRidge`.
- Support vector machines through ‘libsvm’ (package ‘e1071’, now
  suggested): `SVC`, `NuSVC`, `SVR`, `NuSVR`, `OneClassSVM`, and a
  pure-R `LinearSVC`.
- Nearest neighbours: `KNeighborsClassifier`, `KNeighborsRegressor`,
  `RadiusNeighborsClassifier`, `RadiusNeighborsRegressor`,
  `NearestCentroid`, `NearestNeighbors`.
- `GaussianProcessRegressor` with scikit-learn’s default kernel.
- `PLSRegression`.
- Naive Bayes: `GaussianNB`, `MultinomialNB`, `ComplementNB`,
  `BernoulliNB`, `CategoricalNB`.
- Trees: `DecisionTreeClassifier`, `DecisionTreeRegressor`,
  `ExtraTreeClassifier`, `ExtraTreeRegressor`.
- Ensembles: `ExtraTreesClassifier`, `ExtraTreesRegressor`,
  `GradientBoostingClassifier`, `GradientBoostingRegressor`,
  `AdaBoostClassifier`, `BaggingClassifier`, `BaggingRegressor`,
  `VotingClassifier`, `VotingRegressor`, `StackingClassifier`,
  `StackingRegressor`.
- `OneVsRestClassifier`, `OneVsOneClassifier`, `MultiOutputRegressor`,
  `MultiOutputClassifier`.
- Semi-supervised: `LabelPropagation`, `LabelSpreading`,
  `SelfTrainingClassifier`.
- `IsotonicRegression` and `CalibratedClassifierCV`.
- `MLPClassifier` and `MLPRegressor`, a first pure-R version (see
  below).

### New clustering models

From section 2.3: `KMeans`, `MiniBatchKMeans`, `BisectingKMeans`,
`AffinityPropagation`, `MeanShift` (with
[`estimate_bandwidth()`](https://rprodigest.github.io/sklearnR/reference/estimate_bandwidth.md)),
`SpectralClustering`, `AgglomerativeClustering`, `FeatureAgglomeration`
and `DBSCAN`. Cluster labels count from 0, as in scikit-learn.

### Parity

The new deterministic models are tested against scikit-learn 1.10.0
results written by `data-raw/sklearn_reference_models.py`. Models that
draw random numbers (extra trees, bagging, neural networks, k-means++
seeding, mini-batch k-means) are tested for reproducibility and accuracy
instead.

### Not yet included

`HistGradientBoostingClassifier` and `HistGradientBoostingRegressor`,
`GaussianProcessClassifier`, `SGDClassifier` and `SGDRegressor`,
`PassiveAggressiveClassifier`, `LinearSVR`, `Lars`, `LassoLars`,
`ARDRegression`, `QuantileRegressor`, `RANSACRegressor`,
`TheilSenRegressor`, the cross-validated variants other than `RidgeCV`,
the multi-task linear models, `PLSCanonical`, `CCA`, `PLSSVD`,
`OutputCodeClassifier`, `ClassifierChain`, `RegressorChain`,
`AdaBoostRegressor`, the feature selection tools of section 1.13,
`OPTICS`, `HDBSCAN` and `Birch`.

## sklearnR 0.3.0

### New features

- `SimpleImputer` fills in missing values by mean, median, most frequent
  value or a constant, with optional missing-value indicators.
- `OneHotEncoder` turns categories into 0/1 columns, with `drop` and
  `handle_unknown`.
- `GridSearchCV` tunes any estimator or pipeline over a parameter grid.
  It orders candidates and resolves ties as scikit-learn does.
- [`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md)
  gains `scoring`, which takes a metric name or a function.
- Estimators and pipelines gain `$set_params()`. Pipelines use
  scikit-learn’s `step__parameter` names.

### Changed behaviour

- [`train_test_split()`](https://rprodigest.github.io/sklearnR/reference/train_test_split.md)
  returns data frames for data frame input. It used to convert them to
  matrices.
- [`train_test_split()`](https://rprodigest.github.io/sklearnR/reference/train_test_split.md),
  [`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md)
  and the splitters accept missing values and text columns. Estimators
  that need complete numeric data still reject them.
- Unnamed pipeline steps are named after their class, for example
  `standardscaler`, as in scikit-learn’s `make_pipeline()`.
- `Pipeline` keeps copies of the steps it is given, so changing the
  originals afterwards has no effect.

## sklearnR 0.2.0

This release brings defaults and results in line with scikit-learn, so
some results differ from 0.1.0.

### Changed results

- `LogisticRegression` applies an L2 penalty by default (`C = 1`), as
  scikit-learn does. Use `C = Inf` for the previous unpenalised fit.
- `PCA` signs components by scikit-learn’s convention.
- `LinearRegression` returns the minimum-norm solution for collinear or
  wide data instead of dropping columns.
- `RandomForestRegressor` tries every feature at each split and grows
  trees until leaves are pure.
- [`train_test_split()`](https://rprodigest.github.io/sklearnR/reference/train_test_split.md)
  selects the same rows, in the same order, as scikit-learn for a given
  `random_state`.
- [`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md)
  no longer shuffles. Its `random_state` argument is replaced by
  splitters, for example
  `cv = StratifiedKFold$new(5, shuffle = TRUE, random_state = 42)`.
- [`confusion_matrix()`](https://rprodigest.github.io/sklearnR/reference/classification_metrics.md)
  orders numeric classes by value, so 10 follows 9.

### New features

- `LogisticRegression` handles three or more classes and gains `C`,
  `fit_intercept`, `max_iter` and `tol`.
- `LinearRegression` gains `fit_intercept`.
- `PCA` accepts a fractional `n_components`, such as 0.95.
- [`train_test_split()`](https://rprodigest.github.io/sklearnR/reference/train_test_split.md)
  accepts a whole number of test rows.
- Random forests gain `max_features`.
- New splitters `KFold` and `StratifiedKFold`.
- Estimators expose scikit-learn’s fitted attributes, including `coef_`,
  `intercept_`, `components_`, `explained_variance_ratio_`, `mean_` and
  `scale_`. These replace `model_`; the underlying random forest is now
  `forest_`.
- Pipeline steps can be named, and estimators and pipelines print their
  settings.

## sklearnR 0.1.0

- First version: scaling, PCA, linear and logistic regression, random
  forests, pipelines, cross-validation and metrics.
