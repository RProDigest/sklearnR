# Package index

## Transformers

- [`StandardScaler`](https://rprodigest.github.io/sklearnR/reference/StandardScaler.md)
  : Standardise features
- [`SimpleImputer`](https://rprodigest.github.io/sklearnR/reference/SimpleImputer.md)
  : Fill in missing values
- [`OneHotEncoder`](https://rprodigest.github.io/sklearnR/reference/OneHotEncoder.md)
  : Encode categories as 0/1 columns
- [`PCA`](https://rprodigest.github.io/sklearnR/reference/PCA.md) :
  Principal component analysis

## Column transformers

- [`make_column_transformer()`](https://rprodigest.github.io/sklearnR/reference/ColumnTransformer.md)
  : Apply transformers to columns of a data frame
- [`make_column_selector()`](https://rprodigest.github.io/sklearnR/reference/make_column_selector.md)
  : Select data frame columns by name pattern or type

## Feature selection

- [`VarianceThreshold`](https://rprodigest.github.io/sklearnR/reference/VarianceThreshold.md)
  : Remove low-variance features
- [`univariate_selection`](https://rprodigest.github.io/sklearnR/reference/univariate_selection.md)
  [`SelectKBest`](https://rprodigest.github.io/sklearnR/reference/univariate_selection.md)
  [`SelectPercentile`](https://rprodigest.github.io/sklearnR/reference/univariate_selection.md)
  [`SelectFpr`](https://rprodigest.github.io/sklearnR/reference/univariate_selection.md)
  [`SelectFdr`](https://rprodigest.github.io/sklearnR/reference/univariate_selection.md)
  [`SelectFwe`](https://rprodigest.github.io/sklearnR/reference/univariate_selection.md)
  [`GenericUnivariateSelect`](https://rprodigest.github.io/sklearnR/reference/univariate_selection.md)
  : Select features by univariate tests
- [`f_oneway()`](https://rprodigest.github.io/sklearnR/reference/univariate_scores.md)
  [`f_classif()`](https://rprodigest.github.io/sklearnR/reference/univariate_scores.md)
  [`chi2()`](https://rprodigest.github.io/sklearnR/reference/univariate_scores.md)
  [`r_regression()`](https://rprodigest.github.io/sklearnR/reference/univariate_scores.md)
  [`f_regression()`](https://rprodigest.github.io/sklearnR/reference/univariate_scores.md)
  : Univariate scores for feature selection
- [`mutual_info_regression()`](https://rprodigest.github.io/sklearnR/reference/mutual_info.md)
  [`mutual_info_classif()`](https://rprodigest.github.io/sklearnR/reference/mutual_info.md)
  : Mutual information between features and a target
- [`SelectFromModel`](https://rprodigest.github.io/sklearnR/reference/SelectFromModel.md)
  : Select features by a model's importances
- [`rfe`](https://rprodigest.github.io/sklearnR/reference/rfe.md)
  [`RFE`](https://rprodigest.github.io/sklearnR/reference/rfe.md)
  [`RFECV`](https://rprodigest.github.io/sklearnR/reference/rfe.md) :
  Recursive feature elimination
- [`SequentialFeatureSelector`](https://rprodigest.github.io/sklearnR/reference/SequentialFeatureSelector.md)
  : Sequential feature selection

## Linear models

- [`LinearRegression`](https://rprodigest.github.io/sklearnR/reference/LinearRegression.md)
  : Ordinary least squares
- [`LogisticRegression`](https://rprodigest.github.io/sklearnR/reference/LogisticRegression.md)
  : Logistic regression
- [`ridge`](https://rprodigest.github.io/sklearnR/reference/ridge.md)
  [`Ridge`](https://rprodigest.github.io/sklearnR/reference/ridge.md)
  [`RidgeClassifier`](https://rprodigest.github.io/sklearnR/reference/ridge.md)
  : Ridge regression and classification
- [`RidgeCV`](https://rprodigest.github.io/sklearnR/reference/RidgeCV.md)
  : Ridge regression with built-in cross-validation
- [`elastic_net`](https://rprodigest.github.io/sklearnR/reference/elastic_net.md)
  [`Lasso`](https://rprodigest.github.io/sklearnR/reference/elastic_net.md)
  [`ElasticNet`](https://rprodigest.github.io/sklearnR/reference/elastic_net.md)
  : Lasso and elastic net
- [`BayesianRidge`](https://rprodigest.github.io/sklearnR/reference/BayesianRidge.md)
  : Bayesian ridge regression
- [`HuberRegressor`](https://rprodigest.github.io/sklearnR/reference/HuberRegressor.md)
  : Huber regression
- [`glm_regressors`](https://rprodigest.github.io/sklearnR/reference/glm_regressors.md)
  [`PoissonRegressor`](https://rprodigest.github.io/sklearnR/reference/glm_regressors.md)
  [`GammaRegressor`](https://rprodigest.github.io/sklearnR/reference/glm_regressors.md)
  [`TweedieRegressor`](https://rprodigest.github.io/sklearnR/reference/glm_regressors.md)
  : Generalised linear models
- [`OrthogonalMatchingPursuit`](https://rprodigest.github.io/sklearnR/reference/OrthogonalMatchingPursuit.md)
  : Orthogonal matching pursuit
- [`Perceptron`](https://rprodigest.github.io/sklearnR/reference/Perceptron.md)
  : Perceptron
- [`lars`](https://rprodigest.github.io/sklearnR/reference/lars.md)
  [`Lars`](https://rprodigest.github.io/sklearnR/reference/lars.md)
  [`LassoLars`](https://rprodigest.github.io/sklearnR/reference/lars.md)
  : Least angle regression and LARS lasso
- [`lars_cv`](https://rprodigest.github.io/sklearnR/reference/lars_cv.md)
  [`LarsCV`](https://rprodigest.github.io/sklearnR/reference/lars_cv.md)
  [`LassoLarsCV`](https://rprodigest.github.io/sklearnR/reference/lars_cv.md)
  : Cross-validated least angle regression
- [`LassoLarsIC`](https://rprodigest.github.io/sklearnR/reference/LassoLarsIC.md)
  : LARS lasso with an information criterion
- [`lars_path()`](https://rprodigest.github.io/sklearnR/reference/lars_path.md)
  : Least angle regression path
- [`ARDRegression`](https://rprodigest.github.io/sklearnR/reference/ARDRegression.md)
  : Automatic relevance determination regression
- [`QuantileRegressor`](https://rprodigest.github.io/sklearnR/reference/QuantileRegressor.md)
  : Quantile regression
- [`RANSACRegressor`](https://rprodigest.github.io/sklearnR/reference/RANSACRegressor.md)
  : RANSAC regression
- [`TheilSenRegressor`](https://rprodigest.github.io/sklearnR/reference/TheilSenRegressor.md)
  : Theil-Sen regression
- [`elastic_net_cv`](https://rprodigest.github.io/sklearnR/reference/elastic_net_cv.md)
  [`LassoCV`](https://rprodigest.github.io/sklearnR/reference/elastic_net_cv.md)
  [`ElasticNetCV`](https://rprodigest.github.io/sklearnR/reference/elastic_net_cv.md)
  : Lasso and elastic net with built-in cross-validation
- [`RidgeClassifierCV`](https://rprodigest.github.io/sklearnR/reference/RidgeClassifierCV.md)
  : Ridge classification with built-in cross-validation
- [`LogisticRegressionCV`](https://rprodigest.github.io/sklearnR/reference/LogisticRegressionCV.md)
  : Logistic regression with built-in cross-validation
- [`OrthogonalMatchingPursuitCV`](https://rprodigest.github.io/sklearnR/reference/OrthogonalMatchingPursuitCV.md)
  : Orthogonal matching pursuit with built-in cross-validation
- [`multi_task_elastic_net`](https://rprodigest.github.io/sklearnR/reference/multi_task_elastic_net.md)
  [`MultiTaskLasso`](https://rprodigest.github.io/sklearnR/reference/multi_task_elastic_net.md)
  [`MultiTaskElasticNet`](https://rprodigest.github.io/sklearnR/reference/multi_task_elastic_net.md)
  [`MultiTaskLassoCV`](https://rprodigest.github.io/sklearnR/reference/multi_task_elastic_net.md)
  [`MultiTaskElasticNetCV`](https://rprodigest.github.io/sklearnR/reference/multi_task_elastic_net.md)
  : Multi-task lasso and elastic net
- [`sgd`](https://rprodigest.github.io/sklearnR/reference/sgd.md)
  [`SGDClassifier`](https://rprodigest.github.io/sklearnR/reference/sgd.md)
  [`SGDRegressor`](https://rprodigest.github.io/sklearnR/reference/sgd.md)
  [`SGDOneClassSVM`](https://rprodigest.github.io/sklearnR/reference/sgd.md)
  : Linear models fitted by stochastic gradient descent

## Discriminant analysis and naive Bayes

- [`discriminant_analysis`](https://rprodigest.github.io/sklearnR/reference/discriminant_analysis.md)
  [`LinearDiscriminantAnalysis`](https://rprodigest.github.io/sklearnR/reference/discriminant_analysis.md)
  [`QuadraticDiscriminantAnalysis`](https://rprodigest.github.io/sklearnR/reference/discriminant_analysis.md)
  : Linear and quadratic discriminant analysis
- [`naive_bayes`](https://rprodigest.github.io/sklearnR/reference/naive_bayes.md)
  [`GaussianNB`](https://rprodigest.github.io/sklearnR/reference/naive_bayes.md)
  [`MultinomialNB`](https://rprodigest.github.io/sklearnR/reference/naive_bayes.md)
  [`ComplementNB`](https://rprodigest.github.io/sklearnR/reference/naive_bayes.md)
  [`BernoulliNB`](https://rprodigest.github.io/sklearnR/reference/naive_bayes.md)
  [`CategoricalNB`](https://rprodigest.github.io/sklearnR/reference/naive_bayes.md)
  : Naive Bayes classifiers

## Kernel methods and support vector machines

- [`KernelRidge`](https://rprodigest.github.io/sklearnR/reference/KernelRidge.md)
  : Kernel ridge regression
- [`svm`](https://rprodigest.github.io/sklearnR/reference/svm.md)
  [`SVC`](https://rprodigest.github.io/sklearnR/reference/svm.md)
  [`NuSVC`](https://rprodigest.github.io/sklearnR/reference/svm.md)
  [`SVR`](https://rprodigest.github.io/sklearnR/reference/svm.md)
  [`NuSVR`](https://rprodigest.github.io/sklearnR/reference/svm.md)
  [`OneClassSVM`](https://rprodigest.github.io/sklearnR/reference/svm.md)
  [`LinearSVC`](https://rprodigest.github.io/sklearnR/reference/svm.md)
  : Support vector machines
- [`LinearSVR`](https://rprodigest.github.io/sklearnR/reference/LinearSVR.md)
  : Linear support vector regression
- [`GaussianProcessRegressor`](https://rprodigest.github.io/sklearnR/reference/GaussianProcessRegressor.md)
  : Gaussian process regression
- [`GaussianProcessClassifier`](https://rprodigest.github.io/sklearnR/reference/GaussianProcessClassifier.md)
  : Gaussian process classification

## Nearest neighbours

- [`neighbors`](https://rprodigest.github.io/sklearnR/reference/neighbors.md)
  [`KNeighborsClassifier`](https://rprodigest.github.io/sklearnR/reference/neighbors.md)
  [`KNeighborsRegressor`](https://rprodigest.github.io/sklearnR/reference/neighbors.md)
  [`RadiusNeighborsClassifier`](https://rprodigest.github.io/sklearnR/reference/neighbors.md)
  [`RadiusNeighborsRegressor`](https://rprodigest.github.io/sklearnR/reference/neighbors.md)
  [`NearestCentroid`](https://rprodigest.github.io/sklearnR/reference/neighbors.md)
  [`NearestNeighbors`](https://rprodigest.github.io/sklearnR/reference/neighbors.md)
  : Nearest-neighbour models
- [`neighbors_transformers`](https://rprodigest.github.io/sklearnR/reference/neighbors_transformers.md)
  [`KNeighborsTransformer`](https://rprodigest.github.io/sklearnR/reference/neighbors_transformers.md)
  [`RadiusNeighborsTransformer`](https://rprodigest.github.io/sklearnR/reference/neighbors_transformers.md)
  : Nearest-neighbour graphs as transformers
- [`NeighborhoodComponentsAnalysis`](https://rprodigest.github.io/sklearnR/reference/NeighborhoodComponentsAnalysis.md)
  : Neighbourhood components analysis

## Trees and ensembles

- [`decision_tree`](https://rprodigest.github.io/sklearnR/reference/decision_tree.md)
  [`DecisionTreeClassifier`](https://rprodigest.github.io/sklearnR/reference/decision_tree.md)
  [`DecisionTreeRegressor`](https://rprodigest.github.io/sklearnR/reference/decision_tree.md)
  [`ExtraTreeClassifier`](https://rprodigest.github.io/sklearnR/reference/decision_tree.md)
  [`ExtraTreeRegressor`](https://rprodigest.github.io/sklearnR/reference/decision_tree.md)
  : Decision trees
- [`random_forest`](https://rprodigest.github.io/sklearnR/reference/random_forest.md)
  [`RandomForestClassifier`](https://rprodigest.github.io/sklearnR/reference/random_forest.md)
  [`RandomForestRegressor`](https://rprodigest.github.io/sklearnR/reference/random_forest.md)
  : Random forests
- [`extra_trees`](https://rprodigest.github.io/sklearnR/reference/extra_trees.md)
  [`ExtraTreesClassifier`](https://rprodigest.github.io/sklearnR/reference/extra_trees.md)
  [`ExtraTreesRegressor`](https://rprodigest.github.io/sklearnR/reference/extra_trees.md)
  : Extremely randomised trees
- [`RandomTreesEmbedding`](https://rprodigest.github.io/sklearnR/reference/RandomTreesEmbedding.md)
  : Random trees embedding
- [`gradient_boosting`](https://rprodigest.github.io/sklearnR/reference/gradient_boosting.md)
  [`GradientBoostingRegressor`](https://rprodigest.github.io/sklearnR/reference/gradient_boosting.md)
  [`GradientBoostingClassifier`](https://rprodigest.github.io/sklearnR/reference/gradient_boosting.md)
  : Gradient boosting
- [`hist_gradient_boosting`](https://rprodigest.github.io/sklearnR/reference/hist_gradient_boosting.md)
  [`HistGradientBoostingRegressor`](https://rprodigest.github.io/sklearnR/reference/hist_gradient_boosting.md)
  [`HistGradientBoostingClassifier`](https://rprodigest.github.io/sklearnR/reference/hist_gradient_boosting.md)
  : Histogram-based gradient boosting
- [`AdaBoostClassifier`](https://rprodigest.github.io/sklearnR/reference/AdaBoostClassifier.md)
  : AdaBoost
- [`AdaBoostRegressor`](https://rprodigest.github.io/sklearnR/reference/AdaBoostRegressor.md)
  : AdaBoost regression
- [`bagging`](https://rprodigest.github.io/sklearnR/reference/bagging.md)
  [`BaggingClassifier`](https://rprodigest.github.io/sklearnR/reference/bagging.md)
  [`BaggingRegressor`](https://rprodigest.github.io/sklearnR/reference/bagging.md)
  : Bagging
- [`voting_stacking`](https://rprodigest.github.io/sklearnR/reference/voting_stacking.md)
  [`VotingClassifier`](https://rprodigest.github.io/sklearnR/reference/voting_stacking.md)
  [`VotingRegressor`](https://rprodigest.github.io/sklearnR/reference/voting_stacking.md)
  [`StackingClassifier`](https://rprodigest.github.io/sklearnR/reference/voting_stacking.md)
  [`StackingRegressor`](https://rprodigest.github.io/sklearnR/reference/voting_stacking.md)
  : Voting and stacking ensembles

## Other supervised models

- [`PLSRegression`](https://rprodigest.github.io/sklearnR/reference/PLSRegression.md)
  : Partial least squares regression
- [`cross_decomposition`](https://rprodigest.github.io/sklearnR/reference/cross_decomposition.md)
  [`PLSCanonical`](https://rprodigest.github.io/sklearnR/reference/cross_decomposition.md)
  [`CCA`](https://rprodigest.github.io/sklearnR/reference/cross_decomposition.md)
  [`PLSSVD`](https://rprodigest.github.io/sklearnR/reference/cross_decomposition.md)
  : Canonical PLS, CCA and PLS-SVD
- [`IsotonicRegression`](https://rprodigest.github.io/sklearnR/reference/IsotonicRegression.md)
  : Isotonic regression
- [`mlp`](https://rprodigest.github.io/sklearnR/reference/mlp.md)
  [`MLPClassifier`](https://rprodigest.github.io/sklearnR/reference/mlp.md)
  [`MLPRegressor`](https://rprodigest.github.io/sklearnR/reference/mlp.md)
  : Multi-layer perceptrons
- [`multiclass`](https://rprodigest.github.io/sklearnR/reference/multiclass.md)
  [`OneVsRestClassifier`](https://rprodigest.github.io/sklearnR/reference/multiclass.md)
  [`OneVsOneClassifier`](https://rprodigest.github.io/sklearnR/reference/multiclass.md)
  [`MultiOutputRegressor`](https://rprodigest.github.io/sklearnR/reference/multiclass.md)
  [`MultiOutputClassifier`](https://rprodigest.github.io/sklearnR/reference/multiclass.md)
  : Multiclass and multi-output strategies
- [`OutputCodeClassifier`](https://rprodigest.github.io/sklearnR/reference/OutputCodeClassifier.md)
  : Error-correcting output codes
- [`chains`](https://rprodigest.github.io/sklearnR/reference/chains.md)
  [`ClassifierChain`](https://rprodigest.github.io/sklearnR/reference/chains.md)
  [`RegressorChain`](https://rprodigest.github.io/sklearnR/reference/chains.md)
  : Classifier and regressor chains
- [`semi_supervised`](https://rprodigest.github.io/sklearnR/reference/semi_supervised.md)
  [`LabelPropagation`](https://rprodigest.github.io/sklearnR/reference/semi_supervised.md)
  [`LabelSpreading`](https://rprodigest.github.io/sklearnR/reference/semi_supervised.md)
  [`SelfTrainingClassifier`](https://rprodigest.github.io/sklearnR/reference/semi_supervised.md)
  : Semi-supervised classification
- [`CalibratedClassifierCV`](https://rprodigest.github.io/sklearnR/reference/CalibratedClassifierCV.md)
  : Probability calibration

## Baselines

- [`dummy`](https://rprodigest.github.io/sklearnR/reference/dummy.md)
  [`DummyClassifier`](https://rprodigest.github.io/sklearnR/reference/dummy.md)
  [`DummyRegressor`](https://rprodigest.github.io/sklearnR/reference/dummy.md)
  : Baselines that ignore the features

## Clustering

- [`kmeans`](https://rprodigest.github.io/sklearnR/reference/kmeans.md)
  [`KMeans`](https://rprodigest.github.io/sklearnR/reference/kmeans.md)
  [`MiniBatchKMeans`](https://rprodigest.github.io/sklearnR/reference/kmeans.md)
  [`BisectingKMeans`](https://rprodigest.github.io/sklearnR/reference/kmeans.md)
  : K-means clustering
- [`DBSCAN`](https://rprodigest.github.io/sklearnR/reference/DBSCAN.md)
  : Density-based clustering with DBSCAN
- [`MeanShift`](https://rprodigest.github.io/sklearnR/reference/MeanShift.md)
  : Mean shift clustering
- [`estimate_bandwidth()`](https://rprodigest.github.io/sklearnR/reference/estimate_bandwidth.md)
  : Estimate a mean shift bandwidth
- [`AffinityPropagation`](https://rprodigest.github.io/sklearnR/reference/AffinityPropagation.md)
  : Affinity propagation
- [`agglomerative`](https://rprodigest.github.io/sklearnR/reference/agglomerative.md)
  [`AgglomerativeClustering`](https://rprodigest.github.io/sklearnR/reference/agglomerative.md)
  [`FeatureAgglomeration`](https://rprodigest.github.io/sklearnR/reference/agglomerative.md)
  : Hierarchical clustering
- [`SpectralClustering`](https://rprodigest.github.io/sklearnR/reference/SpectralClustering.md)
  : Spectral clustering
- [`OPTICS`](https://rprodigest.github.io/sklearnR/reference/OPTICS.md)
  : Ordering points to identify the clustering structure (OPTICS)
- [`HDBSCAN`](https://rprodigest.github.io/sklearnR/reference/HDBSCAN.md)
  : Hierarchical density-based clustering (HDBSCAN)
- [`Birch`](https://rprodigest.github.io/sklearnR/reference/Birch.md) :
  Balanced iterative reducing and clustering using hierarchies (Birch)

## Gaussian mixtures and biclustering

- [`gaussian_mixture`](https://rprodigest.github.io/sklearnR/reference/gaussian_mixture.md)
  [`GaussianMixture`](https://rprodigest.github.io/sklearnR/reference/gaussian_mixture.md)
  [`BayesianGaussianMixture`](https://rprodigest.github.io/sklearnR/reference/gaussian_mixture.md)
  : Gaussian mixture models
- [`spectral_biclustering`](https://rprodigest.github.io/sklearnR/reference/spectral_biclustering.md)
  [`SpectralCoclustering`](https://rprodigest.github.io/sklearnR/reference/spectral_biclustering.md)
  [`SpectralBiclustering`](https://rprodigest.github.io/sklearnR/reference/spectral_biclustering.md)
  : Spectral co-clustering and biclustering

## Manifold learning

- [`Isomap`](https://rprodigest.github.io/sklearnR/reference/Isomap.md)
  : Isomap embedding
- [`LocallyLinearEmbedding`](https://rprodigest.github.io/sklearnR/reference/LocallyLinearEmbedding.md)
  : Locally linear embedding
- [`SpectralEmbedding`](https://rprodigest.github.io/sklearnR/reference/SpectralEmbedding.md)
  : Spectral embedding
- [`ClassicalMDS`](https://rprodigest.github.io/sklearnR/reference/ClassicalMDS.md)
  : Classical multidimensional scaling
- [`MDS`](https://rprodigest.github.io/sklearnR/reference/MDS.md) :
  Multidimensional scaling by SMACOF
- [`TSNE`](https://rprodigest.github.io/sklearnR/reference/TSNE.md) :
  t-distributed stochastic neighbour embedding
- [`trustworthiness()`](https://rprodigest.github.io/sklearnR/reference/trustworthiness.md)
  : Trustworthiness of an embedding

## Matrix decomposition

- [`IncrementalPCA`](https://rprodigest.github.io/sklearnR/reference/IncrementalPCA.md)
  : Incremental principal component analysis
- [`KernelPCA`](https://rprodigest.github.io/sklearnR/reference/KernelPCA.md)
  : Kernel principal component analysis
- [`TruncatedSVD`](https://rprodigest.github.io/sklearnR/reference/TruncatedSVD.md)
  : Truncated singular value decomposition
- [`FactorAnalysis`](https://rprodigest.github.io/sklearnR/reference/FactorAnalysis.md)
  : Factor analysis
- [`FastICA`](https://rprodigest.github.io/sklearnR/reference/FastICA.md)
  : Independent component analysis
- [`sparse_pca`](https://rprodigest.github.io/sklearnR/reference/sparse_pca.md)
  [`SparsePCA`](https://rprodigest.github.io/sklearnR/reference/sparse_pca.md)
  [`MiniBatchSparsePCA`](https://rprodigest.github.io/sklearnR/reference/sparse_pca.md)
  : Sparse principal component analysis
- [`dictionary_learning`](https://rprodigest.github.io/sklearnR/reference/dictionary_learning.md)
  [`SparseCoder`](https://rprodigest.github.io/sklearnR/reference/dictionary_learning.md)
  [`DictionaryLearning`](https://rprodigest.github.io/sklearnR/reference/dictionary_learning.md)
  [`MiniBatchDictionaryLearning`](https://rprodigest.github.io/sklearnR/reference/dictionary_learning.md)
  : Sparse coding and dictionary learning
- [`nmf`](https://rprodigest.github.io/sklearnR/reference/nmf.md)
  [`NMF`](https://rprodigest.github.io/sklearnR/reference/nmf.md)
  [`MiniBatchNMF`](https://rprodigest.github.io/sklearnR/reference/nmf.md)
  : Non-negative matrix factorisation
- [`LatentDirichletAllocation`](https://rprodigest.github.io/sklearnR/reference/LatentDirichletAllocation.md)
  : Latent Dirichlet allocation

## Covariance, outliers and density

- [`covariance`](https://rprodigest.github.io/sklearnR/reference/covariance.md)
  [`EmpiricalCovariance`](https://rprodigest.github.io/sklearnR/reference/covariance.md)
  [`ShrunkCovariance`](https://rprodigest.github.io/sklearnR/reference/covariance.md)
  [`LedoitWolf`](https://rprodigest.github.io/sklearnR/reference/covariance.md)
  [`OAS`](https://rprodigest.github.io/sklearnR/reference/covariance.md)
  [`GraphicalLasso`](https://rprodigest.github.io/sklearnR/reference/covariance.md)
  [`GraphicalLassoCV`](https://rprodigest.github.io/sklearnR/reference/covariance.md)
  [`MinCovDet`](https://rprodigest.github.io/sklearnR/reference/covariance.md)
  : Covariance estimators
- [`empirical_covariance()`](https://rprodigest.github.io/sklearnR/reference/covariance_functions.md)
  [`shrunk_covariance()`](https://rprodigest.github.io/sklearnR/reference/covariance_functions.md)
  [`ledoit_wolf()`](https://rprodigest.github.io/sklearnR/reference/covariance_functions.md)
  [`oas()`](https://rprodigest.github.io/sklearnR/reference/covariance_functions.md)
  : Covariance of the columns of a matrix
- [`EllipticEnvelope`](https://rprodigest.github.io/sklearnR/reference/EllipticEnvelope.md)
  : Outlier detection with a robust covariance
- [`IsolationForest`](https://rprodigest.github.io/sklearnR/reference/IsolationForest.md)
  : Isolation forest
- [`LocalOutlierFactor`](https://rprodigest.github.io/sklearnR/reference/LocalOutlierFactor.md)
  : Local outlier factor
- [`KernelDensity`](https://rprodigest.github.io/sklearnR/reference/KernelDensity.md)
  : Kernel density estimation
- [`BernoulliRBM`](https://rprodigest.github.io/sklearnR/reference/BernoulliRBM.md)
  : Bernoulli restricted Boltzmann machine

## Pipelines and model selection

- [`Pipeline`](https://rprodigest.github.io/sklearnR/reference/Pipeline.md)
  : Chain transformers and a final model
- [`train_test_split()`](https://rprodigest.github.io/sklearnR/reference/train_test_split.md)
  : Split data into training and test sets
- [`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md)
  : Score a model by cross-validation
- [`cross_validate()`](https://rprodigest.github.io/sklearnR/reference/cross_validate.md)
  : Cross-validate with several metrics and timings
- [`GridSearchCV`](https://rprodigest.github.io/sklearnR/reference/GridSearchCV.md)
  : Tune parameters by cross-validated grid search
- [`RandomizedSearchCV`](https://rprodigest.github.io/sklearnR/reference/RandomizedSearchCV.md)
  : Tune parameters on random candidates
- [`HalvingGridSearchCV`](https://rprodigest.github.io/sklearnR/reference/HalvingGridSearchCV.md)
  : Tune parameters by successive halving
- [`loguniform()`](https://rprodigest.github.io/sklearnR/reference/loguniform.md)
  [`uniform()`](https://rprodigest.github.io/sklearnR/reference/loguniform.md)
  [`randint()`](https://rprodigest.github.io/sklearnR/reference/loguniform.md)
  : Distributions for a random search
- [`splitters`](https://rprodigest.github.io/sklearnR/reference/splitters.md)
  [`KFold`](https://rprodigest.github.io/sklearnR/reference/splitters.md)
  [`StratifiedKFold`](https://rprodigest.github.io/sklearnR/reference/splitters.md)
  [`GroupKFold`](https://rprodigest.github.io/sklearnR/reference/splitters.md)
  [`TimeSeriesSplit`](https://rprodigest.github.io/sklearnR/reference/splitters.md)
  : Cross-validation splitters
- [`all_estimators()`](https://rprodigest.github.io/sklearnR/reference/all_estimators.md)
  : List the package's estimators

## Metrics

- [`accuracy_score()`](https://rprodigest.github.io/sklearnR/reference/classification_metrics.md)
  [`confusion_matrix()`](https://rprodigest.github.io/sklearnR/reference/classification_metrics.md)
  [`classification_report()`](https://rprodigest.github.io/sklearnR/reference/classification_metrics.md)
  [`balanced_accuracy_score()`](https://rprodigest.github.io/sklearnR/reference/classification_metrics.md)
  : Classification metrics
- [`roc_auc_score()`](https://rprodigest.github.io/sklearnR/reference/roc_auc_score.md)
  : Area under the ROC curve
- [`mean_squared_error()`](https://rprodigest.github.io/sklearnR/reference/regression_metrics.md)
  [`r2_score()`](https://rprodigest.github.io/sklearnR/reference/regression_metrics.md)
  : Regression metrics

## Methods shared by many estimators

- [`estimator_methods`](https://rprodigest.github.io/sklearnR/reference/estimator_methods.md)
  : Methods beyond fit, predict and transform

## R generics

- [`predict(`*`<sklearnR_estimator>`*`)`](https://rprodigest.github.io/sklearnR/reference/sklearnR_generics.md)
  [`predict(`*`<sklearnR_pipeline>`*`)`](https://rprodigest.github.io/sklearnR/reference/sklearnR_generics.md)
  [`predict(`*`<sklearnR_search>`*`)`](https://rprodigest.github.io/sklearnR/reference/sklearnR_generics.md)
  [`as.data.frame(`*`<sklearnR_search>`*`)`](https://rprodigest.github.io/sklearnR/reference/sklearnR_generics.md)
  [`tidy(`*`<sklearnR_search>`*`)`](https://rprodigest.github.io/sklearnR/reference/sklearnR_generics.md)
  [`glance(`*`<sklearnR_search>`*`)`](https://rprodigest.github.io/sklearnR/reference/sklearnR_generics.md)
  [`tidy(`*`<sklearnR_classification_report>`*`)`](https://rprodigest.github.io/sklearnR/reference/sklearnR_generics.md)
  [`glance(`*`<sklearnR_classification_report>`*`)`](https://rprodigest.github.io/sklearnR/reference/sklearnR_generics.md)
  [`tidy(`*`<sklearnR_estimator>`*`)`](https://rprodigest.github.io/sklearnR/reference/sklearnR_generics.md)
  [`glance(`*`<sklearnR_estimator>`*`)`](https://rprodigest.github.io/sklearnR/reference/sklearnR_generics.md)
  [`autoplot(`*`<sklearnR_search>`*`)`](https://rprodigest.github.io/sklearnR/reference/sklearnR_generics.md)
  [`autoplot(`*`<sklearnR_classification_report>`*`)`](https://rprodigest.github.io/sklearnR/reference/sklearnR_generics.md)
  [`autoplot(`*`<sklearnR_estimator>`*`)`](https://rprodigest.github.io/sklearnR/reference/sklearnR_generics.md)
  : R generics for sklearnR models
