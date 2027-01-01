#' List the package's estimators
#'
#' Returns every estimator, or those of some types, following
#' `sklearn.utils.all_estimators()`. Use it to try many models in one loop.
#'
#' An estimator can have more than one type, as in scikit-learn: `KMeans` is a
#' clusterer and a transformer. Some, such as [Pipeline] and `VotingClassifier`,
#' cannot be built without arguments.
#'
#' @param type_filter `NULL` for every estimator, or one or more of
#'   `"classifier"`, `"regressor"`, `"cluster"` and `"transformer"`.
#' @return A named list of constructors in alphabetical order. Build one with
#'   `$new()`.
#' @export
#' @examples
#' names(all_estimators("cluster"))
#' models <- all_estimators("classifier")[c("GaussianNB", "LogisticRegression")]
#' vapply(models, function(m) {
#'   mean(cross_val_score(m$new(), iris[1:4], iris$Species))
#' }, numeric(1))
all_estimators <- function(type_filter = NULL) {
  types <- setdiff(names(estimator_types), "other")
  if (!is.null(type_filter) &&
      (!is.character(type_filter) || !length(type_filter) ||
       !all(type_filter %in% types))) {
    stop("type_filter must be NULL or one or more of: ",
         paste(types, collapse = ", "), call. = FALSE)
  }
  picked <- estimator_types[type_filter %||% names(estimator_types)]
  found <- sort(unique(unlist(picked, use.names = FALSE)), method = "radix")
  mget(found, envir = topenv())
}

# The types scikit-learn 1.10.0 gives these estimators ("other": none). Left out
# of "transformer" because they have no $transform() here: IsotonicRegression,
# LinearDiscriminantAnalysis, VotingClassifier and VotingRegressor.
estimator_types <- list(
  classifier = c(
    "AdaBoostClassifier", "BaggingClassifier", "BernoulliNB",
    "CalibratedClassifierCV", "CategoricalNB", "ClassifierChain",
    "ComplementNB", "DecisionTreeClassifier", "DummyClassifier",
    "ExtraTreeClassifier", "ExtraTreesClassifier", "GaussianNB",
    "GaussianProcessClassifier", "GradientBoostingClassifier",
    "HistGradientBoostingClassifier", "KNeighborsClassifier",
    "LabelPropagation", "LabelSpreading", "LinearDiscriminantAnalysis",
    "LinearSVC", "LogisticRegression", "LogisticRegressionCV",
    "MLPClassifier", "MultiOutputClassifier", "MultinomialNB",
    "NearestCentroid", "NuSVC", "OneVsOneClassifier", "OneVsRestClassifier",
    "OutputCodeClassifier", "Perceptron", "QuadraticDiscriminantAnalysis",
    "RadiusNeighborsClassifier", "RandomForestClassifier",
    "RidgeClassifier", "RidgeClassifierCV", "SGDClassifier", "SVC",
    "SelfTrainingClassifier", "StackingClassifier", "VotingClassifier"),
  regressor = c(
    "ARDRegression", "AdaBoostRegressor", "BaggingRegressor",
    "BayesianRidge", "CCA", "DecisionTreeRegressor", "DummyRegressor",
    "ElasticNet", "ElasticNetCV", "ExtraTreeRegressor",
    "ExtraTreesRegressor", "GammaRegressor", "GaussianProcessRegressor",
    "GradientBoostingRegressor", "HistGradientBoostingRegressor",
    "HuberRegressor", "IsotonicRegression", "KNeighborsRegressor",
    "KernelRidge", "Lars", "LarsCV", "Lasso", "LassoCV", "LassoLars",
    "LassoLarsCV", "LassoLarsIC", "LinearRegression", "LinearSVR",
    "MLPRegressor", "MultiOutputRegressor", "MultiTaskElasticNet",
    "MultiTaskElasticNetCV", "MultiTaskLasso", "MultiTaskLassoCV", "NuSVR",
    "OrthogonalMatchingPursuit", "OrthogonalMatchingPursuitCV",
    "PLSCanonical", "PLSRegression", "PoissonRegressor",
    "QuantileRegressor", "RANSACRegressor", "RadiusNeighborsRegressor",
    "RandomForestRegressor", "RegressorChain", "Ridge", "RidgeCV",
    "SGDRegressor", "SVR", "StackingRegressor", "TheilSenRegressor",
    "TweedieRegressor", "VotingRegressor"),
  cluster = c(
    "AffinityPropagation", "AgglomerativeClustering", "Birch",
    "BisectingKMeans", "DBSCAN", "FeatureAgglomeration", "HDBSCAN",
    "KMeans", "MeanShift", "MiniBatchKMeans", "OPTICS", "SpectralClustering"),
  transformer = c(
    "BernoulliRBM", "Birch", "BisectingKMeans", "CCA", "ColumnTransformer",
    "DictionaryLearning", "FactorAnalysis", "FastICA",
    "FeatureAgglomeration", "GenericUnivariateSelect", "IncrementalPCA",
    "Isomap", "KMeans", "KNeighborsTransformer", "KernelPCA",
    "LatentDirichletAllocation", "LocallyLinearEmbedding",
    "MiniBatchDictionaryLearning", "MiniBatchKMeans", "MiniBatchNMF",
    "MiniBatchSparsePCA", "NMF", "NeighborhoodComponentsAnalysis",
    "OneHotEncoder", "PCA", "PLSCanonical", "PLSRegression", "PLSSVD",
    "RFE", "RFECV", "RadiusNeighborsTransformer", "RandomTreesEmbedding",
    "SelectFdr", "SelectFpr", "SelectFromModel", "SelectFwe", "SelectKBest",
    "SelectPercentile", "SequentialFeatureSelector", "SimpleImputer",
    "SparseCoder", "SparsePCA", "StackingClassifier", "StackingRegressor",
    "StandardScaler", "TSNE", "TruncatedSVD", "VarianceThreshold"),
  other = c(
    "BayesianGaussianMixture", "ClassicalMDS", "EllipticEnvelope",
    "EmpiricalCovariance", "GaussianMixture", "GraphicalLasso",
    "GraphicalLassoCV", "GridSearchCV", "IsolationForest", "KernelDensity",
    "LedoitWolf", "LocalOutlierFactor", "MDS", "MinCovDet",
    "NearestNeighbors", "OAS", "OneClassSVM", "Pipeline", "SGDOneClassSVM",
    "ShrunkCovariance", "SpectralBiclustering", "SpectralCoclustering",
    "SpectralEmbedding")
)
