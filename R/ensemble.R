#' Random forests
#'
#' Random forest classifier and regressor with the defaults of
#' `sklearn.ensemble`. Trees are grown by the 'randomForest' package until
#' leaves are pure. The regressor considers every feature at each split and the
#' classifier considers the square root of the number of features.
#'
#' Forests agree with scikit-learn statistically, not tree by tree, because the
#' two libraries draw bootstrap samples and split candidates differently.
#' `predict_proba()` returns the share of trees voting for each class.
#'
#' @section Construction:
#' `RandomForestClassifier$new(n_estimators = 100, random_state = NULL,
#' max_features = "sqrt")`
#'
#' `RandomForestRegressor$new(n_estimators = 100, random_state = NULL,
#' max_features = 1.0)`
#'
#' * `n_estimators`: number of trees.
#' * `max_features`: features tried at each split. `"sqrt"`, `"log2"`, a
#'   fraction of the features in (0, 1], or a whole number from 2 up. R does not
#'   distinguish `1` from `1.0`, so `1` means all features; write `1L` for a
#'   single feature.
#' * `random_state`: optional seed. Your own random stream is left untouched.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
#' `$clone()`. The classifier also has `$predict_proba(X)`.
#'
#' @section Fitted attributes:
#' `forest_` (the underlying 'randomForest' object), `n_features_in_`,
#' `feature_names_in_` and, for the classifier, `classes_`.
#'
#' @format NULL
#' @usage NULL
#' @name random_forest
#' @examples
#' model <- RandomForestClassifier$new(n_estimators = 50, random_state = 42)
#' model$fit(iris[, 1:4], iris$Species)
#' head(model$predict_proba(iris[, 1:4]))
NULL

#' @rdname random_forest
#' @format NULL
#' @usage NULL
#' @export
RandomForestClassifier <- list(new = function(n_estimators = 100,
                                              random_state = NULL,
                                              max_features = "sqrt") {
  new_forest("RandomForestClassifier", "classifier", n_estimators,
             max_features, random_state)
})

#' @rdname random_forest
#' @format NULL
#' @usage NULL
#' @export
RandomForestRegressor <- list(new = function(n_estimators = 100,
                                             random_state = NULL,
                                             max_features = 1.0) {
  new_forest("RandomForestRegressor", "regressor", n_estimators,
             max_features, random_state)
})

new_forest <- function(name, kind, n_estimators, max_features, random_state) {
  new_estimator(
    name, kind,
    list(n_estimators = n_estimators, max_features = max_features,
         random_state = random_state),
    fit = function(X, y, params) {
      stopifnot(is_count(params$n_estimators))
      forest <- with_seed(params$random_state, randomForest::randomForest(
        x = X, y = y, ntree = params$n_estimators,
        mtry = split_features(params$max_features, ncol(X)), nodesize = 1
      ))
      list(forest_ = forest)
    },
    predict = function(self, X) stats::predict(self$forest_, X),
    predict_proba = function(self, X) {
      unclass(stats::predict(self$forest_, X, type = "prob"))
    },
    extra = random_forest_methods
  )
}

split_features <- function(max_features, p) {
  if (identical(max_features, "sqrt")) return(max(1, floor(sqrt(p))))
  if (identical(max_features, "log2")) return(max(1, floor(log2(p))))
  if (is.integer(max_features) || (is_count(max_features) && max_features > 1)) {
    if (is_count(max_features) && max_features <= p) return(max_features)
  } else if (is.numeric(max_features) && length(max_features) == 1 &&
             is.finite(max_features) && max_features > 0 && max_features <= 1) {
    return(max(1, floor(max_features * p)))
  }
  stop("max_features must be \"sqrt\", \"log2\", a fraction in (0, 1] or a ",
       "whole number up to the number of features", call. = FALSE)
}
