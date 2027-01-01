# CART trees in the manner of sklearn.tree --------------------------------
#
# A tree is a list of node vectors: feature (0 for a leaf), threshold, left,
# right, n (rows), weight, impurity and a value matrix with one row per node
# (class shares for classification, the mean for regression). Rows go left
# when x <= threshold, as in scikit-learn.

node_impurity <- function(stats, criterion) {
  # stats: matrix of weighted class counts (classification) or a 3-column
  # matrix of weight, sum and sum of squares (regression); one row per split
  if (criterion %in% c("squared_error", "friedman_mse")) {
    w <- stats[, 1]
    return(pmax(stats[, 3] / w - (stats[, 2] / w)^2, 0))
  }
  w <- rowSums(stats)
  p <- stats / w
  if (criterion == "gini") return(1 - rowSums(p^2))
  -rowSums(ifelse(p > 0, p * log2(p), 0))
}

resolve_max_features <- function(max_features, p) {
  if (is.null(max_features)) return(p)
  split_features(max_features, p)
}

grow_tree <- function(X, y, w, params, regression, n_classes = 0,
                      splitter = "best") {
  # grown in compiled code (src/tree.cpp), breadth first, drawing the random
  # feature order and thresholds from R's random stream
  if (!is.double(X)) storage.mode(X) <- "double"
  max_depth <- if (is.null(params$max_depth)) Inf else params$max_depth
  crit <- switch(params$criterion, gini = 1L, entropy = 2L, 3L)
  nodes <- .tree_grow(X, as.double(y), as.double(w), regression,
                      as.integer(n_classes), crit, as.double(max_depth),
                      as.double(params$min_samples_split),
                      as.double(params$min_samples_leaf),
                      as.double(params$min_impurity_decrease),
                      as.double(resolve_max_features(params$max_features,
                                                     ncol(X))),
                      splitter == "random")
  importances <- nodes$raw_importances
  total <- sum(importances)
  nodes$importances <- if (total > 0) importances / total else importances
  nodes
}

find_split <- function(X, y, w, rows, regression, n_classes, criterion,
                       min_leaf, max_features, splitter) {
  # the search itself runs in compiled code (src/tree.cpp); the random
  # feature order is drawn here so the random stream is unchanged
  crit <- switch(criterion, gini = 1L, entropy = 2L, 3L)
  .tree_find_split(X, as.double(y), as.double(w), as.integer(rows),
                   sample.int(ncol(X)), regression, as.integer(n_classes),
                   crit, as.integer(min_leaf), as.integer(max_features),
                   splitter == "random")
}

tree_apply <- function(tree, X) {
  if (!is.matrix(X) || !is.double(X)) X <- as.matrix(X) + 0
  .tree_apply(X, as.integer(tree$feature), as.double(tree$threshold),
              as.integer(tree$left), as.integer(tree$right))
}

tree_params_check <- function(params, regression) {
  ok <- if (regression) c("squared_error", "friedman_mse") else
    c("gini", "entropy", "log_loss")
  if (!params$criterion %in% ok) {
    stop("criterion must be one of: ", paste(ok, collapse = ", "),
         call. = FALSE)
  }
  if (params$criterion == "log_loss") params$criterion <- "entropy"
  stopifnot(is.null(params$max_depth) || is_count(params$max_depth),
            is_count(params$min_samples_split), params$min_samples_split >= 2,
            is_count(params$min_samples_leaf),
            is.numeric(params$min_impurity_decrease))
  params
}

new_tree <- function(name, kind, params, splitter) {
  regression <- kind == "regressor"
  new_estimator(
    name, kind, params,
    weighted = TRUE,
    fit = function(X, y, params, sample_weight = NULL) {
      params <- tree_params_check(params, regression)
      tree <- with_seed(params$random_state, grow_tree(
        X, if (regression) y else as.integer(y),
        sample_weight %||% rep(1, nrow(X)), params,
        regression, if (regression) 0 else nlevels(y), splitter))
      list(tree_ = tree, feature_importances_ = stats::setNames(
        tree$importances, colnames(X)),
        n_leaves_ = sum(tree$feature == 0),
        max_depth_ = max(tree$depth))
    },
    predict = if (regression) function(self, X) {
      self$tree_$value[tree_apply(self$tree_, X), 1]
    },
    predict_proba = if (!regression) function(self, X) {
      self$tree_$value[tree_apply(self$tree_, X), , drop = FALSE]
    },
    extra = function(obj, check) {
      obj$apply <- function(X) tree_apply(obj$tree_, check(X))
      obj$get_depth <- function() obj$max_depth_
      obj$get_n_leaves <- function() obj$n_leaves_
      obj$decision_path <- function(X) {
        leaf <- obj$apply(X)
        nodes <- tree_children(obj$tree_)
        tree_paths(nodes$left, nodes$right, leaf)
      }
      obj$cost_complexity_pruning_path <- function(X, y, sample_weight = NULL) {
        pruning_path(obj$clone()$fit(X, y, sample_weight)$tree_)
      }
    }
  )
}

#' Decision trees
#'
#' Classification and regression trees grown as `sklearn.tree` grows them:
#' binary splits at midpoints between neighbouring values, rows with
#' \eqn{x \le} threshold going left, impurity measured by Gini index, entropy
#' or squared error, and the same stopping rules. Features are examined in a
#' random order, so when two splits are exactly as good the one kept can
#' differ from scikit-learn's; otherwise the trees are the same.
#'
#' `ExtraTreeClassifier` and `ExtraTreeRegressor` draw one random threshold per
#' feature instead of searching for the best, as in scikit-learn's extremely
#' randomised trees.
#'
#' @section Construction:
#' `DecisionTreeClassifier$new(criterion = "gini", max_depth = NULL,
#' min_samples_split = 2, min_samples_leaf = 1, max_features = NULL,
#' random_state = NULL, min_impurity_decrease = 0)`
#'
#' `DecisionTreeRegressor$new(criterion = "squared_error", ...)` with the
#' same remaining arguments. The extra trees take the same arguments, with
#' `max_features = "sqrt"` for the classifier and `1` for the regressor.
#'
#' * `criterion`: `"gini"`, `"entropy"` or `"log_loss"` for classification;
#'   `"squared_error"` or `"friedman_mse"` for regression.
#' * `max_features`: features examined at each split; `NULL` for all, or as in
#'   [RandomForestClassifier].
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$apply(X)` (the leaf of each
#' row), `$get_depth()`, `$get_n_leaves()`, `$set_params(...)`, `$clone()`
#' and, for classifiers, `$predict_proba(X)`.
#'
#' @section Fitted attributes:
#' `tree_` (the node table), `feature_importances_`, `n_leaves_`,
#' `max_depth_`, `n_features_in_`, `feature_names_in_` and, for classifiers,
#' `classes_`.
#'
#' @format NULL
#' @usage NULL
#' @name decision_tree
#' @examples
#' tree <- DecisionTreeClassifier$new(max_depth = 2)$fit(iris[1:4], iris$Species)
#' tree$feature_importances_
#' tree$predict(iris[c(1, 51, 101), 1:4])
NULL

tree_args <- function(criterion, max_depth, min_samples_split,
                      min_samples_leaf, max_features, random_state,
                      min_impurity_decrease) {
  list(criterion = criterion, max_depth = max_depth,
       min_samples_split = min_samples_split,
       min_samples_leaf = min_samples_leaf, max_features = max_features,
       random_state = random_state,
       min_impurity_decrease = min_impurity_decrease)
}

#' @rdname decision_tree
#' @format NULL
#' @usage NULL
#' @export
DecisionTreeClassifier <- list(new = function(criterion = "gini",
                                              max_depth = NULL,
                                              min_samples_split = 2,
                                              min_samples_leaf = 1,
                                              max_features = NULL,
                                              random_state = NULL,
                                              min_impurity_decrease = 0) {
  new_tree("DecisionTreeClassifier", "classifier",
           tree_args(criterion, max_depth, min_samples_split, min_samples_leaf,
                     max_features, random_state, min_impurity_decrease), "best")
})

#' @rdname decision_tree
#' @format NULL
#' @usage NULL
#' @export
DecisionTreeRegressor <- list(new = function(criterion = "squared_error",
                                             max_depth = NULL,
                                             min_samples_split = 2,
                                             min_samples_leaf = 1,
                                             max_features = NULL,
                                             random_state = NULL,
                                             min_impurity_decrease = 0) {
  new_tree("DecisionTreeRegressor", "regressor",
           tree_args(criterion, max_depth, min_samples_split, min_samples_leaf,
                     max_features, random_state, min_impurity_decrease), "best")
})

#' @rdname decision_tree
#' @format NULL
#' @usage NULL
#' @export
ExtraTreeClassifier <- list(new = function(criterion = "gini",
                                           max_depth = NULL,
                                           min_samples_split = 2,
                                           min_samples_leaf = 1,
                                           max_features = "sqrt",
                                           random_state = NULL,
                                           min_impurity_decrease = 0) {
  new_tree("ExtraTreeClassifier", "classifier",
           tree_args(criterion, max_depth, min_samples_split, min_samples_leaf,
                     max_features, random_state, min_impurity_decrease),
           "random")
})

#' @rdname decision_tree
#' @format NULL
#' @usage NULL
#' @export
ExtraTreeRegressor <- list(new = function(criterion = "squared_error",
                                          max_depth = NULL,
                                          min_samples_split = 2,
                                          min_samples_leaf = 1,
                                          max_features = 1,
                                          random_state = NULL,
                                          min_impurity_decrease = 0) {
  new_tree("ExtraTreeRegressor", "regressor",
           tree_args(criterion, max_depth, min_samples_split, min_samples_leaf,
                     max_features, random_state, min_impurity_decrease),
           "random")
})
