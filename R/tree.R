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
  criterion <- params$criterion
  max_depth <- if (is.null(params$max_depth)) Inf else params$max_depth
  min_split <- params$min_samples_split
  min_leaf <- params$min_samples_leaf
  min_decrease <- params$min_impurity_decrease
  n_total <- sum(w)
  p <- ncol(X)
  max_features <- resolve_max_features(params$max_features, p)
  stats_of <- function(rows) {
    if (regression) {
      ww <- w[rows]
      return(matrix(c(sum(ww), sum(ww * y[rows]), sum(ww * y[rows]^2)), 1))
    }
    matrix(vapply(seq_len(n_classes), function(k) sum(w[rows][y[rows] == k]),
                  0), 1)
  }
  value_of <- function(s) {
    if (regression) return(s[1, 2] / s[1, 1])
    s[1, ] / sum(s)
  }
  nodes <- list(feature = integer(), threshold = numeric(), left = integer(),
                right = integer(), n = integer(), weight = numeric(),
                impurity = numeric(), depth = integer())
  values <- list()
  importances <- numeric(p)
  add_node <- function(rows, depth) {
    s <- stats_of(rows)
    id <- length(nodes$feature) + 1L
    nodes$feature[id] <<- 0L
    nodes$threshold[id] <<- NA_real_
    nodes$left[id] <<- NA_integer_
    nodes$right[id] <<- NA_integer_
    nodes$n[id] <<- length(rows)
    nodes$weight[id] <<- sum(w[rows])
    nodes$impurity[id] <<- node_impurity(s, criterion)
    nodes$depth[id] <<- depth
    values[[id]] <<- value_of(s)
    id
  }
  root <- add_node(seq_len(nrow(X)), 0L)
  queue <- list(list(id = root, rows = seq_len(nrow(X))))
  while (length(queue)) {
    item <- queue[[1]]
    queue <- queue[-1]
    id <- item$id
    rows <- item$rows
    n <- length(rows)
    if (nodes$depth[id] >= max_depth || n < min_split || n < 2 * min_leaf ||
        nodes$impurity[id] <= 1e-7) next
    best <- find_split(X, y, w, rows, regression, n_classes, criterion,
                       min_leaf, max_features, splitter)
    if (is.null(best)) next
    wt <- nodes$weight[id]
    decrease <- wt / n_total * (nodes$impurity[id] - best$child_impurity)
    if (decrease + 1e-7 < min_decrease) next
    go_left <- X[rows, best$feature] <= best$threshold
    left <- add_node(rows[go_left], nodes$depth[id] + 1L)
    right <- add_node(rows[!go_left], nodes$depth[id] + 1L)
    nodes$feature[id] <- best$feature
    nodes$threshold[id] <- best$threshold
    nodes$left[id] <- left
    nodes$right[id] <- right
    importances[best$feature] <- importances[best$feature] +
      wt * nodes$impurity[id] - nodes$weight[left] * nodes$impurity[left] -
      nodes$weight[right] * nodes$impurity[right]
    queue <- c(queue, list(list(id = left, rows = rows[go_left]),
                           list(id = right, rows = rows[!go_left])))
  }
  nodes$value <- do.call(rbind, lapply(values, function(v) matrix(v, 1)))
  nodes$raw_importances <- importances
  total <- sum(importances)
  nodes$importances <- if (total > 0) importances / total else importances
  nodes
}

find_split <- function(X, y, w, rows, regression, n_classes, criterion,
                       min_leaf, max_features, splitter) {
  n <- length(rows)
  best <- NULL
  best_score <- -Inf
  visited <- 0
  for (f in sample.int(ncol(X))) {
    x <- X[rows, f]
    lo <- min(x)
    hi <- max(x)
    if (hi <= lo + 1e-7) next
    visited <- visited + 1
    if (splitter == "random") {
      t <- stats::runif(1, lo, hi)
      if (t == hi) t <- lo
      left <- x <= t
      nl <- sum(left)
      if (nl >= min_leaf && n - nl >= min_leaf) {
        imp <- split_impurity(y[rows], w[rows], left, regression, n_classes,
                              criterion)
        if (-imp > best_score) {
          best_score <- -imp
          best <- list(feature = f, threshold = t, child_impurity = imp)
        }
      }
    } else {
      o <- order(x)
      xs <- x[o]
      ys <- y[rows][o]
      ws <- w[rows][o]
      pos <- which(xs[-1] > xs[-n] + 1e-7)
      pos <- pos[pos >= min_leaf & pos <= n - min_leaf]
      if (length(pos)) {
        if (regression) {
          cw <- cumsum(ws)
          cs <- cumsum(ws * ys)
          cq <- cumsum(ws * ys^2)
          L <- cbind(cw, cs, cq)[pos, , drop = FALSE]
          R <- sweep(-L, 2, c(cw[n], cs[n], cq[n]), "+")
          wl <- L[, 1]
          wr <- R[, 1]
        } else {
          onehot <- matrix(0, n, n_classes)
          onehot[cbind(seq_len(n), ys)] <- ws
          C <- apply(onehot, 2, cumsum)
          if (n == 1) C <- matrix(C, 1)
          L <- C[pos, , drop = FALSE]
          R <- sweep(-L, 2, C[n, ], "+")
          wl <- rowSums(L)
          wr <- rowSums(R)
        }
        imp <- (wl * node_impurity(L, criterion) +
                  wr * node_impurity(R, criterion)) / (wl + wr)
        k <- which.min(imp)
        if (-imp[k] > best_score + 1e-12) {
          best_score <- -imp[k]
          i <- pos[k]
          t <- (xs[i] + xs[i + 1]) / 2
          if (t == xs[i + 1]) t <- xs[i]
          best <- list(feature = f, threshold = t, child_impurity = imp[k])
        }
      }
    }
    if (visited >= max_features) break
  }
  best
}

split_impurity <- function(y, w, left, regression, n_classes, criterion) {
  side <- function(m) {
    if (regression) {
      matrix(c(sum(w[m]), sum(w[m] * y[m]), sum(w[m] * y[m]^2)), 1)
    } else {
      matrix(vapply(seq_len(n_classes), function(k) sum(w[m][y[m] == k]), 0), 1)
    }
  }
  wl <- sum(w[left])
  wr <- sum(w[!left])
  (wl * node_impurity(side(left), criterion) +
     wr * node_impurity(side(!left), criterion)) / (wl + wr)
}

tree_apply <- function(tree, X) {
  node <- rep(1L, nrow(X))
  repeat {
    internal <- tree$feature[node] > 0
    if (!any(internal)) break
    i <- which(internal)
    f <- tree$feature[node[i]]
    go <- X[cbind(i, f)] <= tree$threshold[node[i]]
    node[i] <- ifelse(go, tree$left[node[i]], tree$right[node[i]])
  }
  node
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
    fit = function(X, y, params) {
      params <- tree_params_check(params, regression)
      tree <- with_seed(params$random_state, grow_tree(
        X, if (regression) y else as.integer(y), rep(1, nrow(X)), params,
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
