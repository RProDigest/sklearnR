#' Methods beyond fit, predict and transform
#'
#' Estimators have the same methods as in scikit-learn. These go beyond the
#' ones on each estimator's own page. Call them with `$`, and use
#' `is.function(model$method)` to ask whether a model has one.
#'
#' @section Probabilities and scores:
#' * `$predict_log_proba(X)`: logarithms of `$predict_proba(X)`, for most
#'   classifiers. Discriminant analysis, naive Bayes and `NearestCentroid` work
#'   them out directly, so very unlikely classes do not become `-Inf`.
#' * `$predict_joint_log_proba(X)`: log of prior times likelihood, for naive
#'   Bayes.
#' * `$staged_predict(X)`, `$staged_predict_proba(X)`,
#'   `$staged_decision_function(X)` (gradient boosting and AdaBoost) and
#'   `$staged_score(X, y)` (AdaBoost): results after each boosting stage. The
#'   first three return lists.
#' * `$sample_y(X, n_samples = 1, random_state = 0)`: draws from a
#'   [GaussianProcessRegressor], one column each; from the prior before fitting.
#'
#' @section Learning in batches:
#' `$partial_fit()` adds rows to what a model has learnt, for [StandardScaler],
#' `MiniBatchKMeans`, `Perceptron`, naive Bayes, the SGD models, neural networks
#' and others. Classifiers need all the `classes` on the first call:
#' `$partial_fit(X, y, classes = NULL)`. Sample weights are not provided.
#'
#' @section Output columns:
#' * `$get_feature_names_out(input_features = NULL)`: names of the columns that
#'   `$transform()` gives, for every transformer. Where `$transform()` names its
#'   columns in R's way, these are the same names: `PC1`, `PC2` and so on for
#'   [PCA], where scikit-learn has `pca0` and `pca1`. Otherwise they are
#'   scikit-learn's. In a [Pipeline] names are followed through all the steps.
#' * `$inverse_transform(X)`: back to the original features, for [PCA],
#'   [StandardScaler], [OneHotEncoder], [SimpleImputer] (with
#'   `add_indicator = TRUE`), `FeatureAgglomeration`, [PLSRegression] and others.
#'
#' @section Trees:
#' Node numbers count from 1 and differ from scikit-learn's.
#' * `$apply(X)`: the leaf each row reaches, for trees, forests and gradient
#'   boosting.
#' * `$decision_path(X)`: a sparse matrix (`dgCMatrix`, from 'Matrix') of rows by
#'   nodes, 1 where the row passes through. Forests return a list with this
#'   `indicator` for all trees side by side and `n_nodes_ptr`, where tree `b`
#'   has columns `n_nodes_ptr[b] + 1` to `n_nodes_ptr[b + 1]`.
#' * `$cost_complexity_pruning_path(X, y, sample_weight = NULL)`: `ccp_alphas`
#'   and `impurities` of a tree pruned step by step.
#'
#' @section Neighbour graphs:
#' `$kneighbors_graph(X = NULL, n_neighbors = NULL, mode = "connectivity")` and
#' `$radius_neighbors_graph(X = NULL, radius = NULL, mode = "connectivity")`
#' give a `dgCMatrix` of rows by training rows, holding 1 or, with
#' `mode = "distance"`, the distance. Without `X` the training rows are used and
#' a row is not its own neighbour.
#'
#' @section Elastic net paths:
#' `$path(X, y, l1_ratio = 0.5, eps = 1e-3, n_alphas = 100, alphas = NULL,
#' max_iter = 1000, tol = 1e-4)` of the lasso and elastic net models returns
#' `alphas`, `coefs` and `dual_gaps`. `LassoCV` and `MultiTaskLassoCV` have no
#' `l1_ratio`. The data are used as they are, without an intercept, so centre
#' them first.
#'
#' @section Robust covariance:
#' `$correct_covariance(data)` and `$reweight_covariance(data)` of `MinCovDet`
#' and [EllipticEnvelope] run the last two steps of fitting again. As in
#' scikit-learn they change the model.
#'
#' @name estimator_methods
#' @examples
#' model <- GaussianNB$new()
#' model$partial_fit(iris[1:75, 1:4], iris$Species[1:75],
#'                   classes = levels(iris$Species))
#' model$partial_fit(iris[76:150, 1:4], iris$Species[76:150])
#' model$score(iris[1:4], iris$Species)
#'
#' pipe <- Pipeline$new(list(StandardScaler$new(), PCA$new(2)))$fit(iris[1:4])
#' pipe$get_feature_names_out()
#' head(pipe$inverse_transform(pipe$transform(iris[1:4])), 3)
NULL

# Methods that many estimators share, and the longer ones of single families.
# new_estimator() calls shared_methods() last, so an estimator only needs code
# of its own where scikit-learn's does something else.

shared_methods <- function(obj, check) {
  if (obj$name %in% logs_probabilities && is.function(obj$predict_proba) &&
      !is.function(obj$predict_log_proba)) {
    obj$predict_log_proba <- function(X) log(obj$predict_proba(X))
  }
  count <- output_counts[[obj$name]]
  if (!is.null(count)) {
    set_names_out(obj, function(names) output_names(obj, count(obj)))
  }
}

# scikit-learn gives predict_log_proba() to these classifiers, not to all.
# Others that have it define it themselves.
logs_probabilities <- c(
  "AdaBoostClassifier", "BaggingClassifier", "DecisionTreeClassifier",
  "ExtraTreeClassifier", "ExtraTreesClassifier", "GradientBoostingClassifier",
  "LogisticRegression", "LogisticRegressionCV", "MLPClassifier",
  "RandomForestClassifier")

# Logarithms of softmax(), without underflow for very unlikely classes
log_softmax <- function(eta) {
  eta <- as.matrix(eta)
  top <- apply(eta, 1, max)
  eta - (top + log(rowSums(exp(eta - top))))
}

log_proba_from <- function(obj, scores) {
  out <- log_softmax(scores)
  dimnames(out) <- list(rownames(out), obj$classes_)
  out
}

# Names of output columns ----------------------------------------------------

# `f` turns input names into output names. $.names_out() is f() itself, for
# pipelines; $get_feature_names_out() first checks the names it is given.
set_names_out <- function(obj, f) {
  obj$.names_out <- function(names) {
    if (is.null(obj$n_features_in_)) stop("Call fit first", call. = FALSE)
    as.character(f(names))
  }
  obj$get_feature_names_out <- function(input_features = NULL) {
    if (is.null(obj$n_features_in_)) stop("Call fit first", call. = FALSE)
    obj$.names_out(check_names_in(obj, input_features))
  }
}

check_names_in <- function(obj, input_features) {
  if (is.null(input_features)) return(fs_names(obj))
  if (!is.character(input_features) ||
      length(input_features) != obj$n_features_in_ ||
      (!is.null(obj$feature_names_in_) &&
       !identical(input_features, obj$feature_names_in_))) {
    stop("input_features must match the feature names seen in fit",
         call. = FALSE)
  }
  input_features
}

# Names for k generated columns: those that transform() gives them in R, counted
# from 1, or else scikit-learn's, which are the class name counted from 0
output_names <- function(obj, k) {
  own <- column_prefixes[obj$name]
  if (!k) return(character())
  if (!is.na(own)) return(paste0(own, seq_len(k)))
  paste0(tolower(obj$name), seq_len(k) - 1)
}

column_prefixes <- c(
  PCA = "PC", IncrementalPCA = "PC", SparsePCA = "SPC",
  MiniBatchSparsePCA = "SPC", TruncatedSVD = "SV", FactorAnalysis = "F",
  FastICA = "IC", Isomap = "isomap", LocallyLinearEmbedding = "lle",
  StackingClassifier = "stack", StackingRegressor = "stack")

# How many columns transform() returns, for estimators that name them after
# themselves (scikit-learn's ClassNamePrefixFeaturesOutMixin)
output_counts <- local({
  rows <- function(what) function(obj) nrow(obj[[what]])
  columns <- function(what) function(obj) ncol(obj[[what]])
  c(
    sapply(c("BernoulliRBM", "DictionaryLearning", "FactorAnalysis", "FastICA",
             "IncrementalPCA", "LatentDirichletAllocation",
             "MiniBatchDictionaryLearning", "MiniBatchNMF",
             "MiniBatchSparsePCA", "NMF", "PCA", "SparsePCA", "TruncatedSVD"),
           function(name) rows("components_"), simplify = FALSE),
    sapply(c("KMeans", "BisectingKMeans", "MiniBatchKMeans"),
           function(name) rows("cluster_centers_"), simplify = FALSE),
    sapply(c("Isomap", "LocallyLinearEmbedding", "TSNE"),
           function(name) columns("embedding_"), simplify = FALSE),
    sapply(c("CCA", "PLSCanonical", "PLSRegression", "PLSSVD"),
           function(name) columns("x_weights_"), simplify = FALSE),
    list(Birch = rows("subcluster_centers_"),
         FeatureAgglomeration = function(obj) obj$n_clusters_,
         IsotonicRegression = function(obj) 1,
         KernelPCA = function(obj) length(obj$eigenvalues_),
         KNeighborsTransformer = function(obj) obj$n_samples_fit_,
         RadiusNeighborsTransformer = function(obj) obj$n_samples_fit_,
         SparseCoder = function(obj) nrow(as.matrix(obj$params$dictionary)))
  )
})

# Going back to the original features ----------------------------------------

# A numeric matrix of transformed rows with the expected number of columns
transformed_rows <- function(X, columns, missing = FALSE) {
  X <- as.matrix(X)
  if (!is.numeric(X) || any(if (missing) is.infinite(X) else !is.finite(X))) {
    stop("X must be a ", if (!missing) "complete ", "numeric matrix",
         call. = FALSE)
  }
  if (ncol(X) != columns) {
    stop("X must have ", columns, " columns, not ", ncol(X), call. = FALSE)
  }
  X
}

need_fit <- function(obj) {
  if (is.null(obj$n_features_in_)) stop("Call fit first", call. = FALSE)
}

# Learning in batches -----------------------------------------------------------

# Validate one batch; the first one fixes the number and names of the features
batch_input <- function(obj, check, X) {
  if (!is.null(obj$n_features_in_)) return(check(X))
  X <- features(X)
  obj$n_features_in_ <- ncol(X)
  obj$feature_names_in_ <- colnames(X)
  X
}

# The batch's target as a factor over all the classes, which the first call to
# partial_fit() must name
batch_target <- function(obj, X, y, classes) {
  check_target(X, y)
  if (is.null(obj$classes_)) {
    if (is.null(classes)) {
      stop("classes must be given on the first call to partial_fit",
           call. = FALSE)
    }
    known <- class_labels(classes)
    if (length(known) < 2) {
      stop("A classifier needs at least two classes", call. = FALSE)
    }
  } else {
    known <- obj$classes_
    if (!is.null(classes) &&
        !identical(as.character(class_labels(classes)), as.character(known))) {
      stop("classes do not match those of the first call", call. = FALSE)
    }
  }
  if (!all(as.character(y) %in% as.character(known))) {
    stop("y holds a label not in classes", call. = FALSE)
  }
  list(y = factor(as.character(y), levels = as.character(known)),
       classes = known)
}

# Mean and variance of old and new rows together
pool_moments <- function(n_old, mean_old, var_old, X) {
  n <- nrow(X)
  if (n == 0) return(list(n = n_old, mean = mean_old, var = var_old))
  mean <- colMeans(X)
  var <- colMeans(sweep(X, 2, mean)^2)
  if (n_old == 0) return(list(n = n, mean = mean, var = var))
  total <- n_old + n
  list(n = total, mean = (n_old * mean_old + n * mean) / total,
       var = (n_old * var_old + n * var +
                n_old * n / total * (mean_old - mean)^2) / total)
}

# Trees -------------------------------------------------------------------------

# A sparse matrix of rows by nodes, 1 where a row passes through the node.
# `left` and `right` hold 0 for leaves.
tree_paths <- function(left, right, leaf) {
  parent <- integer(length(left))
  inner <- which(left > 0)
  parent[left[inner]] <- inner
  parent[right[inner]] <- inner
  ends <- unique(leaf)
  chains <- lapply(ends, function(node) {
    path <- integer()
    while (node > 0) {
      path <- c(path, node)
      node <- parent[node]
    }
    path
  })
  mine <- chains[match(leaf, ends)]
  nodes <- unlist(mine)
  neighbour_graph(rep(seq_along(leaf), lengths(mine)), nodes,
                  rep(1, length(nodes)), length(leaf), length(left))
}

tree_children <- function(tree) {
  inner <- tree$feature > 0
  list(left = ifelse(inner, tree$left, 0L),
       right = ifelse(inner, tree$right, 0L))
}

# The paths through several trees side by side, as scikit-learn's forests
forest_paths <- function(children, leaves) {
  each <- lapply(seq_along(children), function(b) {
    tree_paths(children[[b]]$left, children[[b]]$right, leaves[, b])
  })
  list(indicator = do.call(cbind, each),
       n_nodes_ptr = c(0, cumsum(vapply(each, ncol, 0))))
}

tree_ensemble_methods <- function(obj, check) {
  leaves <- function(X) {
    if (is.null(obj$estimators_)) stop("Call fit first", call. = FALSE)
    matrix(vapply(obj$estimators_, function(t) tree_apply(t, X),
                  integer(nrow(X))), nrow(X))
  }
  obj$apply <- function(X) leaves(check(X))
  obj$decision_path <- function(X) {
    forest_paths(lapply(obj$estimators_, tree_children), leaves(check(X)))
  }
}

# The same for forests grown by 'randomForest'
random_forest_methods <- function(obj, check) {
  leaves <- function(X) {
    p <- stats::predict(obj$forest_, X, nodes = TRUE)
    unname(matrix(as.integer(attr(p, "nodes")), nrow(X)))
  }
  obj$apply <- function(X) leaves(check(X))
  obj$decision_path <- function(X) {
    X <- check(X)
    f <- obj$forest_$forest
    children <- lapply(seq_len(f$ntree), function(b) {
      used <- seq_len(f$ndbigtree[b])
      if (is.null(f$treemap)) {
        list(left = f$leftDaughter[used, b], right = f$rightDaughter[used, b])
      } else {
        list(left = f$treemap[used, 1, b], right = f$treemap[used, 2, b])
      }
    })
    forest_paths(children, leaves(X))
  }
}

# Minimal cost-complexity pruning: repeatedly turn the node whose branch gains
# least per extra leaf into a leaf, and record the alpha at which that happens
pruning_path <- function(tree) {
  k <- length(tree$feature)
  left <- tree$left
  right <- tree$right
  inner <- tree$feature > 0
  risk <- tree$weight * tree$impurity / tree$weight[1]
  # ties go to the first node in scikit-learn's depth-first order
  rank <- integer(k)
  stack <- 1L
  for (i in seq_len(k)) {
    node <- stack[length(stack)]
    stack <- stack[-length(stack)]
    rank[node] <- i
    if (inner[node]) stack <- c(stack, right[node], left[node])
  }
  branch <- risk
  leaves <- rep(1, k)
  parent <- integer(k)
  for (node in rev(which(inner))) {              # children follow their parents
    branch[node] <- branch[left[node]] + branch[right[node]]
    leaves[node] <- leaves[left[node]] + leaves[right[node]]
    parent[c(left[node], right[node])] <- node
  }
  alphas <- 0
  impurities <- branch[1]
  below <- function(node) {
    if (!inner[node]) return(node)
    c(node, below(left[node]), below(right[node]))
  }
  while (inner[1]) {
    open <- which(inner)
    open <- open[order(rank[open])]
    alpha <- (risk[open] - branch[open]) / (leaves[open] - 1)
    weakest <- open[which.min(alpha)]
    alphas <- c(alphas, min(alpha))
    gain <- risk[weakest] - branch[weakest]
    lost <- leaves[weakest] - 1
    inner[below(weakest)] <- FALSE
    node <- weakest
    while (node > 0) {
      branch[node] <- branch[node] + gain
      leaves[node] <- leaves[node] - lost
      node <- parent[node]
    }
    impurities <- c(impurities, branch[1])
  }
  list(ccp_alphas = alphas, impurities = impurities)
}

# Boosting ----------------------------------------------------------------------

# Raw predictions after each stage of gradient boosting
gb_stages <- function(self, X) {
  if (is.null(self$estimators_)) stop("Call fit first", call. = FALSE)
  Fm <- matrix(self$init_, nrow(X), length(self$init_), byrow = TRUE)
  lapply(self$estimators_, function(stage) {
    for (j in seq_along(stage)) {
      t <- stage[[j]]
      Fm[, j] <<- Fm[, j] +
        self$params$learning_rate * t$value[tree_apply(t, X), 1]
    }
    Fm
  })
}

# Leaves reached: rows by stages and, for the classifier, by trees per stage
gb_apply <- function(self, X, classify) {
  if (is.null(self$estimators_)) stop("Call fit first", call. = FALSE)
  k <- length(self$estimators_[[1]])
  out <- vapply(seq_len(k), function(j) {
    vapply(self$estimators_, function(stage) {
      tree_apply(stage[[j]], X)
    }, integer(nrow(X)))
  }, integer(nrow(X) * length(self$estimators_)))
  shape <- c(nrow(X), length(self$estimators_))
  array(out, if (classify) c(shape, k) else shape)
}

gb_staged_methods <- function(obj, check, classify) {
  obj$apply <- function(X) gb_apply(obj, check(X), classify)
  if (!classify) {
    obj$staged_predict <- function(X) {
      lapply(gb_stages(obj, check(X)), function(Fm) Fm[, 1])
    }
    return(invisible())
  }
  obj$staged_decision_function <- function(X) {
    lapply(gb_stages(obj, check(X)), function(Fm) {
      if (ncol(Fm) == 1) Fm[, 1] else Fm
    })
  }
  staged_class_methods(obj, gb_proba)
}

gb_proba <- function(obj, d) {
  if (is.null(dim(d))) cbind(stats::plogis(-d), stats::plogis(d)) else
    softmax(d)
}

ada_proba <- function(obj, d) {
  if (is.null(dim(d))) softmax(cbind(-d, d) / 2) else softmax(d / (ncol(d) - 1))
}

# staged_predict_proba() and staged_predict() from staged_decision_function()
staged_class_methods <- function(obj, proba) {
  obj$staged_predict_proba <- function(X) {
    lapply(obj$staged_decision_function(X), function(d) {
      p <- proba(obj, d)
      dimnames(p) <- list(NULL, obj$classes_)
      p
    })
  }
  obj$staged_predict <- function(X) {
    lapply(obj$staged_decision_function(X), function(d) {
      obj$classes_[if (is.null(dim(d))) (d > 0) + 1 else
        max.col(d, ties.method = "first")]
    })
  }
}

# The score of each stage's predictions
add_staged_score <- function(obj, metric) {
  obj$staged_score <- function(X, y) {
    vapply(obj$staged_predict(X), function(p) metric(y, p), 0)
  }
}

# Neighbour graphs --------------------------------------------------------------

neighbour_graph_methods <- function(obj) {
  # which rows are neighbours, or how far away
  graph <- function(found, mode) {
    neighbour_graph(rep(seq_along(found$indices), lengths(found$indices)),
                    unlist(found$indices),
                    if (mode == "distance") unlist(found$distances) else
                      rep(1, sum(lengths(found$indices))),
                    length(found$indices), obj$n_samples_fit_)
  }
  by_row <- function(M) lapply(seq_len(nrow(M)), function(i) M[i, ])
  if (!is.null(obj$params$n_neighbors)) {
    obj$kneighbors_graph <- function(X = NULL, n_neighbors = NULL,
                                     mode = "connectivity") {
      check_mode(mode)
      nn <- obj$kneighbors(X, n_neighbors)
      graph(lapply(nn, by_row), mode)
    }
  }
  if (!is.null(obj$params$radius)) {
    obj$radius_neighbors_graph <- function(X = NULL, radius = NULL,
                                           mode = "connectivity") {
      check_mode(mode)
      graph(obj$radius_neighbors(X, radius), mode)
    }
  }
}

# Elastic net paths -------------------------------------------------------------

# scikit-learn's enet_path(): the data are used as they are, without an
# intercept, and each fit starts from the one before
enet_path_method <- function(obj, multi, lasso = FALSE) {
  path <- function(X, y, l1_ratio, eps, n_alphas, alphas, max_iter, tol) {
    X <- features(X)
    if (multi) lcv_need_matrix(y, obj$name) else check_target(X, y)
    Y <- lcv_response(y)
    if (!is.numeric(Y) || nrow(Y) != nrow(X) || any(!is.finite(Y))) {
      stop("Expected a finite numeric response with one row per row",
           call. = FALSE)
    }
    lcv_check_enet(list(l1_ratio = l1_ratio, max_iter = max_iter, tol = tol,
                        fit_intercept = FALSE))
    prep <- lcv_prepare(X, Y, FALSE)
    if (is.null(alphas)) {
      check_positive(eps, "eps")
      stopifnot(is_count(n_alphas))
      alphas <- lcv_alpha_grid(prep, l1_ratio, eps, n_alphas)
    } else {
      if (!is.numeric(alphas) || any(!is.finite(alphas)) || any(alphas < 0)) {
        stop("alphas must be non-negative numbers", call. = FALSE)
      }
      alphas <- sort(alphas, decreasing = TRUE)
    }
    coefs <- array(0, c(ncol(Y), ncol(X), length(alphas)),
                   list(colnames(Y), colnames(X), NULL))
    gaps <- numeric(length(alphas))
    W <- NULL
    for (a in seq_along(alphas)) {
      fit <- lcv_enet(prep, alphas[a], l1_ratio, max_iter, tol, W, obj$name)
      W <- fit$W
      coefs[, , a] <- t(W)
      gaps[a] <- fit$gap / nrow(X)
    }
    if (!multi) {
      coefs <- matrix(coefs, ncol(X), length(alphas),
                      dimnames = list(colnames(X), NULL))
    }
    list(alphas = alphas, coefs = coefs, dual_gaps = gaps)
  }
  obj$path <- if (lasso) {
    function(X, y, eps = 1e-3, n_alphas = 100, alphas = NULL, max_iter = 1000,
             tol = 1e-4) {
      path(X, y, 1, eps, n_alphas, alphas, max_iter, tol)
    }
  } else {
    function(X, y, l1_ratio = 0.5, eps = 1e-3, n_alphas = 100, alphas = NULL,
             max_iter = 1000, tol = 1e-4) {
      path(X, y, l1_ratio, eps, n_alphas, alphas, max_iter, tol)
    }
  }
}
