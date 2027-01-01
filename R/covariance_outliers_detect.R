# Outlier and novelty detection, kernel density, restricted Boltzmann machine

# Distances computed coordinate by coordinate (as scikit-learn's KD tree does)
# rather than through the expanded square, so near-duplicate rows keep their
# small distances exactly
co_distances <- function(A, B, metric = "euclidean", p = 2) {
  if (metric == "minkowski" && p == 2) metric <- "euclidean"
  if (metric == "minkowski" && p == 1) metric <- "manhattan"
  if (!metric %in% c("euclidean", "manhattan", "chebyshev", "minkowski")) {
    return(pairwise_distances(A, B, metric, p))
  }
  D <- matrix(0, nrow(A), nrow(B))
  for (k in seq_len(ncol(A))) {
    d <- abs(outer(A[, k], B[, k], "-"))
    D <- switch(metric,
      euclidean = D + d^2,
      manhattan = D + d,
      chebyshev = pmax(D, d),
      minkowski = D + d^p)
  }
  switch(metric, euclidean = sqrt(D), minkowski = D^(1 / p), D)
}

# Isolation forest --------------------------------------------------------------

# Average path length of an unsuccessful search in a binary search tree of n
# rows: scikit-learn's c(n)
co_average_path_length <- function(n) {
  out <- numeric(length(n))
  out[n == 2] <- 1
  big <- n > 2
  out[big] <- 2 * (log(n[big] - 1) + 0.5772156649015329) - 2 * (n[big] - 1) / n[big]
  out
}

# One isolation tree, grown on the rows of X by random splits as
# ExtraTreeRegressor(max_features = 1, splitter = "random") grows it
co_isolation_tree <- function(X, max_depth) {
  nodes <- list(feature = integer(), threshold = numeric(), left = integer(),
                right = integer(), n = integer(), depth = integer())
  queue <- list(list(rows = seq_len(nrow(X)), depth = 0L, parent = 0L,
                     side = ""))
  id <- 0L
  while (length(queue)) {
    item <- queue[[length(queue)]]
    queue[[length(queue)]] <- NULL
    id <- id + 1L
    rows <- item$rows
    nodes$n[id] <- length(rows)
    nodes$depth[id] <- item$depth
    nodes$feature[id] <- 0L
    nodes$threshold[id] <- NA_real_
    nodes$left[id] <- nodes$right[id] <- 0L
    if (item$parent > 0) {
      if (item$side == "left") nodes$left[item$parent] <- id else
        nodes$right[item$parent] <- id
    }
    if (item$depth >= max_depth || length(rows) < 2) next
    chosen <- 0L
    for (f in sample.int(ncol(X))) {
      r <- range(X[rows, f])
      if (r[2] > r[1] + 1e-7) {
        chosen <- f
        break
      }
    }
    if (!chosen) next
    t <- stats::runif(1, r[1], r[2])
    if (t == r[2]) t <- r[1]
    nodes$feature[id] <- chosen
    nodes$threshold[id] <- t
    go_left <- X[rows, chosen] <= t
    queue[[length(queue) + 1]] <- list(rows = rows[!go_left],
                                       depth = item$depth + 1L, parent = id,
                                       side = "right")
    queue[[length(queue) + 1]] <- list(rows = rows[go_left],
                                       depth = item$depth + 1L, parent = id,
                                       side = "left")
  }
  nodes$path <- nodes$depth + co_average_path_length(nodes$n)
  nodes
}

# Path length of each row of X through one tree, leaf correction included
co_tree_path <- function(tree, X) {
  node <- rep(1L, nrow(X))
  repeat {
    inner <- which(tree$feature[node] > 0)
    if (!length(inner)) break
    at <- node[inner]
    left <- X[cbind(inner, tree$feature[at])] <= tree$threshold[at]
    node[inner] <- ifelse(left, tree$left[at], tree$right[at])
  }
  tree$path[node]
}

co_iforest_scores <- function(self, X) {
  depth <- numeric(nrow(X))
  for (i in seq_along(self$estimators_)) {
    cols <- self$estimators_features_[[i]]
    depth <- depth + co_tree_path(self$estimators_[[i]], X[, cols, drop = FALSE])
  }
  denominator <- length(self$estimators_) *
    co_average_path_length(self$max_samples_)
  -2^(-if (denominator != 0) depth / denominator else 1)
}

co_sample_count <- function(value, n, what) {
  if (is.integer(value) || (is_count(value) && value > 1)) {
    if (!is_count(value)) {
      stop(what, " must be a whole number of at least 1", call. = FALSE)
    }
    return(value)
  }
  if (is.numeric(value) && length(value) == 1 && is.finite(value) &&
      value > 0 && value <= 1) {
    return(as.integer(value * n))
  }
  stop(what, " must be \"auto\", a fraction in (0, 1] or a whole number",
       call. = FALSE)
}

#' Isolation forest
#'
#' `sklearn.ensemble.IsolationForest`: an ensemble of random isolation trees.
#' Each tree splits a subsample of rows on random features at random
#' thresholds until every row is alone or the depth reaches
#' `ceiling(log2(max_samples))`; rows that are isolated in few splits are
#' anomalies. The score of a row is `-2^(-E[h] / c(max_samples))`, where `h` is
#' its path length (plus `c(n)` for a leaf holding `n` rows) and `c(n)` is the
#' average path length of an unsuccessful binary search, as in scikit-learn.
#' `$predict()` gives 1 for inliers and -1 for outliers.
#'
#' Trees are grown with R's generator, so scores agree with scikit-learn's
#' statistically (their ranking of rows), not tree by tree. `warm_start`,
#' `n_jobs`, `verbose` and sample weights are not provided.
#'
#' @section Construction:
#' `IsolationForest$new(n_estimators = 100, max_samples = "auto",
#' contamination = "auto", max_features = 1, bootstrap = FALSE,
#' random_state = NULL)`
#'
#' * `max_samples`: `"auto"` (256 rows or all of them, whichever is fewer), a
#'   whole number of rows or a fraction of the rows.
#' * `contamination`: `"auto"` (offset -0.5, as in the original paper) or the
#'   expected share of outliers in (0, 0.5\], which sets `offset_` to that
#'   quantile of the training scores.
#' * `max_features`: a whole number of features, or a fraction of them, drawn
#'   without replacement for each tree.
#'
#' @section Methods:
#' `$fit(X)`, `$predict(X)`, `$fit_predict(X)`, `$decision_function(X)`
#' (`score_samples` minus `offset_`; negative for outliers),
#' `$score_samples(X)` (the opposite of the anomaly score: lower is more
#' abnormal), `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `estimators_` (the trees), `estimators_features_` and `estimators_samples_`
#' (1-based columns and rows used by each tree), `max_samples_`, `offset_`,
#' `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' X <- rbind(as.matrix(iris[1:50, 1:2]), c(7, 2), c(3, 5))
#' forest <- IsolationForest$new(n_estimators = 50, random_state = 1)$fit(X)
#' tail(forest$score_samples(X))
#' tail(forest$predict(X))
IsolationForest <- list(new = function(n_estimators = 100,
                                       max_samples = "auto",
                                       contamination = "auto",
                                       max_features = 1, bootstrap = FALSE,
                                       random_state = NULL) {
  new_estimator(
    "IsolationForest", "unsupervised",
    list(n_estimators = n_estimators, max_samples = max_samples,
         contamination = contamination, max_features = max_features,
         bootstrap = bootstrap, random_state = random_state),
    fit = function(X, y, params) {
      if (!is_count(params$n_estimators)) {
        stop("n_estimators must be a whole number of at least 1",
             call. = FALSE)
      }
      co_flag(params$bootstrap, "bootstrap")
      co_check_contamination(params$contamination)
      n <- nrow(X)
      if (identical(params$max_samples, "auto")) {
        max_samples <- min(256L, n)
      } else {
        max_samples <- co_sample_count(params$max_samples, n, "max_samples")
        if (max_samples > n) {
          warning("max_samples (", max_samples, ") is greater than the total ",
                  "number of samples (", n, "). max_samples will be set to ",
                  "n_samples for estimation.", call. = FALSE)
          max_samples <- n
        }
      }
      if (max_samples < 1) {
        stop("max_samples gives no rows to fit on", call. = FALSE)
      }
      n_features <- split_features(params$max_features, ncol(X))
      max_depth <- ceiling(log2(max(max_samples, 2)))
      fitted <- with_seed(params$random_state, {
        lapply(seq_len(params$n_estimators), function(i) {
          cols <- if (n_features < ncol(X)) {
            sample.int(ncol(X), n_features)
          } else {
            seq_len(ncol(X))
          }
          rows <- sample.int(n, max_samples, replace = params$bootstrap)
          list(tree = co_isolation_tree(X[rows, cols, drop = FALSE], max_depth),
               cols = cols, rows = rows)
        })
      })
      out <- list(estimators_ = lapply(fitted, `[[`, "tree"),
                  estimators_features_ = lapply(fitted, `[[`, "cols"),
                  estimators_samples_ = lapply(fitted, `[[`, "rows"),
                  max_samples_ = max_samples)
      out$offset_ <- if (identical(params$contamination, "auto")) -0.5 else
        unname(stats::quantile(co_iforest_scores(out, X),
                               params$contamination, type = 7))
      out
    },
    extra = function(obj, check) {
      obj$score_samples <- function(X) co_iforest_scores(obj, check(X))
      obj$decision_function <- function(X) obj$score_samples(X) - obj$offset_
      obj$predict <- function(X) ifelse(obj$decision_function(X) < 0, -1L, 1L)
      obj$fit_predict <- function(X, y = NULL) obj$fit(X)$predict(X)
    }
  )
})

# Local outlier factor ------------------------------------------------------------

co_lrd <- function(self, dist, index) {
  dist_k <- matrix(self$k_distances_[index], nrow(index))
  reach <- pmax(dist, dist_k)
  1 / (rowMeans(reach) + 1e-10)
}

co_lof_neighbours <- function(self, X = NULL) {
  D <- co_distances(if (is.null(X)) self$fit_X_ else X, self$fit_X_,
                    self$params$metric, self$params$p)
  if (is.null(X)) diag(D) <- Inf
  nearest(D, self$n_neighbors_)
}

#' Local outlier factor
#'
#' `sklearn.neighbors.LocalOutlierFactor`: compares the local density of each
#' row, measured by reachability distances to its `n_neighbors` nearest
#' neighbours, with the densities of those neighbours. Distances are computed
#' exactly by brute force; ties in distance go to the earlier training row.
#' Outliers get -1 and inliers 1.
#'
#' With `novelty = FALSE` (outlier detection) the model scores its own
#' training rows: use `$fit_predict()` and `negative_outlier_factor_`. With
#' `novelty = TRUE` (novelty detection) it scores new rows through
#' `$predict()`, `$decision_function()` and `$score_samples()`; as in
#' scikit-learn, each mode refuses the other mode's methods.
#'
#' @section Construction:
#' `LocalOutlierFactor$new(n_neighbors = 20, algorithm = "auto",
#' leaf_size = 30, metric = "minkowski", p = 2, metric_params = NULL,
#' contamination = "auto", novelty = FALSE, n_jobs = NULL)`
#'
#' * `metric`: `"minkowski"` (with power `p`), `"euclidean"`, `"manhattan"`,
#'   `"chebyshev"`, `"cosine"` or `"sqeuclidean"`.
#' * `contamination`: `"auto"` (offset -1.5) or the expected share of outliers
#'   in (0, 0.5\].
#' * `algorithm`, `leaf_size` and `n_jobs` are accepted for compatibility;
#'   `metric_params` must be `NULL`.
#'
#' @section Methods:
#' `$fit(X)`, `$fit_predict(X)` (outlier detection),
#' `$predict(X)`, `$decision_function(X)` and `$score_samples(X)` (novelty
#' detection), `$kneighbors(X = NULL, n_neighbors = NULL)`,
#' `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `negative_outlier_factor_` (minus the LOF of each training row; lower is
#' more abnormal), `offset_`, `n_neighbors_`, `n_samples_fit_`, `fit_X_`,
#' `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' X <- rbind(as.matrix(iris[1:50, 1:2]), c(7, 2))
#' lof <- LocalOutlierFactor$new(n_neighbors = 10)
#' tail(lof$fit_predict(X))
#' tail(lof$negative_outlier_factor_)
#' novel <- LocalOutlierFactor$new(novelty = TRUE)$fit(iris[1:50, 1:2])
#' novel$predict(data.frame(Sepal.Length = c(5, 7), Sepal.Width = c(3.4, 2)))
LocalOutlierFactor <- list(new = function(n_neighbors = 20, algorithm = "auto",
                                          leaf_size = 30, metric = "minkowski",
                                          p = 2, metric_params = NULL,
                                          contamination = "auto",
                                          novelty = FALSE, n_jobs = NULL) {
  new_estimator(
    "LocalOutlierFactor", "unsupervised",
    list(n_neighbors = n_neighbors, algorithm = algorithm,
         leaf_size = leaf_size, metric = metric, p = p,
         metric_params = metric_params, contamination = contamination,
         novelty = novelty, n_jobs = n_jobs),
    fit = function(X, y, params) {
      if (!is_count(params$n_neighbors)) {
        stop("n_neighbors must be a whole number of at least 1", call. = FALSE)
      }
      neighbour_params(params)
      check_positive(params$p, "p")
      if (!is.null(params$metric_params)) {
        stop("metric_params is not supported", call. = FALSE)
      }
      co_check_contamination(params$contamination)
      co_flag(params$novelty, "novelty")
      n <- nrow(X)
      if (n < 2) stop("LocalOutlierFactor needs at least two rows",
                      call. = FALSE)
      if (params$n_neighbors > n) {
        warning("n_neighbors (", params$n_neighbors, ") is greater than the ",
                "total number of samples (", n, "). n_neighbors will be set ",
                "to (n_samples - 1) for estimation.", call. = FALSE)
      }
      fit <- list(fit_X_ = X, n_samples_fit_ = n, params = params,
                  n_neighbors_ = max(1, min(params$n_neighbors, n - 1)))
      nn <- co_lof_neighbours(fit)
      fit$k_distances_ <- nn$distance[, fit$n_neighbors_]
      fit$lrd_ <- co_lrd(fit, nn$distance, nn$index)
      ratios <- matrix(fit$lrd_[nn$index], n) / fit$lrd_
      nof <- -rowMeans(ratios)
      offset <- if (identical(params$contamination, "auto")) -1.5 else
        unname(stats::quantile(nof, params$contamination, type = 7))
      if (min(nof) < -1e7 && !params$novelty) {
        warning("Duplicate values are leading to incorrect results. Increase ",
                "the number of neighbors for more accurate results.",
                call. = FALSE)
      }
      fit$params <- NULL
      c(fit, list(negative_outlier_factor_ = nof, offset_ = offset))
    },
    extra = function(obj, check) {
      obj$kneighbors <- function(X = NULL, n_neighbors = NULL) {
        k <- if (is.null(n_neighbors)) obj$n_neighbors_ else n_neighbors
        if (is.null(obj$fit_X_)) stop("Call fit first", call. = FALSE)
        stopifnot(is_count(k), k <= obj$n_samples_fit_)
        D <- co_distances(if (is.null(X)) obj$fit_X_ else check(X), obj$fit_X_,
                          obj$params$metric, obj$params$p)
        if (is.null(X)) diag(D) <- Inf
        nn <- nearest(D, k)
        list(distances = nn$distance, indices = nn$index)
      }
      neighbour_graph_methods(obj)
      need <- function(novelty, method) {
        if (!isTRUE(obj$params$novelty == novelty)) {
          stop(if (novelty) {
            paste0(method, " is not available when novelty = FALSE. Use ",
                   "novelty = TRUE to score new data; the scores of the ",
                   "training rows are in negative_outlier_factor_.")
          } else {
            paste0("fit_predict is not available when novelty = TRUE. Use ",
                   "novelty = FALSE to predict on the training set.")
          }, call. = FALSE)
        }
      }
      obj$fit_predict <- function(X, y = NULL) {
        need(FALSE, "fit_predict")
        obj$fit(X)
        ifelse(obj$negative_outlier_factor_ < obj$offset_, -1L, 1L)
      }
      obj$score_samples <- function(X) {
        need(TRUE, "score_samples")
        nn <- co_lof_neighbours(obj, check(X))
        lrd <- co_lrd(obj, nn$distance, nn$index)
        -rowMeans(matrix(obj$lrd_[nn$index], nrow(nn$index)) / lrd)
      }
      obj$decision_function <- function(X) {
        need(TRUE, "decision_function")
        obj$score_samples(X) - obj$offset_
      }
      obj$predict <- function(X) {
        need(TRUE, "predict")
        ifelse(obj$decision_function(X) < 0, -1L, 1L)
      }
    }
  )
})

# Kernel density ---------------------------------------------------------------------

co_kernels <- c("gaussian", "tophat", "epanechnikov", "exponential", "linear",
                "cosine")

co_log_kernel <- function(dist, h, kernel) {
  if (kernel == "gaussian") return(-0.5 * dist^2 / h^2)
  if (kernel == "exponential") return(-dist / h)
  inside <- dist < h
  d <- dist[inside]
  out <- matrix(-Inf, nrow(dist), ncol(dist))
  out[inside] <- switch(kernel,
    tophat = 0,
    epanechnikov = log(1 - d^2 / h^2),
    linear = log(1 - d / h),
    cosine = log(cos(0.5 * pi * d / h)))
  out
}

# log of the kernel normalisation (sklearn's _log_kernel_norm)
co_log_kernel_norm <- function(h, d, kernel) {
  log_vn <- function(n) 0.5 * n * log(pi) - lgamma(0.5 * n + 1)
  log_sn <- function(n) log(2 * pi) + log_vn(n - 1)
  factor <- switch(kernel,
    gaussian = 0.5 * d * log(2 * pi),
    tophat = log_vn(d),
    epanechnikov = log_vn(d) + log(2 / (d + 2)),
    exponential = log_sn(d - 1) + lgamma(d),
    linear = log_vn(d) - log(d + 1),
    cosine = {
      total <- 0
      tmp <- 2 / pi
      for (k in seq(1, d, by = 2)) {
        total <- total + tmp
        tmp <- tmp * -(d - k) * (d - k - 1) * (2 / pi)^2
      }
      # scikit-learn's series; it is negative, so the log is NaN, for some
      # dimensions (4 among them), and that is kept for parity
      suppressWarnings(log(total)) + log_sn(d - 1)
    })
  -factor - d * log(h)
}

#' Kernel density estimation
#'
#' `sklearn.neighbors.KernelDensity`: the density at a point is the mean of a
#' kernel of width `bandwidth` centred on each training row. Densities are
#' computed exactly (scikit-learn's result with `atol = rtol = 0`) by brute
#' force, and returned as logs.
#'
#' `bandwidth = "scott"` and `"silverman"` use scikit-learn's rules,
#' `n^(-1 / (d + 4))` and `(n * (d + 2) / 4)^(-1 / (d + 4))`, which do not scale
#' by the spread of the data. `$sample()` draws from the fitted density for the
#' `"gaussian"` and `"tophat"` kernels; with a whole-number `random_state` it
#' draws from NumPy's `RandomState(random_state)` stream and returns
#' scikit-learn's sample. Sample weights are not provided.
#'
#' The `"cosine"` kernel's normalising constant follows scikit-learn's series,
#' which is not positive in every dimension: with 4 features scikit-learn
#' 1.10.0 returns `NaN` log densities, and so does this version.
#'
#' @section Construction:
#' `KernelDensity$new(bandwidth = 1, algorithm = "auto", kernel = "gaussian",
#' metric = "euclidean", atol = 0, rtol = 0, breadth_first = TRUE,
#' leaf_size = 40, metric_params = NULL)`
#'
#' * `kernel`: `"gaussian"`, `"tophat"`, `"epanechnikov"`, `"exponential"`,
#'   `"linear"` or `"cosine"`.
#' * `metric`: `"euclidean"`, `"manhattan"` or `"chebyshev"` (the kernel's
#'   normalisation is the Euclidean one, as in scikit-learn).
#' * `atol` and `rtol` are accepted; the exact density meets any tolerance.
#'   `algorithm`, `breadth_first` and `leaf_size` do not change the result.
#'
#' @section Methods:
#' `$fit(X)`, `$score_samples(X)` (log density of each row), `$score(X)`
#' (their sum), `$sample(n_samples = 1, random_state = NULL)`,
#' `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `bandwidth_`, `fit_X_` (the training rows), `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' kde <- KernelDensity$new(bandwidth = 0.5)$fit(iris[1:4])
#' kde$score_samples(iris[c(1, 51, 101), 1:4])
#' kde$sample(3, random_state = 0)
KernelDensity <- list(new = function(bandwidth = 1, algorithm = "auto",
                                     kernel = "gaussian", metric = "euclidean",
                                     atol = 0, rtol = 0, breadth_first = TRUE,
                                     leaf_size = 40, metric_params = NULL) {
  new_estimator(
    "KernelDensity", "unsupervised",
    list(bandwidth = bandwidth, algorithm = algorithm, kernel = kernel,
         metric = metric, atol = atol, rtol = rtol,
         breadth_first = breadth_first, leaf_size = leaf_size,
         metric_params = metric_params),
    fit = function(X, y, params) {
      if (!(is.character(params$kernel) && length(params$kernel) == 1 &&
            params$kernel %in% co_kernels)) {
        stop("kernel must be one of: ", paste(co_kernels, collapse = ", "),
             call. = FALSE)
      }
      if (!(is.character(params$metric) && length(params$metric) == 1 &&
            params$metric %in% c("euclidean", "manhattan", "chebyshev"))) {
        stop("metric must be \"euclidean\", \"manhattan\" or \"chebyshev\"",
             call. = FALSE)
      }
      if (!params$algorithm %in% c("auto", "kd_tree", "ball_tree")) {
        stop("algorithm must be \"auto\", \"kd_tree\" or \"ball_tree\"",
             call. = FALSE)
      }
      if (!is.null(params$metric_params)) {
        stop("metric_params is not supported", call. = FALSE)
      }
      check_positive(params$atol, "atol", zero = TRUE)
      check_positive(params$rtol, "rtol", zero = TRUE)
      n <- nrow(X)
      d <- ncol(X)
      h <- params$bandwidth
      h <- if (identical(h, "scott")) {
        n^(-1 / (d + 4))
      } else if (identical(h, "silverman")) {
        (n * (d + 2) / 4)^(-1 / (d + 4))
      } else {
        if (!(is.numeric(h) && length(h) == 1 && is.finite(h) && h > 0)) {
          stop("bandwidth must be a positive number, \"scott\" or ",
               "\"silverman\"", call. = FALSE)
        }
        h
      }
      list(bandwidth_ = h, fit_X_ = X)
    },
    extra = function(obj, check) {
      obj$score_samples <- function(X) {
        X <- check(X)
        h <- obj$bandwidth_
        D <- co_distances(X, obj$fit_X_, obj$params$metric)
        logk <- co_log_kernel(D, h, obj$params$kernel)
        top <- apply(logk, 1, max)
        sums <- ifelse(is.finite(top),
                       top + log(rowSums(exp(logk - ifelse(is.finite(top),
                                                           top, 0)))),
                       -Inf)
        unname(sums + co_log_kernel_norm(h, ncol(X), obj$params$kernel) -
                 log(nrow(obj$fit_X_)))
      }
      obj$score <- function(X, y = NULL) sum(obj$score_samples(X))
      obj$sample <- function(n_samples = 1, random_state = NULL) {
        if (is.null(obj$fit_X_)) stop("Call fit first", call. = FALSE)
        kernel <- obj$params$kernel
        if (!kernel %in% c("gaussian", "tophat")) {
          stop("sample() is available only for the gaussian and tophat ",
               "kernels", call. = FALSE)
        }
        if (!is_count(n_samples)) {
          stop("n_samples must be a whole number of at least 1", call. = FALSE)
        }
        data <- obj$fit_X_
        rng <- co_rng(random_state)
        i <- floor(rng$double(n_samples) * nrow(data)) + 1
        centres <- data[i, , drop = FALSE]
        d <- ncol(data)
        g <- matrix(rng$gauss(n_samples * d), n_samples, d, byrow = TRUE)
        out <- if (kernel == "gaussian") {
          centres + obj$bandwidth_ * g
        } else {
          s_sq <- rowSums(g^2)
          correction <- stats::pgamma(0.5 * s_sq, 0.5 * d)^(1 / d) *
            obj$bandwidth_ / sqrt(s_sq)
          centres + g * correction
        }
        dimnames(out) <- list(NULL, colnames(data))
        out
      }
    }
  )
})

# Restricted Boltzmann machine ------------------------------------------------------

co_sigmoid <- function(x) 1 / (1 + exp(-x))

# np.logaddexp(0, x)
co_logaddexp0 <- function(x) {
  ifelse(x == 0, log(2), ifelse(x < 0, log1p(exp(x)), x + log1p(exp(-x))))
}

co_rbm_hidden <- function(self, v) {
  co_sigmoid(sweep(v %*% t(self$components_), 2, self$intercept_hidden_, "+"))
}

co_rbm_sample_visible <- function(self, h, rng) {
  p <- co_sigmoid(sweep(h %*% self$components_, 2, self$intercept_visible_,
                        "+"))
  u <- matrix(rng$double(length(p)), nrow(p), ncol(p), byrow = TRUE)
  (u < p) * 1
}

co_rbm_free_energy <- function(self, v) {
  -drop(v %*% self$intercept_visible_) -
    rowSums(co_logaddexp0(sweep(v %*% t(self$components_), 2,
                                self$intercept_hidden_, "+")))
}

# One step of persistent contrastive divergence on the rows of v_pos; `state`
# holds the parameters and h_samples_
co_rbm_step <- function(state, v_pos, rng, learning_rate) {
  h_pos <- co_rbm_hidden(state, v_pos)
  v_neg <- co_rbm_sample_visible(state, state$h_samples_, rng)
  h_neg <- co_rbm_hidden(state, v_neg)
  lr <- learning_rate / nrow(v_pos)
  update <- crossprod(h_pos, v_pos) - crossprod(h_neg, v_neg)
  state$components_ <- state$components_ + lr * update
  state$intercept_hidden_ <- state$intercept_hidden_ +
    lr * (colSums(h_pos) - colSums(h_neg))
  state$intercept_visible_ <- state$intercept_visible_ +
    lr * (colSums(v_pos) - colSums(v_neg))
  u <- matrix(rng$double(length(h_neg)), nrow(h_neg), ncol(h_neg),
              byrow = TRUE)
  h_neg[u < h_neg] <- 1
  state$h_samples_ <- floor(h_neg)
  state
}

co_rbm_params <- function(params) {
  if (!is_count(params$n_components)) {
    stop("n_components must be a whole number of at least 1", call. = FALSE)
  }
  check_positive(params$learning_rate, "learning_rate")
  if (!is_count(params$batch_size)) {
    stop("batch_size must be a whole number of at least 1", call. = FALSE)
  }
  if (!is_count(params$n_iter)) {
    stop("n_iter must be a whole number of at least 1", call. = FALSE)
  }
}

co_rbm_init <- function(params, n_features, rng) {
  k <- params$n_components
  list(components_ = matrix(0.01 * rng$gauss(k * n_features), k, n_features,
                            byrow = TRUE),
       intercept_hidden_ = numeric(k),
       intercept_visible_ = numeric(n_features),
       h_samples_ = matrix(0, params$batch_size, k))
}

#' Bernoulli restricted Boltzmann machine
#'
#' `sklearn.neural_network.BernoulliRBM`: a restricted Boltzmann machine with
#' binary visible and hidden units, trained by persistent contrastive
#' divergence on mini-batches of `batch_size` rows. Inputs should be binary or
#' scaled to \[0, 1\]. `$transform()` gives the hidden units' activation
#' probabilities, which serve as learned features.
#'
#' With a whole-number `random_state`, the initial weights and every Gibbs
#' sample are drawn from NumPy's `RandomState(random_state)` stream in
#' scikit-learn's order, so the fit reproduces scikit-learn's; with `NULL`
#' they come from R's generator. `$score_samples()` is the pseudo-likelihood
#' of each row, from the free energy after flipping one randomly chosen unit;
#' it draws the units afresh from `random_state` on every call, as
#' scikit-learn does.
#'
#' @section Construction:
#' `BernoulliRBM$new(n_components = 256, learning_rate = 0.1, batch_size = 10,
#' n_iter = 10, verbose = 0, random_state = NULL)`
#'
#' @section Methods:
#' `$fit(X)`, `$partial_fit(X)` (one update on all rows of `X`, initialising
#' the model on the first call), `$transform(X)`, `$fit_transform(X)`,
#' `$gibbs(v)` (one Gibbs step from visible rows `v`: a logical matrix of
#' sampled visible units), `$score_samples(X)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `components_` (one row of weights per hidden unit), `intercept_hidden_`,
#' `intercept_visible_`, `h_samples_` (the persistent hidden chain),
#' `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' X <- as.matrix(iris[1:4]) / 8
#' rbm <- BernoulliRBM$new(n_components = 3, n_iter = 5, random_state = 0)
#' head(rbm$fit_transform(X))
#' mean(rbm$score_samples(X))
BernoulliRBM <- list(new = function(n_components = 256, learning_rate = 0.1,
                                    batch_size = 10, n_iter = 10, verbose = 0,
                                    random_state = NULL) {
  new_estimator(
    "BernoulliRBM", "transformer",
    list(n_components = n_components, learning_rate = learning_rate,
         batch_size = batch_size, n_iter = n_iter, verbose = verbose,
         random_state = random_state),
    fit = function(X, y, params) {
      co_rbm_params(params)
      rng <- co_rng(params$random_state)
      state <- co_rbm_init(params, ncol(X), rng)
      n <- nrow(X)
      size <- params$batch_size
      n_batches <- ceiling(n / size)
      starts <- (seq_len(n_batches) - 1) * size
      for (iteration in seq_len(params$n_iter)) {
        for (s in starts) {
          rows <- (s + 1):min(n, s + size)
          state <- co_rbm_step(state, X[rows, , drop = FALSE], rng,
                               params$learning_rate)
        }
      }
      state
    },
    transform = function(self, X) co_rbm_hidden(self, X),
    extra = function(obj, check) {
      obj$partial_fit <- function(X, y = NULL) {
        first <- is.null(obj$components_)
        X <- if (first) features(X) else check(X)
        co_rbm_params(obj$params)
        if (is.null(obj$random_state_)) {
          obj$random_state_ <- co_rng(obj$params$random_state)
        }
        if (first) {
          list2env(co_rbm_init(obj$params, ncol(X), obj$random_state_),
                   envir = obj)
          obj$n_features_in_ <- ncol(X)
          obj$feature_names_in_ <- colnames(X)
        }
        state <- co_rbm_step(obj, X, obj$random_state_, obj$params$learning_rate)
        for (key in c("components_", "intercept_hidden_",
                      "intercept_visible_", "h_samples_")) {
          obj[[key]] <- state[[key]]
        }
        invisible(obj)
      }
      obj$gibbs <- function(v) {
        v <- check(v)
        if (is.null(obj$random_state_)) {
          obj$random_state_ <- co_rng(obj$params$random_state)
        }
        rng <- obj$random_state_
        p <- co_rbm_hidden(obj, v)
        u <- matrix(rng$double(length(p)), nrow(p), ncol(p), byrow = TRUE)
        out <- co_rbm_sample_visible(obj, (u < p) * 1, rng) == 1
        dimnames(out) <- list(NULL, colnames(v))
        out
      }
      obj$score_samples <- function(X) {
        v <- check(X)
        rng <- co_rng(obj$params$random_state)
        flip <- cbind(seq_len(nrow(v)), rng$randint(ncol(v), nrow(v)) + 1)
        flipped <- v
        flipped[flip] <- 1 - flipped[flip]
        fe <- co_rbm_free_energy(obj, v)
        fe_ <- co_rbm_free_energy(obj, flipped)
        unname(-ncol(v) * co_logaddexp0(-(fe_ - fe)))
      }
    }
  )
})
