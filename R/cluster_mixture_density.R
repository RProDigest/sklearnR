# OPTICS and HDBSCAN in the manner of sklearn.cluster. Labels count from 0, as
# in scikit-learn, and -1 marks noise.

# Distances ------------------------------------------------------------------

# The metric names both estimators take, reduced to one name per metric
cm_metric <- function(metric, p = 2) {
  if (!is.character(metric) || length(metric) != 1) {
    stop("metric must be a metric name", call. = FALSE)
  }
  metric <- switch(metric, l2 = "euclidean", l1 = , cityblock = "manhattan",
                   infinity = "chebyshev", metric)
  if (metric == "minkowski") {
    check_positive(p, "p")
    if (p == 2) metric <- "euclidean"
    if (p == 1) metric <- "manhattan"
  }
  if (!metric %in% c("euclidean", "manhattan", "chebyshev", "minkowski",
                     "cosine", "precomputed")) {
    stop("metric must be \"euclidean\", \"manhattan\", \"chebyshev\", ",
         "\"minkowski\", \"cosine\" or \"precomputed\"", call. = FALSE)
  }
  metric
}

# Distances from row b to every row of A, summed one feature at a time as
# scikit-learn's neighbour trees and SciPy's metrics do
cm_point_dist <- function(A, b, metric, p = 2) {
  acc <- numeric(nrow(A))
  switch(metric,
    euclidean = {
      for (j in seq_along(b)) acc <- acc + (A[, j] - b[j])^2
      sqrt(acc)
    },
    manhattan = {
      for (j in seq_along(b)) acc <- acc + abs(A[, j] - b[j])
      acc
    },
    chebyshev = {
      for (j in seq_along(b)) acc <- pmax(acc, abs(A[, j] - b[j]))
      acc
    },
    minkowski = {
      for (j in seq_along(b)) acc <- acc + abs(A[, j] - b[j])^p
      acc^(1 / p)
    },
    cosine = cm_cosine(A, matrix(b, 1))[, 1]
  )
}

# scikit-learn's cosine_distances: 1 minus the cosine similarity, in [0, 2]
cm_cosine <- function(A, B) {
  na <- sqrt(rowSums(A^2))
  nb <- sqrt(rowSums(B^2))
  S <- tcrossprod(A / ifelse(na == 0, 1, na), B / ifelse(nb == 0, 1, nb))
  pmin(pmax(1 - S, 0), 2)
}

# scikit-learn's euclidean_distances, through the squared norms
cm_dot_euclidean <- function(A, B) {
  D <- -2 * tcrossprod(A, B)
  D <- D + rowSums(A^2)
  D <- sweep(D, 2, rowSums(B^2), "+")
  sqrt(pmax(D, 0))
}

# All pairwise distances between the rows of X
cm_distance_matrix <- function(X, metric, p = 2, dot = FALSE,
                               zero_diag = TRUE) {
  if (metric == "euclidean" && dot) {
    D <- cm_dot_euclidean(X, X)
  } else if (metric == "cosine") {
    D <- cm_cosine(X, X)
  } else {
    D <- vapply(seq_len(nrow(X)), function(i) {
      cm_point_dist(X, X[i, ], metric, p)
    }, numeric(nrow(X)))
  }
  if (zero_diag) diag(D) <- 0
  D
}

# NumPy's round(x, 15), which OPTICS applies to its distances
cm_round15 <- function(x) round(x * 1e15) / 1e15

cm_check_precomputed <- function(X) {
  if (nrow(X) != ncol(X)) {
    stop("A precomputed distance matrix must be square", call. = FALSE)
  }
  if (any(abs(X - t(X)) > 1e-8 + 1e-5 * abs(t(X)))) {
    stop("A precomputed distance matrix must be symmetric", call. = FALSE)
  }
}

# OPTICS ---------------------------------------------------------------------

#' Ordering points to identify the clustering structure (OPTICS)
#'
#' OPTICS orders the rows so that rows in the same dense region follow each
#' other, and records the reachability distance at which each row is reached,
#' following `sklearn.cluster.OPTICS`. Clusters are then read from the
#' reachability plot, either by scikit-learn's steepness (`"xi"`) method or as
#' DBSCAN would find them at one `eps`. Neighbours are found by brute force,
#' with distances rounded to 15 decimals as scikit-learn rounds them, so the
#' ordering, distances, predecessors, cluster hierarchy and labels are
#' scikit-learn's.
#'
#' @section Construction:
#' `OPTICS$new(min_samples = 5, max_eps = Inf, metric = "minkowski", p = 2,
#' cluster_method = "xi", eps = NULL, xi = 0.05, predecessor_correction = TRUE,
#' min_cluster_size = NULL)`
#'
#' * `min_samples`: rows in a neighbourhood (the row itself included) for a
#'   row to be a core row; a number in (0, 1) is a share of the rows (at
#'   least 2).
#' * `max_eps`: the largest neighbourhood radius considered.
#' * `metric`: `"minkowski"` (with `p`), `"euclidean"`, `"manhattan"`,
#'   `"chebyshev"`, `"cosine"` or `"precomputed"` (X is a distance matrix).
#' * `cluster_method`: `"xi"` or `"dbscan"`; `eps` (default `max_eps`) is the
#'   DBSCAN radius.
#' * `xi`, `predecessor_correction`, `min_cluster_size` (rows, or a share of
#'   the rows; default `min_samples`): settings of the `"xi"` method.
#'
#' @section Methods:
#' `$fit(X)`, `$fit_predict(X)`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `labels_` (from 0, -1 for noise), `reachability_` and `core_distances_`
#' (by row, `Inf` where undefined), `ordering_` (row numbers from 1 in
#' cluster order), `predecessor_` (the row each row was reached from, from 1,
#' `NA` for none; scikit-learn counts from 0 and uses -1),
#' `cluster_hierarchy_` (with `"xi"`: one row per cluster giving its first and
#' last position in `ordering_`, from 1),
#' `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' op <- OPTICS$new(min_samples = 10)$fit(iris[1:4])
#' table(op$labels_, iris$Species)
OPTICS <- list(new = function(min_samples = 5, max_eps = Inf,
                              metric = "minkowski", p = 2,
                              cluster_method = "xi", eps = NULL, xi = 0.05,
                              predecessor_correction = TRUE,
                              min_cluster_size = NULL) {
  new_estimator(
    "OPTICS", "clusterer",
    list(min_samples = min_samples, max_eps = max_eps, metric = metric, p = p,
         cluster_method = cluster_method, eps = eps, xi = xi,
         predecessor_correction = predecessor_correction,
         min_cluster_size = min_cluster_size),
    fit = function(X, y, params) {
      n <- nrow(X)
      min_samples <- cm_sample_count(params$min_samples, n, "min_samples")
      if (!is.numeric(params$max_eps) || length(params$max_eps) != 1 ||
          is.na(params$max_eps) || params$max_eps < 0) {
        stop("max_eps must be a non-negative number", call. = FALSE)
      }
      method <- params$cluster_method
      if (!identical(method, "xi") && !identical(method, "dbscan")) {
        stop("cluster_method must be \"xi\" or \"dbscan\"", call. = FALSE)
      }
      graph <- cm_optics_graph(X, min_samples, params$max_eps,
                               params$metric, params$p)
      out <- graph[c("ordering_", "core_distances_", "reachability_",
                     "predecessor_")]
      if (method == "xi") {
        xi <- params$xi
        if (!is.numeric(xi) || length(xi) != 1 || is.na(xi) || xi < 0 ||
            xi > 1) {
          stop("xi must be a number in [0, 1]", call. = FALSE)
        }
        stopifnot(is_flag(params$predecessor_correction))
        size <- if (is.null(params$min_cluster_size)) min_samples else
          cm_sample_count(params$min_cluster_size, n, "min_cluster_size")
        clusters <- cm_xi_clusters(graph$reach[graph$order],
                                   graph$pred[graph$order], graph$order, xi,
                                   min_samples, size,
                                   params$predecessor_correction)
        labels <- rep(-1L, n)
        label <- 0L
        for (r in seq_len(nrow(clusters))) {
          span <- clusters[r, 1]:clusters[r, 2]
          if (all(labels[span] == -1L)) {
            labels[span] <- label
            label <- label + 1L
          }
        }
        out$labels_ <- integer(n)
        out$labels_[graph$order] <- labels
        out$cluster_hierarchy_ <- clusters
      } else {
        eps <- if (is.null(params$eps)) params$max_eps else params$eps
        check_positive(eps, "eps", zero = TRUE)
        if (eps > params$max_eps) {
          stop("eps must be at most max_eps", call. = FALSE)
        }
        far <- graph$reach > eps
        near <- graph$core <= eps
        labels <- integer(n)
        labels[graph$order] <- cumsum(far[graph$order] & near[graph$order]) - 1L
        labels[far & !near] <- -1L
        out$labels_ <- labels
      }
      out
    },
  )
})

# A count of rows, given as a number of rows or as a share of n
cm_sample_count <- function(x, n, what) {
  if (!is.numeric(x) || length(x) != 1 || !is.finite(x) || x <= 0 ||
      x == 1 || (x > 1 && x != floor(x))) {
    stop(what, " must be a whole number of at least 2 or a share in (0, 1)",
         call. = FALSE)
  }
  if (x > n) {
    stop(what, " must be no greater than the number of rows (", n, ")",
         call. = FALSE)
  }
  if (x < 1) x <- max(2, floor(x * n))
  as.integer(x)
}

cm_optics_graph <- function(X, min_samples, max_eps, metric, p) {
  # scikit-learn computes the reachability distances with pairwise_distances,
  # which goes through the squared norms when the metric is named "euclidean"
  dot <- identical(metric, "euclidean") || identical(metric, "l2")
  if (is.null(p)) p <- 2
  metric <- cm_metric(metric, p)
  if (metric == "precomputed") cm_check_precomputed(X)
  n <- nrow(X)
  # neighbour distances as scikit-learn's trees compute them
  D <- if (metric == "precomputed") X else
    cm_distance_matrix(X, metric, p, zero_diag = metric != "cosine")
  core <- apply(D, 1, function(d) sort(d)[min_samples])
  core[core > max_eps] <- Inf
  core <- cm_round15(core)
  reach <- rep(Inf, n)
  pred <- rep(0L, n)
  processed <- logical(n)
  order <- integer(n)
  for (k in seq_len(n)) {
    open <- which(!processed)
    point <- open[which.min(reach[open])]
    processed[point] <- TRUE
    order[k] <- point
    if (is.finite(core[point])) {
      cand <- which(D[point, ] <= max_eps & !processed)
      if (!length(cand)) next
      d <- if (dot) {
        cm_dot_euclidean(X[point, , drop = FALSE], X[cand, , drop = FALSE])[1, ]
      } else D[point, cand]
      r <- cm_round15(pmax(d, core[point]))
      better <- r < reach[cand]
      reach[cand[better]] <- r[better]
      pred[cand[better]] <- point
    }
  }
  if (all(is.infinite(reach))) {
    warning("All reachability values are Inf; set a larger max_eps or every ",
            "row will be noise", call. = FALSE)
  }
  list(order = order, core = core, reach = reach, pred = pred,
       ordering_ = order, core_distances_ = core, reachability_ = reach,
       predecessor_ = ifelse(pred == 0L, NA_integer_, pred))
}

# scikit-learn's _xi_cluster on the reachability plot `rp` (reachability in
# cluster order). Positions count from 1 here; `pred` and `order` hold row
# numbers from 1, 0 for none. Returns one row per cluster: first and last
# position.
cm_xi_clusters <- function(rp, pred, order, xi, min_samples, min_size,
                           correct) {
  n <- length(rp)
  rp <- c(rp, Inf)
  keep <- 1 - xi
  ratio <- rp[-(n + 1)] / rp[-1]
  na_false <- function(x) !is.na(x) & x
  up_steep <- na_false(ratio <= keep)
  down_steep <- na_false(ratio >= 1 / keep)
  down <- na_false(ratio > 1)
  up <- na_false(ratio < 1)
  extend <- function(steep, xward, start) {
    other <- 0
    end <- start
    index <- start
    while (index <= n) {
      if (steep[index]) {
        other <- 0
        end <- index
      } else if (!xward[index]) {
        other <- other + 1
        if (other > min_samples) break
      } else {
        return(end)
      }
      index <- index + 1
    }
    end
  }
  filter_sdas <- function(sdas, mib) {
    if (is.infinite(mib)) return(list())
    sdas <- Filter(function(d) mib <= rp[d$start] * keep, sdas)
    lapply(sdas, function(d) {
      d$mib <- max(d$mib, mib)
      d
    })
  }
  fix_pred <- function(s, e) {
    while (s < e) {
      if (rp[s] > rp[e]) return(c(s, e))
      if (pred[e] %in% order[s:(e - 1)]) return(c(s, e))
      e <- e - 1
    }
    NULL
  }
  sdas <- list()
  clusters <- list()
  index <- 1
  mib <- 0
  for (steep in which(up_steep | down_steep)) {
    if (steep < index) next
    mib <- max(mib, max(rp[index:steep]))
    sdas <- filter_sdas(sdas, mib)
    if (down_steep[steep]) {
      d_end <- extend(down_steep, up, steep)
      sdas[[length(sdas) + 1]] <- list(start = steep, end = d_end, mib = 0)
      index <- d_end + 1
      mib <- rp[index]
    } else {
      u_start <- steep
      u_end <- extend(up_steep, down, u_start)
      index <- u_end + 1
      mib <- rp[index]
      found <- list()
      for (d in sdas) {
        c_start <- d$start
        c_end <- u_end
        if (rp[c_end + 1] * keep < d$mib) next
        d_max <- rp[d$start]
        if (d_max * keep >= rp[c_end + 1]) {
          while (rp[c_start + 1] > rp[c_end + 1] && c_start < d$end) {
            c_start <- c_start + 1
          }
        } else if (rp[c_end + 1] * keep >= d_max) {
          while (rp[c_end - 1] > d_max && c_end > u_start) c_end <- c_end - 1
        }
        if (correct) {
          span <- fix_pred(c_start, c_end)
          if (is.null(span)) next
          c_start <- span[1]
          c_end <- span[2]
        }
        if (c_end - c_start + 1 < min_size) next
        if (c_start > d$end) next
        if (c_end < u_start) next
        found[[length(found) + 1]] <- c(c_start, c_end)
      }
      clusters <- c(clusters, rev(found))
    }
  }
  if (!length(clusters)) return(matrix(integer(), 0, 2))
  matrix(as.integer(unlist(clusters)), ncol = 2, byrow = TRUE)
}

# HDBSCAN --------------------------------------------------------------------

#' Hierarchical density-based clustering (HDBSCAN)
#'
#' HDBSCAN as in `sklearn.cluster.HDBSCAN`: mutual reachability distances
#' (the larger of two rows' core distances and their own distance) give a
#' minimum spanning tree, hence a single-linkage tree; the tree is condensed
#' to clusters of at least `min_cluster_size` rows, and the most stable
#' clusters (`"eom"`) or the leaves (`"leaf"`) are kept. Rows in no kept
#' cluster are noise (-1). The spanning tree is built by Prim's algorithm for
#' the metrics scikit-learn handles with a neighbour tree, and from the full
#' mutual reachability matrix otherwise (or with `algorithm = "brute"`), as
#' scikit-learn does, so `alpha` acts in the same way. Labels and
#' probabilities are scikit-learn's. Where several tree edges have exactly
#' the same weight, they are merged in row order; scikit-learn's sort can
#' order such ties differently on different processors, which on rare data
#' changes the clusters.
#'
#' Rows with missing or infinite values are left out of the clustering and
#' labelled -3 (missing) or -2 (infinite), with probability `NaN` or 0, as in
#' scikit-learn.
#'
#' @section Construction:
#' `HDBSCAN$new(min_cluster_size = 5, min_samples = NULL,
#' cluster_selection_epsilon = 0, max_cluster_size = NULL,
#' metric = "euclidean", metric_params = NULL, alpha = 1, algorithm = "auto",
#' cluster_selection_method = "eom", allow_single_cluster = FALSE,
#' store_centers = NULL)`
#'
#' * `min_samples`: neighbours (the row itself included) that define a row's
#'   core distance; default `min_cluster_size`.
#' * `cluster_selection_epsilon`: clusters closer than this are merged.
#' * `max_cluster_size`: with `"eom"`, clusters larger than this are split.
#' * `metric`: `"euclidean"`, `"manhattan"`, `"chebyshev"`, `"minkowski"`
#'   (give `metric_params = list(p = ...)`), `"cosine"` or `"precomputed"`.
#' * `alpha`: distances are divided by `alpha`.
#' * `algorithm`: `"auto"`, `"kd_tree"` and `"ball_tree"` use Prim's
#'   algorithm (neighbour trees are not needed in R); `"brute"` uses the
#'   mutual reachability matrix.
#' * `store_centers`: `"centroid"`, `"medoid"` or `"both"` to keep
#'   probability-weighted cluster centres.
#'
#' @section Methods:
#' `$fit(X)`, `$fit_predict(X)`, `$dbscan_clustering(cut_distance,
#' min_cluster_size = 5)` (DBSCAN labels at one cut of the single-linkage
#' tree), `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `labels_` (from 0), `probabilities_`, `centroids_` and `medoids_` (with
#' `store_centers`), `single_linkage_tree_` (one row per merge: the two
#' nodes joined, numbered from 0 with merges numbered from the row count up,
#' their distance and the merged size), `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' hd <- HDBSCAN$new(min_cluster_size = 10)$fit(iris[1:4])
#' table(hd$labels_, iris$Species)
HDBSCAN <- list(new = function(min_cluster_size = 5, min_samples = NULL,
                               cluster_selection_epsilon = 0,
                               max_cluster_size = NULL, metric = "euclidean",
                               metric_params = NULL, alpha = 1,
                               algorithm = "auto",
                               cluster_selection_method = "eom",
                               allow_single_cluster = FALSE,
                               store_centers = NULL) {
  new_estimator(
    "HDBSCAN", "clusterer",
    list(min_cluster_size = min_cluster_size, min_samples = min_samples,
         cluster_selection_epsilon = cluster_selection_epsilon,
         max_cluster_size = max_cluster_size, metric = metric,
         metric_params = metric_params, alpha = alpha, algorithm = algorithm,
         cluster_selection_method = cluster_selection_method,
         allow_single_cluster = allow_single_cluster,
         store_centers = store_centers),
    fit = function(X, y, params) cm_hdbscan_fit(X, params),
    input = function(X) {
      X <- as.matrix(X)
      if (!is.numeric(X) || !length(X) || anyDuplicated(colnames(X))) {
        stop("Supply numeric features with unique names", call. = FALSE)
      }
      X
    },
    extra = function(obj, check) {
      obj$dbscan_clustering <- function(cut_distance, min_cluster_size = 5) {
        if (is.null(obj$single_linkage_tree_)) {
          stop("Call fit first", call. = FALSE)
        }
        check_positive(cut_distance, "cut_distance", zero = TRUE)
        stopifnot(is_count(min_cluster_size))
        labels <- cm_cut_tree(obj$single_linkage_tree_, cut_distance,
                              min_cluster_size)
        labels[obj$labels_ == -2L] <- -2L
        labels[obj$labels_ == -3L] <- -3L
        labels
      }
    }
  )
})

cm_hdbscan_fit <- function(X, params) {
  size <- params$min_cluster_size
  if (!is_count(size) || size < 2) {
    stop("min_cluster_size must be a whole number of at least 2", call. = FALSE)
  }
  k <- if (is.null(params$min_samples)) size else params$min_samples
  stopifnot(is_count(k))
  check_positive(params$cluster_selection_epsilon,
                 "cluster_selection_epsilon", zero = TRUE)
  if (!is.null(params$max_cluster_size)) {
    stopifnot(is_count(params$max_cluster_size))
  }
  check_positive(params$alpha, "alpha")
  method <- params$cluster_selection_method
  if (!identical(method, "eom") && !identical(method, "leaf")) {
    stop("cluster_selection_method must be \"eom\" or \"leaf\"", call. = FALSE)
  }
  stopifnot(is_flag(params$allow_single_cluster))
  algorithm <- params$algorithm
  if (!algorithm %in% c("auto", "brute", "kd_tree", "ball_tree")) {
    stop("algorithm must be \"auto\", \"brute\", \"kd_tree\" or \"ball_tree\"",
         call. = FALSE)
  }
  centres <- params$store_centers
  if (!is.null(centres) && !centres %in% c("centroid", "medoid", "both")) {
    stop("store_centers must be NULL, \"centroid\", \"medoid\" or \"both\"",
         call. = FALSE)
  }
  p <- params$metric_params$p
  if (is.null(p)) p <- 2
  name <- params$metric
  metric <- cm_metric(name, p)
  if (metric == "precomputed" && !is.null(centres)) {
    stop("Centres cannot be stored with a precomputed distance matrix",
         call. = FALSE)
  }
  n_all <- nrow(X)
  missing <- infinite <- integer()
  if (metric == "precomputed") {
    if (anyNA(X)) stop("A precomputed distance matrix has missing values",
                       call. = FALSE)
    cm_check_precomputed(X)
    keep <- seq_len(n_all)
  } else {
    sums <- rowSums(X)
    keep <- which(is.finite(sums))
    missing <- which(is.na(sums))
    infinite <- which(is.infinite(sums))
    X <- X[keep, , drop = FALSE]
  }
  n <- length(keep)
  if (n < 2) stop("HDBSCAN needs more than one complete row", call. = FALSE)
  if (k > n) {
    stop("min_samples (", k, ") must be at most the number of rows (", n, ")",
         call. = FALSE)
  }
  if (algorithm %in% c("kd_tree", "ball_tree") &&
      metric %in% c("cosine", "precomputed")) {
    stop("metric \"", name, "\" needs algorithm \"brute\" or \"auto\"",
         call. = FALSE)
  }
  brute <- algorithm == "brute" || metric %in% c("cosine", "precomputed")
  edges <- if (brute) {
    D <- if (metric == "precomputed") X else
      cm_distance_matrix(X, metric, p, dot = name %in% c("euclidean", "l2"))
    D <- D / params$alpha
    core <- apply(D, 1, function(d) sort(d)[k])
    cm_mst_dense(pmax(D, outer(core, core, pmax)))
  } else {
    cm_mst_prim(X, metric, p, params$alpha, k)
  }
  edges <- edges[order(edges[, 3], method = "radix"), , drop = FALSE]
  tree <- cm_single_linkage(edges)
  fit <- cm_tree_labels(tree, size, method, params$allow_single_cluster,
                        params$cluster_selection_epsilon,
                        params$max_cluster_size)
  labels <- integer(n_all)
  probs <- numeric(n_all)
  labels[keep] <- fit$labels
  probs[keep] <- fit$probabilities
  labels[infinite] <- -2L
  labels[missing] <- -3L
  probs[missing] <- NaN
  if (n < n_all) tree <- cm_remap_tree(tree, keep, sort(c(infinite, missing)))
  out <- list(labels_ = labels, probabilities_ = probs,
              single_linkage_tree_ = tree)
  if (!is.null(centres)) {
    lab <- fit$labels
    found <- sort(unique(lab[lab >= 0]))
    cen <- med <- matrix(NA_real_, length(found), ncol(X),
                         dimnames = list(NULL, colnames(X)))
    for (c in seq_along(found)) {
      rows <- lab == found[c]
      data <- X[rows, , drop = FALSE]
      w <- fit$probabilities[rows]
      cen[c, ] <- colSums(data * w) / sum(w)
      D <- cm_distance_matrix(data, metric, p,
                              dot = name %in% c("euclidean", "l2"))
      med[c, ] <- data[which.min(rowSums(sweep(D, 2, w, "*"))), ]
    }
    if (centres %in% c("centroid", "both")) out$centroids_ <- cen
    if (centres %in% c("medoid", "both")) out$medoids_ <- med
  }
  out
}

# Prim's spanning tree of the mutual reachability graph, computing distances
# as it goes (scikit-learn's mst_from_data_matrix). Rows of the result: the
# two rows joined (from 1) and the edge weight.
cm_mst_prim <- function(X, metric, p, alpha, k) {
  n <- nrow(X)
  core <- vapply(seq_len(n), function(i) {
    sort(cm_point_dist(X, X[i, ], metric, p))[k]
  }, 0)
  in_tree <- logical(n)
  reach <- rep(Inf, n)
  source <- rep(2L, n)
  edges <- matrix(0, n - 1, 3)
  current <- 1L
  for (i in seq_len(n - 1)) {
    in_tree[current] <- TRUE
    cand <- which(!in_tree)
    d <- cm_point_dist(X[cand, , drop = FALSE], X[current, ], metric, p) / alpha
    mr <- pmax(core[current], core[cand], d)
    better <- mr < reach[cand]
    reach[cand[better]] <- mr[better]
    source[cand[better]] <- current
    best <- which.min(reach[cand])
    nxt <- cand[best]
    edges[i, ] <- c(source[nxt], nxt, reach[nxt])
    current <- nxt
  }
  edges
}

# Spanning tree from a full mutual reachability matrix (scikit-learn's
# mst_from_mutual_reachability, which records the newest tree row as the
# edge's first end)
cm_mst_dense <- function(M) {
  n <- nrow(M)
  labels <- seq_len(n)
  reach <- rep(Inf, n)
  current <- 1L
  edges <- matrix(0, n - 1, 3)
  for (i in seq_len(n - 1)) {
    keep <- labels != current
    labels <- labels[keep]
    reach <- pmin(reach[keep], M[current, labels])
    best <- which.min(reach)
    edges[i, ] <- c(current, labels[best], reach[best])
    current <- labels[best]
  }
  edges
}

# Single-linkage tree from spanning tree edges sorted by weight. Rows: left
# node, right node (from 0, nodes n, n + 1, ... are merges), distance, size.
cm_single_linkage <- function(edges) {
  n <- nrow(edges) + 1
  parent <- rep(-1L, 2 * n - 1)
  size <- c(rep(1L, n), integer(n - 1))
  find <- function(x) {
    root <- x
    while (parent[root + 1] != -1L) root <- parent[root + 1]
    while (x != root && parent[x + 1] != root) {
      nxt <- parent[x + 1]
      parent[x + 1] <<- root
      x <- nxt
    }
    root
  }
  tree <- matrix(0, n - 1, 4)
  label <- n
  for (i in seq_len(n - 1)) {
    a <- find(edges[i, 1] - 1L)
    b <- find(edges[i, 2] - 1L)
    tree[i, ] <- c(a, b, edges[i, 3], size[a + 1] + size[b + 1])
    parent[a + 1] <- label
    parent[b + 1] <- label
    size[label + 1] <- size[a + 1] + size[b + 1]
    label <- label + 1L
  }
  colnames(tree) <- c("left_node", "right_node", "value", "cluster_size")
  tree
}

# Put rows left out for missing or infinite values back into the tree's
# numbering, as scikit-learn's remap_single_linkage_tree does
cm_remap_tree <- function(tree, keep, outliers) {
  n_finite <- length(keep)
  for (j in 1:2) {
    node <- tree[, j]
    tree[, j] <- ifelse(node < n_finite, keep[pmin(node, n_finite - 1) + 1] - 1,
                        node + length(outliers))
  }
  last <- max(tree[nrow(tree), 1:2])
  size <- tree[nrow(tree), 4]
  extra <- t(vapply(seq_along(outliers), function(i) {
    c(outliers[i] - 1, last + i, Inf, size + i)
  }, numeric(4)))
  rbind(tree, extra)
}

# Breadth-first list of the nodes below `root` in a single-linkage tree
cm_bfs_tree <- function(tree, root) {
  n <- nrow(tree) + 1
  queue <- root
  out <- integer()
  while (length(queue)) {
    out <- c(out, queue)
    inner <- queue[queue >= n] - n
    queue <- if (length(inner)) as.vector(t(tree[inner + 1, 1:2, drop = FALSE]))
             else integer()
  }
  out
}

# scikit-learn's _condense_tree. Rows: parent, child, lambda, size.
cm_condense <- function(tree, min_size) {
  n <- nrow(tree) + 1
  root <- 2 * nrow(tree)
  nodes <- cm_bfs_tree(tree, root)
  relabel <- integer(root + 1)
  relabel[root + 1] <- n
  next_label <- n + 1
  ignore <- logical(root + 1)
  out <- list()
  add <- function(parent, child, lambda, count) {
    out[[length(out) + 1]] <<- c(parent, child, lambda, count)
  }
  points_below <- function(node, parent, lambda) {
    for (sub in cm_bfs_tree(tree, node)) {
      if (sub < n) add(parent, sub, lambda, 1)
      ignore[sub + 1] <<- TRUE
    }
  }
  for (node in nodes) {
    if (ignore[node + 1] || node < n) next
    row <- tree[node - n + 1, ]
    left <- row[1]
    right <- row[2]
    lambda <- if (row[3] > 0) 1 / row[3] else Inf
    left_n <- if (left >= n) tree[left - n + 1, 4] else 1
    right_n <- if (right >= n) tree[right - n + 1, 4] else 1
    here <- relabel[node + 1]
    if (left_n >= min_size && right_n >= min_size) {
      relabel[left + 1] <- next_label
      add(here, next_label, lambda, left_n)
      relabel[right + 1] <- next_label + 1
      add(here, next_label + 1, lambda, right_n)
      next_label <- next_label + 2
    } else if (left_n < min_size && right_n < min_size) {
      points_below(left, here, lambda)
      points_below(right, here, lambda)
    } else if (left_n < min_size) {
      relabel[right + 1] <- here
      points_below(left, here, lambda)
    } else {
      relabel[left + 1] <- here
      points_below(right, here, lambda)
    }
  }
  m <- matrix(unlist(out), ncol = 4, byrow = TRUE)
  colnames(m) <- c("parent", "child", "value", "cluster_size")
  m
}

# Breadth-first list of the clusters below `root` in a condensed tree
cm_bfs_clusters <- function(ctree, root) {
  queue <- root
  out <- integer()
  while (length(queue)) {
    out <- c(out, queue)
    queue <- ctree[ctree[, 1] %in% queue, 2]
  }
  out
}

# scikit-learn's tree_to_labels: condense, measure stability, select
# clusters, label rows and give each its membership strength
cm_tree_labels <- function(tree, min_size, method, single, epsilon, max_size) {
  ct <- cm_condense(tree, min_size)
  parent <- ct[, 1]
  child <- ct[, 2]
  lambda <- ct[, 3]
  csize <- ct[, 4]
  smallest <- min(parent)
  # stability of each cluster
  births <- rep(NaN, max(max(child), smallest) + 1)
  births[child + 1] <- lambda
  births[smallest + 1] <- 0
  ids <- smallest:max(parent)
  stability <- numeric(length(ids))
  for (i in seq_along(parent)) {
    j <- parent[i] - smallest + 1
    stability[j] <- stability[j] +
      (lambda[i] - births[parent[i] + 1]) * csize[i]
  }
  names(stability) <- ids
  stab <- function(id) stability[[as.character(id)]]
  node_list <- rev(ids)
  if (!single) node_list <- node_list[-length(node_list)]
  is_cluster <- stats::setNames(rep(TRUE, length(node_list)), node_list)
  ctree <- ct[csize > 1, , drop = FALSE]
  n <- max(ct[csize == 1, 2]) + 1
  if (is.null(max_size)) max_size <- n + 1
  sizes <- stats::setNames(ctree[, 4], ctree[, 2])
  if (single) {
    root <- node_list[length(node_list)]
    sizes[as.character(root)] <- sum(ctree[ctree[, 1] == root, 4])
  }
  set_selected <- function(selected) {
    for (c in names(is_cluster)) is_cluster[c] <<- as.numeric(c) %in% selected
  }
  if (method == "eom") {
    for (node in node_list) {
      kids <- ctree[ctree[, 1] == node, 2]
      sub <- sum(vapply(kids, stab, 0))
      if (sub > stab(node) || sizes[[as.character(node)]] > max_size) {
        is_cluster[as.character(node)] <- FALSE
        stability[as.character(node)] <- sub
      } else {
        below <- setdiff(cm_bfs_clusters(ctree, node), node)
        is_cluster[as.character(below)] <- FALSE
      }
    }
    if (epsilon != 0 && nrow(ctree) > 0) {
      eom <- as.numeric(names(is_cluster)[is_cluster])
      selected <- numeric()
      if (length(eom) == 1 && eom == min(ctree[, 1])) {
        if (single) selected <- eom
      } else {
        selected <- cm_epsilon_search(eom, ctree, epsilon, single)
      }
      set_selected(selected)
    }
  } else {
    leaves <- cm_leaves(ctree)
    if (!length(leaves)) {
      is_cluster[] <- FALSE
      is_cluster[as.character(min(parent))] <- TRUE
    }
    selected <- if (epsilon != 0) cm_epsilon_search(leaves, ctree, epsilon,
                                                    single) else leaves
    set_selected(selected)
  }
  clusters <- sort(as.numeric(names(is_cluster)[is_cluster]))
  # labelling
  uf <- cm_union_find(max(parent) + 1)
  for (i in seq_along(parent)) {
    if (!child[i] %in% clusters) uf$union(parent[i], child[i])
  }
  labels <- integer(smallest)
  for (i in seq_len(smallest)) {
    cl <- uf$find(i - 1)
    label <- -1L
    if (cl != smallest) {
      label <- match(cl, clusters) - 1L
    } else if (length(clusters) == 1 && single) {
      point_lambda <- lambda[child == i - 1]
      threshold <- if (epsilon != 0) 1 / epsilon else
        max(lambda[parent == cl])
      if (point_lambda >= threshold) label <- match(cl, clusters) - 1L
    }
    labels[i] <- label
  }
  # probabilities
  deaths <- numeric(max(parent) + 1)
  current <- parent[1]
  top <- lambda[1]
  for (i in seq_along(parent)[-1]) {
    if (parent[i] == current) {
      top <- max(top, lambda[i])
    } else {
      deaths[current + 1] <- top
      current <- parent[i]
      top <- lambda[i]
    }
  }
  deaths[current + 1] <- top
  probs <- numeric(smallest)
  for (i in seq_along(parent)) {
    point <- child[i]
    if (point >= smallest) next
    lab <- labels[point + 1]
    if (lab == -1L) next
    top <- deaths[clusters[lab + 1] + 1]
    probs[point + 1] <- if (top == 0 || is.infinite(lambda[i])) 1 else
      min(lambda[i], top) / top
  }
  list(labels = labels, probabilities = probs)
}

cm_leaves <- function(ctree) {
  if (!nrow(ctree)) return(numeric())
  walk <- function(node) {
    kids <- ctree[ctree[, 1] == node, 2]
    if (!length(kids)) return(node)
    unlist(lapply(kids, walk))
  }
  walk(min(ctree[, 1]))
}

cm_epsilon_search <- function(leaves, ctree, epsilon, single) {
  root <- min(ctree[, 1])
  upwards <- function(leaf) {
    parent <- ctree[ctree[, 2] == leaf, 1]
    if (parent == root) return(if (single) parent else leaf)
    parent_eps <- 1 / ctree[ctree[, 2] == parent, 3]
    if (parent_eps > epsilon) parent else upwards(parent)
  }
  selected <- numeric()
  processed <- numeric()
  for (leaf in cm_py_set_order(leaves)) {
    eps <- 1 / ctree[ctree[, 2] == leaf, 3][1]
    if (eps < epsilon) {
      if (!leaf %in% processed) {
        up <- upwards(leaf)
        selected <- c(selected, up)
        processed <- c(processed, setdiff(cm_bfs_clusters(ctree, up), up))
      }
    } else {
      selected <- c(selected, leaf)
    }
  }
  unique(selected)
}

# scikit-learn's TreeUnionFind, by rank with path compression; nodes from 0
cm_union_find <- function(size) {
  env <- new.env()
  env$parent <- seq_len(size) - 1L
  env$rank <- integer(size)
  env$find <- function(x) {
    if (env$parent[x + 1] != x) env$parent[x + 1] <- env$find(env$parent[x + 1])
    env$parent[x + 1]
  }
  env$union <- function(x, y) {
    xr <- env$find(x)
    yr <- env$find(y)
    if (env$rank[xr + 1] < env$rank[yr + 1]) {
      env$parent[xr + 1] <- yr
    } else if (env$rank[xr + 1] > env$rank[yr + 1]) {
      env$parent[yr + 1] <- xr
    } else {
      env$parent[yr + 1] <- xr
      env$rank[xr + 1] <- env$rank[xr + 1] + 1L
    }
  }
  env
}

# scikit-learn's labelling_at_cut: DBSCAN-like labels at one tree height
cm_cut_tree <- function(tree, cut, min_size) {
  root <- 2 * nrow(tree)
  n <- root %/% 2 + 1
  uf <- cm_union_find(root + 1)
  cluster <- n
  for (i in seq_len(nrow(tree))) {
    if (tree[i, 3] < cut) {
      uf$union(tree[i, 1], cluster)
      uf$union(tree[i, 2], cluster)
    }
    cluster <- cluster + 1
  }
  roots <- vapply(seq_len(n) - 1, uf$find, 0)
  counts <- table(roots)
  ids <- sort(unique(roots))
  big <- ids[counts[as.character(ids)] >= min_size]
  labels <- match(roots, big) - 1L
  labels[is.na(labels)] <- -1L
  labels
}

# The order in which Python iterates over set(values) for small non-negative
# whole numbers (CPython's open-addressing table), which scikit-learn's
# epsilon search follows
cm_py_set_order <- function(values) {
  mask <- 7
  table <- rep(NA_real_, 8)
  used <- 0
  probe <- function(table, mask, v) {
    i <- v %% (mask + 1)
    perturb <- v
    repeat {
      span <- if (i + 9 <= mask) 0:9 else 0
      for (s in span) if (is.na(table[i + s + 1])) return(i + s + 1)
      perturb <- perturb %/% 32
      i <- (i * 5 + 1 + perturb) %% (mask + 1)
    }
  }
  for (v in values) {
    if (v %in% table) next
    table[probe(table, mask, v)] <- v
    used <- used + 1
    if (used * 5 >= mask * 3) {
      size <- 8
      while (size <= used * 4) size <- size * 2
      old <- table[!is.na(table)]
      mask <- size - 1
      table <- rep(NA_real_, size)
      for (w in old) table[probe(table, mask, w)] <- w
    }
  }
  table[!is.na(table)]
}
