# Spectral biclustering in the manner of sklearn.cluster.SpectralCoclustering
# and SpectralBiclustering. Row and column labels and bicluster numbers count
# from 0, as in scikit-learn; the row and column numbers get_indices() returns
# count from 1, like the package's other row numbers.

#' Spectral co-clustering and biclustering
#'
#' Clusters the rows and columns of a data matrix at the same time, following
#' `sklearn.cluster.SpectralCoclustering` (Dhillon's method: each row cluster
#' goes with one column cluster) and `sklearn.cluster.SpectralBiclustering`
#' (Kluger's method: a checkerboard of row clusters by column clusters). The
#' matrix is normalised, its leading singular vectors are found, and k-means
#' groups the rows and columns of the resulting embedding. Singular vectors
#' come from R's exact [svd()] for both `svd_method` values; `"arpack"` keeps
#' scikit-learn's ordering of its vectors (ascending, so the vector it drops
#' is the smallest of those it computed). The final k-means steps use R's
#' generator, so the labels can be numbered differently from
#' scikit-learn's, but planted biclusters are recovered as scikit-learn
#' recovers them.
#'
#' @section Construction:
#' `SpectralCoclustering$new(n_clusters = 3, svd_method = "randomized",
#' n_svd_vecs = NULL, mini_batch = FALSE, init = "k-means++", n_init = 10,
#' random_state = NULL)`
#'
#' `SpectralBiclustering$new(n_clusters = 3, method = "bistochastic",
#' n_components = 6, n_best = 3, svd_method = "randomized",
#' n_svd_vecs = NULL, mini_batch = FALSE, init = "k-means++", n_init = 10,
#' random_state = NULL)`
#'
#' * `n_clusters`: biclusters for co-clustering; for biclustering one number
#'   for both rows and columns, or two numbers (row clusters, column
#'   clusters).
#' * `method`: normalisation, `"bistochastic"`, `"scale"` or `"log"`.
#' * `n_components`, `n_best`: singular vectors computed, and the number of
#'   those best approximated by a piecewise-constant vector that are kept.
#' * `svd_method`: `"randomized"` or `"arpack"`, see above; `n_svd_vecs` is
#'   accepted for compatibility and not needed by the exact decomposition.
#' * `mini_batch`, `init`, `n_init`, `random_state`: settings of the k-means
#'   steps ([MiniBatchKMeans] when `mini_batch = TRUE`, else [KMeans]).
#'
#' @section Methods:
#' `$fit(X)`, `$get_indices(i)` (row and column numbers, from 1, of bicluster
#' `i`, counted from 0), `$get_shape(i)`, `$get_submatrix(i, data)`,
#' `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `rows_` and `columns_` (logical matrices with one row per bicluster),
#' `biclusters_` (both, as a list), `row_labels_` and `column_labels_` (from
#' 0), `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name spectral_biclustering
#' @examples
#' X <- matrix(stats::rnorm(40 * 30), 40, 30) + 10
#' X[1:20, 1:15] <- X[1:20, 1:15] + 8
#' X[21:40, 16:30] <- X[21:40, 16:30] + 8
#' co <- SpectralCoclustering$new(n_clusters = 2, random_state = 0)$fit(X)
#' table(co$row_labels_, rep(1:2, each = 20))
#' co$get_shape(0)
NULL

#' @rdname spectral_biclustering
#' @format NULL
#' @usage NULL
#' @export
SpectralCoclustering <- list(new = function(n_clusters = 3,
                                            svd_method = "randomized",
                                            n_svd_vecs = NULL,
                                            mini_batch = FALSE,
                                            init = "k-means++", n_init = 10,
                                            random_state = NULL) {
  cm_bicluster_estimator(
    "SpectralCoclustering",
    list(n_clusters = n_clusters, svd_method = svd_method,
         n_svd_vecs = n_svd_vecs, mini_batch = mini_batch, init = init,
         n_init = n_init, random_state = random_state),
    function(X, params) {
      k <- params$n_clusters
      if (!is_count(k) || k > nrow(X)) {
        stop("n_clusters must be a whole number no larger than the number ",
             "of rows", call. = FALSE)
      }
      norm <- cm_scale_normalize(X)
      n_sv <- 1 + ceiling(log2(k))
      sv <- cm_svd(norm$X, n_sv, 1, params$svd_method)
      z <- rbind(norm$row * sv$u, norm$col * sv$v)
      labels <- cm_bicluster_kmeans(z, k, params)$labels
      rows <- labels[seq_len(nrow(X))]
      cols <- labels[-seq_len(nrow(X))]
      list(row_labels_ = rows, column_labels_ = cols,
           rows_ = t(vapply(seq_len(k) - 1L, function(c) rows == c,
                            logical(nrow(X)))),
           columns_ = t(vapply(seq_len(k) - 1L, function(c) cols == c,
                               logical(ncol(X)))))
    }
  )
})

#' @rdname spectral_biclustering
#' @format NULL
#' @usage NULL
#' @export
SpectralBiclustering <- list(new = function(n_clusters = 3,
                                            method = "bistochastic",
                                            n_components = 6, n_best = 3,
                                            svd_method = "randomized",
                                            n_svd_vecs = NULL,
                                            mini_batch = FALSE,
                                            init = "k-means++", n_init = 10,
                                            random_state = NULL) {
  cm_bicluster_estimator(
    "SpectralBiclustering",
    list(n_clusters = n_clusters, method = method,
         n_components = n_components, n_best = n_best,
         svd_method = svd_method, n_svd_vecs = n_svd_vecs,
         mini_batch = mini_batch, init = init, n_init = n_init,
         random_state = random_state),
    function(X, params) {
      k <- params$n_clusters
      if (!is.numeric(k) || !length(k) %in% 1:2 ||
          !all(vapply(k, is_count, TRUE)) || any(k > nrow(X))) {
        stop("n_clusters must be one or two whole numbers no larger than ",
             "the number of rows", call. = FALSE)
      }
      k <- rep_len(k, 2)
      stopifnot(is_count(params$n_components), is_count(params$n_best))
      if (params$n_best > params$n_components) {
        stop("n_best must be at most n_components", call. = FALSE)
      }
      n_sv <- params$n_components
      norm <- switch(params$method,
        bistochastic = cm_bistochastic(X),
        scale = cm_scale_normalize(X)$X,
        log = cm_log_normalize(X),
        stop("method must be \"bistochastic\", \"scale\" or \"log\"",
             call. = FALSE))
      discard <- if (params$method == "log") 0 else 1
      sv <- cm_svd(norm, n_sv + discard, discard, params$svd_method)
      best_u <- cm_best_piecewise(t(sv$u), params$n_best, k[1], params)
      best_v <- cm_best_piecewise(t(sv$v), params$n_best, k[2], params)
      rows <- cm_bicluster_kmeans(X %*% t(best_v), k[1], params)$labels
      cols <- cm_bicluster_kmeans(t(X) %*% t(best_u), k[2], params)$labels
      grid <- expand.grid(col = seq_len(k[2]) - 1L, row = seq_len(k[1]) - 1L)
      list(row_labels_ = rows, column_labels_ = cols,
           rows_ = t(vapply(grid$row, function(c) rows == c, logical(nrow(X)))),
           columns_ = t(vapply(grid$col, function(c) cols == c,
                               logical(ncol(X)))))
    }
  )
})

cm_bicluster_estimator <- function(name, params, fit_spectral) {
  new_estimator(
    name, "unsupervised", params,
    fit = function(X, y, params) {
      if (!params$svd_method %in% c("randomized", "arpack")) {
        stop("svd_method must be \"randomized\" or \"arpack\"", call. = FALSE)
      }
      if (!is.null(params$n_svd_vecs)) stopifnot(is_count(params$n_svd_vecs))
      stopifnot(is_flag(params$mini_batch), is_count(params$n_init))
      out <- fit_spectral(X, params)
      out$biclusters_ <- list(out$rows_, out$columns_)
      out
    },
    extra = function(obj, check) {
      obj$get_indices <- function(i) {
        if (is.null(obj$rows_)) stop("Call fit first", call. = FALSE)
        if (!is.numeric(i) || length(i) != 1 || i < 0 || i >= nrow(obj$rows_) ||
            i != floor(i)) {
          stop("i must be a bicluster number from 0 to ", nrow(obj$rows_) - 1,
               call. = FALSE)
        }
        list(which(obj$rows_[i + 1, ]), which(obj$columns_[i + 1, ]))
      }
      obj$get_shape <- function(i) lengths(obj$get_indices(i))
      obj$get_submatrix <- function(i, data) {
        idx <- obj$get_indices(i)
        as.matrix(data)[idx[[1]], idx[[2]], drop = FALSE]
      }
    }
  )
}

cm_nonnegative <- function(X, floor = 0) {
  low <- min(X)
  if (low < floor) X <- X + (floor - low)
  X
}

cm_scale_normalize <- function(X) {
  X <- cm_nonnegative(X)
  row <- 1 / sqrt(rowSums(X))
  col <- 1 / sqrt(colSums(X))
  row[is.nan(row)] <- 0
  col[is.nan(col)] <- 0
  list(X = sweep(row * X, 2, col, "*"), row = row, col = col)
}

cm_bistochastic <- function(X, max_iter = 1000, tol = 1e-5) {
  X <- cm_nonnegative(X)
  scaled <- X
  for (i in seq_len(max_iter)) {
    new <- cm_scale_normalize(scaled)$X
    dist <- sqrt(sum((scaled - new)^2))
    scaled <- new
    if (dist < tol) break
  }
  scaled
}

cm_log_normalize <- function(X) {
  L <- log(cm_nonnegative(X, 1))
  sweep(L - rowMeans(L), 2, colMeans(L)) + mean(L)
}

# Leading singular vectors, the first `discard` of them dropped. "arpack"
# keeps SciPy's ascending order, as scikit-learn does.
cm_svd <- function(A, k, discard, method) {
  k <- min(k, nrow(A), ncol(A))
  s <- svd(A, nu = k, nv = k)
  keep <- if (method == "arpack") rev(seq_len(k)) else seq_len(k)
  keep <- keep[setdiff(seq_len(k), seq_len(discard))]
  list(u = s$u[, keep, drop = FALSE], v = s$v[, keep, drop = FALSE])
}

cm_bicluster_kmeans <- function(Z, k, params) {
  Z <- as.matrix(Z)
  colnames(Z) <- NULL
  new <- if (params$mini_batch) MiniBatchKMeans$new else KMeans$new
  m <- new(n_clusters = k, init = params$init, n_init = params$n_init,
           random_state = params$random_state)$fit(Z)
  list(centres = m$cluster_centers_, labels = m$labels_)
}

# The n_best rows of `vectors` closest to a piecewise-constant vector with k
# levels
cm_best_piecewise <- function(vectors, n_best, k, params) {
  dists <- apply(vectors, 1, function(v) {
    m <- cm_bicluster_kmeans(matrix(v, ncol = 1), k, params)
    sqrt(sum((v - m$centres[m$labels + 1L, 1])^2))
  })
  vectors[order(dists)[seq_len(n_best)], , drop = FALSE]
}
