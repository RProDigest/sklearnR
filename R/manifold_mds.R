# Multidimensional scaling (sklearn.manifold.ClassicalMDS and MDS)

mf_dissimilarities <- function(X, metric) {
  if (identical(metric, "precomputed")) {
    return(mf_check_symmetric(mf_square(X)))
  }
  mf_check_metric(metric, precomputed = FALSE)
  mf_distances(X, NULL, metric)
}

mf_classical <- function(D, k) {
  B <- D^2
  B <- sweep(B, 2, colMeans(B))
  B <- sweep(B, 1, rowMeans(B))
  B <- -0.5 * B
  e <- eigen((B + t(B)) / 2, symmetric = TRUE)
  w <- e$values[seq_len(k)]
  U <- mf_flip_columns(e$vectors[, seq_len(k), drop = FALSE])
  if (any(w < 0)) {
    warning("Some of the eigenvalues kept are negative; their coordinates ",
            "are NaN, as in scikit-learn. Choose fewer components.",
            call. = FALSE)
  }
  list(embedding = sweep(U, 2, suppressWarnings(sqrt(w)), "*"), values = w)
}

#' Classical multidimensional scaling
#'
#' Torgerson's classical scaling, following `sklearn.manifold.ClassicalMDS`:
#' the doubly centred matrix of squared dissimilarities is decomposed and the
#' rows are placed by its leading eigenvectors, each scaled by the square
#' root of its eigenvalue and signed so that its entry of largest absolute
#' value is positive. With Euclidean distances the result equals [PCA] scores
#' up to sign.
#'
#' @section Construction:
#' `ClassicalMDS$new(n_components = 2, metric = "euclidean")`
#'
#' * `metric`: `"euclidean"`, `"manhattan"`, `"chebyshev"`, `"cosine"`,
#'   `"sqeuclidean"`, `"minkowski"` (power 2) or `"precomputed"` (X is a
#'   symmetric dissimilarity matrix).
#'
#' @section Methods:
#' `$fit(X)`, `$fit_transform(X)`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `embedding_`, `eigenvalues_`, `dissimilarity_matrix_`, `n_features_in_`
#' and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' cmds <- ClassicalMDS$new(metric = "precomputed")$fit(as.matrix(eurodist))
#' head(cmds$embedding_)
ClassicalMDS <- list(new = function(n_components = 2, metric = "euclidean") {
  new_estimator(
    "ClassicalMDS", "unsupervised",
    list(n_components = n_components, metric = metric),
    fit = function(X, y, params) {
      D <- mf_dissimilarities(X, params$metric)
      mf_check_count(params$n_components, "n_components", nrow(D))
      cmds <- mf_classical(D, params$n_components)
      list(embedding_ = mf_embedding_names(cmds$embedding, "mds"),
           eigenvalues_ = cmds$values, dissimilarity_matrix_ = D)
    },
    extra = function(obj, check) {
      obj$fit_transform <- function(X, y = NULL) obj$fit(X)$embedding_
    }
  )
})

# NumPy's legacy RandomState(seed).random_sample(): each double is built from
# two 32-bit Mersenne Twister outputs. Without a seed, R's own runif().
mf_uniform_stream <- function(seed) {
  if (is.null(seed)) return(function(n) stats::runif(n))
  state <- numpy_state(seed)
  function(n) {
    old <- get_seed()
    on.exit(restore_seed(old))
    assign(".Random.seed", state, envir = globalenv())
    bits <- floor(stats::runif(2 * n) * 2^32)
    state <<- get_seed()
    a <- bits[c(TRUE, FALSE)] %/% 32
    b <- bits[c(FALSE, TRUE)] %/% 64
    (a * 67108864 + b) / 9007199254740992
  }
}

# Increasing least-squares fit of y on x, ties in x pooled (as scikit-learn's
# IsotonicRegression), returned in the original order
mf_monotone <- function(x, y) {
  o <- order(x, y)
  ux <- unique(x[o])
  g <- match(x[o], ux)
  fitted <- pava(as.vector(tapply(y[o], g, mean)), tabulate(g))
  out <- numeric(length(x))
  out[o] <- fitted[g]
  out
}

# One run of the SMACOF majorisation, as scikit-learn's _smacof_single
mf_smacof <- function(D, start, metric, max_iter, eps, normalized) {
  n <- nrow(D)
  upper <- upper.tri(D)
  keep <- upper & D != 0
  X <- start
  dist <- mf_distances(X)
  old <- NULL
  for (it in seq_len(max_iter)) {
    if (metric) {
      disparities <- D
    } else {
      fitted <- if (it == 1) D[keep] else mf_monotone(D[keep], dist[keep])
      disparities <- matrix(0, n, n)
      disparities[keep] <- fitted
      disparities <- disparities *
        sqrt(n * (n - 1) / 2 / sum(disparities^2))
      disparities <- disparities + t(disparities)
    }
    dist[dist == 0] <- 1e-5
    ratio <- disparities / dist
    B <- -ratio
    diag(B) <- diag(B) + rowSums(ratio)
    X <- B %*% X / n
    dist <- mf_distances(X)
    stress <- sum((dist - disparities)^2) / 2
    if (!is.null(old) && (old - stress) / (sum(dist^2) / 2) < eps) break
    old <- stress
  }
  if (normalized) stress <- sqrt(stress / (sum(dist^2) / 2))
  list(X = X, stress = stress, n_iter = it)
}

#' Multidimensional scaling by SMACOF
#'
#' Metric and non-metric multidimensional scaling, following
#' `sklearn.manifold.MDS`: the stress between embedded distances and the
#' dissimilarities (metric) or their best increasing transformation
#' (non-metric, by isotonic regression) is minimised by the SMACOF
#' majorisation algorithm. The default start is [ClassicalMDS], which makes
#' the result deterministic.
#'
#' @section Construction:
#' `MDS$new(n_components = 2, metric_mds = TRUE, n_init = 1,
#' init = "classical_mds", max_iter = 300, eps = 1e-6, random_state = NULL,
#' metric = "euclidean", normalized_stress = "auto")`
#'
#' * `metric_mds`: `TRUE` for metric scaling, `FALSE` for non-metric.
#' * `init`: `"classical_mds"` or `"random"` (uniform starting points; the
#'   best of `n_init` runs is kept). A start matrix can also be given to
#'   `$fit(X, init = )`, which then runs once.
#' * `random_state`: a whole number draws the same random starts as
#'   scikit-learn's NumPy generator; `NULL` uses R's generator, so
#'   `set.seed()` applies.
#' * `eps`: the run stops when the stress falls by less than `eps` times
#'   half the sum of squared embedded distances.
#' * `metric`: `"euclidean"`, `"manhattan"`, `"chebyshev"`, `"cosine"`,
#'   `"sqeuclidean"`, `"minkowski"` (power 2) or `"precomputed"` (X is a
#'   symmetric dissimilarity matrix).
#' * `normalized_stress`: `TRUE` reports Kruskal's stress-1, `FALSE` the raw
#'   stress; `"auto"` means `TRUE` for non-metric scaling only.
#'
#' @section Methods:
#' `$fit(X, init = NULL)`, `$fit_transform(X, init = NULL)`,
#' `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `embedding_`, `stress_`, `n_iter_` (iterations of the best run),
#' `dissimilarity_matrix_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' mds <- MDS$new()$fit(scale(mtcars))
#' mds$stress_
#' nonmetric <- MDS$new(metric_mds = FALSE)$fit(scale(mtcars))
#' nonmetric$stress_
MDS <- list(new = function(n_components = 2, metric_mds = TRUE, n_init = 1,
                           init = "classical_mds", max_iter = 300, eps = 1e-6,
                           random_state = NULL, metric = "euclidean",
                           normalized_stress = "auto") {
  given <- new.env(parent = emptyenv())
  new_estimator(
    "MDS", "unsupervised",
    list(n_components = n_components, metric_mds = metric_mds,
         n_init = n_init, init = init, max_iter = max_iter, eps = eps,
         random_state = random_state, metric = metric,
         normalized_stress = normalized_stress),
    fit = function(X, y, params) {
      if (!is_flag(params$metric_mds)) {
        stop("metric_mds must be TRUE or FALSE", call. = FALSE)
      }
      if (!(is.character(params$init) && length(params$init) == 1 &&
            params$init %in% c("classical_mds", "random"))) {
        stop("init must be \"classical_mds\" or \"random\"", call. = FALSE)
      }
      mf_check_count(params$n_init, "n_init")
      mf_check_count(params$max_iter, "max_iter")
      if (!is.numeric(params$eps) || length(params$eps) != 1 ||
          !is.finite(params$eps) || params$eps < 0) {
        stop("eps must be a non-negative number", call. = FALSE)
      }
      normalized <- params$normalized_stress
      if (identical(normalized, "auto")) normalized <- !params$metric_mds
      if (!is_flag(normalized)) {
        stop("normalized_stress must be TRUE, FALSE or \"auto\"",
             call. = FALSE)
      }
      D <- mf_dissimilarities(X, params$metric)
      n <- nrow(D)
      k <- params$n_components
      start <- given$init
      if (!is.null(start)) {
        start <- as.matrix(start)
        if (!is.numeric(start) || nrow(start) != n || any(!is.finite(start))) {
          stop("init must be a finite numeric matrix with one row per sample",
               call. = FALSE)
        }
        start <- unname(start)
      } else {
        mf_check_count(k, "n_components", n)
        if (params$init == "classical_mds") start <- mf_classical(D, k)$embedding
      }
      runs <- params$n_init
      if (!is.null(start) && runs != 1) {
        warning("Explicit initial positions passed: performing only one ",
                "init of the MDS instead of ", runs, call. = FALSE)
        runs <- 1
      }
      draw <- if (is.null(start)) mf_uniform_stream(params$random_state)
      best <- NULL
      for (r in seq_len(runs)) {
        X0 <- if (is.null(start)) matrix(draw(n * k), n, k, byrow = TRUE) else
          start
        fit <- mf_smacof(D, X0, params$metric_mds, params$max_iter,
                         params$eps, normalized)
        if (is.null(best) || fit$stress < best$stress) best <- fit
      }
      list(embedding_ = mf_embedding_names(best$X, "mds"),
           stress_ = best$stress, n_iter_ = best$n_iter,
           dissimilarity_matrix_ = D)
    },
    extra = function(obj, check) {
      plain_fit <- obj$fit
      obj$fit <- function(X, y = NULL, init = NULL) {
        given$init <- init
        on.exit(given$init <- NULL)
        plain_fit(X, y)
      }
      obj$fit_transform <- function(X, y = NULL, init = NULL) {
        obj$fit(X, y, init)$embedding_
      }
    }
  )
})
