# t-distributed stochastic neighbour embedding (sklearn.manifold.TSNE) and
# trustworthiness()

mf_machine_eps <- .Machine$double.eps

# Round doubles to single precision, keeping dimensions (scikit-learn passes
# squared distances to its perplexity search as float32)
mf_float32 <- function(x) {
  out <- readBin(writeBin(as.double(x), raw(), size = 4), "double", size = 4,
                 n = length(x))
  dim(out) <- dim(x)
  out
}

# Conditional probabilities p(j | i) whose perplexity matches the target,
# found by scikit-learn's binary search on the Gaussian precision. With as
# many columns as rows the diagonal (each row's own distance) is skipped.
mf_conditional_p <- function(sqd, perplexity) {
  n <- nrow(sqd)
  m <- ncol(sqd)
  skip_self <- m >= n
  desired <- log(mf_float32(perplexity))
  tolerance <- mf_float32(1e-5)
  tiny <- mf_float32(1e-8)
  P <- matrix(0, n, m)
  for (i in seq_len(n)) {
    d <- sqd[i, ]
    use <- if (skip_self) seq_len(m) != i else rep(TRUE, m)
    beta <- 1
    lo <- -Inf
    hi <- Inf
    for (step in 1:100) {
      p <- numeric(m)
      p[use] <- exp(-d[use] * beta)
      total <- sum(p)
      if (total == 0) total <- tiny
      p <- p / total
      entropy <- log(total) + beta * sum(d * p)
      gap <- entropy - desired
      if (abs(gap) <= tolerance) break
      if (gap > 0) {
        lo <- beta
        beta <- if (hi == Inf) beta * 2 else (beta + hi) / 2
      } else {
        hi <- beta
        beta <- if (lo == -Inf) beta / 2 else (beta + lo) / 2
      }
    }
    P[i, ] <- p
  }
  P
}

# Joint probabilities from all pairwise squared distances (method "exact")
mf_joint_p <- function(sqd, perplexity) {
  P <- mf_conditional_p(mf_float32(sqd), perplexity)
  P <- P + t(P)
  P <- pmax(P / max(sum(P), mf_machine_eps), mf_machine_eps)
  diag(P) <- 0
  P
}

# Joint probabilities from each row's nearest neighbours (method
# "barnes_hut"); D holds distances (not squared), self excluded by caller
mf_joint_p_nn <- function(D, k, perplexity) {
  n <- nrow(D)
  nn <- nearest(D, k)
  cond <- mf_conditional_p(mf_float32(nn$distance^2), perplexity)
  P <- matrix(0, n, n)
  P[cbind(rep(seq_len(n), k), as.vector(nn$index))] <- cond
  P <- P + t(P)
  P / max(sum(P), mf_machine_eps)
}

# Squared Euclidean distances between embedded rows, by coordinate
# differences (as SciPy's pdist) rather than the dot-product shortcut
mf_sq_embedded <- function(Y) {
  out <- 0
  for (j in seq_len(ncol(Y))) out <- out + outer(Y[, j], Y[, j], "-")^2
  out
}

# Kullback-Leibler divergence of the Student-t similarities from P and its
# gradient; `clamp` floors Q at machine epsilon, as scikit-learn's exact
# method does
mf_tsne_objective <- function(Y, P, dof, clamp = TRUE, error = TRUE) {
  w <- (1 + mf_sq_embedded(Y) / dof)^(-(dof + 1) / 2)
  diag(w) <- 0
  Q <- w / sum(w)
  if (clamp) Q <- pmax(Q, mf_machine_eps)
  diag(Q) <- 0
  kl <- NaN
  if (error) {
    nz <- P > 0
    kl <- sum(P[nz] * log(pmax(P[nz], mf_machine_eps) / Q[nz]))
  }
  PQd <- (P - Q) * w
  grad <- (rowSums(PQd) * Y - PQd %*% Y) * (2 * (dof + 1) / dof)
  list(error = kl, grad = grad)
}

# scikit-learn's _gradient_descent with gains and momentum; `it` counts from
# 0 as in Python and the last iteration index is returned
mf_tsne_descent <- function(objective, p, it, max_iter, n_iter_check,
                            n_iter_without_progress, momentum, learning_rate,
                            min_grad_norm, min_gain = 0.01) {
  update <- p * 0
  gains <- p * 0 + 1
  error <- best_error <- .Machine$double.xmax
  best_iter <- i <- it
  for (i in seq.int(it, length.out = max(max_iter - it, 0))) {
    check <- (i + 1) %% n_iter_check == 0
    res <- objective(p, check || i == max_iter - 1)
    error <- res$error
    grad <- res$grad
    inc <- update * grad < 0
    gains[inc] <- gains[inc] + 0.2
    gains[!inc] <- gains[!inc] * 0.8
    gains <- pmax(gains, min_gain)
    grad <- grad * gains
    update <- momentum * update - learning_rate * grad
    p <- p + update
    if (check) {
      grad_norm <- sqrt(sum(grad^2))
      if (error < best_error) {
        best_error <- error
        best_iter <- i
      } else if (i - best_iter > n_iter_without_progress) {
        break
      }
      if (grad_norm <= min_grad_norm) break
    }
  }
  list(p = p, error = error, it = i)
}

mf_check_number <- function(x, name, lower = -Inf, upper = Inf,
                            open_lower = FALSE) {
  if (!is.numeric(x) || length(x) != 1 || !is.finite(x) || x < lower ||
      x > upper || (open_lower && x == lower)) {
    stop(name, " must be a number ",
         if (open_lower) "above " else "of at least ", lower,
         if (is.finite(upper)) paste(" and at most", upper), call. = FALSE)
  }
}

#' t-distributed stochastic neighbour embedding
#'
#' t-SNE, following `sklearn.manifold.TSNE`: similarities of the rows,
#' calibrated to a target perplexity, are matched by Student-t similarities
#' in a low-dimensional embedding by gradient descent with momentum, gains
#' and an early exaggeration phase of 250 iterations.
#'
#' The joint probabilities are computed as scikit-learn computes them (both
#' methods), and so are the objective, its gradient and the update rule.
#' Two things differ:
#' * `method = "barnes_hut"` (the default) uses scikit-learn's sparse
#'   nearest-neighbour probabilities (`3 * perplexity + 1` neighbours) but
#'   computes the repulsive forces exactly over all pairs, which is the
#'   Barnes-Hut gradient in the limit `angle = 0`. `angle` is accepted and
#'   ignored. The cost per iteration grows with the square of the number of
#'   rows, which suits up to a few thousand rows.
#' * The optimisation runs in double precision, where scikit-learn uses
#'   single precision for the embedding, so final embeddings differ even from
#'   the same start; the divergence reached and the trustworthiness are
#'   comparable.
#'
#' @section Construction:
#' `TSNE$new(n_components = 2, perplexity = 30, early_exaggeration = 12,
#' learning_rate = "auto", max_iter = 1000, n_iter_without_progress = 300,
#' min_grad_norm = 1e-7, metric = "euclidean", init = "pca",
#' random_state = NULL, method = "barnes_hut", angle = 0.5)`
#'
#' * `perplexity`: roughly the number of neighbours each row attends to;
#'   it must be below the number of rows.
#' * `learning_rate`: a positive number or `"auto"`, which is
#'   `max(n / early_exaggeration / 4, 50)`.
#' * `max_iter`: at least 250. The run also stops after
#'   `n_iter_without_progress` iterations without a fall in the divergence
#'   (checked every 50) or when the gradient norm falls to `min_grad_norm`.
#' * `metric`: `"euclidean"` (squared distances, as scikit-learn), one of
#'   `"manhattan"`, `"chebyshev"`, `"cosine"`, `"sqeuclidean"`,
#'   `"minkowski"` (power 2), whose distances are squared, or
#'   `"precomputed"` (X is a square distance matrix).
#' * `init`: `"pca"` (deterministic; not with a precomputed metric),
#'   `"random"` (normal with standard deviation 1e-4, drawn under
#'   `random_state` with R's generator) or a start matrix.
#' * `method`: `"barnes_hut"` (at most three components) or `"exact"`.
#'
#' @section Methods:
#' `$fit(X)`, `$fit_transform(X)`, `$set_params(...)` and `$clone()`. As in
#' scikit-learn there is no `$transform()` for new rows.
#'
#' @section Fitted attributes:
#' `embedding_`, `kl_divergence_`, `n_iter_` (index of the last iteration,
#' counting from 0 as in scikit-learn), `learning_rate_`, `n_features_in_`
#' and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' x <- unique(scale(iris[1:4]))[seq(1, 140, 2), ]
#' tsne <- TSNE$new(perplexity = 10, max_iter = 300)$fit(x)
#' tsne$kl_divergence_
#' trustworthiness(x, tsne$embedding_)
TSNE <- list(new = function(n_components = 2, perplexity = 30,
                            early_exaggeration = 12, learning_rate = "auto",
                            max_iter = 1000, n_iter_without_progress = 300,
                            min_grad_norm = 1e-7, metric = "euclidean",
                            init = "pca", random_state = NULL,
                            method = "barnes_hut", angle = 0.5) {
  new_estimator(
    "TSNE", "unsupervised",
    list(n_components = n_components, perplexity = perplexity,
         early_exaggeration = early_exaggeration,
         learning_rate = learning_rate, max_iter = max_iter,
         n_iter_without_progress = n_iter_without_progress,
         min_grad_norm = min_grad_norm, metric = metric, init = init,
         random_state = random_state, method = method, angle = angle),
    fit = function(X, y, params) {
      n <- nrow(X)
      k <- params$n_components
      mf_check_count(k, "n_components")
      if (!(is.character(params$method) && length(params$method) == 1 &&
            params$method %in% c("barnes_hut", "exact"))) {
        stop("method must be \"barnes_hut\" or \"exact\"", call. = FALSE)
      }
      if (params$method == "barnes_hut" && k > 3) {
        stop("method = \"barnes_hut\" allows at most 3 components",
             call. = FALSE)
      }
      mf_check_number(params$perplexity, "perplexity", 0, open_lower = TRUE)
      if (params$perplexity >= n) {
        stop("perplexity (", params$perplexity, ") must be less than the ",
             "number of rows (", n, ")", call. = FALSE)
      }
      mf_check_number(params$early_exaggeration, "early_exaggeration", 1)
      mf_check_number(params$min_grad_norm, "min_grad_norm", 0)
      mf_check_number(params$angle, "angle", 0, 1)
      if (!is_count(params$max_iter) || params$max_iter < 250) {
        stop("max_iter must be a whole number of at least 250", call. = FALSE)
      }
      patience <- params$n_iter_without_progress
      if (!is.numeric(patience) || length(patience) != 1 ||
          !is.finite(patience) || patience != floor(patience) ||
          patience < -1) {
        stop("n_iter_without_progress must be a whole number of at least -1",
             call. = FALSE)
      }
      rate <- params$learning_rate
      if (identical(rate, "auto")) {
        rate <- max(n / params$early_exaggeration / 4, 50)
      } else {
        mf_check_number(rate, "learning_rate", 0, open_lower = TRUE)
      }
      metric <- params$metric
      init <- params$init
      pre <- identical(metric, "precomputed")
      if (pre) {
        if (identical(init, "pca")) {
          stop("init = \"pca\" cannot be used with metric = \"precomputed\"",
               call. = FALSE)
        }
        D <- mf_square(X)
      } else {
        mf_check_metric(metric, precomputed = FALSE)
        D <- mf_distances(X, NULL, metric)
      }
      if (params$method == "exact") {
        sqd <- if (identical(metric, "euclidean")) {
          mf_distances(X, NULL, "sqeuclidean")
        } else D^2
        P <- mf_joint_p(sqd, params$perplexity)
      } else {
        diag(D) <- Inf
        P <- mf_joint_p_nn(D, min(n - 1, floor(3 * params$perplexity + 1)),
                           params$perplexity)
      }
      with_seed(params$random_state, {
        random_start <- function() {
          matrix(1e-4 * stats::rnorm(n * k), n, k)
        }
        if (is.numeric(init)) {
          Y <- as.matrix(init)
          if (!identical(dim(Y), c(n, as.integer(k))) || any(!is.finite(Y))) {
            stop("An init matrix must be finite with one row per sample and ",
                 "n_components columns", call. = FALSE)
          }
          Y <- unname(Y) + 0
        } else if (identical(init, "pca")) {
          Y <- PCA$new(n_components = k)$fit_transform(X)
          spread <- sqrt(mean((Y[, 1] - mean(Y[, 1]))^2))
          if (spread < 1e-12) {
            warning("The data are (near) constant, so PCA initialisation is ",
                    "not meaningful; using random initialisation",
                    call. = FALSE)
            Y <- random_start()
          } else {
            Y <- unname(Y) / spread * 1e-4
          }
        } else if (identical(init, "random")) {
          Y <- random_start()
        } else {
          stop("init must be \"pca\", \"random\" or a matrix", call. = FALSE)
        }
      })
      dof <- max(k - 1, 1)
      exact <- params$method == "exact"
      objective <- function(P) {
        function(p, error) {
          res <- mf_tsne_objective(matrix(p, n, k), P, dof, clamp = exact,
                                   error = error)
          res$grad <- as.vector(res$grad)
          res
        }
      }
      stage <- mf_tsne_descent(objective(P * params$early_exaggeration),
                               as.vector(Y), 0, 250, 50, 250, 0.5, rate,
                               params$min_grad_norm)
      if (stage$it < 250 || params$max_iter - 250 > 0) {
        stage <- mf_tsne_descent(objective(P), stage$p, stage$it + 1,
                                 params$max_iter, 50, patience, 0.8, rate,
                                 params$min_grad_norm)
      }
      list(embedding_ = mf_embedding_names(matrix(stage$p, n, k), "tsne"),
           kl_divergence_ = stage$error, n_iter_ = stage$it,
           learning_rate_ = rate)
    },
    extra = function(obj, check) {
      obj$fit_transform <- function(X, y = NULL) obj$fit(X)$embedding_
    }
  )
})

#' Trustworthiness of an embedding
#'
#' How well an embedding keeps local structure, following
#' `sklearn.manifold.trustworthiness`: each row's `n_neighbors` nearest rows
#' in the embedding are penalised by how far down they rank among its
#' neighbours in the original space. The result is 1 when no embedded
#' neighbour is an intruder and falls towards 0 as intruders rank further
#' away. Ties in distance are broken by row order.
#'
#' @param X The original data, or a square distance matrix with
#'   `metric = "precomputed"`.
#' @param X_embedded The embedded rows, in the same order.
#' @param n_neighbors Neighbours considered; less than half the rows.
#' @param metric Distance in the original space: `"euclidean"`,
#'   `"manhattan"`, `"chebyshev"`, `"cosine"`, `"sqeuclidean"`,
#'   `"minkowski"` (power 2) or `"precomputed"`. The embedding always uses
#'   Euclidean distance.
#' @return A number between 0 and 1.
#' @export
#' @examples
#' pca <- PCA$new(n_components = 2)$fit(iris[1:4])
#' trustworthiness(iris[1:4], pca$transform(iris[1:4]), n_neighbors = 10)
trustworthiness <- function(X, X_embedded, n_neighbors = 5,
                            metric = "euclidean") {
  X <- features(X)
  E <- features(X_embedded)
  n <- nrow(X)
  if (nrow(E) != n) {
    stop("X and X_embedded must have the same number of rows", call. = FALSE)
  }
  mf_check_count(n_neighbors, "n_neighbors")
  if (n_neighbors >= n / 2) {
    stop("n_neighbors (", n_neighbors, ") must be less than half the number ",
         "of rows (", n / 2, ")", call. = FALSE)
  }
  if (identical(metric, "precomputed")) {
    D <- mf_square(X)
  } else {
    mf_check_metric(metric, precomputed = FALSE)
    D <- mf_distances(X, NULL, metric)
  }
  diag(D) <- Inf
  rank <- t(apply(D, 1, function(d) {
    r <- integer(n)
    r[order(d, seq_len(n))] <- seq_len(n)
    r
  }))
  DE <- mf_distances(E)
  diag(DE) <- Inf
  near <- nearest(DE, n_neighbors)$index
  ranks <- rank[cbind(rep(seq_len(n), n_neighbors), as.vector(near))] -
    n_neighbors
  penalty <- sum(ranks[ranks > 0])
  1 - penalty * 2 / (n * n_neighbors * (2 * n - 3 * n_neighbors - 1))
}
