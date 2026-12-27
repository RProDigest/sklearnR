# Matrix decomposition beyond PCA: shared helpers, IncrementalPCA, KernelPCA,
# TruncatedSVD, FactorAnalysis and FastICA (scikit-learn user guide 2.5).

# Shared helpers -------------------------------------------------------------

# A random stream that carries on between calls, so that partial_fit() and
# refits draw what a single seeded run would. Without a seed it uses R's own
# generator, so set.seed() applies.
dc_stream <- function(seed) {
  stream <- new.env(parent = emptyenv())
  stream$seed <- seed
  stream$state <- NULL
  stream
}

dc_draw <- function(stream, expr) {
  if (is.null(stream$seed)) return(force(expr))
  old <- get_seed()
  on.exit(restore_seed(old))
  if (is.null(stream$state)) set.seed(stream$seed) else
    assign(".Random.seed", stream$state, envir = globalenv())
  out <- force(expr)
  stream$state <- get_seed()
  out
}

# Rows of each mini-batch, as sklearn.utils.gen_batches() makes them
dc_batches <- function(n, size, min_size = 0) {
  out <- list()
  start <- 0
  for (i in seq_len(n %/% size)) {
    end <- start + size
    if (end + min_size > n) next
    out[[length(out) + 1]] <- (start + 1):end
    start <- end
  }
  if (start < n) out[[length(out) + 1]] <- (start + 1):n
  out
}

# Signs of an SVD as sklearn.utils.extmath.svd_flip() fixes them: the entry of
# largest absolute value in each column of U (u_based) or row of Vt is positive
dc_flip <- function(U, Vt, u_based = TRUE) {
  if (u_based) {
    top <- max.col(t(abs(U)), ties.method = "first")
    s <- sign(U[cbind(top, seq_len(ncol(U)))])
  } else {
    top <- max.col(abs(Vt), ties.method = "first")
    s <- sign(Vt[cbind(seq_len(nrow(Vt)), top)])
  }
  s[s == 0] <- 1
  list(U = if (!is.null(U)) sweep(U, 2, s, "*"), Vt = if (!is.null(Vt)) Vt * s)
}

# Thin SVD returning U, d and Vt
dc_svd <- function(X) {
  s <- svd(X)
  list(U = s$u, d = s$d, Vt = t(s$v))
}

# Halko's randomised SVD (sklearn.utils.extmath.randomized_svd). The Gaussian
# test matrix comes from R's generator. Power iterations are normalised by QR
# where scikit-learn uses LU; both keep the same range, so the result agrees to
# rounding whenever the range finder captures the leading subspace.
dc_randomized_svd <- function(M, k, n_oversamples = 10, n_iter = "auto",
                              normalizer = "auto", flip = TRUE,
                              stream = dc_stream(NULL)) {
  if (identical(n_iter, "auto")) n_iter <- if (k < 0.1 * min(dim(M))) 7 else 4
  transpose <- nrow(M) < ncol(M)
  if (transpose) M <- t(M)
  size <- k + n_oversamples
  Q <- dc_draw(stream, matrix(stats::rnorm(ncol(M) * size), ncol(M), size))
  if (identical(normalizer, "auto")) normalizer <- if (n_iter <= 2) "none" else "QR"
  norm <- if (normalizer == "none") identity else function(A) qr.Q(qr(A))
  for (i in seq_len(n_iter)) {
    Q <- norm(M %*% Q)
    Q <- norm(crossprod(M, Q))
  }
  Q <- qr.Q(qr(M %*% Q))
  s <- dc_svd(crossprod(Q, M))
  U <- Q %*% s$U
  if (flip) {
    f <- if (!transpose) dc_flip(U, s$Vt) else dc_flip(U, s$Vt, u_based = FALSE)
    U <- f$U
    s$Vt <- f$Vt
  }
  keep <- seq_len(min(k, length(s$d)))
  if (transpose) {
    return(list(U = t(s$Vt[keep, , drop = FALSE]), d = s$d[keep],
                Vt = t(U[, keep, drop = FALSE])))
  }
  list(U = U[, keep, drop = FALSE], d = s$d[keep], Vt = s$Vt[keep, , drop = FALSE])
}

# Moore-Penrose inverse with scipy.linalg.pinv's default cut-off
dc_pinv <- function(A) {
  s <- svd(A)
  keep <- s$d > max(dim(A)) * .Machine$double.eps * max(s$d)
  s$v[, keep, drop = FALSE] %*% (t(s$u[, keep, drop = FALSE]) / s$d[keep])
}

dc_whole <- function(x, what, null = TRUE, zero = FALSE) {
  if (null && is.null(x)) return(invisible())
  ok <- is.numeric(x) && length(x) == 1 && is.finite(x) && x == floor(x) &&
    x >= if (zero) 0 else 1
  if (!ok) {
    stop(what, " must be a whole number of at least ", if (zero) 0 else 1,
         if (null) " or NULL", call. = FALSE)
  }
}

dc_number <- function(x, what, lower = 0, upper = Inf) {
  if (!is.numeric(x) || length(x) != 1 || !is.finite(x) || x < lower ||
      x > upper) {
    stop(what, " must be a number from ", lower,
         if (is.finite(upper)) paste(" to", upper), call. = FALSE)
  }
}

dc_choice <- function(x, what, choices) {
  if (!is.character(x) || length(x) != 1 || !x %in% choices) {
    stop(what, " must be one of ", paste0("\"", choices, "\"", collapse = ", "),
         call. = FALSE)
  }
}

dc_flag <- function(x, what) {
  if (!is_flag(x)) stop(what, " must be TRUE or FALSE", call. = FALSE)
}

dc_matrix <- function(X, what = "X") {
  X <- as.matrix(X)
  if (!is.numeric(X) || !length(X) || any(!is.finite(X))) {
    stop(what, " must be a complete numeric matrix", call. = FALSE)
  }
  X
}

dc_names <- function(M, cols, prefix) {
  dimnames(M) <- list(paste0(prefix, seq_len(nrow(M))), cols)
  M
}

# Adds a $partial_fit(X) method. `update(state, X, params)` returns the new
# fitted attributes; `state` is NULL on the first call, otherwise the model.
dc_partial_fit <- function(obj, check, update) {
  obj$partial_fit <- function(X, y = NULL) {
    first <- is.null(obj$n_features_in_)
    X <- if (first) features(X) else check(X)
    fitted <- update(if (first) NULL else obj, X, obj$params)
    list2env(fitted, envir = obj)
    if (first) {
      obj$n_features_in_ <- ncol(X)
      obj$feature_names_in_ <- colnames(X)
    }
    invisible(obj)
  }
}

# IncrementalPCA ---------------------------------------------------------------

#' Incremental principal component analysis
#'
#' Principal component analysis fitted one mini-batch at a time, following
#' `sklearn.decomposition.IncrementalPCA`: each batch updates the running mean
#' and variance (Chan, Golub and LeVeque) and an SVD of the previous components
#' stacked on the centred batch. The result is deterministic and matches
#' scikit-learn, including the signs of the components.
#'
#' @section Construction:
#' `IncrementalPCA$new(n_components = NULL, whiten = FALSE, batch_size = NULL)`
#'
#' * `n_components`: components to keep; `NULL` keeps the smaller of the batch
#'   size and the number of features.
#' * `whiten`: scale the scores to unit variance.
#' * `batch_size`: rows per batch in `$fit()`; `NULL` means five times the
#'   number of features.
#'
#' @section Methods:
#' `$fit(X)`, `$partial_fit(X)` (one more batch; the first call starts a new
#' model), `$transform(X)`, `$fit_transform(X)`, `$inverse_transform(X)`,
#' `$get_covariance()`, `$get_precision()`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `components_`, `explained_variance_`, `explained_variance_ratio_`,
#' `singular_values_`, `mean_`, `var_`, `noise_variance_`, `n_components_`,
#' `n_samples_seen_`, `batch_size_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' ipca <- IncrementalPCA$new(n_components = 2, batch_size = 50)$fit(iris[1:4])
#' ipca$explained_variance_ratio_
#' ipca$partial_fit(iris[1:20, 1:4])$n_samples_seen_
IncrementalPCA <- list(new = function(n_components = NULL, whiten = FALSE,
                                      batch_size = NULL) {
  new_estimator(
    "IncrementalPCA", "transformer",
    list(n_components = n_components, whiten = whiten, batch_size = batch_size),
    fit = function(X, y, params) {
      dc_ipca_check(params)
      size <- if (is.null(params$batch_size)) 5 * ncol(X) else params$batch_size
      state <- NULL
      for (rows in dc_batches(nrow(X), size, max(params$n_components, 0))) {
        state <- dc_ipca_update(state, X[rows, , drop = FALSE], params)
      }
      state$batch_size_ <- size
      state
    },
    transform = function(self, X) {
      out <- sweep(X, 2, self$mean_) %*% t(self$components_)
      if (isTRUE(self$params$whiten)) {
        scale <- pmax(sqrt(self$explained_variance_), .Machine$double.eps)
        out <- sweep(out, 2, scale, "/")
      }
      out
    },
    extra = function(obj, check) {
      dc_partial_fit(obj, check, function(state, X, params) {
        dc_ipca_check(params)
        out <- dc_ipca_update(state, X, params)
        out$batch_size_ <- if (is.null(state$batch_size_)) {
          if (is.null(params$batch_size)) 5 * ncol(X) else params$batch_size
        } else state$batch_size_
        out
      })
      obj$inverse_transform <- function(X) {
        if (is.null(obj$components_)) stop("Call fit first", call. = FALSE)
        X <- dc_matrix(X)
        C <- obj$components_
        if (ncol(X) != nrow(C)) stop("X must have one column per component", call. = FALSE)
        if (isTRUE(obj$params$whiten)) C <- C * sqrt(obj$explained_variance_)
        sweep(X %*% C, 2, obj$mean_, "+")
      }
      obj$get_covariance <- function() dc_pca_covariance(obj)
      obj$get_precision <- function() solve(dc_pca_covariance(obj))
    }
  )
})

dc_ipca_check <- function(params) {
  dc_whole(params$n_components, "n_components")
  dc_flag(params$whiten, "whiten")
  dc_whole(params$batch_size, "batch_size")
}

dc_ipca_update <- function(state, X, params) {
  n <- nrow(X)
  p <- ncol(X)
  k <- params$n_components
  first <- is.null(state$components_)
  if (is.null(k)) {
    k <- if (first) min(n, p) else nrow(state$components_)
  } else if (k > p) {
    stop("n_components=", k, " invalid for n_features=", p, call. = FALSE)
  } else if (k > n && first) {
    stop("n_components=", k, " must be at most the ", n, " rows of the first ",
         "batch", call. = FALSE)
  }
  if (!first && nrow(state$components_) != k) {
    stop("The number of components changed between calls to partial_fit; ",
         "set n_components to a fixed value", call. = FALSE)
  }
  last_n <- if (first) 0 else state$n_samples_seen_
  last_mean <- if (first) numeric(p) else state$mean_
  last_var <- if (first) numeric(p) else state$var_
  # Chan, Golub and LeVeque's update of the column means and variances
  new_sum <- colSums(X)
  total <- last_n + n
  col_mean <- (last_mean * last_n + new_sum) / total
  temp <- sweep(X, 2, new_sum / n)
  new_ss <- colSums(temp^2) - colSums(temp)^2 / n
  if (last_n == 0) {
    ss <- new_ss
  } else {
    ratio <- last_n / n
    ss <- last_var * last_n + new_ss +
      ratio / total * (last_mean * last_n / ratio - new_sum)^2
  }
  col_var <- ss / total
  if (last_n == 0) {
    Xc <- sweep(X, 2, col_mean)
  } else {
    batch_mean <- colMeans(X)
    correction <- sqrt(last_n / total * n) * (last_mean - batch_mean)
    Xc <- rbind(state$singular_values_ * state$components_,
                sweep(X, 2, batch_mean), correction)
  }
  s <- dc_svd(Xc)
  Vt <- dc_flip(NULL, s$Vt, u_based = FALSE)$Vt
  variance <- s$d^2 / (total - 1)
  keep <- seq_len(k)
  list(components_ = dc_names(Vt[keep, , drop = FALSE], colnames(X), "PC"),
       explained_variance_ = variance[keep],
       explained_variance_ratio_ = (s$d^2 / sum(col_var * total))[keep],
       singular_values_ = s$d[keep], mean_ = col_mean, var_ = col_var,
       noise_variance_ = if (k %in% c(n, p)) 0 else mean(variance[-keep]),
       n_components_ = k, n_samples_seen_ = total)
}

dc_pca_covariance <- function(obj) {
  if (is.null(obj$components_)) stop("Call fit first", call. = FALSE)
  C <- obj$components_
  ev <- obj$explained_variance_
  if (isTRUE(obj$params$whiten)) C <- C * sqrt(ev)
  diff <- pmax(ev - obj$noise_variance_, 0)
  cov <- crossprod(C * diff, C)
  diag(cov) <- diag(cov) + obj$noise_variance_
  unname(cov)
}

# KernelPCA ---------------------------------------------------------------------

dc_kernel <- function(A, B, kernel, gamma, degree, coef0, kernel_params = NULL) {
  if (is.function(kernel)) return(as.matrix(do.call(kernel, c(list(A, B), kernel_params))))
  if (identical(kernel, "cosine")) {
    unit <- function(M) {
      r <- sqrt(rowSums(M^2))
      r[r == 0] <- 1
      M / r
    }
    return(tcrossprod(unit(A), unit(B)))
  }
  kernel_matrix(A, B, kernel, gamma, degree, coef0)
}

#' Kernel principal component analysis
#'
#' Principal component analysis in a kernel feature space, following
#' `sklearn.decomposition.KernelPCA`: the centred kernel matrix is
#' eigendecomposed, each eigenvector is signed so that its entry of largest
#' absolute value is positive, and an optional kernel ridge regression learns
#' the map back to the input space (`fit_inverse_transform`).
#'
#' Every `eigen_solver` other than `"randomized"` is solved by a full symmetric
#' eigendecomposition, so `"arpack"` (and `"auto"`) give the exact eigenpairs
#' and ignore `tol` and `max_iter`. `"randomized"` uses a randomised SVD with
#' R's generator.
#'
#' @section Construction:
#' `KernelPCA$new(n_components = NULL, kernel = "linear", gamma = NULL,
#' degree = 3, coef0 = 1, kernel_params = NULL, alpha = 1,
#' fit_inverse_transform = FALSE, eigen_solver = "auto", tol = 0,
#' max_iter = NULL, iterated_power = "auto", remove_zero_eig = FALSE,
#' random_state = NULL)`
#'
#' * `kernel`: `"linear"`, `"poly"`, `"rbf"`, `"sigmoid"`, `"cosine"`,
#'   `"laplacian"`, `"precomputed"` (X is the kernel matrix) or a function of
#'   two matrices, called with `kernel_params` as further arguments.
#' * `gamma`: kernel scale; by default one over the number of features.
#' * `alpha`: ridge penalty of the inverse map.
#' * `remove_zero_eig`: drop components with a zero eigenvalue (always done
#'   when `n_components` is `NULL`).
#'
#' @section Methods:
#' `$fit(X)`, `$transform(X)`, `$fit_transform(X)`, `$inverse_transform(X)`
#' (needs `fit_inverse_transform = TRUE`), `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `eigenvalues_`, `eigenvectors_` (one column per component, unit length),
#' `X_fit_`, `gamma_`, `dual_coef_` and `X_transformed_fit_` (with the inverse
#' map), `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' kpca <- KernelPCA$new(n_components = 2, kernel = "rbf", gamma = 0.5,
#'                       fit_inverse_transform = TRUE)
#' scores <- kpca$fit_transform(iris[1:4])
#' head(kpca$inverse_transform(scores), 3)
KernelPCA <- list(new = function(n_components = NULL, kernel = "linear",
                                 gamma = NULL, degree = 3, coef0 = 1,
                                 kernel_params = NULL, alpha = 1,
                                 fit_inverse_transform = FALSE,
                                 eigen_solver = "auto", tol = 0,
                                 max_iter = NULL, iterated_power = "auto",
                                 remove_zero_eig = FALSE, random_state = NULL) {
  new_estimator(
    "KernelPCA", "transformer",
    list(n_components = n_components, kernel = kernel, gamma = gamma,
         degree = degree, coef0 = coef0, kernel_params = kernel_params,
         alpha = alpha, fit_inverse_transform = fit_inverse_transform,
         eigen_solver = eigen_solver, tol = tol, max_iter = max_iter,
         iterated_power = iterated_power, remove_zero_eig = remove_zero_eig,
         random_state = random_state),
    fit = function(X, y, params) dc_kpca_fit(X, params),
    transform = function(self, X) {
      K <- dc_kpca_kernel(self, X, self$X_fit_)
      K <- t(t(K - rowMeans(K)) - self$.K_fit_rows) + self$.K_fit_all
      lambda <- self$eigenvalues_
      scaled <- self$eigenvectors_
      scaled[, lambda > 0] <- sweep(scaled[, lambda > 0, drop = FALSE], 2,
                                    sqrt(lambda[lambda > 0]), "/")
      scaled[, lambda == 0] <- 0
      K %*% scaled
    },
    extra = function(obj, check) {
      obj$fit_transform <- function(X, y = NULL) {
        obj$fit(X)
        sweep(obj$eigenvectors_, 2, sqrt(obj$eigenvalues_), "*")
      }
      obj$inverse_transform <- function(X) {
        if (is.null(obj$dual_coef_)) {
          stop("The inverse transform needs fit_inverse_transform = TRUE",
               call. = FALSE)
        }
        X <- dc_matrix(X)
        if (ncol(X) != ncol(obj$X_transformed_fit_)) {
          stop("X must have one column per component", call. = FALSE)
        }
        dc_kpca_kernel(obj, X, obj$X_transformed_fit_) %*% obj$dual_coef_
      }
    }
  )
})

dc_kpca_kernel <- function(self, A, B) {
  p <- self$params
  if (identical(p$kernel, "precomputed")) return(A)
  dc_kernel(A, B, p$kernel, self$gamma_, p$degree, p$coef0, p$kernel_params)
}

dc_kpca_fit <- function(X, params) {
  dc_whole(params$n_components, "n_components")
  kernels <- c("linear", "poly", "polynomial", "rbf", "sigmoid", "cosine",
               "laplacian", "precomputed")
  if (!is.function(params$kernel)) dc_choice(params$kernel, "kernel", kernels)
  if (!is.null(params$gamma)) dc_number(params$gamma, "gamma")
  dc_number(params$alpha, "alpha")
  dc_flag(params$fit_inverse_transform, "fit_inverse_transform")
  dc_flag(params$remove_zero_eig, "remove_zero_eig")
  dc_choice(params$eigen_solver, "eigen_solver",
            c("auto", "dense", "arpack", "randomized"))
  precomputed <- identical(params$kernel, "precomputed")
  if (params$fit_inverse_transform && precomputed) {
    stop("Cannot fit_inverse_transform with a precomputed kernel", call. = FALSE)
  }
  gamma <- if (is.null(params$gamma)) 1 / ncol(X) else params$gamma
  self <- list(params = params, gamma_ = gamma)
  K <- dc_kpca_kernel(self, X, X)
  if (nrow(K) != ncol(K)) stop("A precomputed kernel must be square", call. = FALSE)
  rows <- colMeans(K)
  all <- mean(rows)
  K <- t(t(K - rowMeans(K)) - rows) + all
  n <- nrow(K)
  k <- if (is.null(params$n_components)) n else min(n, params$n_components)
  if (params$eigen_solver == "randomized") {
    s <- dc_randomized_svd(K, k, n_iter = params$iterated_power, flip = FALSE,
                           stream = dc_stream(params$random_state))
    lambda <- s$d * sign(rowSums(s$Vt * t(s$U)))
    vectors <- s$U
  } else {
    e <- eigen((K + t(K)) / 2, symmetric = TRUE)
    lambda <- e$values[seq_len(k)]
    vectors <- e$vectors[, seq_len(k), drop = FALSE]
  }
  lambda <- dc_psd_eigenvalues(lambda)
  vectors <- dc_flip(vectors, NULL)$U
  order <- order(lambda, decreasing = TRUE)
  lambda <- lambda[order]
  vectors <- vectors[, order, drop = FALSE]
  if (params$remove_zero_eig || is.null(params$n_components)) {
    vectors <- vectors[, lambda > 0, drop = FALSE]
    lambda <- lambda[lambda > 0]
  }
  out <- list(eigenvalues_ = lambda, eigenvectors_ = vectors, X_fit_ = X,
              gamma_ = gamma, .K_fit_rows = rows, .K_fit_all = all)
  if (params$fit_inverse_transform) {
    Z <- sweep(vectors, 2, sqrt(lambda), "*")
    Kz <- dc_kernel(Z, Z, params$kernel, gamma, params$degree, params$coef0,
                    params$kernel_params)
    diag(Kz) <- diag(Kz) + params$alpha
    out$dual_coef_ <- solve(Kz, X)
    out$X_transformed_fit_ <- Z
  }
  out
}

# sklearn.utils.validation._check_psd_eigenvalues
dc_psd_eigenvalues <- function(lambda) {
  top <- max(lambda)
  if (top < 0) stop("All eigenvalues are negative; the kernel is not ",
                    "positive semi-definite", call. = FALSE)
  low <- min(lambda)
  if (low < -1e-5 * top && low < -1e-10) {
    stop("There are significant negative eigenvalues; the kernel is not ",
         "positive semi-definite", call. = FALSE)
  }
  lambda[lambda < 0] <- 0
  lambda[lambda > 0 & lambda < 1e-12 * top] <- 0
  lambda
}

# TruncatedSVD --------------------------------------------------------------------

#' Truncated singular value decomposition
#'
#' Linear dimensionality reduction by a truncated SVD of the uncentred data
#' (latent semantic analysis), following `sklearn.decomposition.TruncatedSVD`.
#' `algorithm = "arpack"` computes the exact leading singular triplets and
#' matches scikit-learn; `"randomized"` (the default) uses Halko's randomised
#' SVD with R's generator, so it agrees with scikit-learn to the accuracy of
#' the method rather than digit for digit. Components are signed as
#' scikit-learn signs them.
#'
#' @section Construction:
#' `TruncatedSVD$new(n_components = 2, algorithm = "randomized", n_iter = 5,
#' n_oversamples = 10, power_iteration_normalizer = "auto",
#' random_state = NULL, tol = 0)`
#'
#' `power_iteration_normalizer` may be `"auto"`, `"QR"`, `"LU"` (treated as
#' `"QR"`, which spans the same range) or `"none"`. `tol` is accepted for
#' `"arpack"`, whose exact solution needs none.
#'
#' @section Methods:
#' `$fit(X)`, `$transform(X)`, `$fit_transform(X)`, `$inverse_transform(X)`,
#' `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `components_`, `explained_variance_`, `explained_variance_ratio_`,
#' `singular_values_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' svd <- TruncatedSVD$new(n_components = 2, algorithm = "arpack")
#' head(svd$fit_transform(mtcars), 3)
#' svd$explained_variance_ratio_
TruncatedSVD <- list(new = function(n_components = 2, algorithm = "randomized",
                                    n_iter = 5, n_oversamples = 10,
                                    power_iteration_normalizer = "auto",
                                    random_state = NULL, tol = 0) {
  new_estimator(
    "TruncatedSVD", "transformer",
    list(n_components = n_components, algorithm = algorithm, n_iter = n_iter,
         n_oversamples = n_oversamples,
         power_iteration_normalizer = power_iteration_normalizer,
         random_state = random_state, tol = tol),
    fit = function(X, y, params) dc_tsvd_fit(X, params)$model,
    transform = function(self, X) X %*% t(self$components_),
    extra = function(obj, check) {
      obj$fit_transform <- function(X, y = NULL) {
        obj$fit(X)
        if (obj$params$algorithm == "arpack") {
          return(sweep(obj$.U, 2, obj$singular_values_, "*"))
        }
        obj$transform(X)
      }
      obj$inverse_transform <- function(X) {
        if (is.null(obj$components_)) stop("Call fit first", call. = FALSE)
        X <- dc_matrix(X)
        if (ncol(X) != nrow(obj$components_)) {
          stop("X must have one column per component", call. = FALSE)
        }
        X %*% obj$components_
      }
    }
  )
})

dc_tsvd_fit <- function(X, params) {
  dc_whole(params$n_components, "n_components", null = FALSE)
  dc_choice(params$algorithm, "algorithm", c("arpack", "randomized"))
  dc_whole(params$n_iter, "n_iter", null = FALSE, zero = TRUE)
  dc_whole(params$n_oversamples, "n_oversamples", null = FALSE, zero = TRUE)
  dc_choice(params$power_iteration_normalizer, "power_iteration_normalizer",
            c("auto", "QR", "LU", "none"))
  dc_number(params$tol, "tol")
  if (ncol(X) < 2) stop("TruncatedSVD needs at least two features", call. = FALSE)
  k <- params$n_components
  if (params$algorithm == "arpack") {
    if (k >= min(dim(X))) {
      stop("n_components must be smaller than ", min(dim(X)), " with ",
           "algorithm = \"arpack\"", call. = FALSE)
    }
    s <- dc_svd(X)
    keep <- seq_len(k)
    f <- dc_flip(s$U[, keep, drop = FALSE], s$Vt[keep, , drop = FALSE],
                 u_based = FALSE)
    U <- f$U
    Vt <- f$Vt
    d <- s$d[keep]
    scores <- sweep(U, 2, d, "*")
  } else {
    if (k > ncol(X)) stop("n_components must be at most ", ncol(X), call. = FALSE)
    normalizer <- if (params$power_iteration_normalizer == "LU") "QR" else
      params$power_iteration_normalizer
    s <- dc_randomized_svd(X, k, params$n_oversamples, params$n_iter,
                           normalizer, flip = FALSE,
                           stream = dc_stream(params$random_state))
    f <- dc_flip(s$U, s$Vt, u_based = FALSE)
    U <- f$U
    Vt <- f$Vt
    d <- s$d
    scores <- X %*% t(Vt)
  }
  pvar <- function(M) colMeans(sweep(M, 2, colMeans(M))^2)
  variance <- pvar(scores)
  model <- list(components_ = dc_names(Vt, colnames(X), "SV"),
                explained_variance_ = variance,
                explained_variance_ratio_ = variance / sum(pvar(X)),
                singular_values_ = d, .U = U)
  list(model = model)
}

# FactorAnalysis ------------------------------------------------------------------

#' Factor analysis
#'
#' Maximum-likelihood factor analysis by the SVD-based EM of Barber (2012),
#' following `sklearn.decomposition.FactorAnalysis`, with optional varimax or
#' quartimax rotation of the loadings.
#'
#' `svd_method = "lapack"` is deterministic and matches scikit-learn up to the
#' sign of each factor, which LAPACK chooses. `"randomized"` (scikit-learn's
#' default) draws its test matrix from R's generator; when the number of
#' features is at most `n_components + 10` its range finder is exact and the
#' fit agrees with `"lapack"` to rounding.
#'
#' @section Construction:
#' `FactorAnalysis$new(n_components = NULL, tol = 0.01, max_iter = 1000,
#' noise_variance_init = NULL, svd_method = "randomized", iterated_power = 3,
#' rotation = NULL, random_state = 0)`
#'
#' * `rotation`: `NULL`, `"varimax"` or `"quartimax"`.
#' * `noise_variance_init`: starting noise variance of each feature (default
#'   all ones).
#'
#' @section Methods:
#' `$fit(X)`, `$transform(X)` (posterior means of the factors),
#' `$fit_transform(X)`, `$get_covariance()`, `$get_precision()`,
#' `$score_samples(X)` (log-likelihood of each row), `$score(X)` (their mean),
#' `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `components_` (one row per factor), `noise_variance_`, `loglike_`,
#' `n_iter_`, `mean_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' fa <- FactorAnalysis$new(n_components = 2, rotation = "varimax",
#'                          svd_method = "lapack")$fit(scale(mtcars))
#' round(fa$components_, 2)
#' fa$score(scale(mtcars))
FactorAnalysis <- list(new = function(n_components = NULL, tol = 1e-2,
                                      max_iter = 1000, noise_variance_init = NULL,
                                      svd_method = "randomized",
                                      iterated_power = 3, rotation = NULL,
                                      random_state = 0) {
  new_estimator(
    "FactorAnalysis", "transformer",
    list(n_components = n_components, tol = tol, max_iter = max_iter,
         noise_variance_init = noise_variance_init, svd_method = svd_method,
         iterated_power = iterated_power, rotation = rotation,
         random_state = random_state),
    fit = function(X, y, params) dc_fa_fit(X, params),
    transform = function(self, X) {
      W <- self$components_
      Wpsi <- sweep(W, 2, self$noise_variance_, "/")
      cov_z <- solve(diag(nrow(W)) + tcrossprod(Wpsi, W))
      sweep(X, 2, self$mean_) %*% t(Wpsi) %*% cov_z
    },
    extra = function(obj, check) {
      obj$get_covariance <- function() {
        if (is.null(obj$components_)) stop("Call fit first", call. = FALSE)
        cov <- crossprod(obj$components_)
        diag(cov) <- diag(cov) + obj$noise_variance_
        unname(cov)
      }
      obj$get_precision <- function() solve(obj$get_covariance())
      obj$score_samples <- function(X) {
        Xr <- sweep(check(X), 2, obj$mean_)
        precision <- obj$get_precision()
        logdet <- determinant(precision, logarithm = TRUE)$modulus
        drop(-0.5 * rowSums(Xr * (Xr %*% precision)) -
               0.5 * (ncol(Xr) * log(2 * pi) - as.numeric(logdet)))
      }
      obj$score <- function(X, y = NULL) mean(obj$score_samples(X))
    }
  )
})

dc_fa_fit <- function(X, params) {
  dc_whole(params$n_components, "n_components")
  dc_number(params$tol, "tol")
  dc_whole(params$max_iter, "max_iter", null = FALSE)
  dc_choice(params$svd_method, "svd_method", c("lapack", "randomized"))
  dc_whole(params$iterated_power, "iterated_power", null = FALSE, zero = TRUE)
  if (!is.null(params$rotation)) {
    dc_choice(params$rotation, "rotation", c("varimax", "quartimax"))
  }
  n <- nrow(X)
  p <- ncol(X)
  k <- if (is.null(params$n_components)) p else params$n_components
  mean <- colMeans(X)
  X <- sweep(X, 2, mean)
  var <- colMeans(X^2)
  psi <- if (is.null(params$noise_variance_init)) rep(1, p) else {
    if (length(params$noise_variance_init) != p) {
      stop("noise_variance_init needs one value per feature", call. = FALSE)
    }
    as.numeric(params$noise_variance_init)
  }
  small <- 1e-12
  llconst <- p * log(2 * pi) + k
  stream <- dc_stream(params$random_state)
  top_svd <- function(M) {
    if (params$svd_method == "lapack") {
      s <- dc_svd(M)
      keep <- seq_len(min(k, length(s$d)))
      list(d = s$d[keep], Vt = s$Vt[keep, , drop = FALSE],
           rest = sum(s$d[-keep]^2))
    } else {
      s <- dc_randomized_svd(M, k, n_iter = params$iterated_power,
                             stream = stream)
      list(d = s$d, Vt = s$Vt, rest = sum(M^2) - sum(s$d^2))
    }
  }
  loglike <- numeric()
  old <- -Inf
  converged <- FALSE
  for (i in seq_len(params$max_iter)) {
    sqrt_psi <- sqrt(psi) + small
    s <- top_svd(sweep(X, 2, sqrt_psi * sqrt(n), "/"))
    s2 <- s$d^2
    W <- sweep(sqrt(pmax(s2 - 1, 0)) * s$Vt, 2, sqrt_psi, "*")
    ll <- -n / 2 * (llconst + sum(log(s2)) + s$rest + sum(log(psi)))
    loglike <- c(loglike, ll)
    if (ll - old < params$tol) {
      converged <- TRUE
      break
    }
    old <- ll
    psi <- pmax(var - colSums(W^2), small)
  }
  if (!converged) warning("FactorAnalysis did not converge", call. = FALSE)
  if (!is.null(params$rotation)) {
    W <- dc_rotate(t(W), params$rotation)[seq_len(min(k, nrow(W))), , drop = FALSE]
  }
  list(components_ = dc_names(W, colnames(X), "F"), noise_variance_ = psi,
       loglike_ = loglike, n_iter_ = i, mean_ = mean)
}

# Orthogonal rotation of a features-by-factors loading matrix; returns
# factors by features
dc_rotate <- function(L, method, tol = 1e-6, max_iter = 100) {
  R <- diag(ncol(L))
  var <- 0
  for (i in seq_len(max_iter)) {
    rot <- L %*% R
    tmp <- if (method == "varimax") {
      sweep(rot, 2, colSums(rot^2) / nrow(L), "*")
    } else 0
    s <- svd(crossprod(L, rot^3 - tmp))
    R <- s$u %*% t(s$v)
    new <- sum(s$d)
    if (var != 0 && new < var * (1 + tol)) break
    var <- new
  }
  t(L %*% R)
}

# FastICA ---------------------------------------------------------------------

#' Independent component analysis
#'
#' FastICA, following `sklearn.decomposition.FastICA`: the data are centred and
#' whitened, then the unmixing matrix is found by the parallel (symmetric) or
#' the deflation fixed-point algorithm with the `"logcosh"`, `"exp"` or
#' `"cube"` contrast function.
#'
#' Given `w_init` the fit is deterministic and matches scikit-learn. Without it
#' the starting matrix is drawn from R's generator, so the components agree
#' with scikit-learn's only up to the usual sign and order ambiguity of ICA.
#'
#' @section Construction:
#' `FastICA$new(n_components = NULL, algorithm = "parallel",
#' whiten = "unit-variance", fun = "logcosh", fun_args = NULL, max_iter = 200,
#' tol = 1e-4, w_init = NULL, whiten_solver = "svd", random_state = NULL)`
#'
#' * `whiten`: `"unit-variance"` (sources scaled to unit variance),
#'   `"arbitrary-variance"` or `FALSE` (data already white; `n_components` is
#'   then ignored).
#' * `fun`: `"logcosh"`, `"exp"`, `"cube"` or a function `f(x, ...)` of a
#'   matrix with one row per component, returning a list of the contrast's
#'   derivative (same shape) and the row means of its second derivative;
#'   `fun_args` is a list of further arguments (`alpha` for `"logcosh"`, from
#'   1 to 2).
#' * `w_init`: starting unmixing matrix, `n_components` square.
#' * `whiten_solver`: `"svd"` or `"eigh"`.
#'
#' @section Methods:
#' `$fit(X)`, `$transform(X)` (the sources), `$fit_transform(X)`,
#' `$inverse_transform(X)`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `components_` (unmixing matrix), `mixing_`, `mean_` and `whitening_` (when
#' whitening), `n_iter_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' time <- seq(0, 8, length.out = 400)
#' S <- cbind(sin(2 * time), sign(sin(3 * time)))
#' X <- S %*% matrix(c(1, 0.5, 1, 2), 2)
#' ica <- FastICA$new(n_components = 2, random_state = 0)
#' cor(ica$fit_transform(X), S)
FastICA <- list(new = function(n_components = NULL, algorithm = "parallel",
                               whiten = "unit-variance", fun = "logcosh",
                               fun_args = NULL, max_iter = 200, tol = 1e-4,
                               w_init = NULL, whiten_solver = "svd",
                               random_state = NULL) {
  new_estimator(
    "FastICA", "transformer",
    list(n_components = n_components, algorithm = algorithm, whiten = whiten,
         fun = fun, fun_args = fun_args, max_iter = max_iter, tol = tol,
         w_init = w_init, whiten_solver = whiten_solver,
         random_state = random_state),
    fit = function(X, y, params) dc_ica_fit(X, params),
    transform = function(self, X) {
      if (!isFALSE(self$params$whiten)) X <- sweep(X, 2, self$mean_)
      X %*% t(self$components_)
    },
    extra = function(obj, check) {
      obj$inverse_transform <- function(X) {
        if (is.null(obj$components_)) stop("Call fit first", call. = FALSE)
        X <- dc_matrix(X)
        if (ncol(X) != ncol(obj$mixing_)) {
          stop("X must have one column per component", call. = FALSE)
        }
        out <- X %*% t(obj$mixing_)
        if (!isFALSE(obj$params$whiten)) out <- sweep(out, 2, obj$mean_, "+")
        out
      }
    }
  )
})

dc_ica_contrast <- function(fun, args) {
  alpha <- if (is.null(args$alpha)) 1 else args$alpha
  if (is.function(fun)) {
    return(function(x) {
      out <- do.call(fun, c(list(x), args))
      list(as.matrix(out[[1]]), as.numeric(out[[2]]))
    })
  }
  switch(fun,
    logcosh = function(x) {
      gx <- tanh(alpha * x)
      list(gx, rowMeans(alpha * (1 - gx^2)))
    },
    exp = function(x) {
      e <- exp(-x^2 / 2)
      list(x * e, rowMeans((1 - x^2) * e))
    },
    cube = function(x) list(x^3, rowMeans(3 * x^2))
  )
}

dc_sym_decorrelation <- function(W) {
  e <- eigen(tcrossprod(W), symmetric = TRUE)
  s <- pmax(e$values, .Machine$double.xmin)
  e$vectors %*% (t(e$vectors) / sqrt(s)) %*% W
}

dc_ica_fit <- function(X, params) {
  dc_whole(params$n_components, "n_components")
  dc_choice(params$algorithm, "algorithm", c("parallel", "deflation"))
  whiten <- params$whiten
  if (!isFALSE(whiten)) {
    dc_choice(whiten, "whiten", c("unit-variance", "arbitrary-variance"))
  }
  if (!is.function(params$fun)) {
    dc_choice(params$fun, "fun", c("logcosh", "exp", "cube"))
  }
  dc_whole(params$max_iter, "max_iter", null = FALSE)
  dc_number(params$tol, "tol")
  dc_choice(params$whiten_solver, "whiten_solver", c("svd", "eigh"))
  args <- if (is.null(params$fun_args)) list() else params$fun_args
  alpha <- if (is.null(args$alpha)) 1 else args$alpha
  if (!is.numeric(alpha) || alpha < 1 || alpha > 2) {
    stop("alpha must be in [1, 2]", call. = FALSE)
  }
  if (nrow(X) < 2) stop("FastICA needs at least two rows", call. = FALSE)
  g <- dc_ica_contrast(params$fun, args)
  n <- nrow(X)
  p <- ncol(X)
  k <- params$n_components
  if (isFALSE(whiten) && !is.null(k)) {
    warning("Ignoring n_components with whiten = FALSE", call. = FALSE)
    k <- NULL
  }
  if (is.null(k)) k <- min(n, p)
  if (k > min(n, p)) {
    k <- min(n, p)
    warning("n_components is too large: it will be set to ", k, call. = FALSE)
  }
  XT <- t(X)
  if (!isFALSE(whiten)) {
    mean <- colMeans(X)
    XT <- XT - mean
    if (params$whiten_solver == "eigh") {
      e <- eigen(tcrossprod(XT), symmetric = TRUE)
      d <- e$values
      d[d < .Machine$double.eps * 10] <- .Machine$double.eps * 10
      d <- sqrt(d)
      u <- e$vectors
    } else {
      s <- svd(XT, nv = 0)
      u <- s$u
      d <- s$d
    }
    u <- sweep(u, 2, sign(u[1, ]), "*")
    K <- t(sweep(u, 2, d, "/"))[seq_len(k), , drop = FALSE]
    X1 <- K %*% XT * sqrt(n)
  } else {
    X1 <- XT
  }
  w_init <- params$w_init
  if (is.null(w_init)) {
    w_init <- with_seed(params$random_state, matrix(stats::rnorm(k * k), k, k))
  } else {
    w_init <- as.matrix(w_init)
    if (!identical(dim(w_init), c(as.integer(k), as.integer(k)))) {
      stop("w_init must be a ", k, " by ", k, " matrix", call. = FALSE)
    }
  }
  run <- if (params$algorithm == "parallel") dc_ica_parallel else dc_ica_deflation
  fit <- run(X1, params$tol, g, params$max_iter, w_init)
  W <- fit$W
  out <- list(n_iter_ = fit$n_iter)
  if (!isFALSE(whiten)) {
    if (whiten == "unit-variance") {
      S <- t(W %*% K %*% XT)
      sd <- sqrt(colMeans(sweep(S, 2, colMeans(S))^2))
      W <- W / sd
    }
    components <- W %*% K
    out$mean_ <- mean
    out$whitening_ <- dc_names(K, colnames(X), "W")
  } else {
    components <- W
  }
  out$components_ <- dc_names(components, colnames(X), "IC")
  out$mixing_ <- dc_pinv(components)
  out
}

dc_ica_parallel <- function(X, tol, g, max_iter, w_init) {
  W <- dc_sym_decorrelation(w_init)
  p <- ncol(X)
  converged <- FALSE
  for (i in seq_len(max_iter)) {
    r <- g(W %*% X)
    W1 <- dc_sym_decorrelation(tcrossprod(r[[1]], X) / p - r[[2]] * W)
    lim <- max(abs(abs(rowSums(W1 * W)) - 1))
    W <- W1
    if (lim < tol) {
      converged <- TRUE
      break
    }
  }
  if (!converged) {
    warning("FastICA did not converge; consider increasing tol or max_iter",
            call. = FALSE)
  }
  list(W = W, n_iter = i)
}

dc_ica_deflation <- function(X, tol, g, max_iter, w_init) {
  k <- nrow(w_init)
  W <- matrix(0, k, k)
  iters <- integer(k)
  for (j in seq_len(k)) {
    w <- w_init[j, ]
    w <- w / sqrt(sum(w^2))
    for (i in seq_len(max_iter)) {
      r <- g(matrix(w %*% X, 1))
      w1 <- drop(X %*% r[[1]][1, ]) / ncol(X) - mean(r[[2]]) * w
      if (j > 1) {
        Wj <- W[seq_len(j - 1), , drop = FALSE]
        w1 <- w1 - drop(crossprod(Wj, Wj %*% w1))
      }
      w1 <- w1 / sqrt(sum(w1^2))
      lim <- abs(abs(sum(w1 * w)) - 1)
      w <- w1
      if (lim < tol) break
    }
    iters[j] <- i
    W[j, ] <- w
  }
  list(W = W, n_iter = max(iters))
}
