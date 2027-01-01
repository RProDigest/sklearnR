# Covariance estimation (sklearn.covariance) ---------------------------------

# Random numbers in the order NumPy's legacy RandomState draws them -----------
#
# With a whole-number seed the stream is NumPy's own (see numpy-rng.R): 32-bit
# outputs, doubles from two of them, normals by the legacy polar method with
# its cached second value, and bounded integers by masked rejection. Without a
# seed the same constructions run on R's generator, so set.seed() applies.
co_rng <- function(seed = NULL) {
  state <- if (is.null(seed)) NULL else numpy_state(seed)
  buffer <- numeric()
  used <- 0
  has_gauss <- FALSE
  cached <- 0
  draw <- function(n) {
    if (is.null(state)) return(floor(stats::runif(n) * 2^32))
    old <- get_seed()
    on.exit(restore_seed(old))
    assign(".Random.seed", state, envir = globalenv())
    out <- floor(stats::runif(n) * 2^32)
    state <<- get_seed()
    out
  }
  take <- function(n) {
    if (n == 0) return(numeric())
    left <- length(buffer) - used
    if (left < n) {
      buffer <<- c(buffer[seq_len(left) + used], draw(max(n - left, 4096)))
      used <<- 0
    }
    out <- buffer[used + seq_len(n)]
    used <<- used + n
    out
  }
  double <- function(n) {
    u <- take(2 * n)
    a <- floor(u[c(TRUE, FALSE)] / 32)
    b <- floor(u[c(FALSE, TRUE)] / 64)
    (a * 67108864 + b) / 9007199254740992
  }
  gauss <- function(n) {
    out <- numeric(n)
    got <- 0
    if (n > 0 && has_gauss) {
      out[1] <- cached
      has_gauss <<- FALSE
      got <- 1
    }
    while (got < n) {
      pairs <- ceiling((n - got) / 2)
      d <- matrix(2 * double(2 * pairs) - 1, 2)
      r2 <- colSums(d^2)
      ok <- which(r2 < 1 & r2 != 0)
      if (!length(ok)) next
      f <- sqrt(-2 * log(r2[ok]) / r2[ok])
      values <- rbind(f * d[2, ok], f * d[1, ok])
      values <- as.vector(values)
      need <- n - got
      if (length(values) > need) {
        cached <<- values[need + 1]
        has_gauss <<- TRUE
        values <- values[seq_len(need)]
      }
      out[got + seq_along(values)] <- values
      got <- got + length(values)
    }
    out
  }
  # n integers uniform on 0..high-1
  randint <- function(high, n) {
    range <- high - 1
    if (range == 0) return(numeric(n))
    size <- 2^(floor(log2(range)) + 1)
    out <- numeric()
    while (length(out) < n) {
      v <- take(n - length(out)) %% size
      out <- c(out, v[v <= range])
    }
    out
  }
  # A random ordering of 0..n-1, as RandomState.permutation(n)
  permutation <- function(n) {
    x <- seq_len(n) - 1
    for (i in rev(seq_len(max(n - 1, 0)))) {
      size <- 2^(floor(log2(i)) + 1)
      repeat {
        j <- take(1) %% size
        if (j <= i) break
      }
      swap <- x[i + 1]
      x[i + 1] <- x[j + 1]
      x[j + 1] <- swap
    }
    x
  }
  list(double = double, gauss = gauss, randint = randint,
       permutation = permutation)
}

# Linear algebra in scipy's terms --------------------------------------------

# Pseudo-inverse of a symmetric matrix (scipy.linalg.pinvh's default cut-off)
co_pinvh <- function(A) {
  e <- eigen(A, symmetric = TRUE)
  cut <- max(abs(e$values)) * nrow(A) * .Machine$double.eps
  keep <- abs(e$values) > cut
  V <- e$vectors[, keep, drop = FALSE]
  out <- V %*% (t(V) / e$values[keep])
  dimnames(out) <- dimnames(A)
  out
}

# log|A|, or -Inf when A is not positive definite (sklearn's fast_logdet)
co_logdet <- function(A) {
  d <- determinant(A, logarithm = TRUE)
  if (d$sign <= 0) return(-Inf)
  as.numeric(d$modulus)
}

co_log_likelihood <- function(emp_cov, precision) {
  p <- nrow(precision)
  (-sum(emp_cov * precision) + co_logdet(precision) - p * log(2 * pi)) / 2
}

co_flag <- function(x, what) {
  if (!is_flag(x)) stop(what, " must be TRUE or FALSE", call. = FALSE)
}

co_empirical <- function(X, assume_centered = FALSE) {
  if (!assume_centered) X <- sweep(X, 2, colMeans(X))
  out <- crossprod(X) / nrow(X)
  dimnames(out) <- list(colnames(X), colnames(X))
  out
}

co_shrink <- function(emp_cov, shrinkage) {
  mu <- sum(diag(emp_cov)) / ncol(emp_cov)
  out <- (1 - shrinkage) * emp_cov
  diag(out) <- diag(out) + shrinkage * mu
  out
}

co_ledoit_wolf_shrinkage <- function(X) {
  n <- nrow(X)
  p <- ncol(X)
  if (p == 1) return(0)
  X2 <- X^2
  trace <- colSums(X2) / n
  mu <- sum(trace) / p
  beta_ <- sum(crossprod(X2))
  delta_ <- sum(crossprod(X)^2) / n^2
  beta <- 1 / (p * n) * (beta_ / n - delta_)
  delta <- (delta_ - 2 * mu * sum(trace) + p * mu^2) / p
  beta <- min(beta, delta)
  if (beta == 0) 0 else beta / delta
}

# Covariance and shrinkage of already centred data, as _ledoit_wolf and _oas
co_ledoit_wolf_fit <- function(X) {
  if (ncol(X) == 1) {
    return(list(covariance = matrix(mean(X^2), 1, 1,
                                    dimnames = list(colnames(X), colnames(X))),
                shrinkage = 0))
  }
  s <- co_ledoit_wolf_shrinkage(X)
  list(covariance = co_shrink(co_empirical(X, TRUE), s), shrinkage = s)
}

co_oas_fit <- function(X) {
  if (ncol(X) == 1) {
    return(list(covariance = matrix(mean(X^2), 1, 1,
                                    dimnames = list(colnames(X), colnames(X))),
                shrinkage = 0))
  }
  n <- nrow(X)
  p <- ncol(X)
  emp <- co_empirical(X, TRUE)
  alpha <- mean(emp^2)
  mu <- sum(diag(emp)) / p
  num <- alpha + mu^2
  den <- (n + 1) * (alpha - mu^2 / p)
  s <- if (den == 0) 1 else min(num / den, 1)
  list(covariance = co_shrink(emp, s), shrinkage = s)
}

co_location <- function(X, assume_centered) {
  if (assume_centered) {
    stats::setNames(numeric(ncol(X)), colnames(X))
  } else {
    colMeans(X)
  }
}

#' Covariance of the columns of a matrix
#'
#' Maximum likelihood covariance estimates and their shrunk versions, as the
#' functions of `sklearn.covariance` compute them.
#'
#' * `empirical_covariance()` divides by the number of rows, not by one less.
#' * `shrunk_covariance()` moves a covariance matrix towards a multiple of the
#'   identity: `(1 - shrinkage) * cov + shrinkage * mu * I`, where `mu` is the
#'   mean of its diagonal.
#' * `ledoit_wolf()` and `oas()` choose that shrinkage from the data, by the
#'   Ledoit-Wolf formula and the oracle approximating shrinkage formula.
#'
#' @param X Numeric features, one row per observation.
#' @param emp_cov A covariance matrix.
#' @param shrinkage Coefficient in \[0, 1\].
#' @param assume_centered If `TRUE`, the data are not centred first.
#' @param block_size Accepted for compatibility; the estimate is computed in
#'   one block.
#' @return `empirical_covariance()` and `shrunk_covariance()` return a matrix;
#'   `ledoit_wolf()` and `oas()` return a list of `shrunk_cov` and `shrinkage`,
#'   the two values scikit-learn returns.
#' @seealso [covariance] for the estimator versions.
#' @name covariance_functions
#' @examples
#' empirical_covariance(iris[1:4])
#' shrunk_covariance(empirical_covariance(iris[1:4]), 0.2)
#' ledoit_wolf(iris[1:4])$shrinkage
#' oas(iris[1:4])$shrinkage
NULL

#' @rdname covariance_functions
#' @export
empirical_covariance <- function(X, assume_centered = FALSE) {
  X <- features(X)
  co_flag(assume_centered, "assume_centered")
  if (nrow(X) == 1) {
    warning("Only one sample available. You may want to reshape your data ",
            "array", call. = FALSE)
  }
  co_empirical(X, assume_centered)
}

#' @rdname covariance_functions
#' @export
shrunk_covariance <- function(emp_cov, shrinkage = 0.1) {
  emp_cov <- features(emp_cov)
  if (nrow(emp_cov) != ncol(emp_cov)) {
    stop("emp_cov must be a square matrix", call. = FALSE)
  }
  co_check_fraction(shrinkage, "shrinkage", zero = TRUE)
  co_shrink(emp_cov, shrinkage)
}

#' @rdname covariance_functions
#' @export
ledoit_wolf <- function(X, assume_centered = FALSE, block_size = 1000) {
  m <- LedoitWolf$new(store_precision = FALSE,
                      assume_centered = assume_centered,
                      block_size = block_size)$fit(X)
  list(shrunk_cov = m$covariance_, shrinkage = m$shrinkage_)
}

#' @rdname covariance_functions
#' @export
oas <- function(X, assume_centered = FALSE) {
  m <- OAS$new(store_precision = FALSE, assume_centered = assume_centered)$fit(X)
  list(shrunk_cov = m$covariance_, shrinkage = m$shrinkage_)
}

co_check_fraction <- function(x, what, zero = FALSE) {
  ok <- is.numeric(x) && length(x) == 1 && is.finite(x) && x <= 1 &&
    (x > 0 || (zero && x == 0))
  if (!ok) {
    stop(what, " must be a number in ", if (zero) "[0, 1]" else "(0, 1]",
         call. = FALSE)
  }
}

# Methods every covariance estimator shares
co_covariance_methods <- function(obj, check) {
  obj$get_precision <- function() {
    if (is.null(obj$covariance_)) stop("Call fit first", call. = FALSE)
    if (!is.null(obj$precision_)) obj$precision_ else co_pinvh(obj$covariance_)
  }
  obj$mahalanobis <- function(X) {
    X <- check(X)
    centred <- sweep(X, 2, obj$location_)
    unname(rowSums((centred %*% obj$get_precision()) * centred))
  }
  obj$score <- function(X_test, y = NULL) {
    X <- check(X_test)
    test_cov <- co_empirical(sweep(X, 2, obj$location_), TRUE)
    co_log_likelihood(test_cov, obj$get_precision())
  }
  obj$error_norm <- function(comp_cov, norm = "frobenius", scaling = TRUE,
                             squared = TRUE) {
    if (is.null(obj$covariance_)) stop("Call fit first", call. = FALSE)
    error <- as.matrix(comp_cov) - obj$covariance_
    squared_norm <- switch(norm,
      frobenius = sum(error^2),
      spectral = max(svd(crossprod(error), 0, 0)$d),
      stop("Only spectral and frobenius norms are implemented", call. = FALSE)
    )
    if (scaling) squared_norm <- squared_norm / nrow(error)
    if (squared) squared_norm else sqrt(squared_norm)
  }
}

co_set_covariance <- function(covariance, store_precision) {
  list(covariance_ = covariance,
       precision_ = if (store_precision) co_pinvh(covariance) else NULL)
}

co_covariance_estimator <- function(name, params, fit, extra = NULL) {
  new_estimator(
    name, "unsupervised", params,
    fit = function(X, y, params) {
      if (!is.null(params$store_precision)) {
        co_flag(params$store_precision, "store_precision")
      }
      co_flag(params$assume_centered, "assume_centered")
      fit(X, params)
    },
    extra = function(obj, check) {
      co_covariance_methods(obj, check)
      if (!is.null(extra)) extra(obj, check)
    }
  )
}

#' Covariance estimators
#'
#' Estimators of a covariance matrix and its inverse (the precision matrix),
#' following `sklearn.covariance`. Each one stores `location_`,
#' `covariance_` and `precision_`, and has scikit-learn's `$mahalanobis()`,
#' `$score()` and `$error_norm()`.
#'
#' * `EmpiricalCovariance` is the maximum likelihood estimate.
#' * `ShrunkCovariance` shrinks it towards a multiple of the identity by a
#'   fixed `shrinkage`; `LedoitWolf` and `OAS` choose the shrinkage from the
#'   data.
#' * `GraphicalLasso` estimates a sparse precision matrix with an L1 penalty
#'   `alpha`, by the same cyclic coordinate descent (with gap safe screening)
#'   that scikit-learn's `mode = "cd"` runs. `mode = "lars"` is not provided.
#'   `covariance = "precomputed"` takes a covariance matrix in place of `X`.
#' * `GraphicalLassoCV` chooses `alpha` by cross-validated log-likelihood over
#'   a grid that it refines `n_refinements` times, warm-starting along the
#'   path exactly as scikit-learn does.
#' * `MinCovDet` is the robust minimum covariance determinant estimate, found
#'   by the FastMCD algorithm and then corrected and reweighted.
#'
#' FastMCD starts from random subsets. With a whole-number `random_state` the
#' subsets are drawn from NumPy's legacy `RandomState(random_state)` stream, so
#' `MinCovDet` and [EllipticEnvelope] reproduce scikit-learn's fit for the same
#' seed; with `NULL` they come from R's generator.
#'
#' @section Construction:
#' `EmpiricalCovariance$new(store_precision = TRUE, assume_centered = FALSE)`
#'
#' `ShrunkCovariance$new(store_precision = TRUE, assume_centered = FALSE,
#' shrinkage = 0.1)`
#'
#' `LedoitWolf$new(store_precision = TRUE, assume_centered = FALSE,
#' block_size = 1000)`
#'
#' `OAS$new(store_precision = TRUE, assume_centered = FALSE)`
#'
#' `GraphicalLasso$new(alpha = 0.01, mode = "cd", covariance = NULL,
#' tol = 1e-4, enet_tol = 1e-4, max_iter = 100, verbose = FALSE,
#' eps = .Machine$double.eps, assume_centered = FALSE)`
#'
#' `GraphicalLassoCV$new(alphas = 4, n_refinements = 4, cv = NULL, tol = 1e-4,
#' enet_tol = 1e-4, max_iter = 100, mode = "cd", n_jobs = NULL,
#' verbose = FALSE, eps = .Machine$double.eps, assume_centered = FALSE)`
#'
#' `MinCovDet$new(store_precision = TRUE, assume_centered = FALSE,
#' support_fraction = NULL, random_state = NULL)`
#'
#' * `alphas`: the number of grid points, or a vector of penalties to try (then
#'   no refinement is done).
#' * `cv`: `NULL` (five unshuffled folds), a number of folds or a splitter such
#'   as [KFold].
#' * `support_fraction`: share of rows in the raw MCD support; `NULL` uses
#'   `(n + p + 1) / 2` rows.
#' * `block_size`, `n_jobs` and `verbose` are accepted for compatibility and do
#'   not change the result.
#'
#' @section Methods:
#' `$fit(X)`, `$mahalanobis(X)` (squared distances), `$score(X_test)` (Gaussian
#' log-likelihood of `X_test` under the fitted model), `$error_norm(comp_cov,
#' norm = "frobenius", scaling = TRUE, squared = TRUE)` (`norm` may also be
#' `"spectral"`), `$get_precision()`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `location_`, `covariance_`, `precision_` (`NULL` when
#' `store_precision = FALSE`), `n_features_in_` and `feature_names_in_`;
#' `shrinkage_` (`LedoitWolf`, `OAS`); `costs_` (one row of objective and dual
#' gap per iteration) and `n_iter_` (graphical lasso); `alpha_` and
#' `cv_results_` (a data frame of `alphas`, `split0_test_score`, ...,
#' `mean_test_score` and `std_test_score`) for `GraphicalLassoCV`;
#' `raw_location_`, `raw_covariance_`, `raw_support_`, `support_` (logical
#' vectors) and `dist_` for `MinCovDet`.
#'
#' @format NULL
#' @usage NULL
#' @name covariance
#' @examples
#' X <- scale(mtcars[c("mpg", "disp", "hp", "wt")])
#' lw <- LedoitWolf$new()$fit(X)
#' lw$shrinkage_
#' head(lw$mahalanobis(X))
#' GraphicalLasso$new(alpha = 0.2)$fit(X)$precision_
#' mcd <- MinCovDet$new(random_state = 0)$fit(X)
#' mcd$location_
NULL

#' @rdname covariance
#' @format NULL
#' @usage NULL
#' @export
EmpiricalCovariance <- list(new = function(store_precision = TRUE,
                                           assume_centered = FALSE) {
  co_covariance_estimator(
    "EmpiricalCovariance",
    list(store_precision = store_precision, assume_centered = assume_centered),
    fit = function(X, params) {
      c(list(location_ = co_location(X, params$assume_centered)),
        co_set_covariance(co_empirical(X, params$assume_centered),
                          params$store_precision))
    }
  )
})

#' @rdname covariance
#' @format NULL
#' @usage NULL
#' @export
ShrunkCovariance <- list(new = function(store_precision = TRUE,
                                        assume_centered = FALSE,
                                        shrinkage = 0.1) {
  co_covariance_estimator(
    "ShrunkCovariance",
    list(store_precision = store_precision, assume_centered = assume_centered,
         shrinkage = shrinkage),
    fit = function(X, params) {
      co_check_fraction(params$shrinkage, "shrinkage", zero = TRUE)
      cov <- co_shrink(co_empirical(X, params$assume_centered),
                       params$shrinkage)
      c(list(location_ = co_location(X, params$assume_centered)),
        co_set_covariance(cov, params$store_precision))
    }
  )
})

#' @rdname covariance
#' @format NULL
#' @usage NULL
#' @export
LedoitWolf <- list(new = function(store_precision = TRUE,
                                  assume_centered = FALSE, block_size = 1000) {
  co_covariance_estimator(
    "LedoitWolf",
    list(store_precision = store_precision, assume_centered = assume_centered,
         block_size = block_size),
    fit = function(X, params) {
      if (!is_count(params$block_size)) {
        stop("block_size must be a whole number of at least 1", call. = FALSE)
      }
      location <- co_location(X, params$assume_centered)
      lw <- co_ledoit_wolf_fit(sweep(X, 2, location))
      c(list(location_ = location, shrinkage_ = lw$shrinkage),
        co_set_covariance(lw$covariance, params$store_precision))
    }
  )
})

#' @rdname covariance
#' @format NULL
#' @usage NULL
#' @export
OAS <- list(new = function(store_precision = TRUE, assume_centered = FALSE) {
  co_covariance_estimator(
    "OAS",
    list(store_precision = store_precision, assume_centered = assume_centered),
    fit = function(X, params) {
      location <- co_location(X, params$assume_centered)
      fit <- co_oas_fit(sweep(X, 2, location))
      c(list(location_ = location, shrinkage_ = fit$shrinkage),
        co_set_covariance(fit$covariance, params$store_precision))
    }
  )
})

# Graphical lasso --------------------------------------------------------------

# C's fmax(): a NaN argument loses
co_fmax <- function(a, b) {
  if (is.nan(a)) return(b)
  if (is.nan(b)) return(a)
  if (a >= b) a else b
}

# Elastic net coordinate descent on a Gram matrix with beta = 0, as
# sklearn.linear_model._cd_fast.enet_coordinate_descent_gram (cyclic, with gap
# safe screening). Minimises w'Qw / 2 - q'w + alpha |w|_1.
co_enet_gram <- function(w, alpha, Q, q, y_norm2, max_iter, tol) {
  eps <- .Machine$double.eps
  p <- length(w)
  Qw <- drop(Q %*% w)
  d_w_tol <- tol
  tol <- tol * y_norm2
  screening <- alpha != 0
  gap_of <- function(smaller_eps) {
    XtA <- q - Qw
    q_dot_w <- sum(w * q)
    R_norm2 <- y_norm2 + sum(w * Qw) - 2 * q_dot_w
    Ry <- y_norm2 - q_dot_w
    if (alpha == 0) {
      return(list(gap = sum(XtA^2), dual = sum(XtA^2), XtA = XtA))
    }
    dual_norm <- Reduce(co_fmax, abs(XtA))
    primal <- 0.5 * R_norm2 + alpha * sum(abs(w))
    scale <- if (isTRUE(dual_norm > alpha)) alpha / dual_norm else 1
    gap <- primal - (-0.5 * scale^2 * R_norm2 + scale * Ry)
    if (smaller_eps && isTRUE(abs(gap) <= 2 * eps * primal)) gap <- 0
    list(gap = gap, dual = dual_norm, XtA = XtA)
  }
  radius_of <- function(gap) sqrt(2 * (abs(gap) + 4 * eps * y_norm2)) / alpha
  g <- gap_of(FALSE)
  if (isTRUE(g$gap >= 0 && g$gap <= tol)) return(list(w = w, gap = g$gap, n_iter = 0))
  active <- seq_len(p)
  excluded <- rep(FALSE, p)
  screen <- function(g, candidates) {
    radius <- radius_of(g$gap)
    keep <- integer()
    for (j in candidates) {
      if (Q[j, j] == 0) {
        w[j] <<- 0
        excluded[j] <<- TRUE
        next
      }
      d_j <- (1 - abs(g$XtA[j] / co_fmax(alpha, g$dual))) / sqrt(Q[j, j])
      if (isTRUE(d_j <= radius)) {
        keep <- c(keep, j)
        excluded[j] <<- FALSE
      } else {
        if (!isTRUE(w[j] == 0)) {
          Qw <<- Qw - w[j] * Q[j, ]
          w[j] <<- 0
        }
        excluded[j] <<- TRUE
      }
    }
    keep
  }
  if (screening) active <- screen(g, seq_len(p))
  converged <- FALSE
  for (n_iter in seq_len(max_iter) - 1) {
    w_max <- 0
    d_w_max <- 0
    for (j in active) {
      if (Q[j, j] == 0) next
      w_j <- w[j]
      tmp <- q[j] - Qw[j] + w_j * Q[j, j]
      w[j] <- sign(tmp) * co_fmax(abs(tmp) - alpha, 0) / Q[j, j]
      if (!isTRUE(w[j] == w_j)) Qw <- Qw + (w[j] - w_j) * Q[j, ]
      d_w_max <- co_fmax(d_w_max, abs(w[j] - w_j))
      w_max <- co_fmax(w_max, abs(w[j]))
    }
    if (isTRUE(w_max == 0) || isTRUE(d_w_max / w_max <= d_w_tol) ||
        n_iter == max_iter - 1 || length(active) <= 1) {
      g <- gap_of(TRUE)
      if (isTRUE(g$gap <= tol)) {
        converged <- TRUE
        break
      }
      if (screening) active <- screen(g, which(!excluded))
    }
  }
  list(w = w, gap = g$gap, n_iter = n_iter + 1, converged = converged)
}

co_dual_gap <- function(emp_cov, precision, alpha) {
  sum(emp_cov * precision) - nrow(precision) +
    alpha * (sum(abs(precision)) - sum(abs(diag(precision))))
}

co_objective <- function(emp_cov, precision, alpha) {
  p <- nrow(precision)
  -2 * co_log_likelihood(emp_cov, precision) + p * log(2 * pi) +
    alpha * (sum(abs(precision)) - sum(abs(diag(precision))))
}

# sklearn.covariance._graph_lasso._graphical_lasso with mode = "cd". Errors
# from an ill-conditioned system carry class co_ill_conditioned.
co_graphical_lasso <- function(emp_cov, alpha, cov_init = NULL, tol = 1e-4,
                               enet_tol = 1e-4, max_iter = 100,
                               eps = .Machine$double.eps, warn = TRUE) {
  p <- ncol(emp_cov)
  names <- dimnames(emp_cov)
  if (alpha == 0) {
    precision <- solve(emp_cov)
    cost <- -2 * co_log_likelihood(emp_cov, precision) + p * log(2 * pi)
    gap <- sum(emp_cov * precision) - p
    return(list(covariance = emp_cov, precision = precision,
                costs = matrix(c(cost, gap), 1,
                               dimnames = list(NULL, c("cost", "dual_gap"))),
                n_iter = 0L))
  }
  covariance <- if (is.null(cov_init)) emp_cov else cov_init
  covariance <- covariance * 0.95
  diag(covariance) <- diag(emp_cov)
  precision <- co_pinvh(covariance)
  costs <- matrix(numeric(), 0, 2, dimnames = list(NULL, c("cost", "dual_gap")))
  ill <- function(msg) {
    stop(structure(class = c("co_ill_conditioned", "error", "condition"),
                   list(message = paste0(msg, ". The system is too ",
                                         "ill-conditioned for this solver"),
                        call = NULL)))
  }
  d_gap <- Inf
  converged <- FALSE
  i <- 0
  for (i in seq_len(max_iter) - 1) {
    for (idx in seq_len(p)) {
      others <- seq_len(p)[-idx]
      sub <- covariance[others, others, drop = FALSE]
      row <- emp_cov[idx, others]
      coefs <- -(precision[others, idx] / (precision[idx, idx] + 1000 * eps))
      coefs <- co_enet_gram(coefs, alpha, sub, row, sum(row * row),
                            max(20, max_iter), enet_tol)$w
      precision[idx, idx] <- 1 / (covariance[idx, idx] -
                                    sum(covariance[others, idx] * coefs))
      precision[others, idx] <- -precision[idx, idx] * coefs
      precision[idx, others] <- -precision[idx, idx] * coefs
      coefs <- drop(sub %*% coefs)
      covariance[idx, others] <- coefs
      covariance[others, idx] <- coefs
    }
    if (!is.finite(sum(precision))) {
      ill("The system is too ill-conditioned for this solver")
    }
    d_gap <- co_dual_gap(emp_cov, precision, alpha)
    cost <- co_objective(emp_cov, precision, alpha)
    costs <- rbind(costs, c(cost, d_gap))
    if (isTRUE(abs(d_gap) < tol)) {
      converged <- TRUE
      break
    }
    if (!is.finite(cost) && i > 0) {
      ill("Non SPD result: the system is too ill-conditioned for this solver")
    }
  }
  if (!converged && warn) {
    warning(sprintf("graphical_lasso: did not converge after %i iteration: dual gap: %.3e",
                    max_iter, d_gap), call. = FALSE)
  }
  dimnames(covariance) <- dimnames(precision) <- names
  list(covariance = covariance, precision = precision, costs = costs,
       n_iter = as.integer(i + 1))
}

co_graphical_params <- function(params) {
  if (!identical(params$mode, "cd")) {
    stop("Only mode = \"cd\" is provided; mode = \"lars\" is not",
         call. = FALSE)
  }
  check_positive(params$tol, "tol")
  check_positive(params$enet_tol, "enet_tol")
  check_positive(params$eps, "eps", zero = TRUE)
  if (!(is_count(params$max_iter) || identical(params$max_iter, 0))) {
    stop("max_iter must be a whole number of at least 0", call. = FALSE)
  }
}

#' @rdname covariance
#' @format NULL
#' @usage NULL
#' @export
GraphicalLasso <- list(new = function(alpha = 0.01, mode = "cd",
                                      covariance = NULL, tol = 1e-4,
                                      enet_tol = 1e-4, max_iter = 100,
                                      verbose = FALSE,
                                      eps = .Machine$double.eps,
                                      assume_centered = FALSE) {
  co_covariance_estimator(
    "GraphicalLasso",
    list(alpha = alpha, mode = mode, covariance = covariance, tol = tol,
         enet_tol = enet_tol, max_iter = max_iter, verbose = verbose,
         eps = eps, assume_centered = assume_centered),
    fit = function(X, params) {
      co_graphical_params(params)
      check_positive(params$alpha, "alpha", zero = TRUE)
      if (ncol(X) < 2 || nrow(X) < 2) {
        stop("GraphicalLasso needs at least two rows and two features",
             call. = FALSE)
      }
      if (identical(params$covariance, "precomputed")) {
        if (nrow(X) != ncol(X)) {
          stop("A precomputed covariance must be square", call. = FALSE)
        }
        emp_cov <- X
        location <- stats::setNames(numeric(ncol(X)), colnames(X))
      } else if (is.null(params$covariance)) {
        emp_cov <- co_empirical(X, params$assume_centered)
        location <- co_location(X, params$assume_centered)
      } else {
        stop("covariance must be NULL or \"precomputed\"", call. = FALSE)
      }
      g <- co_graphical_lasso(emp_cov, params$alpha, NULL, params$tol,
                              params$enet_tol, params$max_iter, params$eps)
      list(location_ = location, covariance_ = g$covariance,
           precision_ = g$precision, costs_ = g$costs, n_iter_ = g$n_iter)
    }
  )
})

# np.logspace(log10(a), log10(b), n)
co_logspace <- function(a, b, n) {
  start <- log10(a)
  stop <- log10(b)
  y <- (seq_len(n) - 1) * ((stop - start) / (n - 1)) + start
  if (n > 1) y[n] <- stop
  10^y
}

co_alpha_max <- function(emp_cov) {
  diag(emp_cov) <- 0
  max(abs(emp_cov))
}

# graphical_lasso_path with a test set: covariances and test log-likelihoods
co_graphical_path <- function(X, alphas, X_test, params) {
  emp_cov <- co_empirical(X)
  test_cov <- co_empirical(X_test)
  covariance <- emp_cov
  covs <- vector("list", length(alphas))
  scores <- numeric(length(alphas))
  for (k in seq_along(alphas)) {
    g <- tryCatch(
      co_graphical_lasso(emp_cov, alphas[k], covariance, params$tol,
                         params$enet_tol, as.integer(0.1 * params$max_iter),
                         params$eps, warn = FALSE),
      co_ill_conditioned = function(e) NULL)
    if (is.null(g)) {
      covs[k] <- list(NA)
      scores[k] <- -Inf
      next
    }
    covariance <- g$covariance
    covs[[k]] <- covariance
    score <- co_log_likelihood(test_cov, g$precision)
    scores[k] <- if (is.finite(score)) score else -Inf
  }
  list(covs = covs, scores = scores)
}

#' @rdname covariance
#' @format NULL
#' @usage NULL
#' @export
GraphicalLassoCV <- list(new = function(alphas = 4, n_refinements = 4,
                                        cv = NULL, tol = 1e-4,
                                        enet_tol = 1e-4, max_iter = 100,
                                        mode = "cd", n_jobs = NULL,
                                        verbose = FALSE,
                                        eps = .Machine$double.eps,
                                        assume_centered = FALSE) {
  co_covariance_estimator(
    "GraphicalLassoCV",
    list(alphas = alphas, n_refinements = n_refinements, cv = cv, tol = tol,
         enet_tol = enet_tol, max_iter = max_iter, mode = mode,
         n_jobs = n_jobs, verbose = verbose, eps = eps,
         assume_centered = assume_centered),
    fit = function(X, params) {
      co_graphical_params(params)
      if (ncol(X) < 2) {
        stop("GraphicalLassoCV needs at least two features", call. = FALSE)
      }
      location <- co_location(X, params$assume_centered)
      emp_cov <- co_empirical(X, params$assume_centered)
      folds <- make_folds(if (is.null(params$cv)) 5 else params$cv, FALSE,
                          X, NULL)
      grid <- params$alphas
      if (length(grid) == 1 && is_count(grid)) {
        n_alphas <- grid
        if (!is_count(params$n_refinements)) {
          stop("n_refinements must be a whole number of at least 1",
               call. = FALSE)
        }
        n_refinements <- params$n_refinements
        alpha_1 <- co_alpha_max(emp_cov)
        alphas <- rev(co_logspace(0.01 * alpha_1, alpha_1, n_alphas))
      } else {
        if (!is.numeric(grid) || !length(grid) || any(!is.finite(grid)) ||
            any(grid <= 0)) {
          stop("alphas must be a whole number or a vector of positive ",
               "penalties", call. = FALSE)
        }
        n_alphas <- NULL
        alphas <- grid
        n_refinements <- 1
      }
      path_alpha <- numeric()
      path_scores <- list()
      best_index <- 1
      for (r in seq_len(n_refinements)) {
        runs <- lapply(folds, function(f) {
          co_graphical_path(X[f$train, , drop = FALSE], alphas,
                            X[f$test, , drop = FALSE], params)
        })
        fold_scores <- lapply(seq_along(alphas), function(k) {
          vapply(runs, function(run) run$scores[k], 0)
        })
        path_alpha <- c(path_alpha, alphas)
        path_scores <- c(path_scores, fold_scores)
        ord <- order(-path_alpha)          # stable, largest alpha first
        path_alpha <- path_alpha[ord]
        path_scores <- path_scores[ord]
        best_score <- -Inf
        last_finite <- 1
        for (index in seq_along(path_alpha)) {
          this_score <- numpy_mean(path_scores[[index]])
          if (!is.nan(this_score) && this_score >= 0.1 / .Machine$double.eps) {
            this_score <- NaN
          }
          if (is.finite(this_score)) last_finite <- index
          if (isTRUE(this_score >= best_score)) {
            best_score <- this_score
            best_index <- index
          }
        }
        n_path <- length(path_alpha)
        if (best_index == 1) {
          alpha_1 <- path_alpha[1]
          alpha_0 <- path_alpha[2]
        } else if (best_index == last_finite && best_index != n_path) {
          alpha_1 <- path_alpha[best_index]
          alpha_0 <- path_alpha[best_index + 1]
        } else if (best_index == n_path) {
          alpha_1 <- path_alpha[best_index]
          alpha_0 <- 0.01 * path_alpha[best_index]
        } else {
          alpha_1 <- path_alpha[best_index - 1]
          alpha_0 <- path_alpha[best_index + 1]
        }
        if (!is.null(n_alphas)) {
          alphas <- co_logspace(alpha_1, alpha_0, n_alphas + 2)
          alphas <- alphas[-c(1, n_alphas + 2)]
        }
      }
      empirical_scores <- vapply(folds, function(f) {
        m <- EmpiricalCovariance$new()$fit(X[f$train, , drop = FALSE])
        m$score(X[f$test, , drop = FALSE])
      }, 0)
      grid_scores <- rbind(do.call(rbind, path_scores), empirical_scores)
      results <- data.frame(alphas = c(path_alpha, 0))
      for (k in seq_len(ncol(grid_scores))) {
        results[[paste0("split", k - 1, "_test_score")]] <- grid_scores[, k]
      }
      results$mean_test_score <- apply(grid_scores, 1, numpy_mean)
      results$std_test_score <- sqrt(apply(
        (grid_scores - results$mean_test_score)^2, 1, numpy_mean))
      rownames(results) <- NULL
      best_alpha <- path_alpha[best_index]
      g <- co_graphical_lasso(emp_cov, best_alpha, NULL, params$tol,
                              params$enet_tol, params$max_iter, params$eps)
      list(location_ = location, alpha_ = best_alpha, cv_results_ = results,
           covariance_ = g$covariance, precision_ = g$precision,
           costs_ = g$costs, n_iter_ = g$n_iter)
    }
  )
})

# Minimum covariance determinant ------------------------------------------------

# One run of concentration steps (sklearn's _c_step); `start` is NULL for a
# random subset or a list of location and covariance. Rows are 1-based.
co_c_step <- function(X, n_support, rng, n_iter = 30, start = NULL) {
  n <- nrow(X)
  dist <- rep(Inf, n)
  smallest <- function(d) order(d)[seq_len(n_support)]
  if (is.null(start)) {
    support <- rng$permutation(n)[seq_len(n_support)] + 1
  } else {
    precision <- co_pinvh(start$covariance)
    centred <- sweep(X, 2, start$location)
    dist <- rowSums((centred %*% precision) * centred)
    support <- smallest(dist)
  }
  location <- colMeans(X[support, , drop = FALSE])
  covariance <- co_empirical(X[support, , drop = FALSE])
  det <- co_logdet(covariance)
  if (is.infinite(det)) precision <- co_pinvh(covariance)
  previous_det <- Inf
  previous <- NULL
  remaining <- n_iter
  while (det < previous_det && remaining > 0 && !is.infinite(det)) {
    previous <- list(location = location, covariance = covariance,
                     det = det, support = support, dist = dist)
    previous_det <- det
    precision <- co_pinvh(covariance)
    centred <- sweep(X, 2, location)
    dist <- rowSums((centred %*% precision) * centred)
    support <- smallest(dist)
    location <- colMeans(X[support, , drop = FALSE])
    covariance <- co_empirical(X[support, , drop = FALSE])
    det <- co_logdet(covariance)
    remaining <- remaining - 1
  }
  previous_dist <- dist
  centred <- sweep(X, 2, location)
  dist <- rowSums((centred %*% precision) * centred)
  current <- list(location = location, covariance = covariance, det = det,
                  support = support, dist = dist)
  result <- NULL
  if (is.infinite(det)) result <- current
  unchanged <- is.finite(previous_det) &&
    identical(sort(support), sort(previous$support))
  close <- (is.infinite(det) && is.infinite(previous_det) &&
              sign(det) == sign(previous_det)) ||
    (is.finite(det) && is.finite(previous_det) &&
       abs(det - previous_det) <= 1e-8 + 1e-5 * abs(previous_det))
  if (close || unchanged) {
    result <- current
  } else if (det > previous_det) {
    warning(sprintf(paste0("Determinant has increased; this should not ",
                           "happen: log(det) > log(previous_det) (%.15f > ",
                           "%.15f). You may want to try with a higher value ",
                           "of support_fraction (current value: %.3f)."),
                    det, previous_det, n_support / n), call. = FALSE)
    result <- previous
    result$dist <- previous_dist
  }
  if (remaining == 0) result <- current
  result$support <- seq_len(n) %in% result$support
  result
}

# sklearn's select_candidates: `starts` is a number of random trials or a list
# of starting estimates
co_select_candidates <- function(X, n_support, starts, select, rng,
                                 n_iter = 30) {
  runs <- if (is.list(starts)) {
    lapply(starts, function(s) co_c_step(X, n_support, rng, n_iter, s))
  } else {
    lapply(seq_len(starts), function(i) co_c_step(X, n_support, rng, n_iter))
  }
  dets <- vapply(runs, function(r) r$det, 0)
  runs[order(dets)[seq_len(select)]]
}

# sklearn's fast_mcd: raw location, covariance, support and distances
co_fast_mcd <- function(X, support_fraction, rng) {
  n <- nrow(X)
  p <- ncol(X)
  n_support <- if (is.null(support_fraction)) {
    min(ceiling(0.5 * (n + p + 1)), n)
  } else {
    as.integer(support_fraction * n)
  }
  if (p == 1) {
    x <- X[, 1]
    if (n_support < n) {
      sorted <- sort(x)
      diff <- sorted[(n_support + 1):n] - sorted[seq_len(n - n_support)]
      start <- which(diff == min(diff))
      location <- mean(0.5 * (sorted[n_support + start] + sorted[start]))
      centred <- x - location
      support <- seq_len(n) %in% order(abs(centred))[seq_len(n_support)]
      covariance <- matrix(mean((x[support] - mean(x[support]))^2), 1, 1)
    } else {
      support <- rep(TRUE, n)
      covariance <- matrix(mean((x - mean(x))^2), 1, 1)
      location <- mean(x)
      centred <- x - location
    }
    dist <- centred^2 * drop(co_pinvh(covariance))
    dimnames(covariance) <- list(colnames(X), colnames(X))
    return(list(location = stats::setNames(location, colnames(X)),
                covariance = covariance, support = support, dist = dist))
  }
  as_starts <- function(runs) {
    lapply(runs, function(r) r[c("location", "covariance")])
  }
  if (n > 500) {
    n_subsets <- n %/% 300
    n_subset <- n %/% n_subsets
    shuffle <- rng$permutation(n) + 1
    h_subset <- ceiling(n_subset * (n_support / n))
    n_trials <- max(10, 500 %/% n_subsets)
    best <- list()
    for (i in seq_len(n_subsets)) {
      rows <- shuffle[(i - 1) * n_subset + seq_len(n_subset)]
      best <- c(best, as_starts(co_select_candidates(
        X[rows, , drop = FALSE], h_subset, n_trials, 10, rng, n_iter = 2)))
    }
    n_merged <- min(1500, n)
    h_merged <- ceiling(n_merged * (n_support / n))
    n_best_merged <- if (n > 1500) 10 else 1
    selection <- rng$permutation(n)[seq_len(n_merged)] + 1
    merged <- co_select_candidates(X[selection, , drop = FALSE], h_merged,
                                   best, n_best_merged, rng)
    if (n < 1500) {
      out <- merged[[1]]
      support <- rep(FALSE, n)
      support[selection] <- out$support
      dist <- numeric(n)
      dist[selection] <- out$dist
      return(list(location = out$location, covariance = out$covariance,
                  support = support, dist = dist))
    }
    out <- co_select_candidates(X, n_support, as_starts(merged), 1, rng)[[1]]
  } else {
    best <- co_select_candidates(X, n_support, 30, 10, rng, n_iter = 2)
    out <- co_select_candidates(X, n_support, as_starts(best), 1, rng)[[1]]
  }
  out[c("location", "covariance", "support", "dist")]
}

co_consistency <- function(p, alpha) {
  alpha / stats::pchisq(stats::qchisq(alpha, p), p + 2)
}

# Everything MinCovDet does after FastMCD: given the raw estimates, the
# consistency correction and the reweighting step
co_mcd_finish <- function(X, raw, assume_centered, store_precision) {
  n <- nrow(X)
  p <- ncol(X)
  if (assume_centered) {
    raw$location <- stats::setNames(numeric(p), colnames(X))
    raw$covariance <- co_empirical(X[raw$support, , drop = FALSE], TRUE)
    raw$dist <- rowSums((X %*% co_pinvh(raw$covariance)) * X)
  }
  n_support <- sum(raw$support)
  if (n_support < n && all(abs(raw$covariance) <= 1e-8)) {
    stop("The covariance matrix of the support data is equal to 0, try to ",
         "increase support_fraction", call. = FALSE)
  }
  dist <- raw$dist / co_consistency(p, n_support / n)
  mask <- dist < stats::qchisq(0.025, p, lower.tail = FALSE)
  location <- if (assume_centered) raw$location else
    colMeans(X[mask, , drop = FALSE])
  covariance <- co_empirical(X[mask, , drop = FALSE], assume_centered) *
    co_consistency(p, 1 - 0.025)
  precision <- co_pinvh(covariance)
  centred <- sweep(X, 2, location)
  c(list(raw_location_ = raw$location, raw_covariance_ = raw$covariance,
         raw_support_ = raw$support, location_ = location, support_ = mask,
         dist_ = unname(rowSums((centred %*% precision) * centred)),
         raw_dist_ = dist),
    co_set_covariance(covariance, store_precision))
}

# The two steps that fit() runs after FastMCD, for use on their own. As in
# scikit-learn, both change the fitted model.
co_mcd_methods <- function(obj, check) {
  obj$correct_covariance <- function(data) {
    need_fit(obj)
    p <- ncol(obj$raw_covariance_)
    n <- length(obj$dist_)
    n_support <- sum(obj$support_)
    if (n_support < n && all(abs(obj$raw_covariance_) <= 1e-8)) {
      stop("The covariance matrix of the support data is equal to 0, try to ",
           "increase support_fraction", call. = FALSE)
    }
    correction <- co_consistency(p, n_support / n)
    obj$dist_ <- obj$dist_ / correction
    obj$raw_covariance_ * correction
  }
  obj$reweight_covariance <- function(data) {
    X <- check(data)
    if (nrow(X) != length(obj$dist_)) {
      stop("data must be the rows the model was fitted on", call. = FALSE)
    }
    p <- ncol(X)
    centred <- obj$params$assume_centered
    mask <- obj$dist_ < stats::qchisq(0.025, p, lower.tail = FALSE)
    location <- if (centred) stats::setNames(numeric(p), colnames(X)) else
      colMeans(X[mask, , drop = FALSE])
    covariance <- co_empirical(X[mask, , drop = FALSE], centred)
    list2env(co_set_covariance(covariance * co_consistency(p, 1 - 0.025),
                               obj$params$store_precision), envir = obj)
    obj$location_ <- location
    obj$support_ <- mask
    obj$dist_ <- obj$mahalanobis(X)
    list(location = location, covariance = covariance, support = mask)
  }
}

co_mcd_fit <- function(X, params) {
  if (!is.null(params$support_fraction)) {
    co_check_fraction(params$support_fraction, "support_fraction")
  }
  if (nrow(X) < 2) stop("MinCovDet needs at least two rows", call. = FALSE)
  if (sum(svd(crossprod(X), 0, 0)$d > 1e-8) != ncol(X)) {
    warning("The covariance matrix associated to your dataset is not full ",
            "rank", call. = FALSE)
  }
  rng <- co_rng(params$random_state)
  raw <- co_fast_mcd(X, params$support_fraction, rng)
  fit <- co_mcd_finish(X, raw, params$assume_centered, params$store_precision)
  fit$raw_dist_ <- NULL
  fit
}

#' @rdname covariance
#' @format NULL
#' @usage NULL
#' @export
MinCovDet <- list(new = function(store_precision = TRUE,
                                 assume_centered = FALSE,
                                 support_fraction = NULL,
                                 random_state = NULL) {
  co_covariance_estimator(
    "MinCovDet",
    list(store_precision = store_precision, assume_centered = assume_centered,
         support_fraction = support_fraction, random_state = random_state),
    fit = co_mcd_fit, extra = co_mcd_methods
  )
})

#' Outlier detection with a robust covariance
#'
#' `sklearn.covariance.EllipticEnvelope`: fits a [MinCovDet] estimate and flags
#' the rows whose squared Mahalanobis distance is in the largest
#' `contamination` share of the training rows. `$predict()` gives 1 for inliers
#' and -1 for outliers. With a whole-number `random_state` the FastMCD subsets
#' come from NumPy's `RandomState(random_state)` stream, as in scikit-learn.
#'
#' @section Construction:
#' `EllipticEnvelope$new(store_precision = TRUE, assume_centered = FALSE,
#' support_fraction = NULL, contamination = 0.1, random_state = NULL)`
#'
#' * `contamination`: expected share of outliers, in (0, 0.5\].
#'
#' @section Methods:
#' `$fit(X)`, `$predict(X)`, `$fit_predict(X)`, `$decision_function(X)`
#' (negative squared Mahalanobis distance minus `offset_`, so outliers are
#' negative), `$score_samples(X)` (negative squared Mahalanobis distance),
#' `$score(X, y)` (accuracy of `$predict(X)` against labels 1 and -1),
#' `$mahalanobis(X)`, `$error_norm(...)`, `$get_precision()`,
#' `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' As for [MinCovDet], plus `offset_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' X <- as.matrix(mtcars[c("mpg", "wt")])
#' env <- EllipticEnvelope$new(contamination = 0.1, random_state = 0)$fit(X)
#' rownames(X)[env$predict(X) == -1]
EllipticEnvelope <- list(new = function(store_precision = TRUE,
                                        assume_centered = FALSE,
                                        support_fraction = NULL,
                                        contamination = 0.1,
                                        random_state = NULL) {
  co_covariance_estimator(
    "EllipticEnvelope",
    list(store_precision = store_precision, assume_centered = assume_centered,
         support_fraction = support_fraction, contamination = contamination,
         random_state = random_state),
    fit = function(X, params) {
      co_check_contamination(params$contamination, auto = FALSE)
      fit <- co_mcd_fit(X, params)
      fit$offset_ <- unname(stats::quantile(-fit$dist_,
                                            params$contamination, type = 7))
      fit
    },
    extra = function(obj, check) {
      co_mcd_methods(obj, check)
      obj$score_samples <- function(X) -obj$mahalanobis(X)
      obj$decision_function <- function(X) obj$score_samples(X) - obj$offset_
      obj$predict <- function(X) ifelse(obj$decision_function(X) >= 0, 1L, -1L)
      obj$fit_predict <- function(X, y = NULL) obj$fit(X)$predict(X)
      obj$score <- function(X, y) accuracy_score(y, obj$predict(X))
    }
  )
})

co_check_contamination <- function(x, auto = TRUE) {
  if (auto && identical(x, "auto")) return(invisible())
  if (!is.numeric(x) || length(x) != 1 || !is.finite(x) || x <= 0 ||
      x > 0.5) {
    stop("contamination must be ", if (auto) "\"auto\" or ", "a number in ",
         "(0, 0.5]", call. = FALSE)
  }
}
