# Least angle regression ------------------------------------------------------
#
# A step-for-step port of scikit-learn's _lars_path_solver, written against
# the Gram matrix. scikit-learn switches between the Gram matrix and X itself
# depending on the shape of X; the two are the same algebra, so results agree
# to rounding.

lars_tiny32 <- 1.1754943508222875e-38      # np.finfo(np.float32).tiny
lars_eps32 <- 1.1920928955078125e-07       # np.finfo(np.float32).eps

# Smallest strictly positive entry, or the largest double when there is none
lars_min_pos <- function(x) {
  x <- x[!is.na(x) & x > 0]
  if (length(x)) min(x) else .Machine$double.xmax
}

# np.around(x, 15): scale, round half to even, scale back
lars_around <- function(x, digits = 15) round(x * 10^digits) / 10^digits

# Lower Cholesky factor of G[active, active], built one column at a time as
# scikit-learn does, with each pivot floored at eps
lars_cholesky <- function(G, active, eps) {
  k <- length(active)
  L <- matrix(0, k, k)
  for (i in seq_len(k)) {
    g <- G[active[i], active[seq_len(i - 1)]]
    w <- if (i > 1) forwardsolve(L[seq_len(i - 1), seq_len(i - 1), drop = FALSE],
                                 g) else numeric(0)
    L[i, seq_len(i - 1)] <- w
    L[i, i] <- max(sqrt(abs(G[active[i], active[i]] - sum(w^2))), eps)
  }
  L
}

lars_chol_solve <- function(L, b) backsolve(t(L), forwardsolve(L, b))

lars_solver <- function(G, Xy, n_samples, max_iter, alpha_min, method, eps,
                        positive) {
  if (method == "lar" && positive) {
    stop("positive = TRUE is not supported with method = \"lar\"",
         call. = FALSE)
  }
  p <- length(Xy)
  max_features <- min(max_iter, p)
  indices <- seq_len(p)          # columns in scikit-learn's swapped order
  Cov <- Xy                      # correlations of the inactive columns
  active <- integer(0)
  sign_active <- numeric(0)
  L <- matrix(0, 0, 0)
  coefs <- list(numeric(p))
  alphas <- numeric(0)
  n_iter <- 0L
  drop <- FALSE
  idx <- integer(0)
  repeat {
    if (length(Cov)) {
      C_idx <- if (positive) which.max(Cov) else which.max(abs(Cov))
      C_ <- Cov[C_idx]
      C <- if (positive) C_ else abs(C_)
    } else {
      C <- 0
    }
    coef <- coefs[[n_iter + 1]]
    alpha <- C / n_samples
    alphas[n_iter + 1] <- alpha
    if (alpha <= alpha_min + lars_eps32) {
      if (abs(alpha - alpha_min) > lars_eps32) {
        if (n_iter > 0) {
          prev_alpha <- alphas[n_iter]
          prev_coef <- coefs[[n_iter]]
          ss <- (prev_alpha - alpha_min) / (prev_alpha - alpha)
          coef <- prev_coef + ss * (coef - prev_coef)
        }
        alphas[n_iter + 1] <- alpha_min
      }
      coefs[[n_iter + 1]] <- coef
      break
    }
    if (n_iter >= max_iter || length(active) >= p) break
    if (!drop) {
      n_active <- length(active)
      s <- if (positive) 1 else sign(C_)
      # bring the chosen column to the front of the inactive block
      pos <- n_active + C_idx
      tmp <- indices[pos]
      indices[pos] <- indices[n_active + 1]
      indices[n_active + 1] <- tmp
      Cov_full <- Cov
      Cov[c(1, C_idx)] <- Cov[c(C_idx, 1)]
      Cov <- Cov[-1]
      j <- indices[n_active + 1]
      g <- G[j, active]
      w <- if (n_active) forwardsolve(L, g) else numeric(0)
      diag_ <- max(sqrt(abs(G[j, j] - sum(w^2))), eps)
      if (diag_ < 1e-7) {
        warning("Regressors in active set degenerate. Dropping a regressor, ",
                "after ", n_iter, " iterations, with an active set of ",
                n_active, " regressors", call. = FALSE)
        # as scikit-learn: the columns stay swapped while the correlations
        # are put back with the chosen one zeroed
        Cov <- Cov_full
        Cov[C_idx] <- 0
        next
      }
      L_new <- matrix(0, n_active + 1, n_active + 1)
      L_new[seq_len(n_active), seq_len(n_active)] <- L
      L_new[n_active + 1, ] <- c(w, diag_)
      L <- L_new
      active <- c(active, j)
      sign_active <- c(sign_active, s)
    }
    n_active <- length(active)
    if (method == "lasso" && n_iter > 0 && alphas[n_iter] < alpha) {
      warning("Early stopping the lars path, as the residues are small and ",
              "the current value of alpha is no longer well controlled. ",
              n_iter, " iterations, with an active set of ", n_active,
              " regressors", call. = FALSE)
      break
    }
    ls <- lars_chol_solve(L, sign_active)
    if (length(ls) == 1 && ls == 0) {
      ls <- 1
      AA <- 1
    } else {
      AA <- 1 / sqrt(sum(ls * sign_active))
      if (!is.finite(AA)) {
        i <- 0
        L_ <- L
        while (!is.finite(AA)) {
          diag(L_) <- diag(L_) + 2^i * eps
          ls <- lars_chol_solve(L_, sign_active)
          AA <- 1 / sqrt(max(sum(ls * sign_active), eps))
          i <- i + 1
        }
      }
      ls <- ls * AA
    }
    inactive <- indices[-seq_len(n_active)]
    corr_eq_dir <- lars_around(drop(crossprod(G[active, inactive, drop = FALSE],
                                              ls)))
    g1 <- lars_min_pos((C - Cov) / (AA - corr_eq_dir + lars_tiny32))
    if (positive) {
      gamma_ <- min(g1, C / AA)
    } else {
      g2 <- lars_min_pos((C + Cov) / (AA + corr_eq_dir + lars_tiny32))
      gamma_ <- min(g1, g2, C / AA)
    }
    drop <- FALSE
    z <- -coef[active] / (ls + lars_tiny32)
    z_pos <- lars_min_pos(z)
    if (z_pos < gamma_) {
      idx <- rev(which(z == z_pos))
      sign_active[idx] <- -sign_active[idx]
      if (method == "lasso") gamma_ <- z_pos
      drop <- TRUE
    }
    n_iter <- n_iter + 1L
    new <- numeric(p)
    new[active] <- coef[active] + gamma_ * ls
    coefs[[n_iter + 1]] <- new
    Cov <- Cov - gamma_ * corr_eq_dir
    if (drop && method == "lasso") {
      dropped <- active[idx]
      active <- active[-idx]
      sign_active <- sign_active[-idx]
      indices <- c(active, dropped, inactive)
      L <- lars_cholesky(G, active, eps)
      temp <- Xy[dropped] - drop(G[dropped, , drop = FALSE] %*% new)
      Cov <- c(temp, Cov)
    }
  }
  path <- do.call(cbind, coefs[seq_len(n_iter + 1)])
  list(alphas = alphas[seq_len(n_iter + 1)], active = active,
       coefs = path, n_iter = n_iter)
}

#' Least angle regression path
#'
#' Computes the least angle regression (`method = "lar"`) or lasso
#' (`method = "lasso"`) path with the LARS algorithm, following
#' `sklearn.linear_model.lars_path()` step for step. For the lasso the
#' objective is \eqn{\frac{1}{2n}||y - Xw||^2 + \alpha||w||_1}. No intercept
#' is fitted: centre `X` and `y` first if you want one.
#'
#' @param X Numeric matrix of features.
#' @param y Numeric response.
#' @param Xy Optional precomputed `crossprod(X, y)`.
#' @param Gram Optional precomputed `crossprod(X)`. `NULL`, `"auto"`, `TRUE`
#'   or `FALSE` compute it from `X`; the result is the same either way.
#' @param max_iter Maximum number of steps.
#' @param alpha_min Smallest value of alpha to reach; the path is interpolated
#'   to stop there exactly.
#' @param method `"lar"` or `"lasso"`.
#' @param eps Floor for the Cholesky pivots.
#' @param return_path Return the whole path (`TRUE`) or only its last point.
#' @param return_n_iter Also return the number of steps.
#' @param positive Restrict coefficients to be non-negative (lasso only).
#' @return A list with `alphas` (the largest absolute correlation divided by
#'   the number of rows, at each step), `active` (active columns at the end of
#'   the path, as column numbers counted from 1; scikit-learn counts from 0), `coefs` (one column per step,
#'   or a vector when `return_path = FALSE`) and, if asked for, `n_iter`. With
#'   `return_path = FALSE`, `alphas` is the final alpha alone.
#' @export
#' @examples
#' X <- scale(as.matrix(mtcars[-1]), scale = FALSE)
#' path <- lars_path(X, mtcars$mpg - mean(mtcars$mpg), method = "lasso")
#' path$alphas
lars_path <- function(X, y, Xy = NULL, Gram = NULL, max_iter = 500,
                      alpha_min = 0, method = "lar",
                      eps = .Machine$double.eps, return_path = TRUE,
                      return_n_iter = FALSE, positive = FALSE) {
  X <- features(X)
  check_target(X, y)
  check_numeric_target(y)
  lars_check_common(method, max_iter, eps, positive)
  check_positive(alpha_min, "alpha_min", zero = TRUE)
  stopifnot(is_flag(return_path), is_flag(return_n_iter))
  G <- if (is.matrix(Gram)) Gram else crossprod(X)
  if (!identical(dim(G), c(ncol(X), ncol(X)))) {
    stop("The shapes of Gram and X do not match", call. = FALSE)
  }
  Xy <- if (is.null(Xy)) drop(crossprod(X, y)) else as.numeric(Xy)
  out <- lars_solver(unname(G), unname(Xy), length(y), max_iter, alpha_min,
                     method, eps, positive)
  res <- if (return_path) {
    list(alphas = out$alphas, active = out$active, coefs = out$coefs)
  } else {
    list(alphas = out$alphas[length(out$alphas)], active = out$active,
         coefs = out$coefs[, ncol(out$coefs)])
  }
  if (return_n_iter) res$n_iter <- out$n_iter
  res
}

lars_check_common <- function(method, max_iter, eps, positive) {
  if (!is.character(method) || length(method) != 1 ||
      !method %in% c("lar", "lasso")) {
    stop("method must be \"lar\" or \"lasso\"", call. = FALSE)
  }
  if (!(identical(max_iter, Inf) || is_count(max_iter) ||
        (is.numeric(max_iter) && length(max_iter) == 1 && max_iter == 0))) {
    stop("max_iter must be a non-negative whole number", call. = FALSE)
  }
  check_positive(eps, "eps")
  stopifnot(is_flag(positive))
}

# Fit one LARS model on centred data; y may be a matrix of responses
lars_fit <- function(X, y, params, method, max_iter, alpha, fit_path,
                     positive = FALSE) {
  stopifnot(is_flag(params$fit_intercept), is_flag(fit_path))
  lars_check_common(method, max_iter, params$eps, positive)
  if (!is.null(params$jitter)) {
    check_positive(params$jitter, "jitter")
    noise <- with_seed(params$random_state,
                       stats::runif(length(as.matrix(y)[, 1]), 0,
                                    params$jitter))
    y <- y + noise
  }
  d <- centre(X, y, params$fit_intercept)
  Y <- as.matrix(d$y)
  G <- crossprod(d$X)
  fits <- lapply(seq_len(ncol(Y)), function(k) {
    lars_solver(G, drop(crossprod(d$X, Y[, k])), nrow(X), max_iter, alpha,
                method, params$eps, positive)
  })
  coef <- t(vapply(fits, function(f) f$coefs[, ncol(f$coefs)],
                   numeric(ncol(X))))
  colnames(coef) <- colnames(X)
  names_path <- function(f) {
    rownames(f$coefs) <- colnames(X)
    f$coefs
  }
  out <- list(
    alphas_ = lapply(fits, function(f) {
      if (fit_path) f$alphas else f$alphas[length(f$alphas)]
    }),
    n_iter_ = vapply(fits, function(f) f$n_iter, 1L)
  )
  if (fit_path) {
    out$active_ <- lapply(fits, function(f) f$active)
    out$coef_path_ <- lapply(fits, names_path)
  }
  intercept <- d$y_mean - drop(coef %*% d$x_mean)
  if (!is.matrix(y)) {
    out <- lapply(out, function(a) if (is.list(a)) a[[1]] else a)
    coef <- coef[1, ]
  }
  c(list(coef_ = coef, intercept_ = intercept), out)
}

lars_predict <- function(self, X) {
  if (is.matrix(self$coef_)) {
    return(sweep(X %*% t(self$coef_), 2, self$intercept_, "+"))
  }
  linear_predict(self, X)
}

#' Least angle regression and LARS lasso
#'
#' Linear models fitted by least angle regression, following
#' `sklearn.linear_model.Lars` and `LassoLars` step for step (see
#' [lars_path()]). `Lars` adds one feature per step and stops after
#' `n_nonzero_coefs` steps. `LassoLars` follows the lasso path, on which
#' features can also leave the model, down to the penalty `alpha` of the
#' objective \eqn{\frac{1}{2n}||y - Xw||^2 + \alpha||w||_1}.
#'
#' @section Construction:
#' `Lars$new(fit_intercept = TRUE, n_nonzero_coefs = 500,
#' eps = .Machine$double.eps, fit_path = TRUE, jitter = NULL,
#' random_state = NULL)`
#'
#' `LassoLars$new(alpha = 1, fit_intercept = TRUE, max_iter = 500,
#' eps = .Machine$double.eps, fit_path = TRUE, positive = FALSE,
#' jitter = NULL, random_state = NULL)`
#'
#' * `jitter`: upper bound of uniform noise added to `y` before fitting, drawn
#'   with R's generator under `random_state`, so the noise differs from
#'   scikit-learn's.
#' * `positive`: restrict coefficients to be non-negative.
#'
#' scikit-learn's `precompute`, `copy_X` and `verbose` are not needed: the
#' Gram matrix is always used, which gives the same path.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
#' `$clone()`. Both accept a matrix of responses, fitting one path per column.
#'
#' @section Fitted attributes:
#' `coef_`, `intercept_`, `alphas_` (the path's alphas, or only the last one
#' when `fit_path = FALSE`), `active_` (active features as column numbers
#' counted from 1; scikit-learn counts from 0), `coef_path_` (features by steps), `n_iter_`,
#' `n_features_in_` and `feature_names_in_`. With several responses,
#' `alphas_`, `active_` and `coef_path_` are lists with one entry per
#' response. `active_` and `coef_path_` are only kept when `fit_path = TRUE`.
#' For a single response `coef_` is a named vector, also with
#' `fit_path = FALSE`, where scikit-learn keeps a one-row matrix.
#'
#' @format NULL
#' @usage NULL
#' @name lars
#' @examples
#' Lars$new(n_nonzero_coefs = 3)$fit(mtcars[-1], mtcars$mpg)$coef_
#' LassoLars$new(alpha = 0.1)$fit(mtcars[-1], mtcars$mpg)$active_
NULL

#' @rdname lars
#' @format NULL
#' @usage NULL
#' @export
Lars <- list(new = function(fit_intercept = TRUE, n_nonzero_coefs = 500,
                            eps = .Machine$double.eps, fit_path = TRUE,
                            jitter = NULL, random_state = NULL) {
  new_estimator(
    "Lars", "regressor",
    list(fit_intercept = fit_intercept, n_nonzero_coefs = n_nonzero_coefs,
         eps = eps, fit_path = fit_path, jitter = jitter,
         random_state = random_state),
    fit = function(X, y, params) {
      lars_fit(X, y, params, "lar", params$n_nonzero_coefs, 0,
               params$fit_path)
    },
    predict = lars_predict,
    targets = "multi"
  )
})

#' @rdname lars
#' @format NULL
#' @usage NULL
#' @export
LassoLars <- list(new = function(alpha = 1, fit_intercept = TRUE,
                                 max_iter = 500, eps = .Machine$double.eps,
                                 fit_path = TRUE, positive = FALSE,
                                 jitter = NULL, random_state = NULL) {
  new_estimator(
    "LassoLars", "regressor",
    list(alpha = alpha, fit_intercept = fit_intercept, max_iter = max_iter,
         eps = eps, fit_path = fit_path, positive = positive, jitter = jitter,
         random_state = random_state),
    fit = function(X, y, params) {
      check_positive(params$alpha, "alpha", zero = TRUE)
      lars_fit(X, y, params, "lasso", params$max_iter, params$alpha,
               params$fit_path, params$positive)
    },
    predict = lars_predict,
    targets = "multi"
  )
})

# Linear interpolation as scipy.interpolate.interp1d, column by column
lars_interp <- function(x, Y, x_new) {
  o <- order(x)
  x <- x[o]
  Y <- Y[o, , drop = FALSE]
  hi <- findInterval(x_new, x, left.open = TRUE) + 1L
  hi <- pmin(pmax(hi, 2L), length(x))
  lo <- hi - 1L
  slope <- (Y[hi, , drop = FALSE] - Y[lo, , drop = FALSE]) / (x[hi] - x[lo])
  slope * (x_new - x[lo]) + Y[lo, , drop = FALSE]
}

lars_cv_fit <- function(X, y, params, method, positive) {
  stopifnot(is_flag(params$fit_intercept))
  lars_check_common(method, params$max_iter, params$eps, positive)
  if (!is_count(params$max_n_alphas)) {
    stop("max_n_alphas must be a positive whole number", call. = FALSE)
  }
  folds <- make_folds(if (is.null(params$cv)) 5 else params$cv, FALSE, X, y)
  paths <- lapply(folds, function(fold) {
    d <- centre(X[fold$train, , drop = FALSE], y[fold$train],
                params$fit_intercept)
    X_test <- sweep(X[fold$test, , drop = FALSE], 2, d$x_mean)
    y_test <- y[fold$test] - d$y_mean
    f <- lars_solver(crossprod(d$X), drop(crossprod(d$X, d$y)), nrow(d$X),
                     params$max_iter, 0, method, params$eps, positive)
    list(alphas = f$alphas, residues = t(X_test %*% f$coefs - y_test))
  })
  all_alphas <- sort(unique(unlist(lapply(paths, `[[`, "alphas"))))
  stride <- max(1, floor(length(all_alphas) / params$max_n_alphas))
  all_alphas <- all_alphas[seq(1, length(all_alphas), by = stride)]
  mse <- vapply(paths, function(f) {
    a <- rev(f$alphas)
    r <- f$residues[rev(seq_len(nrow(f$residues))), , drop = FALSE]
    if (a[1] != 0) {
      a <- c(0, a)
      r <- rbind(r[1, ], r)
    }
    if (a[length(a)] != all_alphas[length(all_alphas)]) {
      a <- c(a, all_alphas[length(all_alphas)])
      r <- rbind(r, r[nrow(r), ])
    }
    rowMeans(lars_interp(a, r, all_alphas)^2)
  }, numeric(length(all_alphas)))
  mse <- matrix(mse, length(all_alphas))
  keep <- apply(is.finite(mse), 1, all)
  all_alphas <- all_alphas[keep]
  mse <- mse[keep, , drop = FALSE]
  best <- all_alphas[which.min(rowMeans(mse))]
  fit_params <- c(params, list(jitter = NULL))
  c(lars_fit(X, y, fit_params, method, params$max_iter, best, TRUE, positive),
    list(alpha_ = best, cv_alphas_ = all_alphas, mse_path_ = mse))
}

#' Cross-validated least angle regression
#'
#' `Lars` and `LassoLars` with the stopping point chosen by cross-validation,
#' following `sklearn.linear_model.LarsCV` and `LassoLarsCV`. A path is fitted
#' on each training fold; the held-out squared error is interpolated onto the
#' union of all folds' alphas (at most `max_n_alphas` of them), and the alpha
#' with the smallest mean error is used to refit on all rows.
#'
#' @section Construction:
#' `LarsCV$new(fit_intercept = TRUE, max_iter = 500, cv = NULL,
#' max_n_alphas = 1000, eps = .Machine$double.eps)`
#'
#' `LassoLarsCV$new(fit_intercept = TRUE, max_iter = 500, cv = NULL,
#' max_n_alphas = 1000, eps = .Machine$double.eps, positive = FALSE)`
#'
#' * `cv`: `NULL` for 5 unshuffled folds ([KFold]) as in scikit-learn, a
#'   number of folds, or a splitter.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `alpha_`, `cv_alphas_`, `mse_path_` (alphas by folds), and those of
#' [Lars] for the refitted model: `coef_`, `intercept_`, `alphas_`,
#' `active_`, `coef_path_`, `n_iter_`, `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name lars_cv
#' @examples
#' LassoLarsCV$new()$fit(mtcars[-1], mtcars$mpg)$alpha_
NULL

#' @rdname lars_cv
#' @format NULL
#' @usage NULL
#' @export
LarsCV <- list(new = function(fit_intercept = TRUE, max_iter = 500, cv = NULL,
                              max_n_alphas = 1000,
                              eps = .Machine$double.eps) {
  new_estimator(
    "LarsCV", "regressor",
    list(fit_intercept = fit_intercept, max_iter = max_iter, cv = cv,
         max_n_alphas = max_n_alphas, eps = eps),
    fit = function(X, y, params) lars_cv_fit(X, y, params, "lar", FALSE),
    predict = linear_predict
  )
})

#' @rdname lars_cv
#' @format NULL
#' @usage NULL
#' @export
LassoLarsCV <- list(new = function(fit_intercept = TRUE, max_iter = 500,
                                   cv = NULL, max_n_alphas = 1000,
                                   eps = .Machine$double.eps,
                                   positive = FALSE) {
  new_estimator(
    "LassoLarsCV", "regressor",
    list(fit_intercept = fit_intercept, max_iter = max_iter, cv = cv,
         max_n_alphas = max_n_alphas, eps = eps, positive = positive),
    fit = function(X, y, params) {
      lars_cv_fit(X, y, params, "lasso", params$positive)
    },
    predict = linear_predict
  )
})

#' LARS lasso with an information criterion
#'
#' The lasso path fitted by LARS, with the point on the path chosen by the
#' Akaike or Bayes information criterion, following
#' `sklearn.linear_model.LassoLarsIC`. The criterion at each step is
#' \eqn{n\log(2\pi\sigma^2) + RSS/\sigma^2 + k\,df}, where \eqn{df} counts
#' the non-zero coefficients, \eqn{k} is 2 (AIC) or \eqn{\log n} (BIC) and
#' \eqn{\sigma^2} is `noise_variance`, estimated from an ordinary least squares
#' fit when not given (non-negative least squares when `positive = TRUE`).
#'
#' @section Construction:
#' `LassoLarsIC$new(criterion = "aic", fit_intercept = TRUE, max_iter = 500,
#' eps = .Machine$double.eps, positive = FALSE, noise_variance = NULL)`
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `coef_`, `intercept_`, `alpha_`, `alphas_`, `criterion_` (one value per
#' step of the path), `noise_variance_`, `n_iter_`, `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' m <- LassoLarsIC$new(criterion = "bic")$fit(mtcars[-1], mtcars$mpg)
#' m$alpha_
LassoLarsIC <- list(new = function(criterion = "aic", fit_intercept = TRUE,
                                   max_iter = 500, eps = .Machine$double.eps,
                                   positive = FALSE, noise_variance = NULL) {
  new_estimator(
    "LassoLarsIC", "regressor",
    list(criterion = criterion, fit_intercept = fit_intercept,
         max_iter = max_iter, eps = eps, positive = positive,
         noise_variance = noise_variance),
    fit = function(X, y, params) {
      if (!is.character(params$criterion) || length(params$criterion) != 1 ||
          !params$criterion %in% c("aic", "bic")) {
        stop("criterion must be \"aic\" or \"bic\"", call. = FALSE)
      }
      stopifnot(is_flag(params$fit_intercept))
      lars_check_common("lasso", params$max_iter, params$eps, params$positive)
      d <- centre(X, y, params$fit_intercept)
      n <- nrow(X)
      f <- lars_solver(crossprod(d$X), drop(crossprod(d$X, d$y)), n,
                       params$max_iter, 0, "lasso", params$eps,
                       params$positive)
      rss <- colSums((d$y - d$X %*% f$coefs)^2)
      df <- colSums(abs(f$coefs) > .Machine$double.eps)
      noise <- params$noise_variance
      if (is.null(noise)) {
        if (n <= ncol(X) + params$fit_intercept) {
          stop("LassoLarsIC needs more rows than features to estimate the ",
               "noise variance; give noise_variance instead", call. = FALSE)
        }
        w <- if (params$positive) lars_nnls(d$X, d$y) else
          LinearRegression$new(fit_intercept = FALSE)$fit(d$X, d$y)$coef_
        noise <- sum((d$y - d$X %*% w)^2) / (n - ncol(X) - params$fit_intercept)
      } else {
        check_positive(noise, "noise_variance")
      }
      factor <- if (params$criterion == "aic") 2 else log(n)
      crit <- n * log(2 * pi * noise) + rss / noise + factor * df
      best <- which.min(crit)
      coef <- stats::setNames(f$coefs[, best], colnames(X))
      list(coef_ = coef, intercept_ = d$y_mean - sum(d$x_mean * coef),
           alpha_ = f$alphas[best], alphas_ = f$alphas, criterion_ = crit,
           noise_variance_ = noise, n_iter_ = f$n_iter)
    },
    predict = linear_predict
  )
})

# Non-negative least squares (Lawson and Hanson), as scipy.optimize.nnls
lars_nnls <- function(A, b, tol = NULL) {
  p <- ncol(A)
  AtA <- crossprod(A)
  Atb <- drop(crossprod(A, b))
  if (is.null(tol)) tol <- 10 * max(dim(A)) * .Machine$double.eps *
    max(1, max(abs(Atb)))
  x <- numeric(p)
  passive <- logical(p)
  w <- Atb
  for (outer in seq_len(3 * p + 1)) {
    if (all(passive) || max(w[!passive]) <= tol) break
    j <- which(!passive)[which.max(w[!passive])]
    passive[j] <- TRUE
    repeat {
      s <- numeric(p)
      P <- which(passive)
      s[P] <- solve(AtA[P, P, drop = FALSE], Atb[P])
      if (all(s[P] > 0)) break
      neg <- P[s[P] <= 0]
      a <- min(x[neg] / (x[neg] - s[neg]))
      x <- x + a * (s - x)
      passive[passive & x <= tol] <- FALSE
      x[!passive] <- 0
    }
    x <- s
    w <- Atb - drop(AtA %*% x)
  }
  x
}
