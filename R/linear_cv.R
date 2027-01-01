# Coordinate descent shared by the cross-validated and multi-task elastic nets

# Block coordinate descent on the Gram matrix, as scikit-learn's
# enet_coordinate_descent_multi_task. It minimises
#   0.5 ||Y - X W||^2 + l1 sum_j ||W[j, ]||_2 + 0.5 l2 ||W||^2
# where G = X'X, XY = X'Y (features by targets) and yy = ||Y||^2. With one
# target the block update is the ordinary soft threshold. W (features by
# targets) is the warm start. Fitting stops when the duality gap is below
# tol * yy, checked whenever the largest coefficient change is below tol
# relative to the largest coefficient.
lcv_cd <- function(G, XY, yy, l1, l2, max_iter, tol, W = NULL, who) {
  p <- nrow(G)
  k <- ncol(XY)
  if (is.null(W)) W <- matrix(0, p, k)
  norms <- diag(G)
  W[norms == 0, ] <- 0
  GW <- G %*% W
  limit <- tol * yy
  gap <- lcv_gap(XY, yy, W, GW, l1, l2, FALSE)
  if (gap <= limit) return(list(W = W, gap = gap, n_iter = 0L))
  for (it in seq_len(max_iter)) {
    w_max <- 0
    d_w_max <- 0
    for (j in seq_len(p)) {
      if (norms[j] == 0) next
      old <- W[j, ]
      tmp <- XY[j, ] - GW[j, ] + norms[j] * old
      nn <- sqrt(sum(tmp^2))
      shrink <- if (nn > 0) max(1 - l1 / nn, 0) else 0
      new <- tmp * shrink / (norms[j] + l2)
      change <- new - old
      if (any(change != 0)) {
        GW <- GW + G[, j] %o% change
        W[j, ] <- new
      }
      d_w_max <- max(d_w_max, abs(change))
      w_max <- max(w_max, abs(new))
    }
    if (w_max == 0 || d_w_max / w_max <= tol || it == max_iter) {
      gap <- lcv_gap(XY, yy, W, GW, l1, l2, TRUE)
      if (gap <= limit) return(list(W = W, gap = gap, n_iter = it))
    }
  }
  warning(who, " did not converge; increase max_iter or tol", call. = FALSE)
  list(W = W, gap = gap, n_iter = max_iter)
}

# Duality gap of the problem above, scikit-learn's formulation A (and its
# ridge and least squares cases when l1 is zero)
lcv_gap <- function(XY, yy, W, GW, l1, l2, small_is_zero) {
  wxy <- sum(W * XY)
  r_norm2 <- max(yy - 2 * wxy + sum(W * GW), 0)
  ry <- yy - wxy
  w_norm2 <- sum(W^2)
  xta <- XY - GW - l2 * W
  if (l1 == 0) {
    if (l2 == 0) return(sum((XY - GW)^2))
    primal <- 0.5 * (r_norm2 + l2 * w_norm2)
    gap <- primal - (-0.5 * r_norm2 + ry - sum(xta^2) / (2 * l2))
  } else {
    dual_norm <- max(sqrt(rowSums(xta^2)))
    primal <- 0.5 * (r_norm2 + l2 * w_norm2) + l1 * sum(sqrt(rowSums(W^2)))
    scale <- if (dual_norm > l1) l1 / dual_norm else 1
    gap <- primal - (-0.5 * scale^2 * (r_norm2 + l2 * w_norm2) + scale * ry)
  }
  if (small_is_zero && abs(gap) <= 2 * .Machine$double.eps * primal) gap <- 0
  gap
}

# Centred Gram matrix and cross products of one training set
lcv_prepare <- function(X, Y, fit_intercept) {
  d <- centre(X, Y, fit_intercept)
  list(G = crossprod(d$X), XY = crossprod(d$X, d$y), yy = sum(d$y^2),
       x_mean = d$x_mean, y_mean = d$y_mean, n = nrow(X))
}

lcv_enet <- function(prep, alpha, l1_ratio, max_iter, tol, W = NULL, who) {
  lcv_cd(prep$G, prep$XY, prep$yy, alpha * l1_ratio * prep$n,
         alpha * (1 - l1_ratio) * prep$n, max_iter, tol, W, who)
}

lcv_check_enet <- function(params, multi_ratio = FALSE) {
  check_positive(params$tol, "tol", zero = TRUE)
  stopifnot(is_count(params$max_iter), is_flag(params$fit_intercept))
  rho <- params$l1_ratio
  if (!is.null(rho) && (!is.numeric(rho) || !length(rho) ||
                        (!multi_ratio && length(rho) != 1) ||
                        any(!is.finite(rho)) || any(rho < 0 | rho > 1))) {
    stop("l1_ratio must be ", if (multi_ratio) "numbers" else "a number",
         " between 0 and 1", call. = FALSE)
  }
}

# The grid of scikit-learn's _alpha_grid: from the smallest alpha that keeps
# every coefficient at zero down to eps times it, evenly spaced on a log scale
lcv_alpha_grid <- function(prep, l1_ratio, eps, n_alphas) {
  if (l1_ratio == 0) {
    stop("An automatic grid of alphas needs l1_ratio above 0; supply alphas",
         call. = FALSE)
  }
  top <- sqrt(max(rowSums(prep$XY^2))) / (prep$n * l1_ratio)
  if (top <= 1e-15) return(rep(1e-15, n_alphas))
  lcv_geomspace(top, top * eps, n_alphas)
}

# numpy.geomspace: exact end points, logarithms evenly spaced between them
lcv_geomspace <- function(from, to, n) {
  if (n == 1) return(from)
  a <- log10(from)
  b <- log10(to)
  out <- 10^((0:(n - 1)) * ((b - a) / (n - 1)) + a)
  out[c(1, n)] <- c(from, to)
  out
}

# One response matrix, whatever the estimator was given
lcv_response <- function(y) if (is.matrix(y)) y else matrix(y)

# Fits along the path of every fold and every l1_ratio, then refits the best
# pair on all the rows, as scikit-learn's LinearModelCV.fit
lcv_enet_cv <- function(X, y, params, ratios, who) {
  if (!is.numeric(params$eps) || length(params$eps) != 1 ||
      !is.finite(params$eps) || params$eps <= 0) {
    stop("eps must be a positive number", call. = FALSE)
  }
  alphas <- params$alphas
  automatic <- is_count(alphas)
  if (!automatic && (!is.numeric(alphas) || !length(alphas) ||
                     any(!is.finite(alphas)) || any(alphas < 0))) {
    stop("alphas must be a whole number of alphas or non-negative values",
         call. = FALSE)
  }
  Y <- lcv_response(y)
  full <- lcv_prepare(X, Y, params$fit_intercept)
  grids <- lapply(ratios, function(rho) {
    if (automatic) lcv_alpha_grid(full, rho, params$eps, alphas) else
      sort(alphas, decreasing = TRUE)
  })
  cv <- if (is.null(params$cv)) 5 else params$cv
  folds <- make_folds(cv, FALSE, X, y)
  mse <- array(0, c(length(ratios), length(grids[[1]]), length(folds)))
  for (f in seq_along(folds)) {
    train <- folds[[f]]$train
    test <- folds[[f]]$test
    prep <- lcv_prepare(X[train, , drop = FALSE], Y[train, , drop = FALSE],
                        params$fit_intercept)
    X_test <- X[test, , drop = FALSE]
    for (r in seq_along(ratios)) {
      W <- NULL
      for (a in seq_along(grids[[r]])) {
        W <- lcv_enet(prep, grids[[r]][a], ratios[r], params$max_iter,
                      params$tol, W, who)$W
        intercept <- prep$y_mean - drop(crossprod(W, prep$x_mean))
        residual <- sweep(X_test %*% W, 2, intercept, "+") -
          Y[test, , drop = FALSE]
        mse[r, a, f] <- mean(colMeans(residual^2))
      }
    }
  }
  best <- c(Inf, NA, NA)
  for (r in seq_along(ratios)) {
    mean_mse <- rowMeans(matrix(mse[r, , ], dim(mse)[2]))
    i <- which.min(mean_mse)
    if (mean_mse[i] < best[1]) best <- c(mean_mse[i], grids[[r]][i], ratios[r])
  }
  fit <- lcv_enet(full, best[2], best[3], params$max_iter, params$tol,
                  NULL, who)
  mse_path <- if (length(ratios) == 1) matrix(mse[1, , ], dim(mse)[2]) else mse
  alphas_ <- if (automatic && length(ratios) > 1) do.call(rbind, grids) else
    grids[[1]]
  c(lcv_coefficients(fit, full, X, y, multi = is.matrix(y)),
    list(alpha_ = best[2], l1_ratio_ = best[3], alphas_ = alphas_,
         mse_path_ = mse_path))
}

lcv_coefficients <- function(fit, prep, X, y, multi) {
  coef <- t(fit$W)
  intercept <- prep$y_mean - drop(coef %*% prep$x_mean)
  if (multi) {
    dimnames(coef) <- list(colnames(y), colnames(X))
  } else {
    coef <- stats::setNames(drop(coef), colnames(X))
  }
  list(coef_ = coef, intercept_ = intercept, dual_gap_ = fit$gap / prep$n,
       n_iter_ = fit$n_iter)
}

lcv_multi_predict <- function(self, X) {
  out <- sweep(X %*% t(self$coef_), 2, self$intercept_, "+")
  colnames(out) <- rownames(self$coef_)
  out
}

lcv_need_matrix <- function(y, who) {
  if (!is.matrix(y)) {
    stop(who, " needs a numeric matrix of responses, one column per task; ",
         "for one response use ", sub("MultiTask", "", who), call. = FALSE)
  }
}

#' Lasso and elastic net with built-in cross-validation
#'
#' Chooses the penalty of [Lasso] or [ElasticNet] by cross-validation along a
#' path of alphas, following `sklearn.linear_model.LassoCV` and
#' `ElasticNetCV`. For each fold the models are fitted by coordinate descent
#' from the largest alpha down, each starting from the previous solution; the
#' alpha (and, for `ElasticNetCV`, the `l1_ratio`) with the smallest mean test
#' error over the folds is then refitted on all the rows.
#'
#' With `alphas` a whole number, the grid is built as scikit-learn builds it:
#' from the smallest alpha that sets every coefficient to zero,
#' \eqn{\max_j |x_j^\top (y - \bar y)| / (n \rho)}, down to `eps` times that,
#' evenly spaced on a log scale. Results match scikit-learn once both stop at
#' the optimum, so use a small `tol` in both when comparing; at the default
#' `tol` the two solvers may stop at slightly different points. Sample weights,
#' `positive = TRUE` and `selection = "random"` are not supported.
#'
#' @section Construction:
#' `LassoCV$new(eps = 1e-3, alphas = 100, fit_intercept = TRUE,
#' max_iter = 1000, tol = 1e-4, cv = NULL)`
#'
#' `ElasticNetCV$new(l1_ratio = 0.5, eps = 1e-3, alphas = 100,
#' fit_intercept = TRUE, max_iter = 1000, tol = 1e-4, cv = NULL)`
#'
#' * `alphas`: a whole number gives the size of the automatic grid; otherwise
#'   the alphas to try, in any order (they are sorted from largest down).
#' * `eps`: ratio of the smallest to the largest alpha of the automatic grid.
#' * `l1_ratio`: one value, or several to choose from, between 0 and 1. An
#'   automatic grid needs values above 0.
#' * `cv`: `NULL` for five unshuffled folds ([KFold]), a number of folds or a
#'   splitter.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `alpha_`, `alphas_` (the grid, largest first; one row per `l1_ratio` when an
#' automatic grid is built for several), `mse_path_` (mean squared test error,
#' alphas by folds; an array of l1 ratios by alphas by folds when there are
#' several), `coef_`, `intercept_`, `dual_gap_`, `n_iter_` (of the final fit),
#' `n_features_in_`, `feature_names_in_` and, for `ElasticNetCV`, `l1_ratio_`.
#'
#' @format NULL
#' @usage NULL
#' @name elastic_net_cv
#' @examples
#' m <- LassoCV$new(alphas = 20)$fit(scale(mtcars[-1]), mtcars$mpg)
#' m$alpha_
#' m$coef_
NULL

#' @rdname elastic_net_cv
#' @format NULL
#' @usage NULL
#' @export
LassoCV <- list(new = function(eps = 1e-3, alphas = 100, fit_intercept = TRUE,
                               max_iter = 1000, tol = 1e-4, cv = NULL) {
  new_estimator(
    "LassoCV", "regressor",
    list(eps = eps, alphas = alphas, fit_intercept = fit_intercept,
         max_iter = max_iter, tol = tol, cv = cv),
    fit = function(X, y, params) {
      lcv_check_enet(params)
      fit <- lcv_enet_cv(X, y, params, 1, "LassoCV")
      fit$l1_ratio_ <- NULL
      fit
    },
    predict = linear_predict,
    extra = function(obj, check) {
      enet_path_method(obj, multi = FALSE, lasso = TRUE)
    }
  )
})

#' @rdname elastic_net_cv
#' @format NULL
#' @usage NULL
#' @export
ElasticNetCV <- list(new = function(l1_ratio = 0.5, eps = 1e-3, alphas = 100,
                                    fit_intercept = TRUE, max_iter = 1000,
                                    tol = 1e-4, cv = NULL) {
  new_estimator(
    "ElasticNetCV", "regressor",
    list(l1_ratio = l1_ratio, eps = eps, alphas = alphas,
         fit_intercept = fit_intercept, max_iter = max_iter, tol = tol,
         cv = cv),
    fit = function(X, y, params) {
      if (is.null(params$l1_ratio)) stop("l1_ratio must be set", call. = FALSE)
      lcv_check_enet(params, multi_ratio = TRUE)
      lcv_enet_cv(X, y, params, params$l1_ratio, "ElasticNetCV")
    },
    predict = linear_predict,
    extra = function(obj, check) enet_path_method(obj, multi = FALSE)
  )
})

#' Multi-task lasso and elastic net
#'
#' Linear models for several responses at once whose coefficients are zero
#' for a feature in every task or in none, following
#' `sklearn.linear_model.MultiTaskLasso`, `MultiTaskElasticNet`,
#' `MultiTaskLassoCV` and `MultiTaskElasticNetCV`. With \eqn{W} the matrix of
#' coefficients (tasks by features) the objective is
#' \deqn{\frac{1}{2n}||Y - XW^\top||_F^2 + \alpha\rho\sum_j ||W_{\cdot j}||_2 +
#' \frac{\alpha(1-\rho)}{2}||W||_F^2}
#' with \eqn{\rho} = `l1_ratio` (1 for the lasso). It is minimised by block
#' coordinate descent, one feature (all tasks) at a time, until the duality gap
#' falls below `tol` times \eqn{||Y - \bar Y||_F^2}, as in scikit-learn.
#'
#' The CV versions choose alpha (and `l1_ratio`) as [LassoCV] does: an
#' automatic grid from the smallest alpha that sets every coefficient to zero,
#' \eqn{\max_j ||x_j^\top (Y - \bar Y)||_2 / (n\rho)}, the mean squared error
#' averaged over tasks and folds, and a final refit on all the rows. Use a
#' small `tol` when comparing with scikit-learn. `warm_start`,
#' `selection = "random"` and sample weights are not supported.
#'
#' @section Construction:
#' `MultiTaskLasso$new(alpha = 1, fit_intercept = TRUE, max_iter = 1000,
#' tol = 1e-4)`
#'
#' `MultiTaskElasticNet$new(alpha = 1, l1_ratio = 0.5, fit_intercept = TRUE,
#' max_iter = 1000, tol = 1e-4)`
#'
#' `MultiTaskLassoCV$new(eps = 1e-3, alphas = 100, fit_intercept = TRUE,
#' max_iter = 1000, tol = 1e-4, cv = NULL)`
#'
#' `MultiTaskElasticNetCV$new(l1_ratio = 0.5, eps = 1e-3, alphas = 100,
#' fit_intercept = TRUE, max_iter = 1000, tol = 1e-4, cv = NULL)`
#'
#' The CV arguments are those of [LassoCV] and [ElasticNetCV].
#'
#' @section Methods:
#' `$fit(X, Y)` with `Y` a numeric matrix, one column per task;
#' `$predict(X)` (a matrix, one column per task), `$score(X, Y)` (R squared
#' averaged over tasks), `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `coef_` (tasks by features, as in scikit-learn), `intercept_` (one per
#' task), `dual_gap_`, `n_iter_`, `n_features_in_`, `feature_names_in_` and,
#' for the CV versions, `alpha_`, `alphas_`, `mse_path_` and (elastic net)
#' `l1_ratio_`.
#'
#' @format NULL
#' @usage NULL
#' @name multi_task_elastic_net
#' @examples
#' Y <- as.matrix(mtcars[c("mpg", "qsec")])
#' X <- scale(mtcars[c("wt", "hp", "disp", "drat")])
#' MultiTaskLasso$new(alpha = 0.5)$fit(X, Y)$coef_
#' MultiTaskElasticNetCV$new(alphas = 10, cv = 3)$fit(X, Y)$alpha_
NULL

new_multi_task <- function(name, params) {
  new_estimator(
    name, "regressor", params,
    fit = function(X, y, params) {
      lcv_need_matrix(y, name)
      check_positive(params$alpha, "alpha", zero = TRUE)
      lcv_check_enet(params)
      rho <- if (is.null(params$l1_ratio)) 1 else params$l1_ratio
      prep <- lcv_prepare(X, y, params$fit_intercept)
      fit <- lcv_enet(prep, params$alpha, rho, params$max_iter, params$tol,
                      NULL, name)
      lcv_coefficients(fit, prep, X, y, multi = TRUE)
    },
    predict = lcv_multi_predict,
    extra = function(obj, check) enet_path_method(obj, multi = TRUE),
    targets = "multi"
  )
}

#' @rdname multi_task_elastic_net
#' @format NULL
#' @usage NULL
#' @export
MultiTaskLasso <- list(new = function(alpha = 1, fit_intercept = TRUE,
                                      max_iter = 1000, tol = 1e-4) {
  new_multi_task("MultiTaskLasso",
                 list(alpha = alpha, fit_intercept = fit_intercept,
                      max_iter = max_iter, tol = tol))
})

#' @rdname multi_task_elastic_net
#' @format NULL
#' @usage NULL
#' @export
MultiTaskElasticNet <- list(new = function(alpha = 1, l1_ratio = 0.5,
                                           fit_intercept = TRUE,
                                           max_iter = 1000, tol = 1e-4) {
  new_multi_task("MultiTaskElasticNet",
                 list(alpha = alpha, l1_ratio = l1_ratio,
                      fit_intercept = fit_intercept, max_iter = max_iter,
                      tol = tol))
})

new_multi_task_cv <- function(name, params, elastic) {
  new_estimator(
    name, "regressor", params,
    fit = function(X, y, params) {
      lcv_need_matrix(y, name)
      if (elastic && is.null(params$l1_ratio)) {
        stop("l1_ratio must be set", call. = FALSE)
      }
      lcv_check_enet(params, multi_ratio = TRUE)
      fit <- lcv_enet_cv(X, y, params, if (elastic) params$l1_ratio else 1,
                         name)
      if (!elastic) fit$l1_ratio_ <- NULL
      fit
    },
    predict = lcv_multi_predict,
    extra = function(obj, check) {
      enet_path_method(obj, multi = TRUE, lasso = !elastic)
    },
    targets = "multi"
  )
}

#' @rdname multi_task_elastic_net
#' @format NULL
#' @usage NULL
#' @export
MultiTaskLassoCV <- list(new = function(eps = 1e-3, alphas = 100,
                                        fit_intercept = TRUE, max_iter = 1000,
                                        tol = 1e-4, cv = NULL) {
  new_multi_task_cv("MultiTaskLassoCV",
                    list(eps = eps, alphas = alphas,
                         fit_intercept = fit_intercept, max_iter = max_iter,
                         tol = tol, cv = cv), elastic = FALSE)
})

#' @rdname multi_task_elastic_net
#' @format NULL
#' @usage NULL
#' @export
MultiTaskElasticNetCV <- list(new = function(l1_ratio = 0.5, eps = 1e-3,
                                             alphas = 100,
                                             fit_intercept = TRUE,
                                             max_iter = 1000, tol = 1e-4,
                                             cv = NULL) {
  new_multi_task_cv("MultiTaskElasticNetCV",
                    list(l1_ratio = l1_ratio, eps = eps, alphas = alphas,
                         fit_intercept = fit_intercept, max_iter = max_iter,
                         tol = tol, cv = cv), elastic = TRUE)
})
