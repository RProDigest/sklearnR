# ARD, quantile, RANSAC and Theil-Sen regression --------------------------

# scipy.linalg.pinvh: pseudo-inverse of a symmetric matrix
lars_pinvh <- function(A) {
  e <- eigen(A, symmetric = TRUE)
  cutoff <- max(dim(A)) * .Machine$double.eps * max(abs(e$values))
  keep <- abs(e$values) > cutoff
  U <- e$vectors[, keep, drop = FALSE]
  U %*% (t(U) / e$values[keep])
}

#' Automatic relevance determination regression
#'
#' Bayesian linear regression with one prior precision per coefficient,
#' following `sklearn.linear_model.ARDRegression` update for update.
#' Coefficients whose precision exceeds `threshold_lambda` are pruned to zero.
#'
#' @section Construction:
#' `ARDRegression$new(max_iter = 300, tol = 1e-3, alpha_1 = 1e-6,
#' alpha_2 = 1e-6, lambda_1 = 1e-6, lambda_2 = 1e-6, compute_score = FALSE,
#' threshold_lambda = 1e4, fit_intercept = TRUE)`
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$predict_std(X)` (the standard deviation of
#' the predictive distribution, scikit-learn's `return_std = True`),
#' `$score(X, y)`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `coef_`, `intercept_`, `alpha_` (noise precision), `lambda_` (weight
#' precisions), `sigma_` (posterior covariance of the kept coefficients),
#' `scores_` (log marginal likelihood per iteration, when
#' `compute_score = TRUE`), `n_iter_`, `X_offset_`, `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' m <- ARDRegression$new()$fit(mtcars[-1], mtcars$mpg)
#' m$coef_
ARDRegression <- list(new = function(max_iter = 300, tol = 1e-3,
                                     alpha_1 = 1e-6, alpha_2 = 1e-6,
                                     lambda_1 = 1e-6, lambda_2 = 1e-6,
                                     compute_score = FALSE,
                                     threshold_lambda = 1e4,
                                     fit_intercept = TRUE) {
  new_estimator(
    "ARDRegression", "regressor",
    list(max_iter = max_iter, tol = tol, alpha_1 = alpha_1, alpha_2 = alpha_2,
         lambda_1 = lambda_1, lambda_2 = lambda_2,
         compute_score = compute_score, threshold_lambda = threshold_lambda,
         fit_intercept = fit_intercept),
    fit = function(X, y, params) {
      stopifnot(is_count(params$max_iter), is_flag(params$fit_intercept),
                is_flag(params$compute_score))
      for (key in c("tol", "alpha_1", "alpha_2", "lambda_1", "lambda_2")) {
        check_positive(params[[key]], key, zero = TRUE)
      }
      check_positive(params$threshold_lambda, "threshold_lambda")
      if (nrow(X) < 2) stop("ARDRegression needs at least two rows",
                            call. = FALSE)
      d <- centre(X, y, params$fit_intercept)
      Xc <- d$X
      yc <- d$y
      n <- nrow(Xc)
      p <- ncol(Xc)
      l1 <- params$lambda_1
      l2 <- params$lambda_2
      a1 <- params$alpha_1
      a2 <- params$alpha_2
      sigma_of <- function(alpha, lambda, keep) {
        Xk <- Xc[, keep, drop = FALSE]
        if (n >= p) {
          return(lars_pinvh(diag(lambda[keep], sum(keep)) +
                              alpha * crossprod(Xk)))
        }
        inv <- 1 / lambda[keep]
        Xs <- sweep(Xk, 2, inv, "*")
        S <- lars_pinvh(diag(n) / alpha + tcrossprod(Xs, Xk))
        S <- -crossprod(Xs, S %*% Xs)
        diag(S) <- diag(S) + inv
        S
      }
      coef_of <- function(coef, alpha, keep, sigma) {
        coef[keep] <- alpha * drop(sigma %*% crossprod(Xc[, keep, drop = FALSE],
                                                       yc))
        coef
      }
      keep <- rep(TRUE, p)
      coef <- numeric(p)
      alpha <- 1 / (mean((yc - mean(yc))^2) + .Machine$double.eps)
      lambda <- rep(1, p)
      scores <- numeric(0)
      old <- NULL
      for (it in seq_len(params$max_iter)) {
        sigma <- sigma_of(alpha, lambda, keep)
        coef <- coef_of(coef, alpha, keep, sigma)
        sse <- sum((yc - Xc %*% coef)^2)
        gamma <- 1 - lambda[keep] * diag(sigma)
        lambda[keep] <- (gamma + 2 * l1) / (coef[keep]^2 + 2 * l2)
        alpha <- (n - sum(gamma) + 2 * a1) / (sse + 2 * a2)
        keep <- lambda < params$threshold_lambda
        coef[!keep] <- 0
        if (params$compute_score) {
          ld <- determinant(sigma, logarithm = TRUE)
          logdet <- if (ld$sign > 0) as.numeric(ld$modulus) else -Inf
          s <- sum(l1 * log(lambda) - l2 * lambda) + a1 * log(alpha) -
            a2 * alpha +
            0.5 * (logdet + n * log(alpha) + sum(log(lambda))) -
            0.5 * (alpha * sse + sum(lambda * coef^2))
          scores <- c(scores, s)
        }
        if (it > 1 && sum(abs(old - coef)) < params$tol) break
        old <- coef
        if (!any(keep)) break
      }
      if (any(keep)) {
        sigma <- sigma_of(alpha, lambda, keep)
        coef <- coef_of(coef, alpha, keep, sigma)
      } else {
        sigma <- matrix(0, 0, 0)
      }
      coef <- stats::setNames(coef, colnames(X))
      out <- list(coef_ = coef, intercept_ = d$y_mean - sum(d$x_mean * coef),
                  alpha_ = alpha, lambda_ = lambda, sigma_ = sigma,
                  n_iter_ = it, X_offset_ = d$x_mean)
      if (params$compute_score) out$scores_ <- scores
      out
    },
    predict = linear_predict,
    extra = function(obj, check) {
      obj$predict_std <- function(X) {
        keep <- obj$lambda_ < obj$params$threshold_lambda
        X <- sweep(check(X), 2, obj$X_offset_)[, keep, drop = FALSE]
        sqrt(rowSums((X %*% obj$sigma_) * X) + 1 / obj$alpha_)
      }
    }
  )
})

# Dense revised simplex for min c'x subject to A x = b, x >= 0, started from
# the feasible basis `basis`. Dantzig's rule, with Bland's rule while pivots
# stall, so degenerate vertices cannot cycle.
lars_simplex <- function(A, b, cost, basis, max_iter) {
  m <- nrow(A)
  Binv <- solve(A[, basis, drop = FALSE])
  xB <- drop(Binv %*% b)
  tol <- 1e-10 * max(1, abs(cost))
  stalled <- 0
  it <- 0L
  repeat {
    pi <- drop(cost[basis] %*% Binv)
    d <- cost - drop(pi %*% A)
    d[basis] <- 0
    entering <- which(d < -tol)
    if (!length(entering)) break
    if (it >= max_iter) {
      warning("Linear programming for QuantileRegressor reached the ",
              "iteration limit", call. = FALSE)
      break
    }
    bland <- stalled > 50
    j <- if (bland) entering[1] else entering[which.min(d[entering])]
    w <- drop(Binv %*% A[, j])
    rows <- which(w > 1e-11)
    if (!length(rows)) stop("The linear programme is unbounded", call. = FALSE)
    ratio <- pmax(xB[rows], 0) / w[rows]
    theta <- min(ratio)
    tied <- rows[ratio <= theta + 1e-12 * max(1, theta)]
    r <- if (bland) tied[which.min(basis[tied])] else tied[which.max(w[tied])]
    stalled <- if (theta > 1e-12) 0 else stalled + 1
    xB <- xB - theta * w
    xB[r] <- theta
    Binv[r, ] <- Binv[r, ] / w[r]
    others <- seq_len(m)[-r]
    Binv[others, ] <- Binv[others, ] - outer(w[others], Binv[r, ])
    basis[r] <- j
    it <- it + 1L
    if (it %% 50 == 0) {
      Binv <- solve(A[, basis, drop = FALSE])
      xB <- drop(Binv %*% b)
    }
  }
  x <- numeric(ncol(A))
  x[basis] <- solve(A[, basis, drop = FALSE], b)
  list(x = x, n_iter = it)
}

#' Quantile regression
#'
#' Linear regression of a conditional quantile with an L1 penalty, following
#' `sklearn.linear_model.QuantileRegressor`. It minimises
#' \deqn{\frac{1}{n}\sum_i \rho_q(y_i - x_i w - c) + \alpha||w||_1,}
#' where \eqn{\rho_q} is the pinball loss, by solving scikit-learn's linear
#' programme exactly with a dense revised simplex method written in R. Where
#' the optimum is unique this is the solution scikit-learn's HiGHS solver
#' finds; where several coefficient vectors share the optimal loss the two
#' solvers may return different ones.
#'
#' @section Construction:
#' `QuantileRegressor$new(quantile = 0.5, alpha = 1, fit_intercept = TRUE,
#' solver = "highs", solver_options = NULL)`
#'
#' * `solver`: `"highs"`, `"highs-ds"` or `"highs-ipm"` are accepted for
#'   compatibility; all three use the simplex method here.
#' * `solver_options`: a list that may hold `maxiter`, the pivot limit.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `coef_`, `intercept_`, `n_iter_` (simplex pivots, which differ from
#' HiGHS's iteration count), `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' m <- QuantileRegressor$new(quantile = 0.9, alpha = 0)
#' m$fit(mtcars["wt"], mtcars$mpg)$coef_
QuantileRegressor <- list(new = function(quantile = 0.5, alpha = 1,
                                         fit_intercept = TRUE,
                                         solver = "highs",
                                         solver_options = NULL) {
  new_estimator(
    "QuantileRegressor", "regressor",
    list(quantile = quantile, alpha = alpha, fit_intercept = fit_intercept,
         solver = solver, solver_options = solver_options),
    fit = function(X, y, params) {
      q <- params$quantile
      if (!is.numeric(q) || length(q) != 1 || !is.finite(q) || q <= 0 ||
          q >= 1) {
        stop("quantile must lie strictly between 0 and 1", call. = FALSE)
      }
      check_positive(params$alpha, "alpha", zero = TRUE)
      stopifnot(is_flag(params$fit_intercept))
      if (!identical(params$solver, "highs") &&
          !identical(params$solver, "highs-ds") &&
          !identical(params$solver, "highs-ipm")) {
        stop("solver must be \"highs\", \"highs-ds\" or \"highs-ipm\"",
             call. = FALSE)
      }
      opts <- params$solver_options
      if (!is.null(opts) && (!is.list(opts) ||
                             length(setdiff(names(opts), "maxiter")))) {
        stop("solver_options may only hold maxiter", call. = FALSE)
      }
      n <- nrow(X)
      Z <- if (params$fit_intercept) cbind(1, X) else X
      k <- ncol(Z)
      A <- cbind(Z, -Z, diag(n), -diag(n))
      penalty <- rep(n * params$alpha, k)
      if (params$fit_intercept) penalty[1] <- 0
      cost <- c(penalty, penalty, rep(q, n), rep(1 - q, n))
      basis <- 2 * k + ifelse(y >= 0, 0, n) + seq_len(n)
      max_iter <- if (is.null(opts$maxiter)) 100 * (n + 2 * k) else opts$maxiter
      sol <- lars_simplex(unname(A), y, cost, basis, max_iter)
      w <- sol$x[seq_len(k)] - sol$x[k + seq_len(k)]
      if (params$fit_intercept) {
        intercept <- w[1]
        w <- w[-1]
      } else {
        intercept <- 0
      }
      list(coef_ = stats::setNames(w, colnames(X)), intercept_ = intercept,
           n_iter_ = sol$n_iter)
    },
    predict = linear_predict
  )
})

lars_dynamic_trials <- function(n_inliers, n_samples, min_samples,
                                probability) {
  eps <- .Machine$double.eps
  nom <- max(eps, 1 - probability)
  denom <- max(eps, 1 - (n_inliers / n_samples)^min_samples)
  if (nom == 1) return(0)
  if (denom == 1) return(Inf)
  abs(ceiling(log(nom) / log(denom)))
}

#' RANSAC regression
#'
#' Random sample consensus, following `sklearn.linear_model.RANSACRegressor`:
#' fit the base estimator to random minimal subsets, count the rows whose loss
#' is within `residual_threshold`, keep the subset with most inliers (ties
#' broken by the score on the inliers), and refit on its inliers. Subsets are
#' drawn with R's generator, so they differ from scikit-learn's draws; on data
#' with a clear consensus both find the same inliers.
#'
#' @section Construction:
#' `RANSACRegressor$new(estimator = NULL, min_samples = NULL,
#' residual_threshold = NULL, is_data_valid = NULL, is_model_valid = NULL,
#' max_trials = 100, max_skips = Inf, stop_n_inliers = Inf, stop_score = Inf,
#' stop_probability = 0.99, loss = "absolute_error", random_state = NULL)`
#'
#' * `estimator`: an unfitted regressor; `NULL` means [LinearRegression].
#' * `min_samples`: rows per subset. `NULL` means one more than the number of
#'   features (only for `LinearRegression`); a value in (0, 1) is a share of
#'   the rows.
#' * `residual_threshold`: `NULL` uses the median absolute deviation of `y`.
#' * `is_data_valid`, `is_model_valid`: optional functions of `(X, y)` and
#'   `(model, X, y)` returning `TRUE` or `FALSE`.
#' * `loss`: `"absolute_error"`, `"squared_error"` or a function of
#'   `(y_true, y_pred)` returning one loss per row.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `estimator_` (the model refitted on the inliers), `inlier_mask_`,
#' `n_trials_`, `n_skips_no_inliers_`, `n_skips_invalid_data_`,
#' `n_skips_invalid_model_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' y <- mtcars$mpg
#' y[1:3] <- 60
#' m <- RANSACRegressor$new(residual_threshold = 8, random_state = 1)
#' m$fit(mtcars["wt"], y)
#' which(!m$inlier_mask_)
RANSACRegressor <- list(new = function(estimator = NULL, min_samples = NULL,
                                       residual_threshold = NULL,
                                       is_data_valid = NULL,
                                       is_model_valid = NULL,
                                       max_trials = 100, max_skips = Inf,
                                       stop_n_inliers = Inf, stop_score = Inf,
                                       stop_probability = 0.99,
                                       loss = "absolute_error",
                                       random_state = NULL) {
  new_estimator(
    "RANSACRegressor", "regressor",
    list(estimator = estimator, min_samples = min_samples,
         residual_threshold = residual_threshold,
         is_data_valid = is_data_valid, is_model_valid = is_model_valid,
         max_trials = max_trials, max_skips = max_skips,
         stop_n_inliers = stop_n_inliers, stop_score = stop_score,
         stop_probability = stop_probability, loss = loss,
         random_state = random_state),
    fit = function(X, y, params) {
      base <- params$estimator
      if (is.null(base)) base <- LinearRegression$new()
      if (!is.environment(base) && !is.list(base) ||
          !is.function(base$clone)) {
        stop("estimator must be an unfitted regressor", call. = FALSE)
      }
      base <- base$clone()
      n <- nrow(X)
      ms <- params$min_samples
      if (is.null(ms)) {
        if (!identical(base$name, "LinearRegression")) {
          stop("min_samples must be set when estimator is not ",
               "LinearRegression", call. = FALSE)
        }
        ms <- ncol(X) + 1
      } else if (!is.numeric(ms) || length(ms) != 1 || !is.finite(ms) ||
                 ms <= 0 || (ms >= 1 && ms != floor(ms))) {
        stop("min_samples must be a share in (0, 1) or a whole number",
             call. = FALSE)
      } else if (ms < 1) {
        ms <- ceiling(ms * n)
      }
      if (ms > n) {
        stop("min_samples may not be larger than the number of rows (", n,
             ")", call. = FALSE)
      }
      threshold <- params$residual_threshold
      if (is.null(threshold)) {
        threshold <- stats::median(abs(y - stats::median(y)))
      } else {
        check_positive(threshold, "residual_threshold", zero = TRUE)
      }
      loss <- params$loss
      if (identical(loss, "absolute_error")) {
        loss <- function(y_true, y_pred) abs(y_true - y_pred)
      } else if (identical(loss, "squared_error")) {
        loss <- function(y_true, y_pred) (y_true - y_pred)^2
      } else if (!is.function(loss)) {
        stop("loss must be \"absolute_error\", \"squared_error\" or a function",
             call. = FALSE)
      }
      for (key in c("is_data_valid", "is_model_valid")) {
        if (!is.null(params[[key]]) && !is.function(params[[key]])) {
          stop(key, " must be a function or NULL", call. = FALSE)
        }
      }
      if (!(is_count(params$max_trials) || identical(params$max_trials, Inf))) {
        stop("max_trials must be a positive whole number", call. = FALSE)
      }
      p_stop <- params$stop_probability
      if (!is.numeric(p_stop) || length(p_stop) != 1 || p_stop < 0 ||
          p_stop > 1) {
        stop("stop_probability must lie in [0, 1]", call. = FALSE)
      }
      with_seed(params$random_state, {
        best_n <- 1
        best_score <- -Inf
        best_mask <- NULL
        skips <- c(no_inliers = 0, invalid_data = 0, invalid_model = 0)
        trials <- 0
        max_trials <- params$max_trials
        while (trials < max_trials) {
          trials <- trials + 1
          if (sum(skips) > params$max_skips) break
          rows <- sample.int(n, ms)
          X_sub <- X[rows, , drop = FALSE]
          y_sub <- y[rows]
          if (!is.null(params$is_data_valid) &&
              !isTRUE(params$is_data_valid(X_sub, y_sub))) {
            skips["invalid_data"] <- skips["invalid_data"] + 1
            next
          }
          base$fit(X_sub, y_sub)
          if (!is.null(params$is_model_valid) &&
              !isTRUE(params$is_model_valid(base, X_sub, y_sub))) {
            skips["invalid_model"] <- skips["invalid_model"] + 1
            next
          }
          mask <- loss(y, base$predict(X)) <= threshold
          n_in <- sum(mask)
          if (n_in < best_n) {
            skips["no_inliers"] <- skips["no_inliers"] + 1
            next
          }
          score <- base$score(X[mask, , drop = FALSE], y[mask])
          if (n_in == best_n && isTRUE(score < best_score)) next
          best_n <- n_in
          best_score <- score
          best_mask <- mask
          max_trials <- min(max_trials,
                            lars_dynamic_trials(best_n, n, ms, p_stop))
          if (best_n >= params$stop_n_inliers ||
              isTRUE(best_score >= params$stop_score)) break
        }
        if (is.null(best_mask)) {
          stop(if (sum(skips) > params$max_skips) {
            "RANSAC skipped more iterations than max_skips without finding a valid consensus set"
          } else {
            "RANSAC could not find a valid consensus set in max_trials iterations"
          }, call. = FALSE)
        }
        if (sum(skips) > params$max_skips) {
          warning("RANSAC found a valid consensus set but exited early ",
                  "after skipping more than max_skips iterations",
                  call. = FALSE)
        }
        base$fit(X[best_mask, , drop = FALSE], y[best_mask])
      })
      list(estimator_ = base, inlier_mask_ = unname(best_mask),
           n_trials_ = trials,
           n_skips_no_inliers_ = unname(skips["no_inliers"]),
           n_skips_invalid_data_ = unname(skips["invalid_data"]),
           n_skips_invalid_model_ = unname(skips["invalid_model"]))
    },
    predict = function(self, X) {
      force(X)
      self$estimator_$predict(X)
    },
    input = identity_input
  )
})

# One step of the modified Weiszfeld algorithm (Vardi and Zhang)
lars_weiszfeld_step <- function(W, x_old) {
  eps <- .Machine$double.eps
  diff <- sweep(W, 2, x_old)
  norm <- sqrt(rowSums(diff^2))
  mask <- norm >= eps
  in_set <- as.numeric(sum(mask) < nrow(W))
  diff <- diff[mask, , drop = FALSE]
  norm <- norm[mask]
  quotient <- sqrt(sum(colSums(diff / norm)^2))
  if (quotient > eps) {
    direction <- colSums(W[mask, , drop = FALSE] / norm) / sum(1 / norm)
  } else {
    direction <- 1
    quotient <- 1
  }
  max(0, 1 - in_set / quotient) * direction +
    min(1, in_set / quotient) * x_old
}

lars_spatial_median <- function(W, max_iter, tol) {
  if (ncol(W) == 1) return(list(n_iter = 1, median = stats::median(W[, 1])))
  tol <- tol^2
  old <- colMeans(W)
  it <- 0
  for (it in seq_len(max_iter) - 1) {
    new <- lars_weiszfeld_step(W, old)
    if (sum((old - new)^2) < tol) break
    old <- new
    if (it == max_iter - 1) {
      warning("Maximum number of iterations ", max_iter, " reached in the ",
              "spatial median for TheilSenRegressor", call. = FALSE)
    }
  }
  list(n_iter = it, median = new)
}

# Minimum-norm least squares, as LAPACK's gelss with rcond = -1
lars_lstsq <- function(A, b) {
  s <- svd(A)
  keep <- s$d > .Machine$double.eps * s$d[1]
  drop(s$v[, keep, drop = FALSE] %*%
         (crossprod(s$u[, keep, drop = FALSE], b) / s$d[keep]))
}

#' Theil-Sen regression
#'
#' Robust linear regression by the spatial median of least-squares fits to
#' subsets of `n_subsamples` rows, following
#' `sklearn.linear_model.TheilSenRegressor`. When the number of subsets,
#' `choose(n, n_subsamples)`, is at most `max_subpopulation`, every subset is
#' used and the result is deterministic and the same as scikit-learn's.
#' Otherwise `max_subpopulation` random subsets are drawn with R's generator
#' under `random_state`.
#'
#' @section Construction:
#' `TheilSenRegressor$new(fit_intercept = TRUE, max_subpopulation = 1e4,
#' n_subsamples = NULL, max_iter = 300, tol = 1e-3, random_state = NULL)`
#'
#' * `n_subsamples`: rows per subset; `NULL` means the number of features
#'   (plus one with an intercept), the most robust choice.
#' * `max_iter`, `tol`: limits for the spatial median (Weiszfeld) iterations.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `coef_`, `intercept_`, `breakdown_` (the share of outliers the fit can
#' tolerate), `n_iter_`, `n_subpopulation_`, `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' m <- TheilSenRegressor$new()$fit(mtcars["wt"], mtcars$mpg)
#' c(m$intercept_, m$coef_, m$breakdown_)
TheilSenRegressor <- list(new = function(fit_intercept = TRUE,
                                         max_subpopulation = 1e4,
                                         n_subsamples = NULL, max_iter = 300,
                                         tol = 1e-3, random_state = NULL) {
  new_estimator(
    "TheilSenRegressor", "regressor",
    list(fit_intercept = fit_intercept, max_subpopulation = max_subpopulation,
         n_subsamples = n_subsamples, max_iter = max_iter, tol = tol,
         random_state = random_state),
    fit = function(X, y, params) {
      stopifnot(is_flag(params$fit_intercept))
      if (!is.numeric(params$max_subpopulation) ||
          length(params$max_subpopulation) != 1 ||
          !(params$max_subpopulation >= 1)) {
        stop("max_subpopulation must be at least 1", call. = FALSE)
      }
      if (!is_count(params$max_iter) && !identical(params$max_iter, 0)) {
        stop("max_iter must be a non-negative whole number", call. = FALSE)
      }
      check_positive(params$tol, "tol", zero = TRUE)
      n <- nrow(X)
      p <- ncol(X)
      n_dim <- p + params$fit_intercept
      k <- params$n_subsamples
      if (!is.null(k)) {
        if (!is_count(k)) stop("n_subsamples must be a whole number",
                               call. = FALSE)
        if (k > n) {
          stop("n_subsamples (", k, ") exceeds the number of rows (", n, ")",
               call. = FALSE)
        }
        if (n >= p && n_dim > k) {
          stop("n_subsamples (", k, ") must be at least the number of ",
               "features", if (params$fit_intercept) " plus one", " (", n_dim,
               ")", call. = FALSE)
        }
        if (n < p && k != n) {
          stop("n_subsamples must equal the number of rows when there are ",
               "more features than rows", call. = FALSE)
        }
      } else {
        k <- min(n_dim, n)
      }
      all_subsets <- round(choose(n, k))
      n_sub <- as.integer(min(params$max_subpopulation, max(1, all_subsets)))
      breakdown <- 1 - (0.5^(1 / k) * (n - k + 1) + k - 1) / n
      subsets <- if (all_subsets <= params$max_subpopulation) {
        t(utils::combn(n, k))
      } else {
        with_seed(params$random_state,
                  t(vapply(seq_len(n_sub), function(i) sample.int(n, k),
                           integer(k))))
      }
      subsets <- matrix(subsets, ncol = k)
      Z <- if (params$fit_intercept) cbind(1, X) else X
      W <- t(apply(subsets, 1, function(rows) {
        lars_lstsq(Z[rows, , drop = FALSE], y[rows])
      }))
      W <- matrix(W, ncol = ncol(Z))
      med <- lars_spatial_median(W, params$max_iter, params$tol)
      coefs <- med$median
      if (params$fit_intercept) {
        intercept <- coefs[1]
        coefs <- coefs[-1]
      } else {
        intercept <- 0
      }
      list(coef_ = stats::setNames(coefs, colnames(X)),
           intercept_ = intercept, breakdown_ = breakdown,
           n_iter_ = med$n_iter, n_subpopulation_ = n_sub)
    },
    predict = linear_predict
  )
})
