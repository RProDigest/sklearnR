#' Ordinary least squares
#'
#' Least squares by singular value decomposition, following
#' `sklearn.linear_model.LinearRegression`. When columns are collinear, or there
#' are more columns than rows, the minimum-norm solution is returned.
#'
#' @section Construction:
#' `LinearRegression$new(fit_intercept = TRUE)`
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)` (R squared),
#' `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `coef_`, `intercept_`, `rank_`, `singular_`, `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' model <- LinearRegression$new()$fit(mtcars[c("wt", "hp")], mtcars$mpg)
#' model$coef_
#' model$intercept_
#' model$score(mtcars[c("wt", "hp")], mtcars$mpg)
LinearRegression <- list(new = function(fit_intercept = TRUE) {
  new_estimator(
    "LinearRegression", "regressor", list(fit_intercept = fit_intercept),
    weighted = TRUE,
    fit = function(X, y, params, sample_weight = NULL) {
      stopifnot(is_flag(params$fit_intercept))
      if (!is.null(sample_weight)) {
        s <- weighted_lsq(X, y, sample_weight, params$fit_intercept,
                          function(Xs, ys) {
          d <- svd(Xs)
          keep <- d$d > max(dim(Xs)) * .Machine$double.eps * d$d[1]
          list(coef = drop(d$v[, keep, drop = FALSE] %*%
            (crossprod(d$u[, keep, drop = FALSE], ys) / d$d[keep])),
            rank = sum(keep), d = d$d)
        })
        coef <- stats::setNames(s$fit$coef, colnames(X))
        return(list(coef_ = coef, intercept_ = s$y_mean - sum(s$x_mean * coef),
                    rank_ = s$fit$rank, singular_ = s$fit$d))
      }
      x_mean <- if (params$fit_intercept) colMeans(X) else numeric(ncol(X))
      y_mean <- if (params$fit_intercept) mean(y) else 0
      s <- svd(sweep(X, 2, x_mean))
      keep <- s$d > max(dim(X)) * .Machine$double.eps * s$d[1]
      coef <- s$v[, keep, drop = FALSE] %*%
        (crossprod(s$u[, keep, drop = FALSE], y - y_mean) / s$d[keep])
      coef <- stats::setNames(drop(coef), colnames(X))
      list(coef_ = coef, intercept_ = y_mean - sum(x_mean * coef),
           rank_ = sum(keep), singular_ = s$d)
    },
    predict = function(self, X) drop(X %*% self$coef_) + self$intercept_
  )
})

#' Logistic regression
#'
#' Binary and multinomial logistic regression with an L2 penalty, following
#' `sklearn.linear_model.LogisticRegression`. The penalty is on by default and
#' never applies to the intercept, so scale features to a common range first.
#'
#' The model minimises the same objective as scikit-learn, by Newton's method.
#' The optimum is found to a tighter tolerance than scikit-learn's default
#' solver uses, so expect small differences from a default Python fit; they
#' vanish as `tol` is reduced in Python.
#'
#' @section Construction:
#' `LogisticRegression$new(C = 1, fit_intercept = TRUE, max_iter = 100,
#' tol = 1e-8)`
#'
#' * `C`: inverse penalty strength. Smaller values shrink more; `Inf` removes
#'   the penalty.
#' * `fit_intercept`: whether to estimate an intercept.
#' * `max_iter`: maximum number of Newton steps.
#' * `tol`: stop when no gradient entry exceeds this.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$predict_proba(X)`, `$decision_function(X)`
#' (the linear scores: a vector for two classes, otherwise one column per
#' class), `$score(X, y)` (accuracy), `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `coef_` (one row for two classes, otherwise one row per class),
#' `intercept_`, `classes_`, `n_iter_`, `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' model <- LogisticRegression$new(C = 1)$fit(iris[, 1:4], iris$Species)
#' model$coef_
#' model$score(iris[, 1:4], iris$Species)
LogisticRegression <- list(new = function(C = 1, fit_intercept = TRUE,
                                          max_iter = 100, tol = 1e-8) {
  new_estimator(
    "LogisticRegression", "classifier",
    list(C = C, fit_intercept = fit_intercept, max_iter = max_iter, tol = tol),
    fit = function(X, y, params) {
      C <- params$C
      if (!is.numeric(C) || length(C) != 1 || is.na(C) || C <= 0) {
        stop("C must be a positive number", call. = FALSE)
      }
      stopifnot(is_flag(params$fit_intercept), is_count(params$max_iter),
                is.numeric(params$tol), length(params$tol) == 1, params$tol > 0)
      A <- if (params$fit_intercept) cbind(X, 1) else X
      p <- ncol(X)
      l2 <- rep(c(1 / (C * nrow(X)), 0), c(p, ncol(A) - p))
      binary <- nlevels(y) == 2
      objective <- if (binary) {
        binomial_objective(A, as.integer(y) - 1, l2)
      } else {
        multinomial_objective(A, as.integer(y), nlevels(y), l2)
      }
      rows <- if (binary) 1 else nlevels(y)
      opt <- newton(objective, numeric(ncol(A) * rows), params$max_iter,
                    params$tol)
      theta <- matrix(opt$par, nrow = rows, byrow = TRUE)
      coef <- theta[, seq_len(p), drop = FALSE]
      dimnames(coef) <- list(if (!binary) levels(y), colnames(X))
      list(coef_ = coef,
           intercept_ = if (params$fit_intercept) theta[, p + 1] else
             numeric(rows),
           n_iter_ = opt$iterations)
    },
    predict_proba = function(self, X) {
      eta <- sweep(X %*% t(self$coef_), 2, self$intercept_, "+")
      if (ncol(eta) == 1) {
        return(cbind(stats::plogis(-eta), stats::plogis(eta)))
      }
      softmax(eta)
    },
    decision_function = linear_decision
  )
})

softmax <- function(eta) {
  e <- exp(eta - apply(eta, 1, max))
  e / rowSums(e)
}

# Mean log loss plus the penalty, with gradient and Hessian. `l2` holds one
# penalty weight per column of A, zero for the intercept.
binomial_objective <- function(A, y, l2) {
  n <- nrow(A)
  list(
    value = function(theta) {
      eta <- drop(A %*% theta)
      mean(pmax(eta, 0) + log1p(exp(-abs(eta))) - y * eta) +
        sum(l2 * theta^2) / 2
    },
    derivatives = function(theta) {
      p <- stats::plogis(drop(A %*% theta))
      list(gradient = drop(crossprod(A, p - y)) / n + l2 * theta,
           hessian = crossprod(A, A * (p * (1 - p))) / n +
             diag(l2, length(l2)))
    }
  )
}

# Parameters are stacked class by class. Adding a constant to every class leaves
# softmax unchanged, so the Hessian is singular along those directions. The
# gradient has no component there, and adding ones to every class block makes
# the system solvable without moving the solution.
multinomial_objective <- function(A, y, k, l2) {
  n <- nrow(A)
  m <- ncol(A)
  target <- cbind(seq_len(n), y)
  unstack <- function(theta) A %*% matrix(theta, m, k)
  list(
    value = function(theta) {
      eta <- unstack(theta)
      top <- apply(eta, 1, max)
      mean(top + log(rowSums(exp(eta - top))) - eta[target]) +
        sum(l2 * theta^2) / 2
    },
    derivatives = function(theta) {
      p <- softmax(unstack(theta))
      residual <- p
      residual[target] <- residual[target] - 1
      hessian <- matrix(0, m * k, m * k)
      for (a in seq_len(k)) for (b in seq_len(a)) {
        w <- p[, a] * ((a == b) - p[, b])
        block <- crossprod(A, A * w) / n + diag(1, m)
        if (a == b) block <- block + diag(l2, m)
        ia <- (a - 1) * m + seq_len(m)
        ib <- (b - 1) * m + seq_len(m)
        hessian[ia, ib] <- block
        hessian[ib, ia] <- t(block)
      }
      list(gradient = as.vector(crossprod(A, residual)) / n + l2 * theta,
           hessian = hessian)
    }
  )
}

newton <- function(objective, theta, max_iter, tol,
                   who = "LogisticRegression") {
  value <- objective$value(theta)
  for (iteration in seq_len(max_iter + 1) - 1) {
    d <- objective$derivatives(theta)
    if (max(abs(d$gradient)) <= tol) {
      return(list(par = theta, iterations = iteration))
    }
    if (iteration == max_iter) break
    step <- -solve_symmetric(d$hessian, d$gradient)
    slope <- sum(step * d$gradient)
    size <- 1
    slack <- 8 * .Machine$double.eps * abs(value)
    repeat {
      candidate <- theta + size * step
      new_value <- objective$value(candidate)
      if (is.finite(new_value) &&
          new_value <= value + 1e-4 * size * slope + slack) break
      size <- size / 2
      if (size < 1e-10) {
        candidate <- theta
        new_value <- value
        break
      }
    }
    if (identical(candidate, theta)) break
    theta <- candidate
    value <- new_value
  }
  warning(who, " did not converge; scale the features or ",
          "increase max_iter", call. = FALSE)
  list(par = theta, iterations = iteration)
}

# Solve H x = g, taking the minimum-norm solution when H is singular
solve_symmetric <- function(H, g) {
  if (rcond(H) > 1e-13) return(solve(H, g, tol = 0))
  e <- eigen(H, symmetric = TRUE)
  keep <- e$values > 1e-13 * e$values[1]
  v <- e$vectors[, keep, drop = FALSE]
  drop(v %*% (crossprod(v, g) / e$values[keep]))
}
