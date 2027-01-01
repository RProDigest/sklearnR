# Helpers shared by the linear models --------------------------------------

check_positive <- function(x, what, zero = FALSE) {
  ok <- is.numeric(x) && length(x) == 1 && is.finite(x) &&
    (x > 0 || (zero && x == 0))
  if (!ok) {
    stop(what, " must be a ", if (zero) "non-negative" else "positive",
         " number", call. = FALSE)
  }
}

# Centre X and y when there is an intercept, as scikit-learn does
centre <- function(X, y, fit_intercept) {
  x_mean <- if (fit_intercept) colMeans(X) else numeric(ncol(X))
  y_mean <- if (fit_intercept) {
    if (is.matrix(y)) colMeans(y) else mean(y)
  } else if (is.matrix(y)) numeric(ncol(y)) else 0
  list(X = sweep(X, 2, x_mean),
       y = if (is.matrix(y)) sweep(y, 2, y_mean) else y - y_mean,
       x_mean = x_mean, y_mean = y_mean)
}

linear_predict <- function(self, X) drop(X %*% self$coef_) + self$intercept_

# Targets of -1 and 1, one column per class, or one column for two classes
signed_targets <- function(y) {
  Y <- 2 * stats::model.matrix(~ y - 1) - 1
  if (nlevels(y) == 2) Y <- Y[, 2, drop = FALSE]
  unname(Y)
}

linear_decision <- function(self, X) {
  d <- sweep(X %*% t(self$coef_), 2, self$intercept_, "+")
  if (ncol(d) == 1) drop(d) else d
}

#' Ridge regression and classification
#'
#' Least squares with an L2 penalty, following `sklearn.linear_model.Ridge` and
#' `RidgeClassifier`. The model minimises
#' \eqn{||y - Xw||^2 + \alpha ||w||^2}; the intercept is not penalised.
#' `RidgeClassifier` regresses on targets of -1 and 1, one column per class
#' (a single column for two classes), and predicts the class with the largest
#' decision value.
#'
#' @section Construction:
#' `Ridge$new(alpha = 1, fit_intercept = TRUE)`
#'
#' `RidgeClassifier$new(alpha = 1, fit_intercept = TRUE)`
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
#' `$clone()`. `RidgeClassifier` also has `$decision_function(X)`. `Ridge`
#' accepts a matrix of responses.
#'
#' @section Fitted attributes:
#' `coef_`, `intercept_`, `n_features_in_`, `feature_names_in_` and, for the
#' classifier, `classes_`.
#'
#' @format NULL
#' @usage NULL
#' @name ridge
#' @examples
#' Ridge$new(alpha = 10)$fit(mtcars[-1], mtcars$mpg)$coef_
#' RidgeClassifier$new()$fit(iris[1:4], iris$Species)$score(iris[1:4], iris$Species)
NULL

ridge_solve <- function(X, y, alpha, fit_intercept) {
  check_positive(alpha, "alpha", zero = TRUE)
  stopifnot(is_flag(fit_intercept))
  d <- centre(X, y, fit_intercept)
  A <- crossprod(d$X) + diag(alpha, ncol(X))
  coef <- solve_symmetric_matrix(A, crossprod(d$X, d$y))
  list(coef = coef, intercept = d$y_mean - drop(crossprod(coef, d$x_mean)))
}

solve_symmetric_matrix <- function(A, B) {
  B <- as.matrix(B)
  vapply(seq_len(ncol(B)), function(j) solve_symmetric(A, B[, j]),
         numeric(nrow(A)))
}

#' @rdname ridge
#' @format NULL
#' @usage NULL
#' @export
Ridge <- list(new = function(alpha = 1, fit_intercept = TRUE) {
  new_estimator(
    "Ridge", "regressor", list(alpha = alpha, fit_intercept = fit_intercept),
    weighted = TRUE,
    fit = function(X, y, params, sample_weight = NULL) {
      s <- if (is.null(sample_weight)) {
        ridge_solve(X, y, params$alpha, params$fit_intercept)
      } else {
        wl <- weighted_lsq(X, y, sample_weight, params$fit_intercept,
                           function(Xs, ys) ridge_solve(Xs, ys, params$alpha,
                                                        FALSE))
        coef <- wl$fit$coef
        cm <- if (is.matrix(y)) matrix(coef, ncol(X)) else matrix(coef)
        list(coef = coef,
             intercept = if (params$fit_intercept) {
               wl$y_mean - drop(crossprod(cm, wl$x_mean))
             } else wl$fit$intercept)
      }
      coef <- s$coef
      if (is.matrix(y)) {
        coef <- t(matrix(coef, ncol(X)))
        colnames(coef) <- colnames(X)
      } else {
        coef <- stats::setNames(drop(coef), colnames(X))
      }
      list(coef_ = coef, intercept_ = s$intercept)
    },
    predict = function(self, X) {
      if (is.matrix(self$coef_)) {
        return(sweep(X %*% t(self$coef_), 2, self$intercept_, "+"))
      }
      linear_predict(self, X)
    },
    targets = "multi"
  )
})

#' @rdname ridge
#' @format NULL
#' @usage NULL
#' @export
RidgeClassifier <- list(new = function(alpha = 1, fit_intercept = TRUE) {
  new_estimator(
    "RidgeClassifier", "classifier",
    list(alpha = alpha, fit_intercept = fit_intercept),
    fit = function(X, y, params) {
      s <- ridge_solve(X, signed_targets(y), params$alpha, params$fit_intercept)
      coef <- t(matrix(s$coef, ncol(X)))
      colnames(coef) <- colnames(X)
      list(coef_ = coef, intercept_ = s$intercept)
    },
    decision_function = linear_decision
  )
})

#' Lasso and elastic net
#'
#' Linear regression with L1, or mixed L1 and L2, penalties fitted by cyclic
#' coordinate descent, following `sklearn.linear_model.Lasso` and
#' `ElasticNet`. The objective is
#' \deqn{\frac{1}{2n}||y - Xw||^2 + \alpha\rho||w||_1 +
#' \frac{\alpha(1-\rho)}{2}||w||^2}
#' with \eqn{\rho} = `l1_ratio`. Fitting stops when the duality gap falls below
#' `tol` times \eqn{||y||^2 / n}, as in scikit-learn.
#'
#' @section Construction:
#' `Lasso$new(alpha = 1, fit_intercept = TRUE, max_iter = 1000, tol = 1e-4)`
#'
#' `ElasticNet$new(alpha = 1, l1_ratio = 0.5, fit_intercept = TRUE,
#' max_iter = 1000, tol = 1e-4)`
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `coef_`, `intercept_`, `n_iter_`, `dual_gap_`, `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name elastic_net
#' @examples
#' Lasso$new(alpha = 0.5)$fit(mtcars[-1], mtcars$mpg)$coef_
NULL

#' @rdname elastic_net
#' @format NULL
#' @usage NULL
#' @export
Lasso <- list(new = function(alpha = 1, fit_intercept = TRUE, max_iter = 1000,
                             tol = 1e-4) {
  new_enet("Lasso", list(alpha = alpha, fit_intercept = fit_intercept,
                         max_iter = max_iter, tol = tol))
})

#' @rdname elastic_net
#' @format NULL
#' @usage NULL
#' @export
ElasticNet <- list(new = function(alpha = 1, l1_ratio = 0.5,
                                  fit_intercept = TRUE, max_iter = 1000,
                                  tol = 1e-4) {
  new_enet("ElasticNet", list(alpha = alpha, l1_ratio = l1_ratio,
                              fit_intercept = fit_intercept,
                              max_iter = max_iter, tol = tol))
})

new_enet <- function(name, params) {
  new_estimator(
    name, "regressor", params,
    fit = function(X, y, params) {
      rho <- if (is.null(params$l1_ratio)) 1 else params$l1_ratio
      check_positive(params$alpha, "alpha", zero = TRUE)
      stopifnot(is.numeric(rho), rho >= 0, rho <= 1, is_count(params$max_iter),
                is_flag(params$fit_intercept))
      d <- centre(X, y, params$fit_intercept)
      n <- nrow(X)
      fit <- coordinate_descent(d$X, d$y, params$alpha * rho * n,
                                params$alpha * (1 - rho) * n,
                                params$max_iter, params$tol, name)
      coef <- stats::setNames(fit$w, colnames(X))
      list(coef_ = coef, intercept_ = d$y_mean - sum(d$x_mean * coef),
           n_iter_ = fit$n_iter, dual_gap_ = fit$gap / n)
    },
    predict = linear_predict,
    extra = function(obj, check) enet_path_method(obj, multi = FALSE)
  )
}

soft_threshold <- function(z, t) sign(z) * pmax(abs(z) - t, 0)

# scikit-learn's enet_coordinate_descent: minimises
# 0.5 ||y - Xw||^2 + l1 ||w||_1 + 0.5 l2 ||w||^2
coordinate_descent <- function(X, y, l1, l2, max_iter, tol, who) {
  p <- ncol(X)
  w <- numeric(p)
  norms <- colSums(X^2)
  r <- y
  tol <- tol * sum(y^2)
  gap <- Inf
  for (it in seq_len(max_iter)) {
    w_max <- 0
    d_w_max <- 0
    for (j in seq_len(p)) {
      if (norms[j] == 0) next
      old <- w[j]
      if (old != 0) r <- r + X[, j] * old
      w[j] <- soft_threshold(sum(X[, j] * r), l1) / (norms[j] + l2)
      if (w[j] != 0) r <- r - X[, j] * w[j]
      d_w_max <- max(d_w_max, abs(w[j] - old))
      w_max <- max(w_max, abs(w[j]))
    }
    if (w_max == 0 || d_w_max / w_max <= 1e-4 || it == max_iter) {
      gap <- duality_gap(X, y, w, r, l1, l2)
      if (gap <= tol) return(list(w = w, n_iter = it, gap = gap))
    }
  }
  warning(who, " did not converge; increase max_iter", call. = FALSE)
  list(w = w, n_iter = max_iter, gap = gap)
}

duality_gap <- function(X, y, w, r, l1, l2) {
  xta <- drop(crossprod(X, r)) - l2 * w
  dual_norm <- max(abs(xta))
  r_norm2 <- sum(r^2)
  w_norm2 <- sum(w^2)
  if (dual_norm > l1) {
    const <- l1 / dual_norm
    gap <- 0.5 * (r_norm2 + r_norm2 * const^2)
  } else {
    const <- 1
    gap <- r_norm2
  }
  gap + l1 * sum(abs(w)) - const * sum(r * y) +
    0.5 * l2 * (1 + const^2) * w_norm2
}

#' Bayesian ridge regression
#'
#' Ridge regression whose penalty and noise precision are estimated from the
#' data by evidence maximisation, following
#' `sklearn.linear_model.BayesianRidge` step for step.
#'
#' @section Construction:
#' `BayesianRidge$new(max_iter = 300, tol = 1e-3, alpha_1 = 1e-6,
#' alpha_2 = 1e-6, lambda_1 = 1e-6, lambda_2 = 1e-6, fit_intercept = TRUE)`
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$predict_std(X)` (the standard deviation of
#' the predictive distribution, scikit-learn's `return_std = True`),
#' `$score(X, y)`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `coef_`, `intercept_`, `alpha_` (noise precision), `lambda_` (weight
#' precision), `sigma_`, `n_iter_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' m <- BayesianRidge$new()$fit(mtcars[-1], mtcars$mpg)
#' c(m$alpha_, m$lambda_)
BayesianRidge <- list(new = function(max_iter = 300, tol = 1e-3,
                                     alpha_1 = 1e-6, alpha_2 = 1e-6,
                                     lambda_1 = 1e-6, lambda_2 = 1e-6,
                                     fit_intercept = TRUE) {
  new_estimator(
    "BayesianRidge", "regressor",
    list(max_iter = max_iter, tol = tol, alpha_1 = alpha_1, alpha_2 = alpha_2,
         lambda_1 = lambda_1, lambda_2 = lambda_2,
         fit_intercept = fit_intercept),
    fit = function(X, y, params) {
      stopifnot(is_count(params$max_iter), is_flag(params$fit_intercept))
      d <- centre(X, y, params$fit_intercept)
      Xc <- d$X
      yc <- d$y
      n <- nrow(Xc)
      p <- ncol(Xc)
      alpha <- 1 / (mean((yc - mean(yc))^2) + .Machine$double.eps)
      lambda <- 1
      xty <- drop(crossprod(Xc, yc))
      s <- svd(Xc)
      ev <- s$d^2
      update <- function(alpha, lambda) {
        coef <- if (n > p) {
          drop(s$v %*% (crossprod(s$v, xty) / (ev + lambda / alpha)))
        } else {
          drop(crossprod(Xc, s$u %*% (crossprod(s$u, yc) /
                                        (ev + lambda / alpha))))
        }
        list(coef = coef, rmse = sum((yc - Xc %*% coef)^2))
      }
      old <- NULL
      it <- 0
      for (it in seq_len(params$max_iter)) {
        u <- update(alpha, lambda)
        gamma <- sum(alpha * ev / (lambda + alpha * ev))
        lambda <- (gamma + 2 * params$lambda_1) /
          (sum(u$coef^2) + 2 * params$lambda_2)
        alpha <- (n - gamma + 2 * params$alpha_1) /
          (u$rmse + 2 * params$alpha_2)
        if (!is.null(old) && sum(abs(old - u$coef)) < params$tol) break
        old <- u$coef
      }
      coef <- stats::setNames(update(alpha, lambda)$coef, colnames(X))
      sigma <- solve(crossprod(Xc) * alpha + diag(lambda, p))
      list(coef_ = coef, intercept_ = d$y_mean - sum(d$x_mean * coef),
           alpha_ = alpha, lambda_ = lambda, sigma_ = sigma, n_iter_ = it,
           X_offset_ = d$x_mean)
    },
    predict = linear_predict,
    extra = function(obj, check) {
      obj$predict_std <- function(X) {
        X <- sweep(check(X), 2, obj$X_offset_)
        sqrt(rowSums((X %*% obj$sigma_) * X) + 1 / obj$alpha_)
      }
    }
  )
})

#' Huber regression
#'
#' Linear regression that is robust to outliers, following
#' `sklearn.linear_model.HuberRegressor`. It minimises
#' \deqn{\sum_i \left(\sigma + H_\epsilon\left(\frac{y_i - x_i w - c}{\sigma}
#' \right)\sigma\right) + \alpha ||w||^2}
#' over the coefficients, intercept and scale \eqn{\sigma} with L-BFGS-B.
#'
#' @section Construction:
#' `HuberRegressor$new(epsilon = 1.35, alpha = 1e-4, max_iter = 100,
#' fit_intercept = TRUE, tol = 1e-5)`
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `coef_`, `intercept_`, `scale_`, `outliers_`, `n_iter_`,
#' `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' HuberRegressor$new()$fit(mtcars["wt"], mtcars$mpg)$coef_
HuberRegressor <- list(new = function(epsilon = 1.35, alpha = 1e-4,
                                      max_iter = 100, fit_intercept = TRUE,
                                      tol = 1e-5) {
  new_estimator(
    "HuberRegressor", "regressor",
    list(epsilon = epsilon, alpha = alpha, max_iter = max_iter,
         fit_intercept = fit_intercept, tol = tol),
    fit = function(X, y, params) {
      stopifnot(is.numeric(params$epsilon), params$epsilon >= 1,
                is_count(params$max_iter), is_flag(params$fit_intercept))
      check_positive(params$alpha, "alpha", zero = TRUE)
      p <- ncol(X)
      eps <- params$epsilon
      parts <- function(theta) {
        w <- theta[seq_len(p)]
        c0 <- if (params$fit_intercept) theta[p + 1] else 0
        list(w = w, c0 = c0, sigma = theta[length(theta)])
      }
      loss <- function(theta) {
        k <- parts(theta)
        z <- abs(y - X %*% k$w - k$c0) / k$sigma
        h <- ifelse(z < eps, z^2, 2 * eps * z - eps^2)
        sum(k$sigma + h * k$sigma) + params$alpha * sum(k$w^2)
      }
      grad <- function(theta) {
        k <- parts(theta)
        r <- drop(y - X %*% k$w - k$c0)
        z <- r / k$sigma
        inside <- abs(z) < eps
        dh <- ifelse(inside, 2 * z, 2 * eps * sign(z))   # dH/dz
        gw <- -drop(crossprod(X, dh)) + 2 * params$alpha * k$w
        gc <- -sum(dh)
        gs <- sum(1 + ifelse(inside, -z^2, -eps^2))
        c(gw, if (params$fit_intercept) gc, gs)
      }
      start <- c(numeric(p), if (params$fit_intercept) 0, 1)
      opt <- stats::optim(start, loss, grad, method = "L-BFGS-B",
                          lower = c(rep(-Inf, length(start) - 1),
                                    .Machine$double.eps * 10),
                          control = list(maxit = params$max_iter * 10,
                                         pgtol = params$tol, factr = 10))
      k <- parts(opt$par)
      residual <- abs(y - X %*% k$w - k$c0)
      list(coef_ = stats::setNames(k$w, colnames(X)), intercept_ = k$c0,
           scale_ = k$sigma, outliers_ = drop(residual > k$sigma * eps),
           n_iter_ = unname(opt$counts[1]))
    },
    predict = linear_predict
  )
})

#' Generalised linear models
#'
#' Poisson, gamma and Tweedie regression with an L2 penalty, following
#' `sklearn.linear_model.PoissonRegressor`, `GammaRegressor` and
#' `TweedieRegressor`. They minimise half the mean unit deviance plus
#' \eqn{\frac{\alpha}{2}||w||^2}, by Newton's method.
#'
#' @section Construction:
#' `PoissonRegressor$new(alpha = 1, fit_intercept = TRUE, max_iter = 100,
#' tol = 1e-8)`
#'
#' `GammaRegressor$new(alpha = 1, fit_intercept = TRUE, max_iter = 100,
#' tol = 1e-8)`
#'
#' `TweedieRegressor$new(power = 0, alpha = 1, fit_intercept = TRUE,
#' link = "auto", max_iter = 100, tol = 1e-8)`
#'
#' * `power`: 0 is normal, 1 Poisson, 2 gamma, 3 inverse Gaussian; values
#'   between 1 and 2 give compound Poisson-gamma models.
#' * `link`: `"log"`, `"identity"` or `"auto"` (identity for `power` 0, log
#'   otherwise).
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)` (the mean), `$score(X, y)` (the share of
#' deviance explained, D squared, as in scikit-learn), `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `coef_`, `intercept_`, `n_iter_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name glm_regressors
#' @examples
#' counts <- PoissonRegressor$new(alpha = 0.1)
#' low <- (warpbreaks["tension"] == "L") * 1
#' counts$fit(low, warpbreaks$breaks)$coef_
NULL

#' @rdname glm_regressors
#' @format NULL
#' @usage NULL
#' @export
PoissonRegressor <- list(new = function(alpha = 1, fit_intercept = TRUE,
                                        max_iter = 100, tol = 1e-8) {
  new_glm("PoissonRegressor", list(alpha = alpha, fit_intercept = fit_intercept,
                                   max_iter = max_iter, tol = tol), 1, "log")
})

#' @rdname glm_regressors
#' @format NULL
#' @usage NULL
#' @export
GammaRegressor <- list(new = function(alpha = 1, fit_intercept = TRUE,
                                      max_iter = 100, tol = 1e-8) {
  new_glm("GammaRegressor", list(alpha = alpha, fit_intercept = fit_intercept,
                                 max_iter = max_iter, tol = tol), 2, "log")
})

#' @rdname glm_regressors
#' @format NULL
#' @usage NULL
#' @export
TweedieRegressor <- list(new = function(power = 0, alpha = 1,
                                        fit_intercept = TRUE, link = "auto",
                                        max_iter = 100, tol = 1e-8) {
  new_glm("TweedieRegressor",
          list(power = power, alpha = alpha, fit_intercept = fit_intercept,
               link = link, max_iter = max_iter, tol = tol), NULL, NULL)
})

unit_deviance <- function(y, mu, power) {
  if (power == 0) return((y - mu)^2)
  if (power == 1) return(2 * (ifelse(y > 0, y * log(y / mu), 0) - y + mu))
  if (power == 2) return(2 * (log(mu / y) + y / mu - 1))
  2 * (pmax(y, 0)^(2 - power) / ((1 - power) * (2 - power)) -
         y * mu^(1 - power) / (1 - power) + mu^(2 - power) / (2 - power))
}

new_glm <- function(name, params, power, link) {
  fixed_power <- power
  fixed_link <- link
  inverse <- function(eta, link) if (link == "log") exp(eta) else eta
  new_estimator(
    name, "regressor", params,
    fit = function(X, y, params) {
      power <- if (is.null(fixed_power)) params$power else fixed_power
      link <- if (is.null(fixed_link)) params$link else fixed_link
      if (identical(link, "auto")) link <- if (power <= 0) "identity" else "log"
      stopifnot(link %in% c("log", "identity"), is.numeric(power),
                power <= 0 || power >= 1, is_count(params$max_iter),
                is_flag(params$fit_intercept))
      check_positive(params$alpha, "alpha", zero = TRUE)
      if (power >= 1 && any(y < 0) || power >= 2 && any(y <= 0) ||
          power > 0 && power < 2 && all(y == 0)) {
        stop("The response is outside the range of this distribution",
             call. = FALSE)
      }
      n <- nrow(X)
      p <- ncol(X)
      A <- if (params$fit_intercept) cbind(X, 1) else X
      l2 <- c(rep(params$alpha, p), if (params$fit_intercept) 0)
      objective <- list(
        value = function(theta) {
          mu <- inverse(drop(A %*% theta), link)
          if (link == "identity" && power > 0 && any(mu <= 0)) return(Inf)
          sum(unit_deviance(y, mu, power)) / (2 * n) + sum(l2 * theta^2) / 2
        },
        derivatives = function(theta) {
          eta <- drop(A %*% theta)
          mu <- inverse(eta, link)
          v <- mu^power
          dmu <- if (link == "log") mu else rep(1, n)
          g <- (mu - y) / v * dmu
          w <- dmu^2 / v
          list(gradient = drop(crossprod(A, g)) / n + l2 * theta,
               hessian = crossprod(A, A * w) / n + diag(l2, length(l2)))
        }
      )
      start <- numeric(ncol(A))
      if (params$fit_intercept) {
        start[ncol(A)] <- if (link == "log") log(mean(y)) else mean(y)
      }
      opt <- newton(objective, start, params$max_iter, params$tol, name)
      list(coef_ = stats::setNames(opt$par[seq_len(p)], colnames(X)),
           intercept_ = if (params$fit_intercept) opt$par[p + 1] else 0,
           n_iter_ = opt$iterations, power_ = power, link_ = link)
    },
    predict = function(self, X) {
      inverse(drop(X %*% self$coef_) + self$intercept_, self$link_)
    },
    extra = function(obj, check) {
      obj$score <- function(X, y) {
        mu <- obj$predict(X)
        dev <- sum(unit_deviance(y, mu, obj$power_))
        null <- sum(unit_deviance(y, rep(mean(y), length(y)), obj$power_))
        1 - dev / null
      }
    }
  )
}

#' Perceptron
#'
#' The perceptron of `sklearn.linear_model.Perceptron`: stochastic gradient
#' descent on the perceptron loss with a constant learning rate, one versus
#' the rest for more than two classes. With `shuffle = FALSE` the updates match
#' scikit-learn exactly. With shuffling, rows are reordered each epoch by R's
#' generator, so results agree only statistically.
#'
#' @section Construction:
#' `Perceptron$new(fit_intercept = TRUE, max_iter = 1000, tol = 1e-3,
#' shuffle = TRUE, eta0 = 1, n_iter_no_change = 5, random_state = NULL)`
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$decision_function(X)`, `$score(X, y)`,
#' `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `coef_`, `intercept_`, `n_iter_`, `classes_`, `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' p <- Perceptron$new(random_state = 0)$fit(scale(iris[1:4]), iris$Species)
#' p$score(scale(iris[1:4]), iris$Species)
Perceptron <- list(new = function(fit_intercept = TRUE, max_iter = 1000,
                                  tol = 1e-3, shuffle = TRUE, eta0 = 1,
                                  n_iter_no_change = 5, random_state = NULL) {
  new_estimator(
    "Perceptron", "classifier",
    list(fit_intercept = fit_intercept, max_iter = max_iter, tol = tol,
         shuffle = shuffle, eta0 = eta0, n_iter_no_change = n_iter_no_change,
         random_state = random_state),
    fit = function(X, y, params) {
      stopifnot(is_flag(params$fit_intercept), is_count(params$max_iter),
                is_flag(params$shuffle), is_count(params$n_iter_no_change))
      check_positive(params$eta0, "eta0")
      tol <- if (is.null(params$tol)) -Inf else params$tol
      Y <- signed_targets(y)
      fits <- with_seed(params$random_state, lapply(seq_len(ncol(Y)), function(k) {
        perceptron_sgd(X, Y[, k], params, tol)
      }))
      coef <- do.call(rbind, lapply(fits, `[[`, "w"))
      colnames(coef) <- colnames(X)
      list(coef_ = coef, intercept_ = vapply(fits, `[[`, 0, "b"),
           n_iter_ = max(vapply(fits, `[[`, 0, "n_iter")), .sgd = NULL)
    },
    decision_function = linear_decision,
    extra = function(obj, check) {
      # one pass of stochastic gradient descent with the perceptron loss
      obj$partial_fit <- function(X, y, classes = NULL) {
        X <- batch_input(obj, check, X)
        classes <- batch_target(obj, X, y, classes)$classes
        own <- intersect(names(obj$params),
                         names(formals(SGDClassifier$new)))
        params <- do.call(SGDClassifier$new, c(
          list(loss = "perceptron", penalty = NULL, learning_rate = "constant"),
          obj$params[own]))$params
        s <- sgd_settings(params, "classifier", partial = TRUE)
        state <- obj$.sgd
        if (is.null(state)) {
          state <- sgd_classifier_allocate(
            length(classes), ncol(X), s$average,
            if (!is.null(obj$coef_)) list(coef = obj$coef_,
                                          intercept = obj$intercept_))
          state$t <- 1
        }
        sgd_classifier_save(obj, sgd_classifier_epochs(X, y, classes, state,
                                                       params, s, 1),
                            classes, X)
      }
    }
  )
})

perceptron_sgd <- function(X, y, params, tol) {
  n <- nrow(X)
  w <- numeric(ncol(X))
  b <- 0
  best <- Inf
  stale <- 0
  eta <- params$eta0
  epoch <- 0
  for (epoch in seq_len(params$max_iter)) {
    order <- if (params$shuffle) sample.int(n) else seq_len(n)
    total <- 0
    for (i in order) {
      margin <- y[i] * (sum(X[i, ] * w) + b)
      total <- total + max(0, -margin)
      if (margin <= 0) {
        w <- w + eta * y[i] * X[i, ]
        if (params$fit_intercept) b <- b + eta * y[i]
      }
    }
    if (total > best - tol * n) stale <- stale + 1 else stale <- 0
    if (total < best) best <- total
    if (stale >= params$n_iter_no_change) break
  }
  list(w = w, b = b, n_iter = epoch)
}

#' Orthogonal matching pursuit
#'
#' Greedy sparse regression, following
#' `sklearn.linear_model.OrthogonalMatchingPursuit`. At each step the feature
#' most correlated with the residual joins the model and the coefficients are
#' refitted by least squares.
#'
#' @section Construction:
#' `OrthogonalMatchingPursuit$new(n_nonzero_coefs = NULL, tol = NULL,
#' fit_intercept = TRUE)`
#'
#' With neither set, 10% of the features (at least one) are kept. `tol` stops
#' once the residual sum of squares is below it.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `coef_`, `intercept_`, `n_iter_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' OrthogonalMatchingPursuit$new(n_nonzero_coefs = 2)$fit(mtcars[-1], mtcars$mpg)$coef_
OrthogonalMatchingPursuit <- list(new = function(n_nonzero_coefs = NULL,
                                                 tol = NULL,
                                                 fit_intercept = TRUE) {
  new_estimator(
    "OrthogonalMatchingPursuit", "regressor",
    list(n_nonzero_coefs = n_nonzero_coefs, tol = tol,
         fit_intercept = fit_intercept),
    fit = function(X, y, params) {
      stopifnot(is_flag(params$fit_intercept))
      d <- centre(X, y, params$fit_intercept)
      p <- ncol(X)
      k <- params$n_nonzero_coefs
      if (is.null(k) && is.null(params$tol)) k <- max(floor(0.1 * p), 1)
      if (is.null(k)) k <- p
      stopifnot(is_count(k), k <= p)
      active <- integer()
      r <- d$y
      beta <- numeric()
      for (step in seq_len(k)) {
        if (!is.null(params$tol) && sum(r^2) <= params$tol) break
        score <- abs(drop(crossprod(d$X, r)))
        score[active] <- -Inf
        active <- c(active, which.max(score))
        Xa <- d$X[, active, drop = FALSE]
        beta <- drop(qr.coef(qr(Xa), d$y))
        r <- d$y - Xa %*% beta
      }
      coef <- stats::setNames(numeric(p), colnames(X))
      coef[active] <- beta
      list(coef_ = coef, intercept_ = d$y_mean - sum(d$x_mean * coef),
           n_iter_ = length(active))
    },
    predict = linear_predict
  )
})
