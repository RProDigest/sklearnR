#' Linear support vector regression
#'
#' `LinearSVR` follows `sklearn.svm.LinearSVR`, which is solved by
#' 'liblinear'. It minimises
#' \deqn{\frac{1}{2}||w||^2 + C \sum_i L(y_i - x_i w - b)}
#' where \eqn{L} is the epsilon-insensitive loss
#' \eqn{\max(0, |r| - \epsilon)} or its square. As in 'liblinear', the
#' intercept is treated as the weight of an extra feature of value
#' `intercept_scaling`, so it is penalised too.
#'
#' The optimum is unique, so it is found here directly: dual coordinate
#' descent identifies the free and bounded dual variables, and the free ones
#' are then solved exactly. `coef_` and `intercept_` agree with scikit-learn's
#' when both are solved to a tight tolerance; `n_iter_` counts this solver's
#' passes, not 'liblinear''s. `dual` is checked as scikit-learn checks it
#' (the epsilon-insensitive loss needs the dual) but does not change the
#' answer. `random_state` is accepted for compatibility; this solver does not
#' draw random numbers.
#'
#' @section Construction:
#' `LinearSVR$new(epsilon = 0, tol = 1e-4, C = 1,
#' loss = "epsilon_insensitive", fit_intercept = TRUE, intercept_scaling = 1,
#' dual = "auto", random_state = NULL, max_iter = 1000)`
#'
#' `loss` is `"epsilon_insensitive"` or `"squared_epsilon_insensitive"`.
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
#' m <- LinearSVR$new(C = 0.5, epsilon = 0.5)$fit(scale(mtcars[-1]), mtcars$mpg)
#' m$coef_
LinearSVR <- list(new = function(epsilon = 0, tol = 1e-4, C = 1,
                                 loss = "epsilon_insensitive",
                                 fit_intercept = TRUE, intercept_scaling = 1,
                                 dual = "auto", random_state = NULL,
                                 max_iter = 1000) {
  new_estimator(
    "LinearSVR", "regressor",
    list(epsilon = epsilon, tol = tol, C = C, loss = loss,
         fit_intercept = fit_intercept, intercept_scaling = intercept_scaling,
         dual = dual, random_state = random_state, max_iter = max_iter),
    fit = function(X, y, params) {
      check_positive(params$C, "C")
      check_positive(params$epsilon, "epsilon", zero = TRUE)
      check_positive(params$tol, "tol")
      check_positive(params$intercept_scaling, "intercept_scaling")
      stopifnot(is_flag(params$fit_intercept), is_count(params$max_iter))
      loss <- sgd_choice(params$loss, "loss",
                         c("epsilon_insensitive",
                           "squared_epsilon_insensitive"))
      dual <- params$dual
      if (!(identical(dual, "auto") || is_flag(dual))) {
        stop('dual must be TRUE, FALSE or "auto"', call. = FALSE)
      }
      if (isFALSE(dual) && loss == "epsilon_insensitive") {
        stop("The epsilon-insensitive loss is only supported with dual = TRUE",
             call. = FALSE)
      }
      s <- params$intercept_scaling
      A <- if (params$fit_intercept) cbind(X, s) else X
      dimnames(A) <- NULL
      fit <- sgd_svr_solve(A, as.numeric(y), params$C, params$epsilon,
                           loss == "squared_epsilon_insensitive",
                           params$max_iter)
      p <- ncol(X)
      list(coef_ = stats::setNames(fit$w[seq_len(p)], colnames(X)),
           intercept_ = if (params$fit_intercept) fit$w[p + 1] * s else 0,
           n_iter_ = fit$n_iter)
    },
    predict = linear_predict
  )
})

# Solve the dual of L2-regularised support vector regression,
#   min 0.5 b'(AA' + lambda I) b - y'b + eps ||b||_1,  |b_i| <= U,
# with w = A'b: lambda = 0 and U = C for the epsilon-insensitive loss,
# lambda = 1 / (2C) and no bound for its square.
sgd_svr_solve <- function(A, y, C, eps, squared, max_iter) {
  n <- nrow(A)
  lambda <- if (squared) 0.5 / C else 0
  upper <- if (squared) Inf else C
  Q <- tcrossprod(A)
  H <- diag(Q) + lambda
  beta <- numeric(n)
  w <- numeric(ncol(A))
  scale <- max(1, abs(y))
  # largest violation of the optimality conditions, from the dual gradient
  violation <- function(beta) {
    g <- drop(Q %*% beta) - y + lambda * beta
    v <- ifelse(beta == 0, pmax(abs(g) - eps, 0),
                abs(g + eps * sign(beta)))
    at_upper <- abs(beta) >= upper
    v[at_upper] <- pmax(sign(beta[at_upper]) * (g[at_upper] +
                                                  eps * sign(beta[at_upper])),
                        0)
    max(v)
  }
  target <- 1e-12 * scale
  for (it in seq_len(max_iter)) {
    for (i in seq_len(n)) {
      if (H[i] <= 0) next
      g <- sum(w * A[i, ]) - y[i] + lambda * beta[i]
      z <- beta[i] - g / H[i]
      new <- sign(z) * max(abs(z) - eps / H[i], 0)
      new <- min(max(new, -upper), upper)
      d <- new - beta[i]
      if (d != 0) {
        w <- w + d * A[i, ]
        beta[i] <- new
      }
    }
    # solve the free variables exactly on the current active set
    free <- beta != 0 & abs(beta) < upper
    if (any(free)) {
      rhs <- y[free] - eps * sign(beta[free]) -
        drop(Q[free, !free, drop = FALSE] %*% beta[!free])
      M <- Q[free, free, drop = FALSE] + diag(lambda, sum(free))
      trial <- tryCatch(solve(M, rhs), error = function(e) NULL)
      if (!is.null(trial) && all(sign(trial) == sign(beta[free])) &&
          all(abs(trial) <= upper)) {
        candidate <- beta
        candidate[free] <- trial
        if (violation(candidate) <= target) {
          beta <- candidate
          w <- drop(crossprod(A, beta))
          return(list(w = w, n_iter = it))
        }
      }
    }
    if (violation(beta) <= target) return(list(w = w, n_iter = it))
  }
  warning("LinearSVR did not converge; increase max_iter", call. = FALSE)
  list(w = w, n_iter = max_iter)
}
