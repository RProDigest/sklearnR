#' Gaussian process classification
#'
#' Gaussian process classification by the Laplace approximation, following
#' `sklearn.gaussian_process.GaussianProcessClassifier` with the kernel
#' `1.0 * RBF(1.0)`, that is \eqn{c \exp(-||x - x'||^2 / (2\ell^2))} with
#' scikit-learn's bounds of 1e-5 to 1e5 on `constant_value` (\eqn{c}) and
#' `length_scale` (\eqn{\ell}). Two classes are fitted as in Rasmussen and
#' Williams (2006), Algorithms 3.1, 3.2 and 5.1, with the logistic link.
#' More classes are fitted one versus rest (each binary model has its own
#' kernel) or one versus one.
#'
#' The kernel hyperparameters start from the values given and maximise the
#' log marginal likelihood with L-BFGS-B, using its analytic gradient and
#' scipy's default settings (10 corrections, `ftol` 2.2e-9, `gtol` 1e-5).
#' `optimizer = NULL` keeps them fixed, which is what scikit-learn does with
#' its own default `kernel = None`. `optimizer` may also be a function
#' `function(obj_func, initial_theta, bounds)` returning
#' `list(theta = , value = )`, as in scikit-learn: `obj_func(theta,
#' eval_gradient = TRUE)` gives `list(value = , gradient = )` of the negative
#' log marginal likelihood at the log hyperparameters `theta`, and `bounds`
#' is a two-column matrix of their log bounds.
#'
#' Probabilities use scikit-learn's approximation of the expected logistic
#' function by a weighted sum of five error functions. With
#' `n_restarts_optimizer > 0`, further starts are drawn as scikit-learn draws
#' them (the exponential of a uniform draw within the log bounds, clipped to
#' the bounds). A whole-number `random_state` reproduces NumPy's
#' `RandomState` draws; `NULL` uses R's generator.
#'
#' Not supported: other kernels (only an isotropic or per-feature
#' `length_scale`), `warm_start`, `copy_X_train` and `n_jobs`.
#'
#' @section Construction:
#' `GaussianProcessClassifier$new(length_scale = 1, constant_value = 1,
#' optimizer = "fmin_l_bfgs_b", n_restarts_optimizer = 0,
#' max_iter_predict = 100, random_state = NULL,
#' multi_class = "one_vs_rest")`
#'
#' * `length_scale`: one positive number, or one per feature.
#' * `multi_class`: `"one_vs_rest"` or `"one_vs_one"` (no probabilities).
#' * `max_iter_predict`: Newton steps for the posterior mode.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$predict_proba(X)`, `$score(X, y)`,
#' `$log_marginal_likelihood(theta = NULL)` (`theta` the log
#' hyperparameters, shared by every binary model or given for each in turn),
#' `$latent_mean_and_variance(X)` (two classes only), `$set_params(...)`
#' and `$clone()`.
#'
#' @section Fitted attributes:
#' `kernel_` (the fitted hyperparameters: a named vector for two classes,
#' otherwise a matrix with one row per binary model),
#' `log_marginal_likelihood_value_` (the mean over binary models for more
#' than two classes), `estimators_` (the binary models), `classes_`,
#' `n_classes_`, `n_features_in_` and `feature_names_in_`.
#'
#' @references Rasmussen, C. E. and Williams, C. K. I. (2006). *Gaussian
#'   Processes for Machine Learning*. MIT Press.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' x <- as.matrix(iris[51:150, 3:4])
#' y <- droplevels(iris$Species[51:150])
#' gpc <- GaussianProcessClassifier$new()$fit(x, y)
#' gpc$kernel_
#' head(gpc$predict_proba(x), 3)
GaussianProcessClassifier <- list(new = function(length_scale = 1,
                                                 constant_value = 1,
                                                 optimizer = "fmin_l_bfgs_b",
                                                 n_restarts_optimizer = 0,
                                                 max_iter_predict = 100,
                                                 random_state = NULL,
                                                 multi_class = "one_vs_rest") {
  new_estimator(
    "GaussianProcessClassifier", "classifier",
    list(length_scale = length_scale, constant_value = constant_value,
         optimizer = optimizer, n_restarts_optimizer = n_restarts_optimizer,
         max_iter_predict = max_iter_predict, random_state = random_state,
         multi_class = multi_class),
    fit = function(X, y, params) {
      mp_gpc_check(params, ncol(X))
      k <- nlevels(y)
      code <- as.integer(y)
      pairs <- NULL
      if (k == 2) {
        models <- list(mp_gpc_binary(X, code - 1, params))
      } else if (params$multi_class == "one_vs_rest") {
        models <- lapply(seq_len(k), function(j) {
          mp_gpc_binary(X, as.numeric(code == j), params)
        })
      } else {
        pairs <- utils::combn(k, 2)
        models <- lapply(seq_len(ncol(pairs)), function(c) {
          keep <- code %in% pairs[, c]
          mp_gpc_binary(X[keep, , drop = FALSE],
                        as.numeric(code[keep] == pairs[2, c]), params)
        })
      }
      hyper <- t(vapply(models, function(m) m$hyper,
                        numeric(length(models[[1]]$hyper))))
      colnames(hyper) <- mp_gpc_names(length(models[[1]]$hyper) - 1)
      list(estimators_ = models, pairs_ = pairs, n_classes_ = k,
           kernel_ = if (k == 2) hyper[1, ] else hyper,
           log_marginal_likelihood_value_ =
             mean(vapply(models, function(m) m$lml, 0)))
    },
    predict_proba = function(self, X) {
      force(X)
      if (self$n_classes_ > 2 && self$params$multi_class == "one_vs_one") {
        stop("multi_class = \"one_vs_one\" gives no probabilities; use ",
             "\"one_vs_rest\"", call. = FALSE)
      }
      P <- vapply(self$estimators_, function(m) mp_gpc_proba(m, X),
                  numeric(nrow(X)))
      P <- matrix(P, nrow(X))
      if (ncol(P) == 1) return(cbind(1 - P[, 1], P[, 1]))
      total <- rowSums(P)
      P[total != 0, ] <- P[total != 0, , drop = FALSE] / total[total != 0]
      P
    },
    predict = function(self, X) {
      force(X)
      models <- self$estimators_
      if (self$n_classes_ == 2) {
        return(as.integer(mp_gpc_latent(models[[1]], X)$mean > 0) + 1L)
      }
      if (self$params$multi_class == "one_vs_rest") {
        P <- matrix(vapply(models, function(m) mp_gpc_proba(m, X),
                           numeric(nrow(X))), nrow(X))
        return(max.col(P, ties.method = "first"))
      }
      k <- self$n_classes_
      votes <- conf <- matrix(0, nrow(X), k)
      for (c in seq_along(models)) {
        i <- self$pairs_[1, c]
        j <- self$pairs_[2, c]
        s <- mp_gpc_proba(models[[c]], X)
        pred <- mp_gpc_latent(models[[c]], X)$mean > 0
        conf[, i] <- conf[, i] - s
        conf[, j] <- conf[, j] + s
        votes[, i] <- votes[, i] + !pred
        votes[, j] <- votes[, j] + pred
      }
      max.col(votes + conf / (3 * (abs(conf) + 1)), ties.method = "first")
    },
    extra = function(obj, check) {
      obj$latent_mean_and_variance <- function(X) {
        X <- check(X)
        if (obj$n_classes_ > 2) {
          stop("The latent mean and variance are only available for two ",
               "classes", call. = FALSE)
        }
        out <- mp_gpc_latent(obj$estimators_[[1]], X)
        list(latent_mean = out$mean, latent_var = out$var)
      }
      obj$log_marginal_likelihood <- function(theta = NULL) {
        if (is.null(obj$n_features_in_)) stop("Call fit first", call. = FALSE)
        if (is.null(theta)) return(obj$log_marginal_likelihood_value_)
        models <- obj$estimators_
        d <- length(models[[1]]$hyper)
        if (!is.numeric(theta) ||
            !length(theta) %in% c(d, d * length(models))) {
          stop("theta must hold ", d, " log hyperparameters",
               if (length(models) > 1) {
                 paste0(" (or ", d * length(models), ", ", d, " per model)")
               }, call. = FALSE)
        }
        mean(vapply(seq_along(models), function(i) {
          t <- if (length(theta) == d) theta else
            theta[(i - 1) * d + seq_len(d)]
          m <- models[[i]]
          mp_gpc_objective(m$X, m$y, obj$params$max_iter_predict, FALSE)(t)$lml
        }, 0))
      }
    }
  )
})

mp_gpc_names <- function(n_scales) {
  c("constant_value",
    if (n_scales == 1) "length_scale" else
      paste0("length_scale", seq_len(n_scales)))
}

mp_gpc_check <- function(params, p) {
  check_positive(params$constant_value, "constant_value")
  l <- params$length_scale
  if (!is.numeric(l) || !length(l) %in% c(1, p) || any(!is.finite(l)) ||
      any(l <= 0)) {
    stop("length_scale must be one positive number or one per feature",
         call. = FALSE)
  }
  opt <- params$optimizer
  if (!is.null(opt) && !is.function(opt) && !identical(opt, "fmin_l_bfgs_b")) {
    stop("optimizer must be NULL, \"fmin_l_bfgs_b\" or a function",
         call. = FALSE)
  }
  n <- params$n_restarts_optimizer
  if (!is.numeric(n) || length(n) != 1 || !is.finite(n) || n < 0 ||
      n != floor(n)) {
    stop("n_restarts_optimizer must be a whole number of at least 0",
         call. = FALSE)
  }
  if (!is_count(params$max_iter_predict)) {
    stop("max_iter_predict must be a whole number of at least 1",
         call. = FALSE)
  }
  if (!identical(params$multi_class, "one_vs_rest") &&
      !identical(params$multi_class, "one_vs_one")) {
    stop("multi_class must be \"one_vs_rest\" or \"one_vs_one\"",
         call. = FALSE)
  }
  if (!is.null(params$random_state)) numpy_state(params$random_state)
  invisible(TRUE)
}

# Squared differences per feature, computed directly as scipy's cdist does
mp_gpc_kernel <- function(A, B, hyper, gradient = FALSE) {
  scales <- hyper[-1]
  if (length(scales) == 1) scales <- rep(scales, ncol(A))
  parts <- lapply(seq_len(ncol(A)), function(d) {
    outer(A[, d] / scales[d], B[, d] / scales[d], "-")^2
  })
  K <- hyper[1] * exp(-0.5 * Reduce(`+`, parts))
  if (!gradient) return(K)
  grads <- if (length(hyper) == 2) {
    list(K * Reduce(`+`, parts))
  } else {
    lapply(parts, function(D) K * D)
  }
  list(K = K, gradient = c(list(K), grads))
}

# Newton's method for the posterior mode (Algorithm 3.1). As in scikit-learn
# the returned likelihood is that of the last step that improved it, the
# temporaries those of the final step.
mp_gpc_mode <- function(K, y, max_iter) {
  n <- length(y)
  f <- numeric(n)
  lml <- -Inf
  for (it in seq_len(max_iter)) {
    prob <- stats::plogis(f)
    W <- prob * (1 - prob)
    Wsr <- sqrt(W)
    WsrK <- Wsr * K
    B <- WsrK * rep(Wsr, each = n)
    diag(B) <- diag(B) + 1
    R <- chol(B)
    b <- W * f + (y - prob)
    a <- b - Wsr * backsolve(R, backsolve(R, drop(WsrK %*% b),
                                          transpose = TRUE))
    f <- drop(K %*% a)
    z <- -(2 * y - 1) * f
    value <- -0.5 * sum(a * f) - sum(pmax(z, 0) + log1p(exp(-abs(z)))) -
      sum(log(diag(R)))
    if (value - lml < 1e-10) break
    lml <- value
  }
  list(lml = lml, prob = prob, Wsr = Wsr, R = R, a = a)
}

# Log marginal likelihood and its gradient (Algorithm 5.1) at log
# hyperparameters theta
mp_gpc_objective <- function(X, y, max_iter, gradient = TRUE) {
  function(theta) {
    kern <- mp_gpc_kernel(X, X, exp(theta), gradient)
    K <- if (gradient) kern$K else kern
    mode <- mp_gpc_mode(K, y, max_iter)
    if (!gradient) return(list(lml = mode$lml))
    n <- length(y)
    prob <- mode$prob
    Wsr <- mode$Wsr
    Rm <- Wsr * chol2inv(mode$R) * rep(Wsr, each = n)
    Cm <- backsolve(mode$R, Wsr * K, transpose = TRUE)
    s2 <- -0.5 * (diag(K) - colSums(Cm^2)) *
      (prob * (1 - prob) * (1 - 2 * prob))
    a <- mode$a
    grad <- vapply(kern$gradient, function(Cj) {
      s1 <- 0.5 * sum(a * drop(Cj %*% a)) - 0.5 * sum(Rm * Cj)
      bj <- drop(Cj %*% (y - prob))
      s3 <- bj - drop(K %*% drop(Rm %*% bj))
      s1 + sum(s2 * s3)
    }, 0)
    list(lml = mode$lml, gradient = grad)
  }
}

mp_gpc_binary <- function(X, y, params) {
  hyper <- c(params$constant_value, params$length_scale)
  theta <- log(hyper)
  objective <- mp_gpc_objective(X, y, params$max_iter_predict)
  opt <- params$optimizer
  if (!is.null(opt)) {
    bounds <- matrix(log(c(1e-5, 1e5)), length(theta), 2, byrow = TRUE)
    obj_func <- function(theta, eval_gradient = TRUE) {
      out <- objective(theta)
      if (eval_gradient) list(value = -out$lml, gradient = -out$gradient) else
        -out$lml
    }
    run <- if (is.function(opt)) opt else mp_lbfgsb
    starts <- list(theta)
    if (params$n_restarts_optimizer > 0) {
      draw <- mp_uniform_stream(params$random_state)
      for (r in seq_len(params$n_restarts_optimizer)) {
        u <- bounds[, 1] + (bounds[, 2] - bounds[, 1]) * draw(length(theta))
        starts <- c(starts, list(exp(u)))
      }
    }
    optima <- lapply(starts, function(s) {
      res <- run(obj_func, s, bounds)
      if (!is.list(res) || !is.numeric(res$theta) ||
          length(res$theta) != length(theta) || !is.numeric(res$value) ||
          length(res$value) != 1) {
        stop("optimizer must return list(theta = , value = )", call. = FALSE)
      }
      res
    })
    values <- vapply(optima, function(o) o$value, 0)
    best <- which.min(values)
    theta <- optima[[best]]$theta
    lml <- -values[best]
    mp_gpc_bounds_warning(theta, bounds)
  } else {
    lml <- mp_gpc_objective(X, y, params$max_iter_predict, FALSE)(theta)$lml
  }
  hyper <- exp(theta)
  mode <- mp_gpc_mode(mp_gpc_kernel(X, X, hyper), y, params$max_iter_predict)
  list(hyper = stats::setNames(hyper, mp_gpc_names(length(hyper) - 1)),
       lml = lml, X = X, y = y, prob = mode$prob, Wsr = mode$Wsr, R = mode$R)
}

# L-BFGS-B with scipy's default settings, on a function giving value and
# gradient together
mp_lbfgsb <- function(obj_func, initial_theta, bounds) {
  last <- NULL
  at <- function(theta) {
    if (is.null(last) || !identical(last$theta, theta)) {
      last <<- c(list(theta = theta), obj_func(theta, TRUE))
    }
    last
  }
  start <- pmin(pmax(initial_theta, bounds[, 1]), bounds[, 2])
  res <- stats::optim(start, function(t) at(t)$value,
                      function(t) at(t)$gradient, method = "L-BFGS-B",
                      lower = bounds[, 1], upper = bounds[, 2],
                      control = list(lmm = 10, factr = 1e7, pgtol = 1e-5,
                                     maxit = 15000))
  if (res$convergence != 0) {
    warning("L-BFGS-B did not converge: ", res$message, call. = FALSE)
  }
  list(theta = res$par, value = res$value)
}

mp_gpc_bounds_warning <- function(theta, bounds) {
  near_low <- theta - bounds[, 1] <= 1e-5 * abs(bounds[, 1])
  near_high <- bounds[, 2] - theta <= 1e-5 * abs(bounds[, 2])
  if (any(near_low | near_high)) {
    warning("A fitted kernel hyperparameter is at its bound (1e-5 or 1e5); ",
            "the fit may be poor", call. = FALSE)
  }
}

# Latent mean and variance (Algorithm 3.2, lines 4 to 6)
mp_gpc_latent <- function(m, X) {
  Ks <- mp_gpc_kernel(m$X, X, m$hyper)
  v <- backsolve(m$R, m$Wsr * Ks, transpose = TRUE)
  list(mean = drop(crossprod(Ks, m$y - m$prob)),
       var = m$hyper[[1]] - colSums(v^2))
}

mp_erf <- function(x) sign(x) * stats::pchisq(2 * x^2, 1)

# Expected logistic function under the latent Gaussian, by scikit-learn's
# five error function approximation
mp_gpc_proba <- function(m, X) {
  lambdas <- c(0.41, 0.4, 0.37, 0.44, 0.39)
  coefs <- c(-1854.8214151, 3516.89893646, 221.29346712, 128.12323805,
             -2010.49422654)
  lat <- mp_gpc_latent(m, X)
  alpha <- 1 / (2 * lat$var)
  integrals <- vapply(seq_along(lambdas), function(i) {
    sqrt(pi / alpha) * mp_erf(lambdas[i] * lat$mean *
                                sqrt(alpha / (alpha + lambdas[i]^2))) /
      (2 * sqrt(lat$var * 2 * pi))
  }, numeric(length(alpha)))
  integrals <- matrix(integrals, length(alpha))
  drop(integrals %*% coefs) + 0.5 * sum(coefs)
}

# NumPy's RandomState(seed).random_sample() stream, or R's runif() without
# a seed. Successive calls continue the stream.
mp_uniform_stream <- function(seed) {
  if (is.null(seed)) return(function(n) stats::runif(n))
  state <- numpy_state(seed)
  function(n) {
    old <- get_seed()
    on.exit(restore_seed(old))
    assign(".Random.seed", state, envir = globalenv())
    u <- floor(stats::runif(2 * n) * 2^32)
    state <<- get_seed()
    a <- u[c(TRUE, FALSE)] %/% 32
    b <- u[c(FALSE, TRUE)] %/% 64
    (a * 67108864 + b) / 9007199254740992
  }
}
