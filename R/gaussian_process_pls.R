#' Gaussian process regression
#'
#' Gaussian process regression with the kernel
#' \eqn{c \exp(-||x - x'||^2 / (2\ell^2))} plus optional white noise, following
#' `sklearn.gaussian_process.GaussianProcessRegressor` with its default kernel,
#' `ConstantKernel(1) * RBF(1)`. By default `constant_value`, `length_scale`
#' (and `noise_level`, when it is positive) start from the values given and
#' are chosen by maximising the log marginal likelihood with L-BFGS-B within
#' scikit-learn's bounds of 1e-5 to 1e5. Set `optimizer = NULL` to keep them
#' fixed.
#'
#' @section Construction:
#' `GaussianProcessRegressor$new(length_scale = 1, constant_value = 1,
#' noise_level = 0, alpha = 1e-10, optimizer = "fmin_l_bfgs_b",
#' normalize_y = FALSE,
#' n_restarts_optimizer = 0, random_state = NULL)`
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$predict_std(X)`, `$score(X, y)`,
#' `$log_marginal_likelihood()`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `kernel_` (the fitted hyperparameters), `alpha_`, `L_`, `X_train_`,
#' `y_train_`, `log_marginal_likelihood_value_`, `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' x <- matrix(seq(0, 5, length.out = 12))
#' gp <- GaussianProcessRegressor$new()$fit(x, sin(x[, 1]))
#' gp$predict(matrix(c(1.1, 2.3)))
#' gp$predict_std(matrix(c(1.1, 2.3)))
GaussianProcessRegressor <- list(new = function(length_scale = 1,
                                                constant_value = 1,
                                                noise_level = 0, alpha = 1e-10,
                                                optimizer = "fmin_l_bfgs_b",
                                                normalize_y = FALSE,
                                                n_restarts_optimizer = 0,
                                                random_state = NULL) {
  new_estimator(
    "GaussianProcessRegressor", "regressor",
    list(length_scale = length_scale, constant_value = constant_value,
         noise_level = noise_level, alpha = alpha, optimizer = optimizer,
         normalize_y = normalize_y,
         n_restarts_optimizer = n_restarts_optimizer,
         random_state = random_state),
    fit = function(X, y, params) {
      check_positive(params$length_scale, "length_scale")
      check_positive(params$constant_value, "constant_value")
      check_positive(params$noise_level, "noise_level", zero = TRUE)
      mean_y <- if (params$normalize_y) mean(y) else 0
      sd_y <- if (params$normalize_y) {
        s <- sqrt(mean((y - mean(y))^2))
        if (s == 0) 1 else s
      } else 1
      yn <- (y - mean_y) / sd_y
      D2 <- pairwise_distances(X, X, "sqeuclidean")
      lml <- function(theta) gp_lml(D2, yn, exp(theta), params$alpha)$value
      theta <- log(c(params$constant_value, params$length_scale,
                     max(params$noise_level, 0)))
      free <- c(TRUE, TRUE, params$noise_level > 0)
      if (identical(params$optimizer, "fmin_l_bfgs_b")) {
        bounds <- log(c(1e-5, 1e5))
        target <- function(t) {
          full <- theta
          full[free] <- t
          v <- -lml(full)
          if (is.finite(v)) v else 1e100
        }
        starts <- list(theta[free])
        if (params$n_restarts_optimizer > 0) {
          extra <- with_seed(params$random_state, replicate(
            params$n_restarts_optimizer,
            stats::runif(sum(free), bounds[1], bounds[2]), simplify = FALSE))
          starts <- c(starts, extra)
        }
        best <- NULL
        for (s in starts) {
          opt <- stats::optim(s, target, method = "L-BFGS-B",
                              lower = bounds[1], upper = bounds[2])
          if (is.null(best) || opt$value < best$value) best <- opt
        }
        theta[free] <- best$par
      } else if (!is.null(params$optimizer)) {
        stop("optimizer must be NULL or \"fmin_l_bfgs_b\"", call. = FALSE)
      }
      fit <- gp_lml(D2, yn, exp(theta), params$alpha)
      hyper <- exp(theta)
      if (!free[3]) hyper[3] <- 0
      list(kernel_ = c(constant_value = hyper[1], length_scale = hyper[2],
                       noise_level = hyper[3]),
           alpha_ = fit$alpha, L_ = fit$L, X_train_ = X, y_train_ = y,
           y_mean_ = mean_y, y_sd_ = sd_y,
           log_marginal_likelihood_value_ = fit$value)
    },
    predict = function(self, X) {
      Ks <- gp_kernel(X, self$X_train_, self$kernel_)
      drop(Ks %*% self$alpha_) * self$y_sd_ + self$y_mean_
    },
    extra = function(obj, check) {
      obj$predict_std <- function(X) {
        X <- check(X)
        k <- obj$kernel_
        Ks <- gp_kernel(X, obj$X_train_, k)
        v <- backsolve(obj$L_, t(Ks), upper.tri = FALSE)
        var <- k[["constant_value"]] + k[["noise_level"]] - colSums(v^2)
        sqrt(pmax(var, 0)) * obj$y_sd_
      }
      obj$sample_y <- function(X, n_samples = 1, random_state = 0) {
        stopifnot(is_count(n_samples))
        X <- if (is.null(obj$L_)) features(X) else check(X)
        k <- obj$kernel_ %||% unlist(obj$params[c("constant_value",
                                                  "length_scale",
                                                  "noise_level")])
        cov <- gp_kernel(X, X, k) + diag(k[["noise_level"]], nrow(X))
        mean <- numeric(nrow(X))
        if (!is.null(obj$L_)) {
          v <- backsolve(obj$L_, t(gp_kernel(X, obj$X_train_, k)),
                         upper.tri = FALSE)
          cov <- (cov - crossprod(v)) * obj$y_sd_^2
          mean <- obj$predict(X)
        }
        e <- eigen(cov, symmetric = TRUE)
        z <- with_seed(random_state, matrix(stats::rnorm(nrow(X) * n_samples),
                                            nrow(X)))
        mean + e$vectors %*% (sqrt(pmax(e$values, 0)) * z)
      }
      obj$log_marginal_likelihood <- function() {
        obj$log_marginal_likelihood_value_
      }
    }
  )
})

gp_kernel <- function(A, B, k) {
  k[["constant_value"]] *
    exp(-pairwise_distances(A, B, "sqeuclidean") / (2 * k[["length_scale"]]^2))
}

gp_lml <- function(D2, y, hyper, alpha) {
  n <- length(y)
  K <- hyper[1] * exp(-D2 / (2 * hyper[2]^2)) +
    diag(alpha + if (length(hyper) > 2 && is.finite(hyper[3])) hyper[3] else 0,
         n)
  R <- tryCatch(chol(K), error = function(e) NULL)
  if (is.null(R)) return(list(value = -Inf))
  L <- t(R)
  a <- backsolve(R, forwardsolve(L, y))
  list(value = -0.5 * sum(y * a) - sum(log(diag(L))) - n / 2 * log(2 * pi),
       alpha = a, L = L)
}

#' Partial least squares regression
#'
#' PLS regression by the NIPALS algorithm of
#' `sklearn.cross_decomposition.PLSRegression`, including its sign convention
#' and its scaling of features and responses to unit variance.
#'
#' @section Construction:
#' `PLSRegression$new(n_components = 2, scale = TRUE, max_iter = 500,
#' tol = 1e-6)`
#'
#' @section Methods:
#' `$fit(X, y)` (`y` a vector or a matrix of responses), `$predict(X)`,
#' `$transform(X, Y = NULL)` (the X scores or, with `Y`, a list of `x_scores`
#' and `y_scores`), `$fit_transform(X, Y)` (that list), `$score(X, y)`,
#' `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `coef_` (responses by features), `intercept_`, `x_weights_`,
#' `y_weights_`, `x_loadings_`, `y_loadings_`, `x_scores_`, `y_scores_`,
#' `x_rotations_`, `y_rotations_`, `n_iter_`, `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' pls <- PLSRegression$new(n_components = 2)$fit(mtcars[-1], mtcars$mpg)
#' pls$score(mtcars[-1], mtcars$mpg)
PLSRegression <- list(new = function(n_components = 2, scale = TRUE,
                                     max_iter = 500, tol = 1e-6) {
  new_estimator(
    "PLSRegression", "regressor",
    list(n_components = n_components, scale = scale, max_iter = max_iter,
         tol = tol),
    fit = function(X, y, params) {
      Y <- as.matrix(y)
      k <- params$n_components
      stopifnot(is_count(k), k <= ncol(X), is_flag(params$scale))
      sd1 <- function(M) {
        s <- apply(M, 2, stats::sd)
        s[s == 0] <- 1
        s
      }
      x_mean <- colMeans(X)
      y_mean <- colMeans(Y)
      x_std <- if (params$scale) sd1(X) else rep(1, ncol(X))
      y_std <- if (params$scale) sd1(Y) else rep(1, ncol(Y))
      Xk <- sweep(sweep(X, 2, x_mean), 2, x_std, "/")
      Yk <- sweep(sweep(Y, 2, y_mean), 2, y_std, "/")
      eps <- .Machine$double.eps
      W <- P <- matrix(0, ncol(X), k)
      Cw <- Q <- matrix(0, ncol(Y), k)
      Tx <- U <- matrix(0, nrow(X), k)
      iters <- integer(k)
      for (comp in seq_len(k)) {
        nonzero <- which(colSums(abs(Yk) > 10 * eps) > 0)
        if (!length(nonzero)) break
        y_score <- Yk[, nonzero[1]]
        old <- 100
        for (it in seq_len(params$max_iter)) {
          w <- drop(crossprod(Xk, y_score)) / sum(y_score^2)
          w <- w / (sqrt(sum(w^2)) + eps)
          x_score <- drop(Xk %*% w)
          cw <- drop(crossprod(Yk, x_score)) / sum(x_score^2)
          y_score <- drop(Yk %*% cw) / (sum(cw^2) + eps)
          diff <- w - old
          if (sum(diff^2) < params$tol || ncol(Y) == 1) break
          old <- w
        }
        iters[comp] <- it
        big <- which.max(abs(w))
        flip <- sign(w[big])
        w <- w * flip
        cw <- cw * flip
        x_score <- drop(Xk %*% w)
        y_score <- drop(Yk %*% cw) / sum(cw^2)
        p_load <- drop(crossprod(Xk, x_score)) / sum(x_score^2)
        Xk <- Xk - outer(x_score, p_load)
        q_load <- drop(crossprod(Yk, x_score)) / sum(x_score^2)
        Yk <- Yk - outer(x_score, q_load)
        W[, comp] <- w
        Cw[, comp] <- cw
        P[, comp] <- p_load
        Q[, comp] <- q_load
        Tx[, comp] <- x_score
        U[, comp] <- y_score
      }
      rot <- W %*% solve(crossprod(P, W))
      coef <- t(sweep(rot %*% t(Q), 2, y_std, "*")) /
        matrix(x_std, ncol(Y), ncol(X), byrow = TRUE)
      colnames(coef) <- colnames(X)
      list(coef_ = coef, intercept_ = unname(y_mean), x_weights_ = W,
           y_weights_ = Cw, x_loadings_ = P, y_loadings_ = Q, x_scores_ = Tx,
           y_scores_ = U, x_rotations_ = rot,
           y_rotations_ = Cw %*% pseudo_inverse(crossprod(Q, Cw)),
           x_mean_ = x_mean, x_std_ = x_std, y_mean_ = y_mean, y_std_ = y_std,
           n_iter_ = iters, multi_ = is.matrix(y))
    },
    predict = function(self, X) {
      out <- sweep(sweep(X, 2, self$x_mean_) %*% t(self$coef_), 2,
                   self$intercept_, "+")
      if (self$multi_) out else drop(out)
    },
    extra = function(obj, check) {
      scores <- function(M, mean, sd, rotations) {
        sweep(sweep(M, 2, mean), 2, sd, "/") %*% rotations
      }
      obj$transform <- function(X, Y = NULL) {
        xs <- scores(check(X), obj$x_mean_, obj$x_std_, obj$x_rotations_)
        if (is.null(Y)) return(xs)
        Y <- as.matrix(Y)
        if (!is.numeric(Y) || nrow(Y) != nrow(xs) ||
            ncol(Y) != length(obj$y_std_)) {
          stop("Y must be numeric, with one row per row of X and ",
               length(obj$y_std_), " columns", call. = FALSE)
        }
        list(x_scores = xs,
             y_scores = scores(Y, obj$intercept_, obj$y_std_,
                               obj$y_rotations_))
      }
      obj$fit_transform <- function(X, Y) obj$fit(X, Y)$transform(X, Y)
      pls_inverse_method(obj)
    },
    targets = "multi"
  )
})

# Moore-Penrose inverse with scipy.linalg.pinv()'s default cut-off
pseudo_inverse <- function(A) {
  s <- svd(A)
  keep <- s$d > max(dim(A)) * .Machine$double.eps * s$d[1]
  s$v[, keep, drop = FALSE] %*% (t(s$u[, keep, drop = FALSE]) / s$d[keep])
}

#' Isotonic regression
#'
#' A monotone step function fitted by pool adjacent violators, following
#' `sklearn.isotonic.IsotonicRegression`. Rows with the same `x` are averaged
#' first. Predictions interpolate linearly between the fitted points.
#'
#' @section Construction:
#' `IsotonicRegression$new(y_min = NULL, y_max = NULL, increasing = TRUE,
#' out_of_bounds = "nan")`
#'
#' * `increasing`: `TRUE`, `FALSE` or `"auto"` (the sign of the Spearman
#'   correlation).
#' * `out_of_bounds`: `"nan"`, `"clip"` or `"raise"` for `x` outside the
#'   training range.
#'
#' @section Methods:
#' `$fit(X, y)` (`X` a vector or one-column matrix), `$predict(X)`,
#' `$transform(X)` (the same values), `$fit_transform(X, y)`, `$score(X, y)`,
#' `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `X_thresholds_`, `y_thresholds_`, `X_min_`, `X_max_`, `increasing_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' iso <- IsotonicRegression$new()$fit(1:8, c(1, 3, 2, 4, 3, 5, 7, 6))
#' iso$predict(c(2.5, 7.5))
IsotonicRegression <- list(new = function(y_min = NULL, y_max = NULL,
                                          increasing = TRUE,
                                          out_of_bounds = "nan") {
  new_estimator(
    "IsotonicRegression", "regressor",
    list(y_min = y_min, y_max = y_max, increasing = increasing,
         out_of_bounds = out_of_bounds),
    input = function(X) {
      X <- features(if (is.null(dim(X))) matrix(X, ncol = 1) else X)
      if (ncol(X) != 1) stop("IsotonicRegression takes one feature",
                             call. = FALSE)
      X
    },
    fit = function(X, y, params) {
      stopifnot(params$out_of_bounds %in% c("nan", "clip", "raise"))
      x <- X[, 1]
      inc <- params$increasing
      if (identical(inc, "auto")) {
        inc <- stats::cor(x, y, method = "spearman") >= 0
      }
      o <- order(x, y)
      x <- x[o]
      y <- y[o]
      ux <- unique(x)
      g <- match(x, ux)
      wy <- as.vector(tapply(y, g, mean))
      w <- as.vector(tabulate(g))
      fitted <- pava(if (inc) wy else -wy, w)
      if (!inc) fitted <- -fitted
      lo <- if (is.null(params$y_min)) -Inf else params$y_min
      hi <- if (is.null(params$y_max)) Inf else params$y_max
      fitted <- pmin(pmax(fitted, lo), hi)
      keep <- c(TRUE, diff(fitted) != 0) | c(diff(fitted) != 0, TRUE)
      list(X_thresholds_ = ux[keep], y_thresholds_ = fitted[keep],
           X_min_ = min(ux), X_max_ = max(ux), increasing_ = inc)
    },
    predict = function(self, X) {
      x <- X[, 1]
      out <- self$params$out_of_bounds
      outside <- x < self$X_min_ | x > self$X_max_
      if (out == "raise" && any(outside)) {
        stop("X has values outside the training range", call. = FALSE)
      }
      if (length(self$X_thresholds_) == 1) {
        pred <- rep(self$y_thresholds_, length(x))
      } else {
        pred <- stats::approx(self$X_thresholds_, self$y_thresholds_,
                              xout = x, rule = 2, ties = "ordered")$y
      }
      if (out == "nan") pred[outside] <- NaN
      pred
    },
    extra = function(obj, check) {
      obj$transform <- function(X) obj$predict(X)
      add_fit_transform(obj)
    }
  )
})

# Weighted pool adjacent violators for an increasing fit
pava <- function(y, w) {
  n <- length(y)
  value <- numeric(n)
  weight <- numeric(n)
  size <- integer(n)
  top <- 0
  for (i in seq_len(n)) {
    top <- top + 1
    value[top] <- y[i]
    weight[top] <- w[i]
    size[top] <- 1L
    while (top > 1 && value[top - 1] > value[top]) {
      total <- weight[top - 1] + weight[top]
      value[top - 1] <- (value[top - 1] * weight[top - 1] +
                           value[top] * weight[top]) / total
      weight[top - 1] <- total
      size[top - 1] <- size[top - 1] + size[top]
      top <- top - 1
    }
  }
  rep(value[seq_len(top)], size[seq_len(top)])
}
