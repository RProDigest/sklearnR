# Non-negative matrix factorisation (NMF, MiniBatchNMF) and latent Dirichlet
# allocation.

dc_float32_eps <- 2^-23

dc_check_nonnegative <- function(X, whom) {
  if (any(X < 0)) stop("Negative values in data passed to ", whom, call. = FALSE)
}

dc_beta_value <- function(beta_loss) {
  if (is.character(beta_loss)) {
    dc_choice(beta_loss, "beta_loss",
              c("frobenius", "kullback-leibler", "itakura-saito"))
    return(c(frobenius = 2, `kullback-leibler` = 1, `itakura-saito` = 0)[[beta_loss]])
  }
  if (!is.numeric(beta_loss) || length(beta_loss) != 1 || !is.finite(beta_loss)) {
    stop("beta_loss must be \"frobenius\", \"kullback-leibler\", ",
         "\"itakura-saito\" or a number", call. = FALSE)
  }
  beta_loss
}

# scikit-learn's _beta_divergence for dense data
dc_beta_divergence <- function(X, W, H, beta, square_root = FALSE) {
  WH <- W %*% H
  if (beta == 2) {
    res <- sum((X - WH)^2) / 2
    return(if (square_root) sqrt(res * 2) else res)
  }
  keep <- X > dc_float32_eps
  x <- X[keep]
  wh <- WH[keep]
  wh[wh < dc_float32_eps] <- dc_float32_eps
  if (beta == 1) {
    res <- sum(x * log(x / wh)) + sum(colSums(W) * rowSums(H)) - sum(x)
  } else if (beta == 0) {
    res <- sum(x / wh) - length(X) - sum(log(x / wh))
  } else {
    res <- (sum(x^beta) - beta * sum(x * wh^(beta - 1)) +
              sum(WH^beta) * (beta - 1)) / (beta * (beta - 1))
  }
  if (square_root) sqrt(2 * max(res, 0)) else res
}

# Starting W and H (scikit-learn's _initialize_nmf)
dc_nmf_init <- function(X, k, init, stream, eps = 1e-6) {
  n <- nrow(X)
  p <- ncol(X)
  if (!is.null(init) && init != "random" && k > min(n, p)) {
    stop("init = \"", init, "\" needs n_components <= min(n_samples, ",
         "n_features)", call. = FALSE)
  }
  if (is.null(init)) init <- if (k <= min(n, p)) "nndsvda" else "random"
  if (init == "random") {
    avg <- sqrt(mean(X) / k)
    H <- dc_draw(stream, avg * abs(matrix(stats::rnorm(k * p), k, p, byrow = TRUE)))
    W <- dc_draw(stream, avg * abs(matrix(stats::rnorm(n * k), n, k, byrow = TRUE)))
    return(list(W = W, H = H))
  }
  s <- dc_randomized_svd(X, k, stream = stream)
  U <- s$U
  V <- s$Vt
  W <- matrix(0, n, k)
  H <- matrix(0, k, p)
  W[, 1] <- sqrt(s$d[1]) * abs(U[, 1])
  H[1, ] <- sqrt(s$d[1]) * abs(V[1, ])
  norm2 <- function(v) sqrt(sum(v^2))
  for (j in seq_len(k)[-1]) {
    x <- U[, j]
    y <- V[j, ]
    xp <- pmax(x, 0)
    yp <- pmax(y, 0)
    xn <- abs(pmin(x, 0))
    yn <- abs(pmin(y, 0))
    mp <- norm2(xp) * norm2(yp)
    mn <- norm2(xn) * norm2(yn)
    if (mp > mn) {
      u <- xp / norm2(xp)
      v <- yp / norm2(yp)
      sigma <- mp
    } else {
      u <- xn / norm2(xn)
      v <- yn / norm2(yn)
      sigma <- mn
    }
    lbd <- sqrt(s$d[j] * sigma)
    W[, j] <- lbd * u
    H[j, ] <- lbd * v
  }
  W[W < eps] <- 0
  H[H < eps] <- 0
  if (init == "nndsvda") {
    W[W == 0] <- mean(X)
    H[H == 0] <- mean(X)
  } else if (init == "nndsvdar") {
    avg <- mean(X)
    W[W == 0] <- dc_draw(stream, abs(avg * stats::rnorm(sum(W == 0)) / 100))
    H[H == 0] <- dc_draw(stream, abs(avg * stats::rnorm(sum(H == 0)) / 100))
  }
  list(W = W, H = H)
}

dc_nmf_regularization <- function(X, params) {
  alpha_W <- params$alpha_W
  alpha_H <- if (identical(params$alpha_H, "same")) alpha_W else params$alpha_H
  l1 <- params$l1_ratio
  list(l1_W = ncol(X) * alpha_W * l1, l1_H = nrow(X) * alpha_H * l1,
       l2_W = ncol(X) * alpha_W * (1 - l1), l2_H = nrow(X) * alpha_H * (1 - l1))
}

# One coordinate descent sweep over the columns of W (scikit-learn's
# _update_cdnmf_fast); rows are independent, so each column is updated for all
# rows at once.
dc_nmf_cd_sweep <- function(X, W, Ht, l1, l2, order) {
  HHt <- crossprod(Ht)
  XHt <- X %*% Ht
  if (l2 != 0) diag(HHt) <- diag(HHt) + l2
  if (l1 != 0) XHt <- XHt - l1
  violation <- 0
  for (t in order) {
    grad <- -XHt[, t] + drop(W %*% HHt[t, ])
    pg <- ifelse(W[, t] == 0, pmin(0, grad), grad)
    violation <- violation + sum(abs(pg))
    hess <- HHt[t, t]
    if (hess != 0) W[, t] <- pmax(W[, t] - grad / hess, 0)
  }
  list(W = W, violation = violation)
}

dc_nmf_cd <- function(X, W, H, tol, max_iter, reg, update_H, shuffle, stream) {
  Ht <- t(H)
  k <- ncol(W)
  order <- function() if (shuffle) dc_draw(stream, sample.int(k)) else seq_len(k)
  for (n_iter in seq_len(max_iter)) {
    a <- dc_nmf_cd_sweep(X, W, Ht, reg$l1_W, reg$l2_W, order())
    W <- a$W
    violation <- a$violation
    if (update_H) {
      b <- dc_nmf_cd_sweep(t(X), Ht, W, reg$l1_H, reg$l2_H, order())
      Ht <- b$W
      violation <- violation + b$violation
    }
    if (n_iter == 1) violation_init <- violation
    if (violation_init == 0) break
    if (violation / violation_init <= tol) break
  }
  list(W = W, H = t(Ht), n_iter = n_iter)
}

dc_nmf_gamma <- function(beta) {
  if (beta < 1) 1 / (2 - beta) else if (beta > 2) 1 / (beta - 1) else 1
}

# X / WH-like ratio used by both multiplicative updates
dc_nmf_ratio <- function(X, WH, beta) {
  safe <- WH
  if (beta < 2) safe[safe < dc_float32_eps] <- dc_float32_eps
  if (beta == 1) X / safe else if (beta == 0) X * safe^-2 else safe^(beta - 2) * X
}

dc_nmf_mu_W <- function(X, W, H, beta, l1, l2, gamma) {
  if (beta == 2) {
    num <- X %*% t(H)
    den <- W %*% tcrossprod(H)
  } else {
    WH <- W %*% H
    num <- dc_nmf_ratio(X, WH, beta) %*% t(H)
    if (beta == 1) {
      den <- matrix(rowSums(H), nrow(W), ncol(W), byrow = TRUE)
    } else {
      if (beta < 1) WH[WH < dc_float32_eps] <- dc_float32_eps
      den <- WH^(beta - 1) %*% t(H)
    }
  }
  if (l1 > 0) den <- den + l1
  if (l2 > 0) den <- den + l2 * W
  den[den == 0] <- dc_float32_eps
  delta <- num / den
  if (gamma != 1) delta <- delta^gamma
  W * delta
}

dc_nmf_mu_H <- function(X, W, H, beta, l1, l2, gamma, A = NULL, B = NULL,
                        rho = NULL) {
  if (beta == 2) {
    num <- crossprod(W, X)
    den <- crossprod(W) %*% H
  } else {
    WH <- W %*% H
    num <- crossprod(W, dc_nmf_ratio(X, WH, beta))
    if (beta == 1) {
      w_sum <- colSums(W)
      w_sum[w_sum == 0] <- 1
      den <- matrix(w_sum, nrow(H), ncol(H))
    } else {
      if (beta < 1) WH[WH < dc_float32_eps] <- dc_float32_eps
      den <- crossprod(W, WH^(beta - 1))
    }
  }
  if (l1 > 0) den <- den + l1
  if (l2 > 0) den <- den + l2 * H
  den[den == 0] <- dc_float32_eps
  if (!is.null(A)) {
    if (gamma != 1) H <- H^(1 / gamma)
    A <- rho * A + num * H
    B <- rho * B + den
    H <- A / B
    if (gamma != 1) H <- H^gamma
    return(list(H = H, A = A, B = B))
  }
  delta <- num / den
  if (gamma != 1) delta <- delta^gamma
  list(H = H * delta)
}

dc_nmf_mu <- function(X, W, H, beta, max_iter, tol, reg, update_H) {
  gamma <- dc_nmf_gamma(beta)
  eps64 <- .Machine$double.eps
  error_at_init <- dc_beta_divergence(X, W, H, beta, square_root = TRUE)
  previous <- error_at_init
  for (n_iter in seq_len(max_iter)) {
    W <- dc_nmf_mu_W(X, W, H, beta, reg$l1_W, reg$l2_W, gamma)
    if (beta < 1) W[W < eps64] <- 0
    if (update_H) {
      H <- dc_nmf_mu_H(X, W, H, beta, reg$l1_H, reg$l2_H, gamma)$H
      if (beta <= 1) H[H < eps64] <- 0
    }
    if (tol > 0 && n_iter %% 10 == 0) {
      error <- dc_beta_divergence(X, W, H, beta, square_root = TRUE)
      if ((previous - error) / error_at_init < tol) break
      previous <- error
    }
  }
  list(W = W, H = H, n_iter = n_iter)
}

dc_nmf_check <- function(params, minibatch = FALSE) {
  k <- params$n_components
  if (!is.null(k) && !identical(k, "auto")) dc_whole(k, "n_components")
  if (!is.null(params$init)) {
    dc_choice(params$init, "init",
              c("random", "nndsvd", "nndsvda", "nndsvdar", "custom"))
  }
  beta <- dc_beta_value(params$beta_loss)
  dc_number(params$tol, "tol")
  dc_whole(params$max_iter, "max_iter", null = FALSE)
  dc_number(params$alpha_W, "alpha_W")
  if (!identical(params$alpha_H, "same")) dc_number(params$alpha_H, "alpha_H")
  dc_number(params$l1_ratio, "l1_ratio", 0, 1)
  if (!minibatch) {
    dc_choice(params$solver, "solver", c("cd", "mu"))
    dc_flag(params$shuffle, "shuffle")
    if (params$solver != "mu" && beta != 2) {
      stop("solver \"", params$solver, "\" handles only beta_loss = ",
           "\"frobenius\"", call. = FALSE)
    }
    if (params$solver == "mu" && identical(params$init, "nndsvd")) {
      warning("The multiplicative update (\"mu\") solver cannot update zeros ",
              "in the initialisation; try init = \"nndsvda\" or \"nndsvdar\"",
              call. = FALSE)
    }
  }
  beta
}

dc_nmf_components <- function(params, X, H) {
  k <- params$n_components
  if (is.null(k)) return(ncol(X))
  if (identical(k, "auto")) return(if (is.null(H)) ncol(X) else nrow(H))
  k
}

# Starting W and H as scikit-learn's _check_w_h picks them when update_H is TRUE
dc_nmf_start <- function(X, params, W, H, stream) {
  if (identical(params$init, "custom")) {
    H <- dc_nmf_given(H, "H")
    W <- dc_nmf_given(W, "W")
    k <- dc_nmf_components(params, X, H)
    if (!identical(dim(H), c(as.integer(k), ncol(X))) ||
        !identical(dim(W), c(nrow(X), as.integer(k)))) {
      stop("W must be n_samples by n_components and H n_components by ",
           "n_features", call. = FALSE)
    }
    return(list(W = W, H = H))
  }
  if (!is.null(W) || !is.null(H)) {
    warning("W and H are used only with init = \"custom\"", call. = FALSE)
  }
  dc_nmf_init(X, dc_nmf_components(params, X, NULL), params$init, stream)
}

dc_nmf_given <- function(A, what) {
  if (is.null(A)) stop("init = \"custom\" needs ", what, call. = FALSE)
  A <- dc_matrix(A, what)
  dc_check_nonnegative(A, paste0("NMF (input ", what, ")"))
  if (max(A) == 0) stop(what, " is full of zeros", call. = FALSE)
  A
}

# Adds fit(X, y, W, H) and fit_transform(X, y, W, H) for init = "custom"
dc_nmf_custom <- function(obj, pending) {
  base_fit <- obj$fit
  obj$fit <- function(X, y = NULL, W = NULL, H = NULL) {
    pending$W <- W
    pending$H <- H
    on.exit({
      pending$W <- NULL
      pending$H <- NULL
    })
    base_fit(X, y)
  }
  obj$fit_transform <- function(X, y = NULL, W = NULL, H = NULL) {
    obj$fit(X, y, W, H)
    obj$.W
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

#' Non-negative matrix factorisation
#'
#' Factorise non-negative data as \eqn{X \approx WH}{X ~ W H} with
#' non-negative `W` (the transformed data) and `H` (`components_`), following
#' `sklearn.decomposition.NMF` and `MiniBatchNMF`. `NMF` minimises the
#' Frobenius loss by coordinate descent (`"cd"`) or a beta-divergence by
#' multiplicative updates (`"mu"`); `MiniBatchNMF` runs multiplicative updates
#' on mini-batches. Both take scikit-learn's elementwise L1 and L2 penalties,
#' scaled by the data dimensions.
#'
#' The `"nndsvd"` and `"nndsvda"` starts (`"nndsvda"` is the default when
#' `n_components` is at most the smaller dimension) come from an SVD and the
#' fits match scikit-learn whenever that SVD is exact, which is when the
#' smaller dimension is at most `n_components + 10`. `MiniBatchNMF` does not
#' shuffle, so the same holds for it. `"random"` and `"nndsvdar"` starts, and
#' `shuffle = TRUE`, draw from R's generator.
#'
#' @section Construction:
#' `NMF$new(n_components = "auto", init = NULL, solver = "cd",
#' beta_loss = "frobenius", tol = 1e-4, max_iter = 200, random_state = NULL,
#' alpha_W = 0, alpha_H = "same", l1_ratio = 0, shuffle = FALSE)`
#'
#' `MiniBatchNMF$new(n_components = "auto", init = NULL, batch_size = 1024,
#' beta_loss = "frobenius", tol = 1e-4, max_no_improvement = 10,
#' max_iter = 200, alpha_W = 0, alpha_H = "same", l1_ratio = 0,
#' forget_factor = 0.7, fresh_restarts = FALSE, fresh_restarts_max_iter = 30,
#' transform_max_iter = NULL, random_state = NULL)`
#'
#' * `n_components`: `"auto"` (from `H` with a custom start, otherwise the
#'   number of features), `NULL` (the number of features) or a whole number.
#' * `init`: `NULL`, `"nndsvd"`, `"nndsvda"`, `"nndsvdar"`, `"random"` or
#'   `"custom"` (give `W` and `H` to `$fit()`).
#' * `beta_loss`: `"frobenius"`, `"kullback-leibler"`, `"itakura-saito"` or a
#'   number (only `"frobenius"` with `solver = "cd"`).
#' * `alpha_W`, `alpha_H`, `l1_ratio`: penalty strengths and their L1 share;
#'   `alpha_H = "same"` uses `alpha_W`.
#' * `shuffle`: visit the coordinates in random order (`"cd"`).
#' * `forget_factor`, `fresh_restarts`, `max_no_improvement`: the mini-batch
#'   schedule, as in scikit-learn.
#'
#' @section Methods:
#' `$fit(X, W = NULL, H = NULL)`, `$fit_transform(X, W = NULL, H = NULL)`
#' (returns `W`), `$transform(X)` (solves for `W` with `components_` fixed),
#' `$inverse_transform(W)`, `$set_params(...)`, `$clone()` and, for
#' `MiniBatchNMF`, `$partial_fit(X, W = NULL, H = NULL)`.
#'
#' @section Fitted attributes:
#' `components_`, `n_components_`, `reconstruction_err_`, `n_iter_`,
#' `n_steps_` (`MiniBatchNMF`), `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name nmf
#' @examples
#' nmf <- NMF$new(n_components = 2, init = "nndsvda", max_iter = 500)
#' W <- nmf$fit_transform(iris[1:4])
#' nmf$reconstruction_err_
#' round(nmf$components_, 2)
NULL

#' @rdname nmf
#' @format NULL
#' @usage NULL
#' @export
NMF <- list(new = function(n_components = "auto", init = NULL, solver = "cd",
                           beta_loss = "frobenius", tol = 1e-4, max_iter = 200,
                           random_state = NULL, alpha_W = 0, alpha_H = "same",
                           l1_ratio = 0, shuffle = FALSE) {
  pending <- new.env(parent = emptyenv())
  new_estimator(
    "NMF", "transformer",
    list(n_components = n_components, init = init, solver = solver,
         beta_loss = beta_loss, tol = tol, max_iter = max_iter,
         random_state = random_state, alpha_W = alpha_W, alpha_H = alpha_H,
         l1_ratio = l1_ratio, shuffle = shuffle),
    fit = function(X, y, params) {
      fit <- dc_nmf_fit(X, params, pending$W, pending$H, update_H = TRUE)
      list(components_ = dc_names(fit$H, colnames(X), "NMF"),
           n_components_ = nrow(fit$H), n_iter_ = fit$n_iter,
           reconstruction_err_ = dc_beta_divergence(X, fit$W, fit$H, fit$beta,
                                                    square_root = TRUE),
           .W = fit$W)
    },
    transform = function(self, X) {
      dc_nmf_fit(X, self$params, NULL, unname(self$components_),
                 update_H = FALSE)$W
    },
    extra = function(obj, check) dc_nmf_custom(obj, pending)
  )
})

dc_nmf_fit <- function(X, params, W, H, update_H) {
  dc_check_nonnegative(X, "NMF")
  beta <- dc_nmf_check(params)
  if (min(X) == 0 && beta <= 0) {
    stop("When beta_loss <= 0 and X contains zeros, the solver may diverge; ",
         "add small values to X or use a positive beta_loss", call. = FALSE)
  }
  if (update_H) {
    start <- dc_nmf_start(X, params, W, H, dc_stream(params$random_state))
    W <- start$W
    H <- start$H
  } else {
    k <- nrow(H)
    W <- if (params$solver == "mu") matrix(sqrt(mean(X) / k), nrow(X), k) else
      matrix(0, nrow(X), k)
  }
  reg <- dc_nmf_regularization(X, params)
  fit <- if (params$solver == "cd") {
    dc_nmf_cd(X, W, H, params$tol, params$max_iter, reg, update_H,
              params$shuffle, dc_stream(params$random_state))
  } else {
    dc_nmf_mu(X, W, H, beta, params$max_iter, params$tol, reg, update_H)
  }
  if (fit$n_iter == params$max_iter && params$tol > 0) {
    warning("Maximum number of iterations ", params$max_iter, " reached; ",
            "increase it to improve convergence", call. = FALSE)
  }
  fit$beta <- beta
  fit
}

#' @rdname nmf
#' @format NULL
#' @usage NULL
#' @export
MiniBatchNMF <- list(new = function(n_components = "auto", init = NULL,
                                    batch_size = 1024, beta_loss = "frobenius",
                                    tol = 1e-4, max_no_improvement = 10,
                                    max_iter = 200, alpha_W = 0,
                                    alpha_H = "same", l1_ratio = 0,
                                    forget_factor = 0.7,
                                    fresh_restarts = FALSE,
                                    fresh_restarts_max_iter = 30,
                                    transform_max_iter = NULL,
                                    random_state = NULL) {
  pending <- new.env(parent = emptyenv())
  new_estimator(
    "MiniBatchNMF", "transformer",
    list(n_components = n_components, init = init, batch_size = batch_size,
         beta_loss = beta_loss, tol = tol,
         max_no_improvement = max_no_improvement, max_iter = max_iter,
         alpha_W = alpha_W, alpha_H = alpha_H, l1_ratio = l1_ratio,
         forget_factor = forget_factor, fresh_restarts = fresh_restarts,
         fresh_restarts_max_iter = fresh_restarts_max_iter,
         transform_max_iter = transform_max_iter, random_state = random_state),
    fit = function(X, y, params) dc_mbnmf_fit(X, params, pending$W, pending$H),
    transform = function(self, X) {
      p <- self$params
      dc_mbnmf_solve_W(X, unname(self$components_), p,
                       if (is.null(p$transform_max_iter)) p$max_iter else
                         p$transform_max_iter)
    },
    extra = function(obj, check) {
      dc_nmf_custom(obj, pending)
      obj$partial_fit <- function(X, y = NULL, W = NULL, H = NULL) {
        first <- is.null(obj$n_features_in_)
        X <- if (first) features(X) else check(X)
        p <- obj$params
        dc_check_nonnegative(X, "MiniBatchNMF.partial_fit")
        beta <- dc_mbnmf_check(p)
        if (first) {
          start <- dc_nmf_start(X, p, W, H, dc_stream(p$random_state))
          state <- list(H = start$H, A = start$H, B = matrix(1, nrow(start$H),
                                                            ncol(start$H)),
                        rho = p$forget_factor^(min(p$batch_size, nrow(X)) / nrow(X)),
                        n_steps = 0)
        } else {
          state <- list(H = unname(obj$components_), A = obj$.A, B = obj$.B,
                        rho = obj$.rho, n_steps = obj$n_steps_)
        }
        step <- dc_mbnmf_step(X, NULL, state$H, state$A, state$B, state$rho,
                              p, beta, update_H = TRUE)
        obj$components_ <- dc_names(step$H, colnames(X), "NMF")
        obj$n_components_ <- nrow(step$H)
        obj$.A <- step$A
        obj$.B <- step$B
        obj$.rho <- state$rho
        obj$n_steps_ <- state$n_steps + 1
        if (first) {
          obj$n_features_in_ <- ncol(X)
          obj$feature_names_in_ <- colnames(X)
        }
        invisible(obj)
      }
    }
  )
})

dc_mbnmf_check <- function(params) {
  beta <- dc_nmf_check(params, minibatch = TRUE)
  dc_whole(params$batch_size, "batch_size", null = FALSE)
  dc_whole(params$max_no_improvement, "max_no_improvement")
  dc_number(params$forget_factor, "forget_factor", 0, 1)
  dc_flag(params$fresh_restarts, "fresh_restarts")
  dc_whole(params$fresh_restarts_max_iter, "fresh_restarts_max_iter", null = FALSE)
  dc_whole(params$transform_max_iter, "transform_max_iter")
  beta
}

dc_mbnmf_solve_W <- function(X, H, params, max_iter) {
  beta <- dc_beta_value(params$beta_loss)
  gamma <- dc_nmf_gamma(beta)
  k <- nrow(H)
  W <- matrix(sqrt(mean(X) / k), nrow(X), k)
  buffer <- W
  reg <- dc_nmf_regularization(X, params)
  for (i in seq_len(max_iter)) {
    W <- dc_nmf_mu_W(X, W, H, beta, reg$l1_W, reg$l2_W, gamma)
    diff <- sqrt(sum((W - buffer)^2)) / sqrt(sum(W^2))
    if (params$tol > 0 && diff <= params$tol) break
    buffer <- W
  }
  W
}

dc_mbnmf_step <- function(X, W, H, A, B, rho, params, beta, update_H) {
  reg <- dc_nmf_regularization(X, params)
  gamma <- dc_nmf_gamma(beta)
  if (params$fresh_restarts || is.null(W)) {
    W <- dc_mbnmf_solve_W(X, H, params, params$fresh_restarts_max_iter)
  } else {
    W <- dc_nmf_mu_W(X, W, H, beta, reg$l1_W, reg$l2_W, gamma)
  }
  if (beta < 1) W[W < .Machine$double.eps] <- 0
  cost <- (dc_beta_divergence(X, W, H, beta) + reg$l1_W * sum(W) +
             reg$l1_H * sum(H) + reg$l2_W * sum(W^2) + reg$l2_H * sum(H^2)) /
    nrow(X)
  if (update_H) {
    u <- dc_nmf_mu_H(X, W, H, beta, reg$l1_H, reg$l2_H, gamma, A, B, rho)
    H <- u$H
    A <- u$A
    B <- u$B
    if (beta <= 1) H[H < .Machine$double.eps] <- 0
  }
  list(W = W, H = H, A = A, B = B, cost = cost)
}

dc_mbnmf_fit <- function(X, params, W, H) {
  dc_check_nonnegative(X, "MiniBatchNMF")
  beta <- dc_mbnmf_check(params)
  if (min(X) == 0 && beta <= 0) {
    stop("When beta_loss <= 0 and X contains zeros, the solver may diverge; ",
         "add small values to X or use a positive beta_loss", call. = FALSE)
  }
  n <- nrow(X)
  bs <- min(params$batch_size, n)
  rho <- params$forget_factor^(bs / n)
  start <- dc_nmf_start(X, params, W, H, dc_stream(params$random_state))
  W <- start$W
  H <- start$H
  buffer <- H
  A <- H
  B <- matrix(1, nrow(H), ncol(H))
  ewa <- ewa_min <- NULL
  no_improvement <- 0
  batches <- dc_batches(n, bs)
  per_iter <- ceiling(n / bs)
  n_steps <- params$max_iter * per_iter
  i <- 0
  while (i < n_steps) {
    rows <- batches[[i %% length(batches) + 1]]
    Xb <- X[rows, , drop = FALSE]
    step <- dc_mbnmf_step(Xb, W[rows, , drop = FALSE], H, A, B, rho, params,
                          beta, update_H = TRUE)
    if (!params$fresh_restarts) W[rows, ] <- step$W
    H <- step$H
    A <- step$A
    B <- step$B
    i <- i + 1
    # scikit-learn's _minibatch_convergence
    if (i > 1) {
      a <- min(nrow(Xb) / (n + 1), 1)
      ewa <- if (is.null(ewa)) step$cost else ewa * (1 - a) + step$cost * a
      if (params$tol > 0 &&
          sqrt(sum((H - buffer)^2)) / sqrt(sum(H^2)) <= params$tol) break
      if (is.null(ewa_min) || ewa < ewa_min) {
        no_improvement <- 0
        ewa_min <- ewa
      } else {
        no_improvement <- no_improvement + 1
      }
      if (!is.null(params$max_no_improvement) &&
          no_improvement >= params$max_no_improvement) break
    }
    buffer <- H
  }
  if (params$fresh_restarts) {
    W <- dc_mbnmf_solve_W(X, H, params, if (is.null(params$transform_max_iter))
      params$max_iter else params$transform_max_iter)
  }
  n_iter <- ceiling(i / per_iter)
  if (n_iter == params$max_iter && params$tol > 0) {
    warning("Maximum number of iterations ", params$max_iter, " reached; ",
            "increase it to improve convergence", call. = FALSE)
  }
  list(components_ = dc_names(H, colnames(X), "NMF"), n_components_ = nrow(H),
       reconstruction_err_ = dc_beta_divergence(X, W, H, beta, square_root = TRUE),
       n_iter_ = n_iter, n_steps_ = i, .W = W, .A = A, .B = B, .rho = rho)
}

# Latent Dirichlet allocation -------------------------------------------------

# The digamma approximation scikit-learn's _online_lda_fast uses
dc_psi <- function(x) {
  out <- numeric(length(x))
  small <- x <= 1e-6
  out[small] <- -0.577215664901532860606512090082402431 - 1 / x[small]
  big <- !small
  z <- x[big]
  r <- numeric(length(z))
  repeat {
    m <- z < 6
    if (!any(m)) break
    r[m] <- r[m] - 1 / z[m]
    z[m] <- z[m] + 1
  }
  inv <- 1 / z
  r <- r + (log(z) - 0.5 * inv)
  inv <- inv * inv
  r <- r - inv * ((1 / 12) - inv * ((1 / 120) - inv * (1 / 252)))
  out[big] <- r
  out
}

# E[log theta] for theta ~ Dirichlet(each row of A)
dc_dirichlet_expectation <- function(A) {
  matrix(dc_psi(A), nrow(A)) - dc_psi(rowSums(A))
}

dc_logsumexp_cols <- function(M) {
  top <- apply(M, 2, max)
  top[!is.finite(top)] <- 0
  log(colSums(exp(sweep(M, 2, top)))) + top
}

# scikit-learn's _update_doc_distribution
dc_lda_docs <- function(X, exp_topic_word, prior, max_iter, tol, sstats,
                        stream = NULL) {
  n <- nrow(X)
  k <- nrow(exp_topic_word)
  doc_topic <- if (!is.null(stream)) {
    dc_draw(stream, matrix(stats::rgamma(n * k, shape = 100, scale = 0.01), n, k,
                           byrow = TRUE))
  } else matrix(1, n, k)
  exp_doc_topic <- exp(dc_dirichlet_expectation(doc_topic))
  suff <- if (sstats) matrix(0, k, ncol(X)) else NULL
  eps <- .Machine$double.eps
  for (d in seq_len(n)) {
    ids <- which(X[d, ] != 0)
    cnts <- X[d, ids]
    theta <- doc_topic[d, ]
    e_theta <- exp_doc_topic[d, ]
    beta <- exp_topic_word[, ids, drop = FALSE]
    for (i in seq_len(max_iter)) {
      last <- theta
      norm_phi <- drop(e_theta %*% beta) + eps
      theta <- e_theta * drop(beta %*% (cnts / norm_phi)) + prior
      e_theta <- exp(dc_psi(theta) - dc_psi(sum(theta)))
      if (mean(abs(last - theta)) < tol) break
    }
    doc_topic[d, ] <- theta
    if (sstats) {
      norm_phi <- drop(e_theta %*% beta) + eps
      suff[, ids] <- suff[, ids] + outer(e_theta, cnts / norm_phi)
    }
  }
  list(doc_topic = doc_topic, suff = suff)
}

#' Latent Dirichlet allocation
#'
#' Topic models for count data by variational Bayes, following
#' `sklearn.decomposition.LatentDirichletAllocation`, with batch or online
#' (stochastic) updates of the topic-word distribution. Rows of `X` are
#' documents and columns are word counts.
#'
#' The topic-word start and the per-document starts of each E-step are
#' Gamma(100, 0.01) draws from R's generator, so a fit is reproducible for a
#' given `random_state` and agrees with scikit-learn statistically (similar
#' perplexity), not draw for draw. Given the same `components_`,
#' `$transform()`, `$score()` and `$perplexity()` match scikit-learn, which
#' uses the same digamma approximation.
#'
#' @section Construction:
#' `LatentDirichletAllocation$new(n_components = 10, doc_topic_prior = NULL,
#' topic_word_prior = NULL, learning_method = "batch", learning_decay = 0.7,
#' learning_offset = 10, max_iter = 10, batch_size = 128, evaluate_every = -1,
#' total_samples = 1e6, perp_tol = 0.1, mean_change_tol = 1e-3,
#' max_doc_update_iter = 100, random_state = NULL)`
#'
#' * `doc_topic_prior`, `topic_word_prior`: Dirichlet priors, by default one
#'   over `n_components`.
#' * `learning_method`: `"batch"` or `"online"`; `learning_decay` and
#'   `learning_offset` set the online step size, `batch_size` its mini-batch.
#' * `evaluate_every`: compute the perplexity every so many iterations and
#'   stop when it changes by less than `perp_tol` (not evaluated when 0 or
#'   negative).
#' * `total_samples`: the corpus size assumed by `$partial_fit()`.
#'
#' @section Methods:
#' `$fit(X)`, `$partial_fit(X)` (one online pass over `X`),
#' `$transform(X, normalize = TRUE)` (document-topic distribution),
#' `$fit_transform(X)`, `$score(X)` (approximate log-likelihood bound),
#' `$perplexity(X, sub_sampling = FALSE)`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `components_` (topic-word pseudo-counts), `exp_dirichlet_component_`,
#' `doc_topic_prior_`, `topic_word_prior_`, `n_batch_iter_`, `n_iter_`,
#' `bound_` (final perplexity), `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' set.seed(1)
#' counts <- matrix(rpois(40 * 8, rep(c(4, 1), each = 160)), 40, byrow = TRUE)
#' lda <- LatentDirichletAllocation$new(n_components = 2, random_state = 0)
#' lda$fit(counts)$perplexity(counts)
#' head(lda$transform(counts), 3)
LatentDirichletAllocation <- list(new = function(n_components = 10,
                                                 doc_topic_prior = NULL,
                                                 topic_word_prior = NULL,
                                                 learning_method = "batch",
                                                 learning_decay = 0.7,
                                                 learning_offset = 10,
                                                 max_iter = 10, batch_size = 128,
                                                 evaluate_every = -1,
                                                 total_samples = 1e6,
                                                 perp_tol = 1e-1,
                                                 mean_change_tol = 1e-3,
                                                 max_doc_update_iter = 100,
                                                 random_state = NULL) {
  new_estimator(
    "LatentDirichletAllocation", "transformer",
    list(n_components = n_components, doc_topic_prior = doc_topic_prior,
         topic_word_prior = topic_word_prior, learning_method = learning_method,
         learning_decay = learning_decay, learning_offset = learning_offset,
         max_iter = max_iter, batch_size = batch_size,
         evaluate_every = evaluate_every, total_samples = total_samples,
         perp_tol = perp_tol, mean_change_tol = mean_change_tol,
         max_doc_update_iter = max_doc_update_iter, random_state = random_state),
    fit = function(X, y, params) dc_lda_fit(X, params),
    transform = function(self, X) dc_lda_transform(self, X, TRUE),
    extra = function(obj, check) {
      obj$transform <- function(X, normalize = TRUE) {
        dc_lda_transform(obj, check(X), normalize)
      }
      obj$fit_transform <- function(X, y = NULL, normalize = TRUE) {
        obj$fit(X)$transform(X, normalize = normalize)
      }
      obj$score <- function(X, y = NULL) {
        X <- check(X)
        dc_check_nonnegative(X, "LatentDirichletAllocation.score")
        dc_lda_bound(obj, X, dc_lda_e_step(obj, X)$doc_topic, FALSE)
      }
      obj$perplexity <- function(X, sub_sampling = FALSE) {
        X <- check(X)
        dc_check_nonnegative(X, "LatentDirichletAllocation.perplexity")
        dc_lda_perplexity(obj, X, dc_lda_e_step(obj, X)$doc_topic, sub_sampling)
      }
      dc_partial_fit(obj, check, function(state, X, params) {
        dc_check_nonnegative(X, "LatentDirichletAllocation.partial_fit")
        dc_lda_check(params)
        model <- if (is.null(state)) dc_lda_init(ncol(X), params) else
          mget(c("components_", "exp_dirichlet_component_", "doc_topic_prior_",
                 "topic_word_prior_", "n_batch_iter_", "n_iter_", ".stream"),
               envir = state)
        model$params <- params
        if (!is.null(state) && !is.null(state$bound_)) model$bound_ <- state$bound_
        for (rows in dc_batches(nrow(X), params$batch_size)) {
          model <- dc_lda_em_step(model, X[rows, , drop = FALSE],
                                  params$total_samples, FALSE)
        }
        model$params <- NULL
        model
      })
    }
  )
})

dc_lda_check <- function(params) {
  dc_whole(params$n_components, "n_components", null = FALSE)
  if (!is.null(params$doc_topic_prior)) {
    dc_number(params$doc_topic_prior, "doc_topic_prior", 0, 1)
  }
  if (!is.null(params$topic_word_prior)) {
    dc_number(params$topic_word_prior, "topic_word_prior", 0, 1)
  }
  dc_choice(params$learning_method, "learning_method", c("batch", "online"))
  dc_number(params$learning_decay, "learning_decay", 0, 1)
  dc_number(params$learning_offset, "learning_offset", 1)
  dc_whole(params$max_iter, "max_iter", null = FALSE, zero = TRUE)
  dc_whole(params$batch_size, "batch_size", null = FALSE)
  if (!is.numeric(params$evaluate_every) || length(params$evaluate_every) != 1 ||
      params$evaluate_every != floor(params$evaluate_every)) {
    stop("evaluate_every must be a whole number", call. = FALSE)
  }
  if (!is.numeric(params$total_samples) || params$total_samples <= 0) {
    stop("total_samples must be positive", call. = FALSE)
  }
  dc_number(params$perp_tol, "perp_tol")
  dc_number(params$mean_change_tol, "mean_change_tol")
  dc_whole(params$max_doc_update_iter, "max_doc_update_iter", null = FALSE,
           zero = TRUE)
}

dc_lda_init <- function(p, params) {
  k <- params$n_components
  stream <- dc_stream(params$random_state)
  components <- dc_draw(stream, matrix(stats::rgamma(k * p, shape = 100,
                                                     scale = 0.01), k, p,
                                       byrow = TRUE))
  list(components_ = components,
       exp_dirichlet_component_ = exp(dc_dirichlet_expectation(components)),
       doc_topic_prior_ = if (is.null(params$doc_topic_prior)) 1 / k else
         params$doc_topic_prior,
       topic_word_prior_ = if (is.null(params$topic_word_prior)) 1 / k else
         params$topic_word_prior,
       n_batch_iter_ = 1, n_iter_ = 0, .stream = stream)
}

# `model` is a list or the fitted estimator; it needs the fitted attributes
# and params
dc_lda_e_step <- function(model, X, sstats = FALSE, random_init = FALSE) {
  p <- model$params
  out <- dc_lda_docs(X, model$exp_dirichlet_component_, model$doc_topic_prior_,
                     p$max_doc_update_iter, p$mean_change_tol, sstats,
                     if (random_init) model$.stream)
  if (sstats) out$suff <- out$suff * model$exp_dirichlet_component_
  out
}

dc_lda_em_step <- function(model, X, total_samples, batch_update) {
  suff <- dc_lda_e_step(model, X, sstats = TRUE, random_init = TRUE)$suff
  if (batch_update) {
    model$components_ <- model$topic_word_prior_ + suff
  } else {
    p <- model$params
    weight <- (p$learning_offset + model$n_batch_iter_)^(-p$learning_decay)
    ratio <- total_samples / nrow(X)
    model$components_ <- model$components_ * (1 - weight) +
      weight * (model$topic_word_prior_ + ratio * suff)
  }
  model$exp_dirichlet_component_ <- exp(dc_dirichlet_expectation(model$components_))
  model$n_batch_iter_ <- model$n_batch_iter_ + 1
  model
}

dc_lda_bound <- function(model, X, doc_topic, sub_sampling) {
  loglik <- function(prior, distr, dirichlet, size) {
    sum((prior - distr) * dirichlet) + sum(lgamma(distr) - lgamma(prior)) +
      sum(lgamma(prior * size) - lgamma(rowSums(distr)))
  }
  dd <- dc_dirichlet_expectation(doc_topic)
  dc <- dc_dirichlet_expectation(model$components_)
  score <- 0
  for (d in seq_len(nrow(X))) {
    ids <- which(X[d, ] != 0)
    if (!length(ids)) next
    temp <- dc[, ids, drop = FALSE] + dd[d, ]
    score <- score + sum(X[d, ids] * dc_logsumexp_cols(temp))
  }
  score <- score + loglik(model$doc_topic_prior_, doc_topic, dd,
                          model$params$n_components)
  if (sub_sampling) score <- score * model$params$total_samples / nrow(X)
  score + loglik(model$topic_word_prior_, model$components_, dc,
                 ncol(model$components_))
}

dc_lda_perplexity <- function(model, X, doc_topic, sub_sampling = FALSE) {
  bound <- dc_lda_bound(model, X, doc_topic, sub_sampling)
  words <- sum(X)
  if (sub_sampling) words <- words * model$params$total_samples / nrow(X)
  exp(-bound / words)
}

dc_lda_transform <- function(self, X, normalize) {
  dc_check_nonnegative(X, "LatentDirichletAllocation.transform")
  theta <- dc_lda_e_step(self, X)$doc_topic
  if (normalize) theta <- theta / rowSums(theta)
  theta
}

dc_lda_fit <- function(X, params) {
  dc_check_nonnegative(X, "LatentDirichletAllocation.fit")
  dc_lda_check(params)
  model <- dc_lda_init(ncol(X), params)
  model$params <- params
  n <- nrow(X)
  last <- NULL
  for (i in seq_len(params$max_iter)) {
    if (params$learning_method == "online") {
      for (rows in dc_batches(n, params$batch_size)) {
        model <- dc_lda_em_step(model, X[rows, , drop = FALSE], n, FALSE)
      }
    } else {
      model <- dc_lda_em_step(model, X, n, TRUE)
    }
    if (params$evaluate_every > 0 && i %% params$evaluate_every == 0) {
      bound <- dc_lda_perplexity(model, X, dc_lda_e_step(model, X)$doc_topic)
      if (!is.null(last) && last != 0 && abs(last - bound) < params$perp_tol) break
      last <- bound
    }
    model$n_iter_ <- model$n_iter_ + 1
  }
  model$bound_ <- dc_lda_perplexity(model, X, dc_lda_e_step(model, X)$doc_topic)
  model$params <- NULL
  model$components_ <- dc_names(model$components_, colnames(X), "topic")
  model
}
