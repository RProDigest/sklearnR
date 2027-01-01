#' Canonical PLS, CCA and PLS-SVD
#'
#' Cross decomposition of two blocks of variables, following
#' `sklearn.cross_decomposition`. Both `X` and `Y` are centred and, with
#' `scale = TRUE`, scaled to unit variance.
#'
#' * `PLSCanonical` finds pairs of directions of greatest covariance between
#'   `X` and `Y`, deflating both blocks symmetrically ("canonical" mode A),
#'   by the NIPALS power method or by the singular value decomposition of
#'   \eqn{X^T Y}.
#' * `CCA` finds directions of greatest correlation (NIPALS mode B).
#' * `PLSSVD` takes the leading singular vectors of \eqn{X^T Y} once,
#'   without deflation.
#'
#' Signs follow scikit-learn: each pair of weight vectors is flipped so that
#' the largest entry of the `X` weights is positive (`svd_flip`), so results
#' match scikit-learn's directly. [PLSRegression] is the regression variant.
#'
#' @section Construction:
#' `PLSCanonical$new(n_components = 2, scale = TRUE, algorithm = "nipals",
#' max_iter = 500, tol = 1e-6)`
#'
#' `CCA$new(n_components = 2, scale = TRUE, max_iter = 500, tol = 1e-6)`
#'
#' `PLSSVD$new(n_components = 2, scale = TRUE)`
#'
#' * `algorithm`: `"nipals"` or `"svd"`.
#' * `n_components`: at most the smallest of the number of rows, features
#'   and responses.
#'
#' @section Methods:
#' `$fit(X, Y)` (`Y` a vector or matrix), `$transform(X, Y = NULL)` (the `X`
#' scores, or with `Y` a list of `x_scores` and `y_scores`),
#' `$fit_transform(X, Y)`, `$set_params(...)` and `$clone()`.
#' `PLSCanonical` and `CCA` also have `$inverse_transform(X, Y = NULL)` (from
#' scores back to the original space; with `Y`, a list of `X` and `Y`),
#' `$predict(X)` and `$score(X, Y)` (R squared, averaged over responses).
#'
#' @section Fitted attributes:
#' `x_weights_`, `y_weights_` and, for `PLSCanonical` and `CCA`,
#' `x_loadings_`, `y_loadings_`, `x_rotations_`, `y_rotations_`, `coef_`
#' (responses by features), `intercept_` and `n_iter_` (NIPALS only).
#' Also `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name cross_decomposition
#' @examples
#' X <- as.matrix(mtcars[c("disp", "hp", "wt")])
#' Y <- as.matrix(mtcars[c("mpg", "qsec")])
#' pls <- PLSCanonical$new()$fit(X, Y)
#' pls$x_weights_
#' cca <- CCA$new(n_components = 1)$fit(X, Y)
#' head(cca$transform(X, Y)$y_scores)
#' head(PLSSVD$new()$fit(X, Y)$transform(X))
NULL

#' @rdname cross_decomposition
#' @format NULL
#' @usage NULL
#' @export
PLSCanonical <- list(new = function(n_components = 2, scale = TRUE,
                                    algorithm = "nipals", max_iter = 500,
                                    tol = 1e-6) {
  mp_pls_estimator("PLSCanonical",
                   list(n_components = n_components, scale = scale,
                        algorithm = algorithm, max_iter = max_iter, tol = tol),
                   mode = "A")
})

#' @rdname cross_decomposition
#' @format NULL
#' @usage NULL
#' @export
CCA <- list(new = function(n_components = 2, scale = TRUE, max_iter = 500,
                           tol = 1e-6) {
  mp_pls_estimator("CCA",
                   list(n_components = n_components, scale = scale,
                        max_iter = max_iter, tol = tol),
                   mode = "B")
})

#' @rdname cross_decomposition
#' @format NULL
#' @usage NULL
#' @export
PLSSVD <- list(new = function(n_components = 2, scale = TRUE) {
  new_estimator(
    "PLSSVD", "unsupervised",
    list(n_components = n_components, scale = scale),
    fit = function(X, y, params) {
      Y <- mp_pls_target(y, nrow(X))
      mp_pls_components(params$n_components, min(dim(X), ncol(Y)))
      stopifnot(is_flag(params$scale))
      xs <- mp_center_scale(X, params$scale)
      ys <- mp_center_scale(Y, params$scale)
      k <- params$n_components
      s <- svd(crossprod(xs$M, ys$M), nu = k, nv = k)
      U <- s$u[, seq_len(k), drop = FALSE]
      V <- s$v[, seq_len(k), drop = FALSE]
      signs <- apply(U, 2, function(u) sign(u[which.max(abs(u))]))
      list(x_weights_ = sweep(U, 2, signs, "*"),
           y_weights_ = sweep(V, 2, signs, "*"),
           x_mean_ = xs$mean, x_std_ = xs$std,
           y_mean_ = ys$mean, y_std_ = ys$std)
    },
    extra = function(obj, check) {
      mp_pls_transform_methods(obj, check)
    }
  )
})

mp_pls_estimator <- function(name, params, mode) {
  new_estimator(
    name, "unsupervised", params,
    fit = function(X, y, params) {
      Y <- mp_pls_target(y, nrow(X))
      algorithm <- if (is.null(params$algorithm)) "nipals" else
        params$algorithm
      if (!identical(algorithm, "nipals") && !identical(algorithm, "svd")) {
        stop("algorithm must be \"nipals\" or \"svd\"", call. = FALSE)
      }
      mp_pls_components(params$n_components, min(dim(X), ncol(Y)))
      stopifnot(is_flag(params$scale), is_count(params$max_iter),
                is.numeric(params$tol), length(params$tol) == 1,
                params$tol >= 0)
      fit <- mp_pls_fit(X, Y, params$n_components, params$scale, mode,
                        algorithm, params$max_iter, params$tol)
      fit$multi_ <- is.matrix(y) || is.data.frame(y)
      if (algorithm == "svd") fit$n_iter_ <- NULL
      fit
    },
    extra = function(obj, check) {
      mp_pls_transform_methods(obj, check)
      pls_inverse_method(obj)
      obj$predict <- function(X) {
        X <- check(X)
        out <- sweep(sweep(X, 2, obj$x_mean_) %*% t(obj$coef_), 2,
                     obj$intercept_, "+")
        colnames(out) <- rownames(obj$coef_)
        if (obj$multi_) out else drop(out)
      }
      obj$score <- function(X, y) {
        Y <- mp_pls_target(y, nrow(as.matrix(X)))
        p <- as.matrix(obj$predict(X))
        mean(vapply(seq_len(ncol(Y)), function(j) r2_score(Y[, j], p[, j]), 0))
      }
    }
  )
}

mp_pls_target <- function(y, n) {
  if (is.data.frame(y)) y <- as.matrix(y)
  Y <- if (is.null(dim(y))) matrix(y, ncol = 1) else as.matrix(y)
  if (!is.numeric(Y) || nrow(Y) != n || !length(Y) || any(!is.finite(Y))) {
    stop("Y must be a complete numeric vector or matrix with one row per ",
         "row of X", call. = FALSE)
  }
  Y
}

mp_pls_components <- function(k, bound) {
  if (!is_count(k)) {
    stop("n_components must be a whole number of at least 1", call. = FALSE)
  }
  if (k > bound) {
    stop("n_components can be at most ", bound, call. = FALSE)
  }
}

mp_center_scale <- function(M, scale) {
  mean <- colMeans(M)
  M <- sweep(M, 2, mean)
  std <- if (scale) apply(M, 2, stats::sd) else rep(1, ncol(M))
  std[std == 0] <- 1
  names(std) <- names(mean)
  list(M = sweep(M, 2, std, "/"), mean = mean, std = std)
}

# Rotations are the weights for PLSSVD
mp_pls_transform_methods <- function(obj, check) {
  rotation <- function(block) {
    r <- obj[[paste0(block, "_rotations_")]]
    if (is.null(r)) obj[[paste0(block, "_weights_")]] else r
  }
  obj$transform <- function(X, Y = NULL) {
    X <- check(X)
    xs <- sweep(sweep(X, 2, obj$x_mean_), 2, obj$x_std_, "/") %*% rotation("x")
    if (is.null(Y)) return(xs)
    Y <- mp_pls_target(Y, nrow(X))
    if (ncol(Y) != length(obj$y_mean_)) {
      stop("Y must have ", length(obj$y_mean_), " columns", call. = FALSE)
    }
    ys <- sweep(sweep(Y, 2, obj$y_mean_), 2, obj$y_std_, "/") %*% rotation("y")
    list(x_scores = xs, y_scores = ys)
  }
  obj$fit_transform <- function(X, y) obj$fit(X, y)$transform(X, y)
}

# Moore-Penrose inverse with scipy.linalg.pinv's cut-off
mp_pinv <- function(A, factor = max(dim(A))) {
  s <- svd(A)
  keep <- s$d > factor * .Machine$double.eps * max(s$d)
  s$v[, keep, drop = FALSE] %*%
    (t(s$u[, keep, drop = FALSE]) / s$d[keep])
}

mp_pls_fit <- function(X, Y, k, scale, mode, algorithm, max_iter, tol) {
  xs <- mp_center_scale(X, scale)
  ys <- mp_center_scale(Y, scale)
  Xk <- xs$M
  Yk <- ys$M
  p <- ncol(X)
  q <- ncol(Y)
  eps <- .Machine$double.eps
  W <- P <- matrix(0, p, k)
  Cw <- Q <- matrix(0, q, k)
  iters <- integer()
  for (comp in seq_len(k)) {
    if (algorithm == "nipals") {
      Yk[, colSums(abs(Yk) >= 10 * eps) == 0] <- 0
      first <- mp_pls_power(Xk, Yk, mode, max_iter, tol)
      if (is.null(first)) {
        warning("Y residual is constant at component ", comp, call. = FALSE)
        break
      }
      iters <- c(iters, first$n_iter)
    } else {
      s <- svd(crossprod(Xk, Yk), nu = 1, nv = 1)
      first <- list(w = s$u[, 1], c = s$v[, 1])
    }
    flip <- sign(first$w[which.max(abs(first$w))])
    w <- first$w * flip
    cw <- first$c * flip
    x_score <- drop(Xk %*% w)
    y_score <- drop(Yk %*% cw)
    p_load <- drop(crossprod(Xk, x_score)) / sum(x_score^2)
    Xk <- Xk - outer(x_score, p_load)
    q_load <- drop(crossprod(Yk, y_score)) / sum(y_score^2)
    Yk <- Yk - outer(y_score, q_load)
    W[, comp] <- w
    Cw[, comp] <- cw
    P[, comp] <- p_load
    Q[, comp] <- q_load
  }
  rot_x <- W %*% mp_pinv(crossprod(P, W))
  rot_y <- Cw %*% mp_pinv(crossprod(Q, Cw))
  coef <- t(sweep(rot_x %*% t(Q), 2, ys$std, "*")) /
    matrix(xs$std, q, p, byrow = TRUE)
  dimnames(coef) <- list(colnames(Y), colnames(X))
  rownames(W) <- rownames(P) <- rownames(rot_x) <- colnames(X)
  rownames(Cw) <- rownames(Q) <- rownames(rot_y) <- colnames(Y)
  list(x_weights_ = W, y_weights_ = Cw, x_loadings_ = P, y_loadings_ = Q,
       x_rotations_ = rot_x, y_rotations_ = rot_y, coef_ = coef,
       intercept_ = unname(ys$mean), n_iter_ = iters,
       x_mean_ = xs$mean, x_std_ = xs$std, y_mean_ = ys$mean, y_std_ = ys$std)
}

# First pair of singular vectors by the NIPALS power method, with canonical
# (normalised) Y weights; mode "B" is CCA
mp_pls_power <- function(X, Y, mode, max_iter, tol) {
  eps <- .Machine$double.eps
  live <- which(colSums(abs(Y) > eps) > 0)
  if (!length(live)) return(NULL)
  y_score <- Y[, live[1]]
  old <- 100
  if (mode == "B") {
    X_pinv <- mp_pinv(X, 1e6)
    Y_pinv <- mp_pinv(Y, 1e6)
  }
  for (i in seq_len(max_iter)) {
    w <- if (mode == "B") drop(X_pinv %*% y_score) else
      drop(crossprod(X, y_score)) / sum(y_score^2)
    w <- w / (sqrt(sum(w^2)) + eps)
    x_score <- drop(X %*% w)
    cw <- if (mode == "B") drop(Y_pinv %*% x_score) else
      drop(crossprod(Y, x_score)) / sum(x_score^2)
    cw <- cw / (sqrt(sum(cw^2)) + eps)
    y_score <- drop(Y %*% cw) / (sum(cw^2) + eps)
    diff <- w - old
    if (sum(diff^2) < tol || ncol(Y) == 1) break
    old <- w
  }
  if (i == max_iter) {
    warning("Maximum number of iterations reached", call. = FALSE)
  }
  list(w = w, c = cw, n_iter = i)
}

# From scores back to the original features and, with Y, responses
pls_inverse_method <- function(obj) {
  obj$inverse_transform <- function(X, Y = NULL) {
    force(X)
    if (is.null(obj$n_features_in_)) stop("Call fit first", call. = FALSE)
    back <- function(S, loadings, mean, std, what) {
      S <- as.matrix(S)
      if (!is.numeric(S) || ncol(S) != ncol(loadings) ||
          any(!is.finite(S))) {
        stop(what, " scores must be a numeric matrix with ",
             ncol(loadings), " columns", call. = FALSE)
      }
      out <- sweep(sweep(S %*% t(loadings), 2, std, "*"), 2, mean, "+")
      colnames(out) <- names(mean)
      out
    }
    Xr <- back(X, obj$x_loadings_, obj$x_mean_, obj$x_std_, "X")
    if (is.null(Y)) return(Xr)
    list(X = Xr, Y = back(Y, obj$y_loadings_, obj$y_mean_, obj$y_std_, "Y"))
  }
}
