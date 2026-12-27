# Sparse coding and dictionary learning: SparseCoder, DictionaryLearning,
# MiniBatchDictionaryLearning, SparsePCA and MiniBatchSparsePCA.

# Solvers -----------------------------------------------------------------------

dc_min_pos <- function(x) {
  x <- x[x > 0]
  if (length(x)) min(x) else .Machine$double.xmax
}

# Solves (L L') x = b for a lower-triangular L
dc_chol_solve <- function(L, b) backsolve(t(L), forwardsolve(L, b))

# Least angle regression from a Gram matrix and X'y, transcribed from
# scikit-learn's _lars_path_solver (return_path = FALSE). `method` is "lar"
# (stop after max_iter steps) or "lasso" (the lasso path down to alpha_min).
dc_lars_gram <- function(Gram, Cov, n_samples, max_iter, alpha_min = 0,
                         method = "lar", positive = FALSE) {
  eps <- .Machine$double.eps
  tiny32 <- 1.1754943508222875e-38
  equality_tolerance <- 2^-23
  p <- length(Cov)
  Gram_copy <- Gram
  Cov_copy <- Cov
  max_features <- min(max_iter, p)
  coef <- prev_coef <- numeric(p)
  alpha <- prev_alpha <- 0
  n_iter <- 0
  n_active <- 0
  active <- integer()
  indices <- seq_len(p)
  sign_active <- numeric(max(max_features, 1))
  L <- matrix(0, max(max_features, 1), max(max_features, 1))
  drop <- FALSE
  swap <- function(v, i, j) {
    v[c(i, j)] <- v[c(j, i)]
    v
  }
  repeat {
    if (length(Cov)) {
      C_idx <- if (positive) which.max(Cov) else which.max(abs(Cov))
      C_ <- Cov[C_idx]
      C <- if (positive) C_ else abs(C_)
    } else {
      C <- 0
    }
    alpha <- C / n_samples
    if (alpha <= alpha_min + equality_tolerance) {
      if (abs(alpha - alpha_min) > equality_tolerance) {
        if (n_iter > 0) {
          ss <- (prev_alpha - alpha_min) / (prev_alpha - alpha)
          coef <- prev_coef + ss * (coef - prev_coef)
        }
        alpha <- alpha_min
      }
      break
    }
    if (n_iter >= max_iter || n_active >= p) break
    if (!drop) {
      a <- n_active + 1
      sign_active[a] <- if (positive) 1 else sign(C_)
      m <- a
      n <- C_idx + n_active
      Cov <- swap(Cov, C_idx, 1)
      indices <- swap(indices, m, n)
      Cov_not_shortened <- Cov
      Cov <- Cov[-1]
      Gram[c(m, n), ] <- Gram[c(n, m), ]
      Gram[, c(m, n)] <- Gram[, c(n, m)]
      c_ <- Gram[a, a]
      if (n_active) {
        L[a, seq_len(n_active)] <- forwardsolve(
          L[seq_len(n_active), seq_len(n_active), drop = FALSE],
          Gram[a, seq_len(n_active)])
      }
      v <- sum(L[a, seq_len(n_active)]^2)
      diag_ <- max(sqrt(abs(c_ - v)), eps)
      L[a, a] <- diag_
      if (diag_ < 1e-7) {
        Cov <- Cov_not_shortened
        Cov[1] <- 0
        Cov <- swap(Cov, C_idx, 1)
        next
      }
      active <- c(active, indices[a])
      n_active <- a
    }
    if (method == "lasso" && n_iter > 0 && prev_alpha < alpha) break
    keep <- seq_len(n_active)
    s_a <- sign_active[keep]
    Lk <- L[keep, keep, drop = FALSE]
    ls <- dc_chol_solve(Lk, s_a)
    if (length(ls) == 1 && ls == 0) {
      ls <- 1
      AA <- 1
    } else {
      AA <- 1 / sqrt(sum(ls * s_a))
      i <- 0
      L_ <- Lk
      while (!is.finite(AA)) {
        diag(L_) <- diag(L_) + 2^i * eps
        ls <- dc_chol_solve(L_, s_a)
        AA <- 1 / sqrt(max(sum(ls * s_a), eps))
        i <- i + 1
      }
      ls <- ls * AA
    }
    rest <- if (n_active < p) (n_active + 1):p else integer()
    corr <- round(drop(crossprod(Gram[keep, rest, drop = FALSE], ls)), 15)
    g1 <- dc_min_pos((C - Cov) / (AA - corr + tiny32))
    gamma_ <- if (positive) min(g1, C / AA) else
      min(g1, dc_min_pos((C + Cov) / (AA + corr + tiny32)), C / AA)
    drop <- FALSE
    z <- -coef[active] / (ls + tiny32)
    z_pos <- dc_min_pos(z)
    if (z_pos < gamma_) {
      idx <- rev(which(z == z_pos))
      sign_active[idx] <- -sign_active[idx]
      if (method == "lasso") gamma_ <- z_pos
      drop <- TRUE
    }
    n_iter <- n_iter + 1
    prev_coef <- coef
    prev_alpha <- alpha
    coef <- numeric(p)
    coef[active] <- prev_coef[active] + gamma_ * ls
    Cov <- Cov - gamma_ * corr
    if (drop && method == "lasso") {
      for (ii in idx) {
        # remove row and column ii of the Cholesky factor
        Ld <- L[keep, keep, drop = FALSE][-ii, , drop = FALSE]
        R <- qr.R(qr(t(Ld)))
        R <- R * sign(diag(R))
        keep <- seq_len(length(keep) - 1)
        L[keep, keep] <- t(R)
      }
      dropped <- active[idx]
      active <- active[-idx]
      n_active <- length(active)
      for (ii in idx) {
        if (ii <= n_active) {
          for (i in ii:n_active) {
            indices <- swap(indices, i, i + 1)
            Gram[c(i, i + 1), ] <- Gram[c(i + 1, i), ]
            Gram[, c(i, i + 1)] <- Gram[, c(i + 1, i)]
          }
        }
      }
      temp <- Cov_copy[dropped] - drop(Gram_copy[dropped, , drop = FALSE] %*% coef)
      Cov <- c(temp, Cov)
      sign_active <- c(sign_active[-idx], numeric(length(idx)))
    }
  }
  coef
}

# Orthogonal matching pursuit from a Gram matrix, as scikit-learn's _gram_omp.
# Returns the coefficients and whether it stopped early.
dc_omp_gram <- function(Gram, Xy, k) {
  p <- length(Xy)
  min_float <- .Machine$double.eps
  indices <- seq_len(p)
  alpha <- Xy
  n_active <- 0
  gamma <- numeric()
  L <- matrix(0, k, k)
  early <- FALSE
  repeat {
    lam <- which.max(abs(alpha))
    if (lam <= n_active || alpha[lam]^2 < min_float) {
      early <- TRUE
      break
    }
    a <- n_active + 1
    if (n_active > 0) {
      keep <- seq_len(n_active)
      L[a, keep] <- forwardsolve(L[keep, keep, drop = FALSE], Gram[lam, keep])
      Lkk <- Gram[lam, lam] - sum(L[a, keep]^2)
      if (Lkk <= min_float) {
        early <- TRUE
        break
      }
      L[a, a] <- sqrt(Lkk)
    } else {
      L[1, 1] <- sqrt(Gram[lam, lam])
    }
    Gram[c(a, lam), ] <- Gram[c(lam, a), ]
    Gram[, c(a, lam)] <- Gram[, c(lam, a)]
    indices[c(a, lam)] <- indices[c(lam, a)]
    Xy[c(a, lam)] <- Xy[c(lam, a)]
    n_active <- a
    keep <- seq_len(n_active)
    gamma <- dc_chol_solve(L[keep, keep, drop = FALSE], Xy[keep])
    alpha <- Xy - drop(Gram[, keep, drop = FALSE] %*% gamma)
    if (n_active == k) break
  }
  coef <- numeric(p)
  coef[indices[seq_len(n_active)]] <- gamma
  list(coef = coef, early = early)
}

# Lasso by coordinate descent on a Gram matrix, transcribed from scikit-learn's
# enet_coordinate_descent_gram (cyclic order, gap safe screening, duality gap
# stopping rule): minimises 0.5 w'Qw - q'w + alpha |w|_1 for one sample whose
# squared norm is y2.
dc_cd_gap <- function(w, Qw, q, y2, alpha, positive, smaller_eps) {
  qw <- sum(w * q)
  R2 <- y2 + sum(w * Qw) - 2 * qw
  Ry <- y2 - qw
  XtA <- q - Qw
  if (alpha == 0) return(list(gap = sum(XtA^2), dual_norm = sum(XtA^2), XtA = XtA))
  dual_norm <- if (positive) max(XtA) else max(abs(XtA))
  primal <- 0.5 * R2 + alpha * sum(abs(w))
  scale <- if (dual_norm > alpha) alpha / dual_norm else 1
  gap <- primal - (-0.5 * scale^2 * R2 + scale * Ry)
  if (smaller_eps && abs(gap) <= 2 * .Machine$double.eps * primal) gap <- 0
  list(gap = gap, dual_norm = dual_norm, XtA = XtA)
}

dc_lasso_cd_one <- function(Q, q, y2, alpha, w, max_iter, positive, tol = 1e-8) {
  p <- length(q)
  d <- diag(Q)
  Qw <- drop(Q %*% w)
  d_w_tol <- tol
  tol <- tol * y2
  g <- dc_cd_gap(w, Qw, q, y2, alpha, positive, FALSE)
  if (g$gap >= 0 && g$gap <= tol) return(w)
  excluded <- logical(p)
  screen <- function(g, candidates) {
    if (alpha == 0) return(candidates[d[candidates] != 0])
    radius <- sqrt(2 * (abs(g$gap) + 4 * .Machine$double.eps * y2)) / alpha
    active <- integer()
    for (j in candidates) {
      if (d[j] == 0) {
        w[j] <<- 0
        excluded[j] <<- TRUE
        next
      }
      theta <- g$XtA[j] / max(alpha, g$dual_norm)
      if ((1 - abs(theta)) / sqrt(d[j]) <= radius) {
        active <- c(active, j)
        excluded[j] <<- FALSE
      } else {
        if (w[j] != 0) {
          Qw <<- Qw - w[j] * Q[j, ]
          w[j] <<- 0
        }
        excluded[j] <<- TRUE
      }
    }
    active
  }
  active <- screen(g, seq_len(p))
  for (n_iter in seq_len(max_iter)) {
    w_max <- 0
    d_w_max <- 0
    for (j in active) {
      if (d[j] == 0) next
      old <- w[j]
      tmp <- q[j] - Qw[j] + old * d[j]
      w[j] <- if (positive && tmp < 0) 0 else sign(tmp) * max(abs(tmp) - alpha, 0) / d[j]
      if (w[j] != old) Qw <- Qw + (w[j] - old) * Q[j, ]
      d_w_max <- max(d_w_max, abs(w[j] - old))
      w_max <- max(w_max, abs(w[j]))
    }
    if (w_max == 0 || d_w_max / w_max <= d_w_tol || n_iter == max_iter ||
        length(active) <= 1) {
      g <- dc_cd_gap(w, Qw, q, y2, alpha, positive, TRUE)
      if (g$gap <= tol) break
      active <- screen(g, which(!excluded))
    }
  }
  w
}

dc_lasso_cd <- function(G, B, Y, lambda, init = NULL, max_iter = 1000,
                        positive = FALSE) {
  Ct <- if (is.null(init)) matrix(0, nrow(G), ncol(B)) else init
  y2 <- colSums(Y^2)
  for (s in seq_len(ncol(B))) {
    Ct[, s] <- dc_lasso_cd_one(G, B[, s], y2[s], lambda, Ct[, s], max_iter,
                               positive)
  }
  Ct
}

dc_coding_algorithms <- c("lasso_lars", "lasso_cd", "lars", "omp", "threshold")

# sklearn.decomposition.sparse_encode: rows of X coded on the rows of D
dc_sparse_encode <- function(X, D, algorithm = "lasso_lars",
                             n_nonzero_coefs = NULL, alpha = NULL, init = NULL,
                             max_iter = 1000, positive = FALSE) {
  dc_choice(algorithm, "transform_algorithm", dc_coding_algorithms)
  if (positive && algorithm %in% c("omp", "lars")) {
    stop("Positive constraint not supported for '", algorithm, "' coding method",
         call. = FALSE)
  }
  if (ncol(D) != ncol(X)) {
    stop("Dictionary and X have different numbers of features", call. = FALSE)
  }
  n <- nrow(X)
  p <- ncol(X)
  k <- nrow(D)
  if (algorithm %in% c("lars", "omp")) {
    reg <- if (is.null(n_nonzero_coefs)) min(max(p / 10, 1), k) else n_nonzero_coefs
    reg <- as.integer(reg)
  } else {
    reg <- if (is.null(alpha)) 1 else alpha
  }
  gram <- tcrossprod(D)
  cov <- tcrossprod(D, X)
  code <- switch(algorithm,
    lasso_lars = t(vapply(seq_len(n), function(i)
      dc_lars_gram(gram, cov[, i], p, max_iter, reg / p, "lasso", positive),
      numeric(k))),
    lasso_cd = t(dc_lasso_cd(gram, cov, t(X), reg / p * p,
                             if (!is.null(init)) t(init), max_iter, positive)),
    lars = t(vapply(seq_len(n), function(i)
      dc_lars_gram(gram, cov[, i], p, reg, 0, "lar"), numeric(k))),
    threshold = {
      out <- t(sign(cov) * pmax(abs(cov) - reg, 0))
      if (positive) pmax(out, 0) else out
    },
    omp = {
      if (reg > k) {
        stop("The number of atoms cannot be more than the number of features",
             call. = FALSE)
      }
      fits <- lapply(seq_len(n), function(i) dc_omp_gram(gram, cov[, i], reg))
      if (any(vapply(fits, `[[`, TRUE, "early"))) {
        warning("Orthogonal matching pursuit ended prematurely because of ",
                "linear dependence in the dictionary", call. = FALSE)
      }
      t(vapply(fits, `[[`, numeric(k), "coef"))
    }
  )
  matrix(code, n, k)
}

# Block coordinate update of the dictionary rows (scikit-learn's _update_dict).
# Unused atoms are redrawn from a random row plus noise.
dc_update_dict <- function(D, Y, code, A = NULL, B = NULL, positive = FALSE,
                           stream = dc_stream(NULL)) {
  if (is.null(A)) A <- crossprod(code)
  if (is.null(B)) B <- crossprod(Y, code)
  for (k in seq_len(nrow(D))) {
    if (A[k, k] > 1e-6) {
      D[k, ] <- D[k, ] + (B[, k] - drop(A[k, ] %*% D)) / A[k, k]
    } else {
      newd <- Y[dc_draw(stream, sample.int(nrow(Y), 1)), ]
      sd <- sqrt(mean((newd - mean(newd))^2))
      level <- 0.01 * (if (sd == 0) 1 else sd)
      D[k, ] <- newd + dc_draw(stream, stats::rnorm(length(newd), 0, level))
      code[, k] <- 0
    }
    if (positive) D[k, ] <- pmax(D[k, ], 0)
    D[k, ] <- D[k, ] / max(sqrt(sum(D[k, ]^2)), 1)
  }
  list(D = D, code = code)
}

dc_resize_dict <- function(code, D, k) {
  r <- nrow(D)
  if (k <= r) {
    list(code = if (!is.null(code)) code[, seq_len(k), drop = FALSE],
         D = D[seq_len(k), , drop = FALSE])
  } else {
    list(code = if (!is.null(code)) cbind(code, matrix(0, nrow(code), k - r)),
         D = rbind(D, matrix(0, k - r, ncol(D))))
  }
}

# Batch dictionary learning (scikit-learn's _dict_learning)
dc_dict_learning <- function(X, k, alpha, max_iter, tol, method, method_max_iter,
                             dict_init, code_init, positive_dict, positive_code,
                             stream) {
  if (!is.null(code_init) && !is.null(dict_init)) {
    code <- dc_matrix(code_init, "code_init")
    D <- dc_matrix(dict_init, "dict_init")
    if (nrow(code) != nrow(X) || ncol(D) != ncol(X)) {
      stop("code_init must have one row per sample and dict_init one column ",
           "per feature", call. = FALSE)
    }
  } else {
    s <- dc_svd(X)
    f <- dc_flip(s$U, s$Vt)
    code <- f$U
    D <- f$Vt * s$d
  }
  r <- dc_resize_dict(code, D, k)
  code <- r$code
  D <- r$D
  errors <- numeric()
  ii <- 0
  for (ii in seq_len(max_iter)) {
    code <- dc_sparse_encode(X, D, method, alpha = alpha, init = code,
                             max_iter = method_max_iter, positive = positive_code)
    u <- dc_update_dict(D, X, code, positive = positive_dict, stream = stream)
    D <- u$D
    code <- u$code
    cost <- 0.5 * sum((X - code %*% D)^2) + alpha * sum(abs(code))
    errors <- c(errors, cost)
    if (ii > 1 && errors[ii - 1] - errors[ii] < tol * errors[ii]) break
  }
  list(code = code, D = D, errors = errors, n_iter = ii)
}

# Shared pieces of the sparse coding estimators -----------------------------

dc_coding_params <- function(params) {
  dc_choice(params$transform_algorithm, "transform_algorithm", dc_coding_algorithms)
  dc_whole(params$transform_n_nonzero_coefs, "transform_n_nonzero_coefs")
  if (!is.null(params$transform_alpha)) {
    dc_number(params$transform_alpha, "transform_alpha")
  }
  dc_flag(params$split_sign, "split_sign")
  dc_flag(params$positive_code, "positive_code")
  dc_whole(params$transform_max_iter, "transform_max_iter", null = FALSE,
           zero = TRUE)
}

dc_code_transform <- function(params, X, D) {
  alpha <- params$transform_alpha
  if (is.null(alpha) && !is.null(params$alpha)) alpha <- params$alpha
  code <- dc_sparse_encode(X, D, params$transform_algorithm,
                           params$transform_n_nonzero_coefs, alpha,
                           max_iter = params$transform_max_iter,
                           positive = params$positive_code)
  if (params$split_sign) code <- cbind(pmax(code, 0), -pmin(code, 0))
  code
}

dc_code_inverse <- function(params, code, D) {
  code <- dc_matrix(code)
  k <- nrow(D) * if (params$split_sign) 2 else 1
  if (ncol(code) != k) {
    stop("The code has ", ncol(code), " columns; expected ", k, call. = FALSE)
  }
  if (params$split_sign) {
    half <- seq_len(nrow(D))
    code <- code[, half, drop = FALSE] - code[, -half, drop = FALSE]
  }
  code %*% D
}

#' Sparse coding and dictionary learning
#'
#' Learn a dictionary whose sparse combinations reconstruct the data, or code
#' data on a fixed dictionary, following `sklearn.decomposition.SparseCoder`,
#' `DictionaryLearning` and `MiniBatchDictionaryLearning`.
#'
#' Codes come from `sparse_encode()`'s algorithms, implemented here: least
#' angle regression (`"lars"`, `"lasso_lars"`), coordinate descent
#' (`"lasso_cd"`), orthogonal matching pursuit (`"omp"`) and soft thresholding
#' (`"threshold"`). The lasso codes minimise
#' \eqn{\frac{1}{2}\|x - D^\top c\|^2 + \alpha\|c\|_1}{0.5 ||x - D'c||^2 +
#' alpha ||c||_1} for each row.
#'
#' `DictionaryLearning` starts from the SVD of the data (or from `code_init`
#' and `dict_init`, which are used only when both are given) and is
#' deterministic, matching scikit-learn. `MiniBatchDictionaryLearning` is
#' deterministic too when given `dict_init` and `shuffle = FALSE`; otherwise
#' its randomised SVD start and the row shuffle come from R's generator. Both
#' redraw an atom that falls out of use from a random row, as scikit-learn
#' does; a fit in which that happens is random and agrees with scikit-learn
#' only statistically (a smaller `alpha` keeps every atom in use).
#'
#' @section Construction:
#' `SparseCoder$new(dictionary, transform_algorithm = "omp",
#' transform_n_nonzero_coefs = NULL, transform_alpha = NULL,
#' split_sign = FALSE, positive_code = FALSE, transform_max_iter = 1000)`
#'
#' `DictionaryLearning$new(n_components = NULL, alpha = 1, max_iter = 1000,
#' tol = 1e-8, fit_algorithm = "lars", transform_algorithm = "omp",
#' transform_n_nonzero_coefs = NULL, transform_alpha = NULL, code_init = NULL,
#' dict_init = NULL, split_sign = FALSE, random_state = NULL,
#' positive_code = FALSE, positive_dict = FALSE, transform_max_iter = 1000)`
#'
#' `MiniBatchDictionaryLearning$new(n_components = NULL, alpha = 1,
#' max_iter = 1000, fit_algorithm = "lars", batch_size = 256, shuffle = TRUE,
#' dict_init = NULL, transform_algorithm = "omp",
#' transform_n_nonzero_coefs = NULL, transform_alpha = NULL,
#' split_sign = FALSE, random_state = NULL, positive_code = FALSE,
#' positive_dict = FALSE, transform_max_iter = 1000, tol = 1e-3,
#' max_no_improvement = 10)`
#'
#' * `dictionary`: the atoms, one row each.
#' * `fit_algorithm`: `"lars"` or `"cd"`, the lasso solver used while
#'   learning.
#' * `transform_algorithm`: `"omp"`, `"lasso_lars"`, `"lasso_cd"`, `"lars"`
#'   or `"threshold"`. `transform_n_nonzero_coefs` bounds the atoms used by
#'   `"omp"` and `"lars"` (default a tenth of the features, at least one);
#'   `transform_alpha` is the penalty of the others (default `alpha`, or 1 for
#'   `SparseCoder`).
#' * `split_sign`: return the positive and negative parts of the code side by
#'   side.
#' * `positive_code`, `positive_dict`: constrain the code or the dictionary to
#'   be non-negative (not with `"omp"` or `"lars"`).
#' * `max_no_improvement`: stop after this many mini-batches without a better
#'   smoothed cost; `tol` stops on a small change of the dictionary.
#'
#' @section Methods:
#' `$fit(X)`, `$transform(X)`, `$fit_transform(X)` (for `DictionaryLearning`
#' the code found while learning), `$inverse_transform(code)`,
#' `$set_params(...)`, `$clone()` and, for `MiniBatchDictionaryLearning`,
#' `$partial_fit(X)`. `SparseCoder$transform()` needs no fit.
#'
#' @section Fitted attributes:
#' `components_` (the dictionary, one atom per row), `n_components_`
#' (`SparseCoder`), `error_` and `n_iter_` (`DictionaryLearning`), `n_iter_`
#' and `n_steps_` (`MiniBatchDictionaryLearning`), `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name dictionary_learning
#' @examples
#' X <- scale(as.matrix(iris[1:4]))
#' dl <- DictionaryLearning$new(n_components = 3, alpha = 1, max_iter = 20,
#'                              transform_algorithm = "lasso_lars")
#' code <- dl$fit_transform(X)
#' mean(code == 0)
#' coder <- SparseCoder$new(dl$components_, transform_n_nonzero_coefs = 2)
#' head(coder$transform(X), 3)
NULL

#' @rdname dictionary_learning
#' @format NULL
#' @usage NULL
#' @export
SparseCoder <- list(new = function(dictionary, transform_algorithm = "omp",
                                   transform_n_nonzero_coefs = NULL,
                                   transform_alpha = NULL, split_sign = FALSE,
                                   positive_code = FALSE,
                                   transform_max_iter = 1000) {
  dictionary <- dc_matrix(dictionary, "dictionary")
  new_estimator(
    "SparseCoder", "transformer",
    list(dictionary = dictionary, transform_algorithm = transform_algorithm,
         transform_n_nonzero_coefs = transform_n_nonzero_coefs,
         transform_alpha = transform_alpha, split_sign = split_sign,
         positive_code = positive_code, transform_max_iter = transform_max_iter),
    fit = function(X, y, params) {
      dc_coding_params(params)
      D <- dc_matrix(params$dictionary, "dictionary")
      if (ncol(D) != ncol(X)) {
        stop("Dictionary and X have different numbers of features", call. = FALSE)
      }
      list(n_components_ = nrow(D))
    },
    transform = function(self, X) {
      dc_code_transform(self$params, X, dc_matrix(self$params$dictionary))
    },
    extra = function(obj, check) {
      obj$transform <- function(X) {
        X <- if (is.null(obj$n_features_in_)) features(X) else check(X)
        dc_coding_params(obj$params)
        dc_code_transform(obj$params, X, dc_matrix(obj$params$dictionary))
      }
      obj$inverse_transform <- function(X) {
        dc_code_inverse(obj$params, X, dc_matrix(obj$params$dictionary))
      }
    }
  )
})

#' @rdname dictionary_learning
#' @format NULL
#' @usage NULL
#' @export
DictionaryLearning <- list(new = function(n_components = NULL, alpha = 1,
                                          max_iter = 1000, tol = 1e-8,
                                          fit_algorithm = "lars",
                                          transform_algorithm = "omp",
                                          transform_n_nonzero_coefs = NULL,
                                          transform_alpha = NULL,
                                          code_init = NULL, dict_init = NULL,
                                          split_sign = FALSE,
                                          random_state = NULL,
                                          positive_code = FALSE,
                                          positive_dict = FALSE,
                                          transform_max_iter = 1000) {
  new_estimator(
    "DictionaryLearning", "transformer",
    list(n_components = n_components, alpha = alpha, max_iter = max_iter,
         tol = tol, fit_algorithm = fit_algorithm,
         transform_algorithm = transform_algorithm,
         transform_n_nonzero_coefs = transform_n_nonzero_coefs,
         transform_alpha = transform_alpha, code_init = code_init,
         dict_init = dict_init, split_sign = split_sign,
         random_state = random_state, positive_code = positive_code,
         positive_dict = positive_dict, transform_max_iter = transform_max_iter),
    fit = function(X, y, params) {
      dc_coding_params(params)
      dc_whole(params$n_components, "n_components")
      dc_number(params$alpha, "alpha")
      dc_whole(params$max_iter, "max_iter", null = FALSE, zero = TRUE)
      dc_number(params$tol, "tol")
      dc_choice(params$fit_algorithm, "fit_algorithm", c("lars", "cd"))
      dc_flag(params$positive_dict, "positive_dict")
      if (params$positive_code && params$fit_algorithm == "lars") {
        stop("Positive constraint not supported for 'lars' coding method",
             call. = FALSE)
      }
      k <- if (is.null(params$n_components)) ncol(X) else params$n_components
      fit <- dc_dict_learning(X, k, params$alpha, params$max_iter, params$tol,
                              paste0("lasso_", params$fit_algorithm),
                              params$transform_max_iter, params$dict_init,
                              params$code_init, params$positive_dict,
                              params$positive_code,
                              dc_stream(params$random_state))
      list(components_ = dc_names(fit$D, colnames(X), "atom"),
           error_ = fit$errors, n_iter_ = fit$n_iter, .code = fit$code)
    },
    transform = function(self, X) dc_code_transform(self$params, X, self$components_),
    extra = function(obj, check) {
      obj$fit_transform <- function(X, y = NULL) {
        obj$fit(X)
        code <- obj$.code
        if (obj$params$split_sign) code <- cbind(pmax(code, 0), -pmin(code, 0))
        code
      }
      obj$inverse_transform <- function(X) {
        if (is.null(obj$components_)) stop("Call fit first", call. = FALSE)
        dc_code_inverse(obj$params, X, obj$components_)
      }
    }
  )
})

#' @rdname dictionary_learning
#' @format NULL
#' @usage NULL
#' @export
MiniBatchDictionaryLearning <- list(new = function(n_components = NULL,
                                                   alpha = 1, max_iter = 1000,
                                                   fit_algorithm = "lars",
                                                   batch_size = 256,
                                                   shuffle = TRUE,
                                                   dict_init = NULL,
                                                   transform_algorithm = "omp",
                                                   transform_n_nonzero_coefs = NULL,
                                                   transform_alpha = NULL,
                                                   split_sign = FALSE,
                                                   random_state = NULL,
                                                   positive_code = FALSE,
                                                   positive_dict = FALSE,
                                                   transform_max_iter = 1000,
                                                   tol = 1e-3,
                                                   max_no_improvement = 10) {
  new_estimator(
    "MiniBatchDictionaryLearning", "transformer",
    list(n_components = n_components, alpha = alpha, max_iter = max_iter,
         fit_algorithm = fit_algorithm, batch_size = batch_size,
         shuffle = shuffle, dict_init = dict_init,
         transform_algorithm = transform_algorithm,
         transform_n_nonzero_coefs = transform_n_nonzero_coefs,
         transform_alpha = transform_alpha, split_sign = split_sign,
         random_state = random_state, positive_code = positive_code,
         positive_dict = positive_dict, transform_max_iter = transform_max_iter,
         tol = tol, max_no_improvement = max_no_improvement),
    fit = function(X, y, params) dc_mbdl_fit(X, params),
    transform = function(self, X) dc_code_transform(self$params, X, self$components_),
    extra = function(obj, check) {
      dc_partial_fit(obj, check, function(state, X, params) {
        if (is.null(state)) {
          dc_mbdl_check(params)
          stream <- dc_stream(params$random_state)
          k <- if (is.null(params$n_components)) ncol(X) else params$n_components
          D <- dc_mbdl_init(X, k, params, stream)
          state <- list(.stream = stream, .A = matrix(0, k, k),
                        .B = matrix(0, ncol(X), k), n_steps_ = 0)
        } else {
          D <- state$components_
          k <- nrow(D)
        }
        step <- dc_mbdl_step(X, D, state$.A, state$.B, params, state$.stream,
                             state$n_steps_)
        list(components_ = dc_names(step$D, colnames(X), "atom"), .A = step$A,
             .B = step$B, .stream = state$.stream,
             n_steps_ = state$n_steps_ + 1)
      })
      obj$inverse_transform <- function(X) {
        if (is.null(obj$components_)) stop("Call fit first", call. = FALSE)
        dc_code_inverse(obj$params, X, obj$components_)
      }
    }
  )
})

dc_mbdl_check <- function(params) {
  dc_coding_params(params)
  dc_whole(params$n_components, "n_components")
  dc_number(params$alpha, "alpha")
  dc_whole(params$max_iter, "max_iter", null = FALSE, zero = TRUE)
  dc_choice(params$fit_algorithm, "fit_algorithm", c("lars", "cd"))
  dc_whole(params$batch_size, "batch_size", null = FALSE)
  dc_flag(params$shuffle, "shuffle")
  dc_flag(params$positive_dict, "positive_dict")
  dc_number(params$tol, "tol")
  dc_whole(params$max_no_improvement, "max_no_improvement", zero = TRUE)
  if (params$positive_code && params$fit_algorithm == "lars") {
    stop("Positive constraint not supported for 'lars' coding method",
         call. = FALSE)
  }
}

dc_mbdl_init <- function(X, k, params, stream) {
  if (!is.null(params$dict_init)) {
    D <- dc_matrix(params$dict_init, "dict_init")
    if (ncol(D) != ncol(X)) {
      stop("dict_init must have one column per feature", call. = FALSE)
    }
  } else {
    s <- dc_randomized_svd(X, k, stream = stream)
    D <- s$Vt * s$d
  }
  dc_resize_dict(NULL, D, k)$D
}

dc_mbdl_step <- function(X, D, A, B, params, stream, step) {
  bs <- nrow(X)
  code <- dc_sparse_encode(X, D, paste0("lasso_", params$fit_algorithm),
                           alpha = params$alpha,
                           max_iter = params$transform_max_iter,
                           positive = params$positive_code)
  cost <- (0.5 * sum((X - code %*% D)^2) + params$alpha * sum(abs(code))) / bs
  theta <- if (step < bs - 1) (step + 1) * bs else bs^2 + step + 1 - bs
  beta <- (theta + 1 - bs) / (theta + 1)
  A <- beta * A + crossprod(code) / bs
  B <- beta * B + crossprod(X, code) / bs
  u <- dc_update_dict(D, X, code, A, B, params$positive_dict, stream)
  list(D = u$D, A = A, B = B, cost = cost)
}

dc_mbdl_fit <- function(X, params) {
  dc_mbdl_check(params)
  n <- nrow(X)
  k <- if (is.null(params$n_components)) ncol(X) else params$n_components
  bs <- min(params$batch_size, n)
  stream <- dc_stream(params$random_state)
  D <- dc_mbdl_init(X, k, params, stream)
  old <- D
  if (params$shuffle) X <- X[dc_draw(stream, sample.int(n)), , drop = FALSE]
  A <- matrix(0, k, k)
  B <- matrix(0, ncol(X), k)
  ewa <- ewa_min <- NULL
  no_improvement <- 0
  batches <- dc_batches(n, bs)
  per_iter <- ceiling(n / bs)
  n_steps <- params$max_iter * per_iter
  i <- 0
  while (i < n_steps) {
    rows <- batches[[i %% length(batches) + 1]]
    Xb <- X[rows, , drop = FALSE]
    step <- dc_mbdl_step(Xb, D, A, B, params, stream, i)
    D <- step$D
    A <- step$A
    B <- step$B
    i <- i + 1
    # scikit-learn's _check_convergence
    nb <- nrow(Xb)
    if (i > min(100, n / nb)) {
      if (is.null(ewa)) ewa <- step$cost else {
        a <- min(nb / (n + 1), 1)
        ewa <- ewa * (1 - a) + step$cost * a
      }
      if (params$tol > 0 && sqrt(sum((D - old)^2)) / k <= params$tol) break
      if (is.null(ewa_min) || ewa < ewa_min) {
        no_improvement <- 0
        ewa_min <- ewa
      } else {
        no_improvement <- no_improvement + 1
      }
      if (!is.null(params$max_no_improvement) &&
          no_improvement >= params$max_no_improvement) break
    }
    old <- D
  }
  list(components_ = dc_names(D, colnames(X), "atom"), n_steps_ = i,
       n_iter_ = ceiling(i / per_iter), .A = A, .B = B, .stream = stream)
}

# Sparse PCA --------------------------------------------------------------------

#' Sparse principal component analysis
#'
#' Principal components with sparse loadings, following
#' `sklearn.decomposition.SparsePCA` and `MiniBatchSparsePCA`: dictionary
#' learning on the transposed, centred data, so that the sparse codes become
#' the loadings, each scaled to unit length. Scores come from ridge regression
#' on the loadings.
#'
#' `SparsePCA` starts from an SVD (or from `U_init` and `V_init`, used only
#' together) and matches scikit-learn. `MiniBatchSparsePCA` is deterministic
#' with `shuffle = FALSE` when its randomised SVD start is exact (when the
#' number of features is at most `n_components + 10`); otherwise it uses R's
#' generator and agrees statistically.
#'
#' @section Construction:
#' `SparsePCA$new(n_components = NULL, alpha = 1, ridge_alpha = 0.01,
#' max_iter = 1000, tol = 1e-8, method = "lars", U_init = NULL, V_init = NULL,
#' random_state = NULL)`
#'
#' `MiniBatchSparsePCA$new(n_components = NULL, alpha = 1, ridge_alpha = 0.01,
#' max_iter = 1000, batch_size = 3, shuffle = TRUE, method = "lars",
#' random_state = NULL, tol = 1e-3, max_no_improvement = 10)`
#'
#' * `alpha`: the L1 penalty on the loadings.
#' * `ridge_alpha`: the ridge penalty used by `$transform()`.
#' * `method`: `"lars"` or `"cd"`.
#' * `U_init` (samples by components), `V_init` (components by features):
#'   starting scores and loadings.
#'
#' @section Methods:
#' `$fit(X)`, `$transform(X)`, `$fit_transform(X)`, `$inverse_transform(X)`,
#' `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `components_`, `n_components_`, `mean_`, `n_iter_`, `error_` (`SparsePCA`),
#' `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name sparse_pca
#' @examples
#' spca <- SparsePCA$new(n_components = 2, alpha = 2)$fit(scale(mtcars))
#' round(spca$components_, 2)
NULL

dc_spca_transform <- function(self, X) {
  C <- self$components_
  Xc <- sweep(X, 2, self$mean_)
  t(solve(tcrossprod(C) + diag(self$params$ridge_alpha, nrow(C)),
          C %*% t(Xc)))
}

dc_spca_extra <- function(obj, check) {
  obj$inverse_transform <- function(X) {
    if (is.null(obj$components_)) stop("Call fit first", call. = FALSE)
    X <- dc_matrix(X)
    if (ncol(X) != nrow(obj$components_)) {
      stop("X must have one column per component", call. = FALSE)
    }
    sweep(X %*% obj$components_, 2, obj$mean_, "+")
  }
}

dc_unit_rows <- function(C) {
  norms <- sqrt(rowSums(C^2))
  norms[norms == 0] <- 1
  C / norms
}

dc_spca_check <- function(params) {
  dc_whole(params$n_components, "n_components")
  dc_number(params$alpha, "alpha")
  dc_number(params$ridge_alpha, "ridge_alpha")
  dc_whole(params$max_iter, "max_iter", null = FALSE, zero = TRUE)
  dc_number(params$tol, "tol")
  dc_choice(params$method, "method", c("lars", "cd"))
}

#' @rdname sparse_pca
#' @format NULL
#' @usage NULL
#' @export
SparsePCA <- list(new = function(n_components = NULL, alpha = 1,
                                 ridge_alpha = 0.01, max_iter = 1000,
                                 tol = 1e-8, method = "lars", U_init = NULL,
                                 V_init = NULL, random_state = NULL) {
  new_estimator(
    "SparsePCA", "transformer",
    list(n_components = n_components, alpha = alpha, ridge_alpha = ridge_alpha,
         max_iter = max_iter, tol = tol, method = method, U_init = U_init,
         V_init = V_init, random_state = random_state),
    fit = function(X, y, params) {
      dc_spca_check(params)
      mean <- colMeans(X)
      Xc <- sweep(X, 2, mean)
      k <- if (is.null(params$n_components)) ncol(X) else params$n_components
      code_init <- if (!is.null(params$V_init)) t(dc_matrix(params$V_init, "V_init"))
      dict_init <- if (!is.null(params$U_init)) t(dc_matrix(params$U_init, "U_init"))
      fit <- dc_dict_learning(t(Xc), k, params$alpha, params$max_iter,
                              params$tol, paste0("lasso_", params$method), 1000,
                              dict_init, code_init, FALSE, FALSE,
                              dc_stream(params$random_state))
      f <- dc_flip(fit$code, fit$D)
      C <- dc_unit_rows(t(f$U))
      list(components_ = dc_names(C, colnames(X), "SPC"), n_components_ = nrow(C),
           error_ = fit$errors, n_iter_ = fit$n_iter, mean_ = mean)
    },
    transform = dc_spca_transform,
    extra = dc_spca_extra
  )
})

#' @rdname sparse_pca
#' @format NULL
#' @usage NULL
#' @export
MiniBatchSparsePCA <- list(new = function(n_components = NULL, alpha = 1,
                                          ridge_alpha = 0.01, max_iter = 1000,
                                          batch_size = 3, shuffle = TRUE,
                                          method = "lars", random_state = NULL,
                                          tol = 1e-3, max_no_improvement = 10) {
  new_estimator(
    "MiniBatchSparsePCA", "transformer",
    list(n_components = n_components, alpha = alpha, ridge_alpha = ridge_alpha,
         max_iter = max_iter, batch_size = batch_size, shuffle = shuffle,
         method = method, random_state = random_state, tol = tol,
         max_no_improvement = max_no_improvement),
    fit = function(X, y, params) {
      dc_spca_check(params)
      mean <- colMeans(X)
      Xc <- sweep(X, 2, mean)
      k <- if (is.null(params$n_components)) ncol(X) else params$n_components
      inner <- list(n_components = k, alpha = params$alpha,
                    max_iter = params$max_iter, fit_algorithm = params$method,
                    batch_size = params$batch_size, shuffle = params$shuffle,
                    dict_init = NULL,
                    transform_algorithm = paste0("lasso_", params$method),
                    transform_n_nonzero_coefs = NULL,
                    transform_alpha = params$alpha, split_sign = FALSE,
                    random_state = params$random_state, positive_code = FALSE,
                    positive_dict = FALSE, transform_max_iter = 1000,
                    tol = params$tol,
                    max_no_improvement = params$max_no_improvement)
      fit <- dc_mbdl_fit(t(Xc), inner)
      C <- dc_unit_rows(t(dc_code_transform(inner, t(Xc), fit$components_)))
      list(components_ = dc_names(C, colnames(X), "SPC"), n_components_ = nrow(C),
           n_iter_ = fit$n_iter_, mean_ = mean)
    },
    transform = dc_spca_transform,
    extra = dc_spca_extra
  )
})
