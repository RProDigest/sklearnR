# Gaussian mixtures in the manner of sklearn.mixture, fitted by EM
# (GaussianMixture) and by variational inference (BayesianGaussianMixture).
# Component numbers count from 0, as in scikit-learn.

#' Gaussian mixture models
#'
#' `GaussianMixture` fits a mixture of Gaussians by expectation-maximisation,
#' following `sklearn.mixture.GaussianMixture`; `BayesianGaussianMixture`
#' fits one by variational inference with a Dirichlet process or Dirichlet
#' distribution prior on the weights and Gaussian-Wishart priors on the
#' components, following `sklearn.mixture.BayesianGaussianMixture`, so that
#' surplus components get weights near zero. Each EM step is scikit-learn's,
#' so from the same start the fitted weights, means, covariances, precisions,
#' bounds and iteration counts are scikit-learn's. The random starts
#' (`"kmeans"`, `"k-means++"`, `"random"`, `"random_from_data"`) use R's
#' generator, so they give scikit-learn's solution only when EM reaches the
#' same optimum.
#'
#' @section Construction:
#' `GaussianMixture$new(n_components = 1, covariance_type = "full",
#' tol = 1e-3, reg_covar = 1e-6, max_iter = 100, n_init = 1,
#' init_params = "kmeans", weights_init = NULL, means_init = NULL,
#' precisions_init = NULL, random_state = NULL, warm_start = FALSE)`
#'
#' `BayesianGaussianMixture$new(n_components = 1, covariance_type = "full",
#' tol = 1e-3, reg_covar = 1e-6, max_iter = 100, n_init = 1,
#' init_params = "kmeans",
#' weight_concentration_prior_type = "dirichlet_process",
#' weight_concentration_prior = NULL, mean_precision_prior = NULL,
#' mean_prior = NULL, degrees_of_freedom_prior = NULL,
#' covariance_prior = NULL, random_state = NULL, warm_start = FALSE)`
#'
#' * `covariance_type`: `"full"` (one matrix per component), `"tied"` (one
#'   shared matrix), `"diag"` (one variance per component and feature) or
#'   `"spherical"` (one variance per component).
#' * `init_params`: how the first responsibilities are set: `"kmeans"`,
#'   `"k-means++"`, `"random"` or `"random_from_data"`. As an addition to
#'   scikit-learn, it may also be a matrix with one row per training row and
#'   one column per component holding starting responsibilities, which makes
#'   the fit deterministic.
#' * `weights_init`, `means_init`, `precisions_init`: starting values (the
#'   precisions as an array of `n_components` matrices for `"full"`, a matrix
#'   for `"tied"`, a component-by-feature matrix for `"diag"` and a vector for
#'   `"spherical"`). Given all three, no responsibilities are needed and the
#'   fit is deterministic.
#' * `warm_start`: refit from the previous solution, with one start.
#' * The `*_prior` settings default as in scikit-learn: weight concentration
#'   `1 / n_components`, mean precision 1, the feature means, `n_features`
#'   degrees of freedom and the sample covariance of the features.
#'
#' @section Methods:
#' `$fit(X)`, `$fit_predict(X)`, `$predict(X)` (the most probable component,
#' from 0), `$predict_proba(X)`, `$score_samples(X)` (log density of each
#' row), `$score(X)` (mean log density), `$sample(n_samples = 1)` (a list of
#' a matrix `X` and its components `y`, drawn with `random_state`),
#' `$set_params(...)` and `$clone()`. `GaussianMixture` also has `$aic(X)` and
#' `$bic(X)`.
#'
#' @section Fitted attributes:
#' `weights_`, `means_`, `covariances_`, `precisions_` and
#' `precisions_cholesky_` (arrays of dimension `n_components` by `n_features`
#' by `n_features` for `"full"`, laid out as scikit-learn lays them out),
#' `converged_`, `n_iter_`, `lower_bound_`, `lower_bounds_`,
#' `n_features_in_` and `feature_names_in_`. `BayesianGaussianMixture` adds
#' `weight_concentration_` (a list of two vectors for a Dirichlet process),
#' `mean_precision_`, `degrees_of_freedom_` and the priors used:
#' `weight_concentration_prior_`, `mean_precision_prior_`, `mean_prior_`,
#' `degrees_of_freedom_prior_` and `covariance_prior_`.
#'
#' @format NULL
#' @usage NULL
#' @name gaussian_mixture
#' @examples
#' gm <- GaussianMixture$new(n_components = 3, random_state = 0)$fit(iris[1:4])
#' table(gm$predict(iris[1:4]), iris$Species)
#' gm$bic(iris[1:4])
#' bg <- BayesianGaussianMixture$new(n_components = 5, max_iter = 500,
#'                                  random_state = 0)
#' round(bg$fit(iris[1:4])$weights_, 3)
NULL

#' @rdname gaussian_mixture
#' @format NULL
#' @usage NULL
#' @export
GaussianMixture <- list(new = function(n_components = 1,
                                       covariance_type = "full", tol = 1e-3,
                                       reg_covar = 1e-6, max_iter = 100,
                                       n_init = 1, init_params = "kmeans",
                                       weights_init = NULL, means_init = NULL,
                                       precisions_init = NULL,
                                       random_state = NULL,
                                       warm_start = FALSE) {
  cm_mixture_estimator(
    "GaussianMixture",
    list(n_components = n_components, covariance_type = covariance_type,
         tol = tol, reg_covar = reg_covar, max_iter = max_iter,
         n_init = n_init, init_params = init_params,
         weights_init = weights_init, means_init = means_init,
         precisions_init = precisions_init, random_state = random_state,
         warm_start = warm_start),
    cm_gmm_model, c("weights_", "means_", "covariances_",
                    "precisions_cholesky_")
  )
})

#' @rdname gaussian_mixture
#' @format NULL
#' @usage NULL
#' @export
BayesianGaussianMixture <- list(new = function(
    n_components = 1, covariance_type = "full", tol = 1e-3, reg_covar = 1e-6,
    max_iter = 100, n_init = 1, init_params = "kmeans",
    weight_concentration_prior_type = "dirichlet_process",
    weight_concentration_prior = NULL, mean_precision_prior = NULL,
    mean_prior = NULL, degrees_of_freedom_prior = NULL,
    covariance_prior = NULL, random_state = NULL, warm_start = FALSE) {
  cm_mixture_estimator(
    "BayesianGaussianMixture",
    list(n_components = n_components, covariance_type = covariance_type,
         tol = tol, reg_covar = reg_covar, max_iter = max_iter,
         n_init = n_init, init_params = init_params,
         weight_concentration_prior_type = weight_concentration_prior_type,
         weight_concentration_prior = weight_concentration_prior,
         mean_precision_prior = mean_precision_prior, mean_prior = mean_prior,
         degrees_of_freedom_prior = degrees_of_freedom_prior,
         covariance_prior = covariance_prior, random_state = random_state,
         warm_start = warm_start),
    cm_bgmm_model, c("weight_concentration_", "mean_precision_", "means_",
                     "degrees_of_freedom_", "covariances_",
                     "precisions_cholesky_")
  )
})

# Shared estimator ------------------------------------------------------------

cm_mixture_estimator <- function(name, params, model, state) {
  # the previous solution, handed to fit during a warm-started refit
  warm <- new.env(parent = emptyenv())
  new_estimator(
    name, "clusterer", params,
    fit = function(X, y, params) {
      cm_mixture_fit(X, params, model(params), warm$previous)
    },
    predict = function(self, X) {
      max.col(cm_weighted_log_prob(self, X), ties.method = "first") - 1L
    },
    extra = function(obj, check) {
      fit <- obj$fit
      obj$fit <- function(X, y = NULL) {
        warm$previous <- if (isTRUE(obj$params$warm_start) &&
                             !is.null(obj$converged_)) {
          c(mget(c(state, "lower_bound_"), envir = obj),
            list(n_features = obj$n_features_in_))
        }
        on.exit(warm$previous <- NULL)
        fit(X, y)
      }
      obj$fit_predict <- function(X, y = NULL) obj$fit(X)$predict(X)
      obj$predict_proba <- function(X) {
        exp(cm_log_resp(cm_weighted_log_prob(obj, check(X)))$log_resp)
      }
      obj$score_samples <- function(X) {
        cm_logsumexp(cm_weighted_log_prob(obj, check(X)))
      }
      obj$score <- function(X, y = NULL) mean(obj$score_samples(X))
      obj$sample <- function(n_samples = 1) {
        if (is.null(obj$means_)) stop("Call fit first", call. = FALSE)
        stopifnot(is_count(n_samples))
        cm_mixture_sample(obj, n_samples)
      }
      if (name == "GaussianMixture") {
        n_par <- function() {
          k <- obj$params$n_components
          d <- obj$n_features_in_
          cov <- switch(obj$params$covariance_type,
                        full = k * d * (d + 1) / 2, diag = k * d,
                        tied = d * (d + 1) / 2, spherical = k)
          as.integer(cov + d * k + k - 1)
        }
        obj$bic <- function(X) {
          X <- check(X)
          -2 * obj$score(X) * nrow(X) + n_par() * log(nrow(X))
        }
        obj$aic <- function(X) {
          X <- check(X)
          -2 * obj$score(X) * nrow(X) + 2 * n_par()
        }
      }
    }
  )
}

cm_check_mixture <- function(X, params) {
  k <- params$n_components
  if (!is_count(k)) stop("n_components must be a whole number", call. = FALSE)
  if (nrow(X) < 2) stop("A mixture needs at least two rows", call. = FALSE)
  if (nrow(X) < k) {
    stop("Expected at least n_components = ", k, " rows, got ", nrow(X),
         call. = FALSE)
  }
  if (!params$covariance_type %in% c("full", "tied", "diag", "spherical")) {
    stop("covariance_type must be \"full\", \"tied\", \"diag\" or ",
         "\"spherical\"", call. = FALSE)
  }
  check_positive(params$tol, "tol", zero = TRUE)
  check_positive(params$reg_covar, "reg_covar", zero = TRUE)
  if (!is.numeric(params$max_iter) || length(params$max_iter) != 1 ||
      params$max_iter < 0 || params$max_iter != floor(params$max_iter)) {
    stop("max_iter must be a whole number", call. = FALSE)
  }
  stopifnot(is_count(params$n_init), is_flag(params$warm_start))
  init <- params$init_params
  if (is.matrix(init) || is.data.frame(init)) {
    init <- as.matrix(init)
    if (!is.numeric(init) || !identical(dim(init), c(nrow(X), as.integer(k))) ||
        any(!is.finite(init)) || any(init < 0)) {
      stop("A matrix init_params must hold non-negative responsibilities, one ",
           "row per training row and one column per component", call. = FALSE)
    }
  } else if (!is.character(init) || length(init) != 1 ||
             !init %in% c("kmeans", "k-means++", "random",
                          "random_from_data")) {
    stop("init_params must be \"kmeans\", \"k-means++\", \"random\", ",
         "\"random_from_data\" or a matrix of responsibilities", call. = FALSE)
  }
}

# Starting responsibilities, drawn from R's generator
cm_start_resp <- function(X, k, init) {
  n <- nrow(X)
  if (is.matrix(init) || is.data.frame(init)) return(as.matrix(init) + 0)
  resp <- matrix(0, n, k)
  switch(init,
    kmeans = {
      labels <- KMeans$new(n_clusters = k, n_init = 1)$fit(X)$labels_
      resp[cbind(seq_len(n), labels + 1L)] <- 1
    },
    "k-means++" = resp[cbind(cm_kmeans_pp(X, k), seq_len(k))] <- 1,
    random = {
      resp <- matrix(stats::runif(n * k), n, k, byrow = TRUE)
      resp <- resp / rowSums(resp)
    },
    random_from_data = resp[cbind(sample.int(n, k), seq_len(k))] <- 1
  )
  resp
}

# Rows chosen by k-means++ seeding (scikit-learn's kmeans_plusplus), from 1
cm_kmeans_pp <- function(X, k) {
  n <- nrow(X)
  trials <- 2 + floor(log(k))
  chosen <- integer(k)
  chosen[1] <- sample.int(n, 1)
  closest <- pairwise_distances(X, X[chosen[1], , drop = FALSE],
                                "sqeuclidean")[, 1]
  pot <- sum(closest)
  for (c in seq_len(k)[-1]) {
    cand <- if (pot <= 0) sample.int(n, trials, replace = TRUE) else
      pmin(findInterval(stats::runif(trials) * pot, cumsum(closest)) + 1, n)
    D <- pairwise_distances(X[cand, , drop = FALSE], X, "sqeuclidean")
    D <- pmin(D, matrix(closest, nrow(D), n, byrow = TRUE))
    pots <- rowSums(D)
    best <- which.min(pots)
    chosen[c] <- cand[best]
    closest <- D[best, ]
    pot <- pots[best]
  }
  chosen
}

# scikit-learn's BaseMixture.fit_predict loop
cm_mixture_fit <- function(X, params, model, previous) {
  cm_check_mixture(X, params)
  if (!is.null(previous) && previous$n_features != ncol(X)) {
    stop("A warm start needs the same features as the previous fit",
         call. = FALSE)
  }
  priors <- model$check(X)
  do_init <- is.null(previous)
  n_init <- if (do_init) params$n_init else 1
  best <- NULL
  best_bound <- -Inf
  converged_best <- FALSE
  with_seed(params$random_state, {
    for (init in seq_len(n_init)) {
      st <- if (do_init) model$initialize(X, priors) else
        previous[setdiff(names(previous), c("lower_bound_", "n_features"))]
      bound <- if (do_init) -Inf else previous$lower_bound_
      bounds <- numeric()
      if (params$max_iter == 0) {
        best <- st
        best_iter <- 0
        next
      }
      converged <- FALSE
      for (it in seq_len(params$max_iter)) {
        prev <- bound
        e <- cm_log_resp(model$weighted(st, X, priors))
        st <- model$m_step(X, exp(e$log_resp), priors)
        bound <- model$bound(st, e$log_resp, mean(e$norm), priors, ncol(X))
        bounds <- c(bounds, bound)
        if (abs(bound - prev) < params$tol) {
          converged <- TRUE
          break
        }
      }
      if (bound > best_bound || best_bound == -Inf) {
        best_bound <- bound
        best <- st
        best_iter <- it
        best_bounds <- bounds
        converged_best <- converged
      }
    }
  })
  if (!converged_best && params$max_iter > 0) {
    warning("The best start did not converge; try other starts, a larger ",
            "max_iter or tol, or check for degenerate data", call. = FALSE)
  }
  out <- model$finish(best, priors, colnames(X))
  out$converged_ <- converged_best
  out$n_iter_ <- best_iter
  out$lower_bound_ <- best_bound
  out$lower_bounds_ <- if (params$max_iter == 0) numeric() else best_bounds
  c(out, priors$attributes)
}

cm_logsumexp <- function(A) {
  top <- apply(A, 1, max)
  top[!is.finite(top)] <- 0
  log(rowSums(exp(A - top))) + top
}

cm_log_resp <- function(weighted) {
  norm <- cm_logsumexp(weighted)
  list(norm = norm, log_resp = weighted - norm)
}

cm_weighted_log_prob <- function(self, X) {
  model <- if (self$name == "GaussianMixture") cm_gmm_model(self$params) else
    cm_bgmm_model(self$params)
  priors <- list(mean_prior = self$mean_prior_)
  model$weighted(mget(model$state, envir = self), X, priors)
}

# Gaussian pieces --------------------------------------------------------------

cm_gauss_params <- function(X, resp, reg, type) {
  nk <- colSums(resp) + 10 * .Machine$double.eps
  means <- crossprod(resp, X) / nk
  d <- ncol(X)
  k <- ncol(resp)
  cov <- switch(type,
    full = {
      cv <- array(0, c(k, d, d))
      for (j in seq_len(k)) {
        diff <- sweep(X, 2, means[j, ])
        cv[j, , ] <- crossprod(resp[, j] * diff, diff) / nk[j]
        diag(cv[j, , ]) <- diag(cv[j, , ]) + reg
      }
      cv
    },
    tied = {
      cv <- crossprod(X) - crossprod(means * nk, means)
      cv <- cv / sum(nk)
      diag(cv) <- diag(cv) + reg
      cv
    },
    diag = crossprod(resp, X * X) / nk - means^2 + reg,
    spherical = rowMeans(crossprod(resp, X * X) / nk - means^2 + reg)
  )
  list(nk = nk, means = means, cov = cov)
}

cm_cholesky_failed <- function() {
  stop("Fitting the mixture failed because some components have an ",
       "ill-defined covariance (for instance from single or collapsed rows); ",
       "use fewer components, a larger reg_covar or scaled features",
       call. = FALSE)
}

cm_chol <- function(S) {
  tryCatch(chol(S), error = function(e) cm_cholesky_failed())
}

# Cholesky factors of the precisions, from the covariances
cm_prec_chol <- function(cov, type) {
  switch(type,
    full = {
      pc <- cov
      for (j in seq_len(dim(cov)[1])) {
        pc[j, , ] <- backsolve(cm_chol(cov[j, , ]), diag(dim(cov)[2]))
      }
      pc
    },
    tied = backsolve(cm_chol(cov), diag(ncol(cov))),
    {
      if (any(cov <= 0)) cm_cholesky_failed()
      1 / sqrt(cov)
    }
  )
}

# Cholesky factors from given precisions, upper triangular as in scikit-learn
cm_prec_chol_from_prec <- function(prec, type) {
  flip <- function(P) {
    r <- rev(seq_len(nrow(P)))
    t(cm_chol(P[r, r]))[r, r]
  }
  switch(type,
    full = {
      pc <- prec
      for (j in seq_len(dim(prec)[1])) pc[j, , ] <- flip(prec[j, , ])
      pc
    },
    tied = flip(prec),
    sqrt(prec)
  )
}

cm_precisions <- function(pc, type) {
  switch(type,
    full = {
      p <- pc
      for (j in seq_len(dim(pc)[1])) p[j, , ] <- tcrossprod(pc[j, , ])
      p
    },
    tied = tcrossprod(pc),
    pc^2
  )
}

cm_log_det_chol <- function(pc, type, d) {
  switch(type,
    full = vapply(seq_len(dim(pc)[1]), function(j) {
      sum(log(diag(pc[j, , ])))
    }, 0),
    tied = sum(log(diag(pc))),
    diag = rowSums(log(pc)),
    spherical = d * log(pc)
  )
}

cm_log_gauss <- function(X, means, pc, type) {
  n <- nrow(X)
  d <- ncol(X)
  k <- nrow(means)
  log_det <- cm_log_det_chol(pc, type, d)
  lp <- switch(type,
    full = vapply(seq_len(k), function(j) {
      P <- pc[j, , ]
      y <- sweep(X %*% P, 2, as.vector(means[j, ] %*% P))
      rowSums(y^2)
    }, numeric(n)),
    tied = {
      Xp <- X %*% pc
      mp <- means %*% pc
      sweep(-2 * tcrossprod(Xp, mp), 2, rowSums(mp^2), "+") + rowSums(Xp^2)
    },
    diag = {
      prec <- pc^2
      sweep(-2 * tcrossprod(X, means * prec) + tcrossprod(X^2, prec), 2,
            rowSums(means^2 * prec), "+")
    },
    spherical = {
      prec <- pc^2
      sweep(-2 * sweep(tcrossprod(X, means), 2, prec, "*") +
              outer(rowSums(X^2), prec), 2, rowSums(means^2) * prec, "+")
    }
  )
  lp <- matrix(lp, n, k)
  sweep(-0.5 * (d * log(2 * pi) + lp), 2, log_det, "+")
}

cm_check_shape <- function(x, shape, what) {
  dims <- if (is.null(dim(x))) length(x) else dim(x)
  if (!is.numeric(x) || !identical(as.integer(dims), as.integer(shape)) ||
      any(!is.finite(x))) {
    stop(what, " must have shape (", paste(shape, collapse = ", "), ")",
         call. = FALSE)
  }
}

cm_check_spd <- function(P, what) {
  if (any(abs(P - t(P)) > 1e-8 + 1e-5 * abs(t(P))) ||
      any(eigen(P, symmetric = TRUE, only.values = TRUE)$values <= 0)) {
    stop(what, " must be symmetric and positive definite", call. = FALSE)
  }
}

cm_check_precisions <- function(prec, type, k, d) {
  shape <- switch(type, full = c(k, d, d), tied = c(d, d), diag = c(k, d),
                  spherical = k)
  if (is.data.frame(prec)) prec <- as.matrix(prec)
  cm_check_shape(prec, shape, paste0("precisions_init (", type, ")"))
  if (type == "full") {
    for (j in seq_len(k)) cm_check_spd(prec[j, , ], "Each precision matrix")
  } else if (type == "tied") {
    cm_check_spd(prec, "The tied precision matrix")
  } else if (any(prec <= 0)) {
    stop("precisions_init must be positive", call. = FALSE)
  }
  prec
}

# Gaussian mixture by EM -------------------------------------------------------

cm_gmm_model <- function(params) {
  type <- params$covariance_type
  k <- params$n_components
  reg <- params$reg_covar
  list(
    state = c("weights_", "means_", "covariances_", "precisions_cholesky_"),
    check = function(X) {
      d <- ncol(X)
      w <- params$weights_init
      if (!is.null(w)) {
        cm_check_shape(w, k, "weights_init")
        if (any(w < 0) || any(w > 1)) {
          stop("weights_init must lie in [0, 1]", call. = FALSE)
        }
        if (abs(1 - sum(w)) > 1e-8) {
          stop("weights_init must sum to 1", call. = FALSE)
        }
      }
      m <- params$means_init
      if (!is.null(m)) {
        m <- as.matrix(m)
        cm_check_shape(m, c(k, d), "means_init")
      }
      p <- params$precisions_init
      if (!is.null(p)) p <- cm_check_precisions(p, type, k, d)
      list(weights = if (!is.null(w)) as.numeric(w), means = m, precisions = p)
    },
    initialize = function(X, priors) {
      st <- list(weights_ = priors$weights, means_ = priors$means,
                 covariances_ = NULL, precisions_cholesky_ = NULL)
      if (is.null(priors$weights) || is.null(priors$means) ||
          is.null(priors$precisions)) {
        g <- cm_gauss_params(X, cm_start_resp(X, k, params$init_params),
                             reg, type)
        if (is.null(st$weights_)) st$weights_ <- g$nk / nrow(X)
        if (is.null(st$means_)) st$means_ <- g$means
        if (is.null(priors$precisions)) {
          st$covariances_ <- g$cov
          st$precisions_cholesky_ <- cm_prec_chol(g$cov, type)
        }
      }
      if (!is.null(priors$precisions)) {
        st$precisions_cholesky_ <- cm_prec_chol_from_prec(priors$precisions,
                                                          type)
      }
      st
    },
    weighted = function(st, X, priors) {
      sweep(cm_log_gauss(X, st$means_, st$precisions_cholesky_, type), 2,
            log(st$weights_), "+")
    },
    m_step = function(X, resp, priors) {
      g <- cm_gauss_params(X, resp, reg, type)
      list(weights_ = g$nk / sum(g$nk), means_ = g$means,
           covariances_ = g$cov,
           precisions_cholesky_ = cm_prec_chol(g$cov, type))
    },
    bound = function(st, log_resp, norm, priors, d) norm,
    finish = function(st, priors, names) {
      colnames(st$means_) <- names
      st$precisions_ <- cm_precisions(st$precisions_cholesky_, type)
      st
    }
  )
}

# Variational Gaussian mixture -------------------------------------------------

cm_bgmm_model <- function(params) {
  type <- params$covariance_type
  k <- params$n_components
  reg <- params$reg_covar
  process <- identical(params$weight_concentration_prior_type,
                       "dirichlet_process")
  estimate <- function(X, resp, priors) {
    g <- cm_gauss_params(X, resp, reg, type)
    nk <- g$nk
    xk <- g$means
    sk <- g$cov
    wcp <- priors$weight_concentration_prior
    wc <- if (process) {
      list(1 + nk, wcp + c(rev(cumsum(rev(nk)))[-1], 0))
    } else {
      wcp + nk
    }
    mpp <- priors$mean_precision_prior
    mp <- mpp + nk
    means <- (mpp * matrix(priors$mean_prior, k, ncol(X), byrow = TRUE) +
                nk * xk) / mp
    dofp <- priors$degrees_of_freedom_prior
    cp <- priors$covariance_prior
    diff <- sweep(xk, 2, priors$mean_prior)
    if (type == "tied") {
      dof <- dofp + sum(nk) / k
      cov <- cp + sk * sum(nk) / k + mpp / k * crossprod(diff * (nk / mp), diff)
      cov <- cov / dof
    } else {
      dof <- dofp + nk
      cov <- switch(type,
        full = {
          cv <- array(0, dim(sk))
          for (j in seq_len(k)) {
            cv[j, , ] <- (cp + nk[j] * sk[j, , ] + nk[j] * mpp / mp[j] *
                            tcrossprod(diff[j, ])) / dof[j]
          }
          cv
        },
        diag = (cp_row(cp, k) + nk * (sk + (mpp / mp) * diff^2)) / dof,
        spherical = (cp + nk * (sk + mpp / mp * rowMeans(diff^2))) / dof
      )
    }
    list(weight_concentration_ = wc, mean_precision_ = mp, means_ = means,
         degrees_of_freedom_ = dof, covariances_ = cov,
         precisions_cholesky_ = cm_prec_chol(cov, type))
  }
  cp_row <- function(cp, k) matrix(cp, k, length(cp), byrow = TRUE)
  log_weights <- function(wc) {
    if (process) {
      dsum <- digamma(wc[[1]] + wc[[2]])
      digamma(wc[[1]]) - dsum + c(0, cumsum(digamma(wc[[2]]) - dsum)[-k])
    } else {
      digamma(wc) - digamma(sum(wc))
    }
  }
  wishart_norm <- function(dof, log_det, d) {
    -(dof * log_det + dof * d * 0.5 * log(2) +
        vapply(dof, function(v) sum(lgamma(0.5 * (v - seq_len(d) + 1))), 0))
  }
  list(
    state = c("weight_concentration_", "mean_precision_", "means_",
              "degrees_of_freedom_", "covariances_", "precisions_cholesky_"),
    check = function(X) {
      d <- ncol(X)
      if (!process && !identical(params$weight_concentration_prior_type,
                                 "dirichlet_distribution")) {
        stop("weight_concentration_prior_type must be \"dirichlet_process\" ",
             "or \"dirichlet_distribution\"", call. = FALSE)
      }
      wcp <- params$weight_concentration_prior
      if (is.null(wcp)) {
        wcp <- 1 / k
      } else {
        check_positive(wcp, "weight_concentration_prior")
      }
      mpp <- params$mean_precision_prior
      if (is.null(mpp)) {
        mpp <- 1
      } else {
        check_positive(mpp, "mean_precision_prior")
      }
      mean_prior <- params$mean_prior
      if (is.null(mean_prior)) {
        mean_prior <- colMeans(X)
      } else {
        cm_check_shape(mean_prior, d, "mean_prior")
        mean_prior <- as.numeric(mean_prior)
      }
      dofp <- params$degrees_of_freedom_prior
      if (is.null(dofp)) {
        dofp <- d
      } else {
        check_positive(dofp, "degrees_of_freedom_prior")
        if (dofp <= d - 1) {
          stop("degrees_of_freedom_prior must be greater than ", d - 1,
               call. = FALSE)
        }
      }
      cp <- params$covariance_prior
      if (is.null(cp)) {
        cp <- switch(type, full = , tied = stats::cov(X),
                     diag = apply(X, 2, stats::var),
                     spherical = mean(apply(X, 2, stats::var)))
        cp <- unname(cp)
      } else if (type %in% c("full", "tied")) {
        cp <- as.matrix(cp)
        cm_check_shape(cp, c(d, d), "covariance_prior")
        cm_check_spd(cp, "covariance_prior")
        cp <- unname(cp)
      } else if (type == "diag") {
        cm_check_shape(cp, d, "covariance_prior")
        if (any(cp <= 0)) {
          stop("covariance_prior must be positive", call. = FALSE)
        }
        cp <- as.numeric(cp)
      } else {
        check_positive(cp, "covariance_prior")
      }
      names(mean_prior) <- colnames(X)
      list(weight_concentration_prior = wcp, mean_precision_prior = mpp,
           mean_prior = unname(mean_prior), degrees_of_freedom_prior = dofp,
           covariance_prior = cp,
           attributes = list(weight_concentration_prior_ = wcp,
                             mean_precision_prior_ = mpp,
                             mean_prior_ = mean_prior,
                             degrees_of_freedom_prior_ = dofp,
                             covariance_prior_ = cp))
    },
    initialize = function(X, priors) {
      estimate(X, cm_start_resp(X, k, params$init_params), priors)
    },
    weighted = function(st, X, priors) {
      d <- ncol(X)
      dof <- st$degrees_of_freedom_
      gauss <- sweep(cm_log_gauss(X, st$means_, st$precisions_cholesky_, type),
                     2, rep_len(0.5 * d * log(dof), k), "-")
      log_lambda <- d * log(2) +
        vapply(dof, function(v) sum(digamma(0.5 * (v - seq_len(d) + 1))), 0)
      out <- sweep(gauss, 2, 0.5 * (log_lambda - d / st$mean_precision_), "+")
      sweep(out, 2, log_weights(st$weight_concentration_), "+")
    },
    m_step = function(X, resp, priors) estimate(X, resp, priors),
    bound = function(st, log_resp, norm, priors, d) {
      dof <- st$degrees_of_freedom_
      log_det <- cm_log_det_chol(st$precisions_cholesky_, type, d) -
        0.5 * d * log(dof)
      log_wishart <- if (type == "tied") k * wishart_norm(dof, log_det, d) else
        sum(wishart_norm(dof, log_det, d))
      wc <- st$weight_concentration_
      log_norm_weight <- if (process) -sum(lbeta(wc[[1]], wc[[2]])) else
        lgamma(sum(wc)) - sum(lgamma(wc))
      -sum(exp(log_resp) * log_resp) - log_wishart - log_norm_weight -
        0.5 * d * sum(log(st$mean_precision_))
    },
    finish = function(st, priors, names) {
      wc <- st$weight_concentration_
      w <- if (process) {
        s <- wc[[1]] + wc[[2]]
        wc[[1]] / s * c(1, cumprod((wc[[2]] / s)[-k]))
      } else wc
      st$weights_ <- w / sum(w)
      colnames(st$means_) <- names
      st$precisions_ <- cm_precisions(st$precisions_cholesky_, type)
      st
    }
  )
}

# Draws from a fitted mixture -------------------------------------------------

cm_mixture_sample <- function(obj, n) {
  type <- obj$params$covariance_type
  w <- obj$weights_
  k <- length(w)
  d <- ncol(obj$means_)
  with_seed(obj$params$random_state, {
    counts <- as.vector(stats::rmultinom(1, n, w))
    parts <- lapply(seq_len(k), function(j) {
      m <- counts[j]
      if (!m) return(matrix(0, 0, d))
      Z <- matrix(stats::rnorm(m * d), m, d)
      mu <- obj$means_[j, ]
      if (type %in% c("full", "tied")) {
        S <- if (type == "full") obj$covariances_[j, , ] else obj$covariances_
        sweep(Z %*% chol(S), 2, mu, "+")
      } else {
        sd <- if (type == "diag") sqrt(obj$covariances_[j, ]) else
          sqrt(obj$covariances_[j])
        sweep(sweep(Z, 2, sd, "*"), 2, mu, "+")
      }
    })
    X <- do.call(rbind, parts)
    colnames(X) <- colnames(obj$means_)
    list(X = X, y = rep(seq_len(k) - 1L, counts))
  })
}
